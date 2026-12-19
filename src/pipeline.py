"""End-to-end pipeline syncing telemetry, YOLO, VLM, alerts, and SQLite indexing."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from src.alert_engine import evaluate_clip_alerts
from src.detector import load_model, process_video_detections
from src.indexer import (
    DEFAULT_DB_PATH,
    clear_clip_alerts,
    init_db,
    insert_alert,
    upsert_frames,
    upsert_summary,
)
from src.telemetry_sim import write_telemetry_for_video
from src.vlm_client import analyze_frame, summarize_clip

DEFAULT_VIDEOS_DIR = Path("data/videos")
DEFAULT_TELEMETRY_DIR = Path("data/telemetry")
DEFAULT_FRAMES_DIR = Path("data/frames")
DEFAULT_API_DELAY_S = 4.0


def _short_time(timestamp: str) -> str:
    """Format an ISO timestamp as HH:MM for concise clear-frame descriptions."""
    if not timestamp:
        return "unknown time"
    try:
        return datetime.fromisoformat(timestamp).strftime("%H:%M")
    except ValueError:
        return timestamp


def _load_or_generate_telemetry(
    video_path: Path,
    clip_id: str,
    telemetry_dir: Path,
) -> dict[int, dict[str, Any]]:
    """Load telemetry JSON indexed by frame_id, generating it if missing."""
    telemetry_path = telemetry_dir / f"{clip_id}.json"
    if not telemetry_path.is_file():
        print(f"[{clip_id}] Telemetry missing; generating {telemetry_path.as_posix()}...", flush=True)
        telemetry_path = write_telemetry_for_video(
            video_path, output_dir=telemetry_dir, clip_id=clip_id
        )

    events = json.loads(telemetry_path.read_text(encoding="utf-8"))
    return {int(event["frame_id"]): event for event in events}


def _build_clear_frame_record(
    clip_id: str,
    frame_id: int,
    thumbnail_path: str,
    telemetry_event: dict[str, Any],
) -> dict[str, Any]:
    """Build a FrameRecord directly for empty frames without calling Gemini VLM."""
    timestamp = str(telemetry_event.get("timestamp", ""))
    zone = str(telemetry_event.get("zone", "main_gate"))
    return {
        "clip_id": clip_id,
        "frame_id": frame_id,
        "timestamp": timestamp,
        "zone": zone,
        "yolo_objects": [],
        "vlm_objects": [],
        "activity": "clear",
        "description": (
            f"No security-relevant objects detected at {zone} ({_short_time(timestamp)})."
        ),
        "thumbnail_path": thumbnail_path,
        "telemetry_json": json.dumps(telemetry_event),
    }


def _sleep_if_needed(offline: bool, api_delay_s: float, made_online_call: bool) -> None:
    """Pause between consecutive online API calls to respect free-tier RPM limits."""
    if not offline and api_delay_s > 0 and made_online_call:
        time.sleep(api_delay_s)


def _run_clip_pipeline(
    video_path: str | Path,
    *,
    model: Any | None,
    db_path: str | Path,
    telemetry_dir: str | Path,
    frames_dir: str | Path,
    offline: bool,
    enable_phone_alerts: bool,
    api_delay_s: float,
) -> dict[str, Any]:
    """Internal clip runner accepting an optional preloaded YOLO model."""
    if api_delay_s < 0:
        raise ValueError(f"api_delay_s must be >= 0, got {api_delay_s}")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    clip_id = path.stem
    mode_label = "offline" if offline else "online"
    print(f"\n=== Processing {clip_id} ({mode_label}) ===", flush=True)

    telemetry_by_frame = _load_or_generate_telemetry(path, clip_id, Path(telemetry_dir))
    active_model = model if model is not None else load_model()
    detections = process_video_detections(
        path,
        model=active_model,
        output_dir=frames_dir,
        clip_id=clip_id,
    )

    total_frames = len(detections)
    detected_frames = sum(1 for item in detections if item["yolo_objects"])
    print(
        f"[{clip_id}] Extracted {total_frames} frames; "
        f"{detected_frames} with security-relevant detections "
        f"({total_frames - detected_frames} clear/skipped for VLM).",
        flush=True,
    )

    frame_records: list[dict[str, Any]] = []
    made_online_call = False
    vlm_idx = 0
    for item in detections:
        frame_id = int(item["frame_id"])
        thumbnail_path = str(item["thumbnail_path"])
        yolo_objects = list(item["yolo_objects"])
        telemetry_event = telemetry_by_frame.get(
            frame_id,
            {"clip_id": clip_id, "frame_id": frame_id, "timestamp": "", "zone": "main_gate"},
        )

        if not yolo_objects:
            frame_records.append(
                _build_clear_frame_record(
                    clip_id, frame_id, thumbnail_path, telemetry_event
                )
            )
            continue

        vlm_idx += 1
        _sleep_if_needed(offline, api_delay_s, made_online_call)
        print(
            f"[{clip_id}] Analyzing frame {frame_id:02d} "
            f"({vlm_idx}/{detected_frames}) labels={yolo_objects}...",
            flush=True,
        )
        vlm_result = analyze_frame(
            thumbnail_path,
            telemetry_event,
            yolo_objects,
            offline=offline,
        )
        if not offline:
            made_online_call = True

        frame_records.append(
            {
                "clip_id": clip_id,
                "frame_id": frame_id,
                "timestamp": str(telemetry_event.get("timestamp", "")),
                "zone": str(telemetry_event.get("zone", "main_gate")),
                "yolo_objects": yolo_objects,
                "vlm_objects": list(vlm_result.get("vlm_objects", [])),
                "activity": str(vlm_result.get("activity", "unknown")),
                "description": str(vlm_result.get("description", "")),
                "thumbnail_path": thumbnail_path,
                "telemetry_json": json.dumps(telemetry_event),
            }
        )

    if detected_frames > 0:
        _sleep_if_needed(offline, api_delay_s, made_online_call)
    print(f"[{clip_id}] Evaluating layered alerts...", flush=True)
    alerts = evaluate_clip_alerts(
        frame_records,
        offline=offline,
        enable_phone_alerts=enable_phone_alerts,
    )
    if not offline and detected_frames > 0:
        made_online_call = True

    _sleep_if_needed(offline, api_delay_s, made_online_call)
    print(f"[{clip_id}] Generating 1-sentence summary...", flush=True)
    summary = summarize_clip(clip_id, frame_records, alerts, offline=offline)

    init_db(db_path)
    upsert_frames(db_path, frame_records)
    clear_clip_alerts(db_path, clip_id)
    for alert in alerts:
        insert_alert(db_path, alert)
    upsert_summary(db_path, clip_id, summary)

    print(
        f"[{clip_id}] Indexed {len(frame_records)} frames, {len(alerts)} alert(s), "
        f"and summary into {Path(db_path).as_posix()}.",
        flush=True,
    )
    return {
        "clip_id": clip_id,
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "alerts_count": len(alerts),
        "summary": summary,
        "alerts": alerts,
    }


def run_clip_pipeline(
    video_path: str | Path,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    telemetry_dir: str | Path = DEFAULT_TELEMETRY_DIR,
    frames_dir: str | Path = DEFAULT_FRAMES_DIR,
    offline: bool = False,
    enable_phone_alerts: bool = False,
    api_delay_s: float = DEFAULT_API_DELAY_S,
) -> dict[str, Any]:
    """Run the full pipeline for a single video clip and index results into SQLite."""
    return _run_clip_pipeline(
        video_path,
        model=None,
        db_path=db_path,
        telemetry_dir=telemetry_dir,
        frames_dir=frames_dir,
        offline=offline,
        enable_phone_alerts=enable_phone_alerts,
        api_delay_s=api_delay_s,
    )


def run_pipeline(
    *,
    videos_dir: str | Path = DEFAULT_VIDEOS_DIR,
    db_path: str | Path = DEFAULT_DB_PATH,
    telemetry_dir: str | Path = DEFAULT_TELEMETRY_DIR,
    frames_dir: str | Path = DEFAULT_FRAMES_DIR,
    clip_filter: str | None = None,
    offline: bool = False,
    enable_phone_alerts: bool = False,
    api_delay_s: float = DEFAULT_API_DELAY_S,
) -> list[dict[str, Any]]:
    """Process all .mp4 clips in videos_dir (or one clip via clip_filter)."""
    if api_delay_s < 0:
        raise ValueError(f"api_delay_s must be >= 0, got {api_delay_s}")

    vdir = Path(videos_dir)
    if clip_filter:
        clip_name = clip_filter[:-4] if clip_filter.endswith(".mp4") else clip_filter
        candidate = vdir / f"{clip_name}.mp4"
        if not candidate.is_file():
            raise FileNotFoundError(f"Requested clip not found: {candidate}")
        video_paths = [candidate]
    else:
        video_paths = sorted(vdir.glob("*.mp4"))
        if not video_paths:
            raise FileNotFoundError(f"No .mp4 files found in {vdir}")

    shared_model = load_model()
    results: list[dict[str, Any]] = []
    for video_path in video_paths:
        results.append(
            _run_clip_pipeline(
                video_path,
                model=shared_model,
                db_path=db_path,
                telemetry_dir=telemetry_dir,
                frames_dir=frames_dir,
                offline=offline,
                enable_phone_alerts=enable_phone_alerts,
                api_delay_s=api_delay_s,
            )
        )
    return results


def _print_report(results: list[dict[str, Any]], db_path: Path) -> None:
    """Print a concise summary report for all processed clips."""
    print("\n================ PIPELINE REPORT ================")
    print(f"Database: {db_path.as_posix()}")
    for stats in results:
        print(f"\nClip: {stats['clip_id']}")
        print(
            f"  Frames: {stats['total_frames']} total | "
            f"{stats['detected_frames']} detected | "
            f"Alerts: {stats['alerts_count']}"
        )
        for alert in stats["alerts"]:
            print(
                f"    - frame {alert['frame_id']:02d} [{alert['severity']}] "
                f"{alert['alert_type']} (engine={alert['engine']}, "
                f"phone={alert['phone_notified']}): {alert['message']}"
            )
        print(f"  Summary: {stats['summary']}")
    print("=================================================")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for end-to-end clip ingestion and SQLite indexing."""
    parser = argparse.ArgumentParser(
        description="Run the Drone Security Analyst end-to-end pipeline."
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=DEFAULT_VIDEOS_DIR,
        help="Directory containing input .mp4 video clips (default: data/videos).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="SQLite database output path (default: data/security_index.db).",
    )
    parser.add_argument(
        "--telemetry-dir",
        type=Path,
        default=DEFAULT_TELEMETRY_DIR,
        help="Directory for telemetry JSON files (default: data/telemetry).",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=DEFAULT_FRAMES_DIR,
        help="Directory for extracted JPEG thumbnails (default: data/frames).",
    )
    parser.add_argument(
        "--clip",
        dest="clip_filter",
        type=str,
        default=None,
        help="Optional single clip_id to process (e.g. night_gate).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run fully offline with 0 Gemini API calls (uses deterministic fallbacks).",
    )
    parser.add_argument(
        "--send-phone",
        action="store_true",
        help="Opt-in live ntfy.sh push notification for HIGH alerts (default: OFF).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_API_DELAY_S,
        help=f"Seconds to sleep between online API calls (default: {DEFAULT_API_DELAY_S}).",
    )
    args = parser.parse_args(argv)

    results = run_pipeline(
        videos_dir=args.videos_dir,
        db_path=args.db_path,
        telemetry_dir=args.telemetry_dir,
        frames_dir=args.frames_dir,
        clip_filter=args.clip_filter,
        offline=args.offline,
        enable_phone_alerts=args.send_phone,
        api_delay_s=args.delay,
    )
    _print_report(results, args.db_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
