"""Synthetic telemetry generator synchronized to video clip durations (1 Hz)."""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2

DEFAULT_CLIP_CONFIG: dict[str, Any] = {
    "start_time": "2026-12-19T12:00:00",
    "zone": "main_gate",
    "start_battery_pct": 92.0,
}

CLIP_DEFAULTS: dict[str, dict[str, Any]] = {
    "day_gate": {
        "start_time": "2026-12-19T12:00:00",
        "zone": "main_gate",
        "start_battery_pct": 92.0,
    },
    "night_gate": {
        "start_time": "2026-12-19T00:01:00",
        "zone": "main_gate",
        "start_battery_pct": 89.1,
    },
}

DEFAULT_LAT = 26.47120
DEFAULT_LON = 90.56110
DEFAULT_ALTITUDE_M = 12.0
DEFAULT_BATTERY_DRAIN_PER_SEC = 0.05
LAT_LON_JITTER = 0.00005
ALTITUDE_JITTER_M = 0.3


def get_video_duration_seconds(video_path: str | Path) -> float:
    """Return video duration in seconds using OpenCV video metadata."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video file: {path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS ({fps}) reported for video: {path}")
        if not math.isfinite(frame_count) or frame_count <= 0:
            raise ValueError(
                f"Invalid frame count ({frame_count}) reported for video: {path}"
            )

        return frame_count / fps
    finally:
        capture.release()


def generate_telemetry(
    clip_id: str,
    duration_seconds: float,
    *,
    start_time: str | None = None,
    zone: str | None = None,
    base_lat: float = DEFAULT_LAT,
    base_lon: float = DEFAULT_LON,
    base_altitude_m: float = DEFAULT_ALTITUDE_M,
    start_battery_pct: float | None = None,
    battery_drain_per_sec: float = DEFAULT_BATTERY_DRAIN_PER_SEC,
    status: str = "hovering",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate 1 Hz TelemetryEvent records matching the SPEC.md schema."""
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError(
            f"duration_seconds must be a positive finite number, got {duration_seconds}"
        )

    config = CLIP_DEFAULTS.get(clip_id, DEFAULT_CLIP_CONFIG)
    resolved_start_time = start_time if start_time is not None else config["start_time"]
    resolved_zone = zone if zone is not None else config["zone"]
    resolved_battery = (
        start_battery_pct
        if start_battery_pct is not None
        else float(config["start_battery_pct"])
    )

    start_dt = datetime.fromisoformat(resolved_start_time)
    num_records = max(1, math.ceil(duration_seconds))
    rng = random.Random(seed)

    events: list[dict[str, Any]] = []
    for frame_id in range(num_records):
        timestamp = (start_dt + timedelta(seconds=frame_id)).isoformat(
            timespec="seconds"
        )
        lat = round(base_lat + rng.uniform(-LAT_LON_JITTER, LAT_LON_JITTER), 5)
        lon = round(base_lon + rng.uniform(-LAT_LON_JITTER, LAT_LON_JITTER), 5)
        altitude_m = round(
            base_altitude_m + rng.uniform(-ALTITUDE_JITTER_M, ALTITUDE_JITTER_M), 1
        )
        battery_pct = round(
            max(0.0, min(100.0, resolved_battery - frame_id * battery_drain_per_sec)),
            1,
        )

        events.append(
            {
                "clip_id": clip_id,
                "frame_id": frame_id,
                "timestamp": timestamp,
                "zone": resolved_zone,
                "lat": lat,
                "lon": lon,
                "altitude_m": altitude_m,
                "battery_pct": battery_pct,
                "status": status,
            }
        )

    return events


def write_telemetry_for_video(
    video_path: str | Path,
    output_dir: str | Path = "data/telemetry",
    *,
    clip_id: str | None = None,
    seed: int = 42,
) -> Path:
    """Read a video's duration, generate 1 Hz telemetry, and write JSON to disk."""
    path = Path(video_path)
    resolved_clip_id = clip_id if clip_id is not None else path.stem
    duration_seconds = get_video_duration_seconds(path)
    events = generate_telemetry(resolved_clip_id, duration_seconds, seed=seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{resolved_clip_id}.json"
    out_path.write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to generate telemetry JSON files for video clips."""
    parser = argparse.ArgumentParser(
        description="Generate 1 Hz synthetic telemetry JSON files for drone video clips."
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=Path("data/videos"),
        help="Directory containing input .mp4 video clips (default: data/videos).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/telemetry"),
        help="Directory where telemetry JSON files are written (default: data/telemetry).",
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        help="Optional clip IDs (without .mp4) to process; defaults to all .mp4 files.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible GPS and altitude jitter (default: 42).",
    )
    args = parser.parse_args(argv)

    if args.clips:
        video_paths = [args.videos_dir / f"{clip}.mp4" for clip in args.clips]
    else:
        video_paths = sorted(args.videos_dir.glob("*.mp4"))
        if not video_paths:
            raise FileNotFoundError(f"No .mp4 files found in {args.videos_dir}")

    for video_path in video_paths:
        out_path = write_telemetry_for_video(
            video_path, output_dir=args.output_dir, seed=args.seed
        )
        print(f"Wrote telemetry: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
