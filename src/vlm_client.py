"""Gemini VLM/LLM client with timeouts, retries, and deterministic offline fallbacks."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_VLM_TIMEOUT_S = 15.0
DEFAULT_TEXT_TIMEOUT_S = 12.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_S = 0.5

PLACEHOLDER_API_KEYS: frozenset[str] = frozenset(
    {
        "",
        "your_real_gemini_api_key",
        "your_gemini_api_key",
        "replace_me",
    }
)
VALID_SEVERITIES: frozenset[str] = frozenset({"LOW", "MEDIUM", "HIGH"})
VEHICLE_CLASSES: frozenset[str] = frozenset(
    {"vehicle", "bicycle", "car", "motorcycle", "bus", "truck"}
)
_ENV_LOADED = False


def _load_config() -> tuple[str | None, str]:
    """Load .env once and return (api_key_or_none, model_name)."""
    global _ENV_LOADED
    if not _ENV_LOADED:
        load_dotenv()
        _ENV_LOADED = True

    raw_key = os.getenv("GEMINI_API_KEY", "").strip()
    api_key = None if raw_key.lower() in PLACEHOLDER_API_KEYS else raw_key
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    return api_key, model


def _build_client(api_key: str, timeout_s: float) -> tuple[Any, Any]:
    """Lazy-import google-genai and build a client with an explicit ms timeout."""
    from google import genai
    from google.genai import types

    timeout_ms = max(10000, int(round(timeout_s * 1000)))
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )
    return client, types


def _call_gemini(
    contents: Any,
    *,
    timeout_s: float,
    response_mime_type: str | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> str:
    """Invoke Gemini with explicit timeout and max_retries exponential backoff."""
    api_key, model = _load_config()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing or unset.")

    client, types = _build_client(api_key, timeout_s)
    config = (
        types.GenerateContentConfig(response_mime_type=response_mime_type)
        if response_mime_type
        else None
    )

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            text = getattr(response, "text", None)
            if not text or not str(text).strip():
                raise ValueError("Gemini returned an empty response.")
            return str(text).strip()
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(DEFAULT_RETRY_BACKOFF_S * (2**attempt))

    raise RuntimeError(
        f"Gemini call failed after {max_retries + 1} attempts: {last_error}"
    ) from last_error


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, stripping optional markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from model response.")
    return parsed


def _is_night_hour(timestamp: str | None) -> bool:
    """Return True when an ISO timestamp falls between 00:00 and 04:59."""
    if not timestamp:
        return False
    try:
        hour = datetime.fromisoformat(timestamp).hour
    except ValueError:
        return False
    return 0 <= hour < 5


def _extract_battery_pct(frame: dict[str, Any]) -> float | None:
    """Read battery_pct from a FrameRecord dict or nested telemetry fields."""
    if frame.get("battery_pct") is not None:
        return float(frame["battery_pct"])

    telemetry = frame.get("telemetry")
    if isinstance(telemetry, dict) and telemetry.get("battery_pct") is not None:
        return float(telemetry["battery_pct"])

    telemetry_json = frame.get("telemetry_json")
    if isinstance(telemetry_json, str) and telemetry_json.strip():
        try:
            parsed = json.loads(telemetry_json)
            if isinstance(parsed, dict) and parsed.get("battery_pct") is not None:
                return float(parsed["battery_pct"])
        except (ValueError, TypeError):
            return None

    return None


def _frame_objects(frame: dict[str, Any]) -> list[str]:
    """Combine YOLO and VLM object labels as normalized lowercase strings."""
    labels: list[str] = []
    for key in ("yolo_objects", "vlm_objects"):
        raw = frame.get(key)
        if isinstance(raw, list):
            for item in raw:
                text = str(item).strip().lower()
                if text:
                    labels.append(text)
    return labels


def _has_person_or_vehicle(labels: list[str]) -> bool:
    """Check whether object labels mention a person or any vehicle class."""
    for label in labels:
        tokens = set(re.findall(r"[a-z]+", label))
        if "person" in tokens or tokens.intersection(VEHICLE_CLASSES):
            return True
    return False


def _short_time(timestamp: str | None) -> str:
    """Extract HH:MM from an ISO timestamp string for concise alerts."""
    if not timestamp:
        return "unknown time"
    try:
        return datetime.fromisoformat(timestamp).strftime("%H:%M")
    except ValueError:
        return str(timestamp)


def _to_one_sentence(text: str) -> str:
    """Collapse whitespace and trim output to a single clean sentence."""
    collapsed = " ".join(text.split())
    if not collapsed:
        return "No summary available."
    match = re.split(r"(?<=[.!?])\s+", collapsed, maxsplit=1)
    sentence = match[0].strip()
    if sentence and sentence[-1] not in ".!?":
        sentence += "."
    return sentence


def _mime_type_for_image(path: Path) -> str:
    """Infer MIME type from image file extension."""
    suffix = path.suffix.lower()
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "image/jpeg"


def _fallback_analyze_frame(
    telemetry_event: dict[str, Any], yolo_objects: list[str]
) -> dict[str, Any]:
    """Deterministic fallback for frame context when VLM is offline or fails."""
    clean_objects = [str(obj).strip().lower() for obj in yolo_objects if str(obj).strip()]
    zone = str(telemetry_event.get("zone") or "unknown_zone")
    timestamp = str(telemetry_event.get("timestamp") or "")
    time_label = _short_time(timestamp)

    if not clean_objects:
        activity = "clear"
        description = f"No security-relevant objects detected at {zone} ({time_label})."
    elif "person" in clean_objects and _is_night_hour(timestamp):
        activity = "night_presence"
        description = (
            f"Detected {', '.join(clean_objects)} near {zone} during nighttime "
            f"({time_label}); offline fallback used."
        )
    else:
        activity = "presence"
        description = (
            f"Detected {', '.join(clean_objects)} at {zone} ({time_label}); "
            "offline fallback used."
        )

    return {
        "vlm_objects": clean_objects,
        "activity": activity,
        "description": description,
    }


def _fallback_assess_window(recent_frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic SPEC.md rule fallback for security window assessment."""
    if not recent_frames:
        return {
            "alert_triggered": False,
            "severity": "LOW",
            "alert_type": "NONE",
            "message": "No recent frames available for assessment.",
            "engine": "deterministic_fallback",
        }

    # Check NIGHT_LOITERING (HIGH): person in main_gate, 00:00-05:00, >= 5 consecutive frames.
    consecutive_night_person = 0
    for frame in recent_frames:
        zone = str(frame.get("zone") or "")
        timestamp = str(frame.get("timestamp") or "")
        labels = _frame_objects(frame)
        has_person = any("person" in re.findall(r"[a-z]+", label) for label in labels)
        if zone == "main_gate" and _is_night_hour(timestamp) and has_person:
            consecutive_night_person += 1
            if consecutive_night_person >= 5:
                return {
                    "alert_triggered": True,
                    "severity": "HIGH",
                    "alert_type": "NIGHT_LOITERING",
                    "message": (
                        f"Person loitering at {zone}, {_short_time(timestamp)} "
                        f"({consecutive_night_person} consecutive frames)."
                    ),
                    "engine": "deterministic_fallback",
                }
        else:
            consecutive_night_person = 0

    # Check LOW_BATTERY (MEDIUM): battery_pct < 20.0.
    latest = recent_frames[-1]
    battery = _extract_battery_pct(latest)
    if battery is not None and battery < 20.0:
        return {
            "alert_triggered": True,
            "severity": "MEDIUM",
            "alert_type": "LOW_BATTERY",
            "message": f"Drone battery low at {battery:.1f}%.",
            "engine": "deterministic_fallback",
        }

    # Check REPEAT_VISIT (LOW): person or vehicle re-enters same zone after >= 2 empty frames.
    last_occupied_idx_by_zone: dict[str, int] = {}
    empty_streak_by_zone: Counter[str] = Counter()
    for idx, frame in enumerate(recent_frames):
        zone = str(frame.get("zone") or "")
        labels = _frame_objects(frame)
        if _has_person_or_vehicle(labels):
            if zone in last_occupied_idx_by_zone and empty_streak_by_zone[zone] >= 2:
                return {
                    "alert_triggered": True,
                    "severity": "LOW",
                    "alert_type": "REPEAT_VISIT",
                    "message": (
                        f"Repeat visit detected at {zone}, "
                        f"{_short_time(str(frame.get('timestamp') or ''))}."
                    ),
                    "engine": "deterministic_fallback",
                }
            last_occupied_idx_by_zone[zone] = idx
            empty_streak_by_zone[zone] = 0
        else:
            empty_streak_by_zone[zone] += 1

    return {
        "alert_triggered": False,
        "severity": "LOW",
        "alert_type": "NONE",
        "message": "No suspicious pattern detected in recent window (fallback).",
        "engine": "deterministic_fallback",
    }


def _fallback_summarize_clip(
    clip_id: str,
    frame_records: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> str:
    """Build a factual one-sentence clip summary without calling an external API."""
    total_frames = len(frame_records)
    object_counts: Counter[str] = Counter()
    for frame in frame_records:
        yolo_labels = frame.get("yolo_objects") or []
        if isinstance(yolo_labels, list):
            object_counts.update(str(obj).strip().lower() for obj in yolo_labels if obj)

    if object_counts:
        top_objects = ", ".join(name for name, _ in object_counts.most_common(3))
        detection_clause = f"detected {top_objects}"
    else:
        detection_clause = "recorded no security-relevant detections"

    if alerts:
        severity_rank = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
        highest = max(
            (str(a.get("severity", "LOW")).upper() for a in alerts),
            key=lambda sev: severity_rank.get(sev, 0),
        )
        alert_clause = f"and raised {len(alerts)} alert(s) (highest severity: {highest})"
    else:
        alert_clause = "and raised no alerts"

    return (
        f"Clip {clip_id} ({total_frames} sampled frame(s)) {detection_clause} "
        f"{alert_clause}."
    )


def _fallback_answer_question(
    question: str,
    frame_records: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> str:
    """Answer follow-up questions offline by keyword matching frames and alerts."""
    stopwords = {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "in",
        "on",
        "at",
        "to",
        "of",
        "for",
        "what",
        "when",
        "where",
        "did",
        "any",
        "there",
        "show",
        "me",
        "about",
    }
    keywords = [
        word
        for word in re.findall(r"[a-z0-9_]+", question.lower())
        if len(word) >= 2 and word not in stopwords
    ]

    scored_frames: list[tuple[int, dict[str, Any]]] = []
    for frame in frame_records:
        haystack = " ".join(
            [
                str(frame.get("clip_id", "")),
                str(frame.get("zone", "")),
                str(frame.get("timestamp", "")),
                str(frame.get("activity", "")),
                str(frame.get("description", "")),
                " ".join(_frame_objects(frame)),
            ]
        ).lower()
        score = sum(1 for kw in keywords if kw in haystack)
        if score > 0:
            scored_frames.append((score, frame))

    scored_frames.sort(key=lambda pair: (-pair[0], int(pair[1].get("frame_id", 0))))
    matching_alerts = [
        alert
        for alert in alerts
        if any(
            kw
            in " ".join(
                [
                    str(alert.get("alert_type", "")),
                    str(alert.get("severity", "")),
                    str(alert.get("zone", "")),
                    str(alert.get("message", "")),
                    str(alert.get("timestamp", "")),
                ]
            ).lower()
            for kw in keywords
        )
    ]

    lines: list[str] = []
    if scored_frames:
        lines.append("Offline keyword matches (frames):")
        for _, frame in scored_frames[:5]:
            lines.append(
                f"- frame {frame.get('frame_id')} ({frame.get('timestamp')}): "
                f"{frame.get('description') or frame.get('activity') or 'match'}"
            )

    if matching_alerts:
        lines.append("Offline keyword matches (alerts):")
        for alert in matching_alerts[:3]:
            lines.append(
                f"- frame {alert.get('frame_id')} ({alert.get('timestamp')}) "
                f"[{alert.get('severity')} {alert.get('alert_type')}]: "
                f"{alert.get('message')}"
            )

    if not lines:
        return (
            "Offline fallback found no matching indexed frames or alerts for your "
            f"question: '{question}'."
        )
    return "\n".join(lines)


def analyze_frame(
    thumbnail_path: str | Path,
    telemetry_event: dict[str, Any],
    yolo_objects: list[str],
    *,
    offline: bool = False,
) -> dict[str, Any]:
    """Analyze a single frame thumbnail + telemetry with Gemini VLM (15s timeout)."""
    if offline:
        return _fallback_analyze_frame(telemetry_event, yolo_objects)

    path = Path(thumbnail_path)
    if not path.is_file():
        return _fallback_analyze_frame(telemetry_event, yolo_objects)

    try:
        api_key, _ = _load_config()
        if not api_key:
            return _fallback_analyze_frame(telemetry_event, yolo_objects)

        from google.genai import types

        image_bytes = path.read_bytes()
        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type=_mime_type_for_image(path),
        )
        prompt = (
            "You are a drone security analyst examining one camera frame.\n"
            f"Telemetry: {json.dumps(telemetry_event)}\n"
            f"YOLO pre-detections: {json.dumps(yolo_objects)}\n"
            "Return ONLY a JSON object with exact keys:\n"
            '- "vlm_objects": list of concise visual object descriptions\n'
            '- "activity": short lowercase activity label (e.g. "loitering", "walking", "clear")\n'
            '- "description": one concise factual sentence describing what is visible\n'
            "Do not invent objects that are not visible."
        )
        raw_text = _call_gemini(
            [image_part, prompt],
            timeout_s=DEFAULT_VLM_TIMEOUT_S,
            response_mime_type="application/json",
        )
        parsed = _parse_json_object(raw_text)

        raw_objects = parsed.get("vlm_objects", [])
        if not isinstance(raw_objects, list):
            raise ValueError("vlm_objects must be a list.")
        vlm_objects = [str(item).strip() for item in raw_objects if str(item).strip()]
        activity = str(parsed.get("activity") or "unknown").strip().lower()
        description = str(parsed.get("description") or "").strip()
        if not description:
            raise ValueError("description must be non-empty.")

        return {
            "vlm_objects": vlm_objects,
            "activity": activity,
            "description": description,
        }
    except Exception:
        return _fallback_analyze_frame(telemetry_event, yolo_objects)


def assess_security_window(
    recent_frames: list[dict[str, Any]],
    *,
    offline: bool = False,
) -> dict[str, Any]:
    """Assess a window of recent FrameRecords with Gemini LLM (8s timeout)."""
    if offline or not recent_frames:
        return _fallback_assess_window(recent_frames)

    try:
        prompt = (
            "You are a drone security analyst reviewing a recent sequence of 1 FPS "
            "frame records and telemetry.\n"
            f"Window records: {json.dumps(recent_frames)}\n"
            "Determine if there is a security or safety alert worth raising.\n"
            "Return ONLY a JSON object with exact keys:\n"
            '- "alert_triggered": boolean\n'
            '- "severity": "LOW" | "MEDIUM" | "HIGH"\n'
            '- "alert_type": short uppercase label (e.g. "NIGHT_LOITERING", "REPEAT_VISIT", "LOW_BATTERY", "SUSPICIOUS_BEHAVIOR", or "NONE")\n'
            '- "message": concise alert or status sentence\n'
        )
        raw_text = _call_gemini(
            prompt,
            timeout_s=DEFAULT_TEXT_TIMEOUT_S,
            response_mime_type="application/json",
        )
        parsed = _parse_json_object(raw_text)

        severity = str(parsed.get("severity") or "LOW").strip().upper()
        if severity not in VALID_SEVERITIES:
            severity = "LOW"

        alert_triggered = bool(parsed.get("alert_triggered", False))
        alert_type = str(parsed.get("alert_type") or "NONE").strip().upper()
        message = str(parsed.get("message") or "").strip() or (
            "No suspicious pattern detected in recent window."
        )

        return {
            "alert_triggered": alert_triggered,
            "severity": severity,
            "alert_type": alert_type,
            "message": message,
            "engine": "llm_analyst",
        }
    except Exception:
        return _fallback_assess_window(recent_frames)


def summarize_clip(
    clip_id: str,
    frame_records: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    *,
    offline: bool = False,
) -> str:
    """Generate a grounded one-sentence summary for a clip (8s timeout)."""
    if offline:
        return _fallback_summarize_clip(clip_id, frame_records, alerts)

    try:
        compact_frames = [
            {
                "frame_id": f.get("frame_id"),
                "timestamp": f.get("timestamp"),
                "zone": f.get("zone"),
                "yolo_objects": f.get("yolo_objects"),
                "activity": f.get("activity"),
                "description": f.get("description"),
            }
            for f in frame_records
        ]
        prompt = (
            f"Write exactly ONE concise factual sentence summarizing drone clip '{clip_id}'.\n"
            f"Frames: {json.dumps(compact_frames)}\n"
            f"Alerts: {json.dumps(alerts)}\n"
            "Mention key objects/activity and whether alerts were triggered."
        )
        raw_text = _call_gemini(prompt, timeout_s=DEFAULT_TEXT_TIMEOUT_S)
        return _to_one_sentence(raw_text)
    except Exception:
        return _fallback_summarize_clip(clip_id, frame_records, alerts)


def answer_followup_question(
    question: str,
    frame_records: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
    *,
    offline: bool = False,
) -> str:
    """Answer a natural-language question grounded in frame logs (8s timeout)."""
    if offline:
        return _fallback_answer_question(question, frame_records, alerts)

    try:
        compact_frames = [
            {
                "clip_id": f.get("clip_id"),
                "frame_id": f.get("frame_id"),
                "timestamp": f.get("timestamp"),
                "zone": f.get("zone"),
                "yolo_objects": f.get("yolo_objects"),
                "vlm_objects": f.get("vlm_objects"),
                "activity": f.get("activity"),
                "description": f.get("description"),
            }
            for f in frame_records
        ]
        prompt = (
            "You are a drone security analyst answering a follow-up question strictly "
            "from the indexed frame logs and alerts below.\n"
            f"Question: {question}\n"
            f"Frame logs: {json.dumps(compact_frames)}\n"
            f"Alerts: {json.dumps(alerts)}\n"
            "Cite exact frame_id values and timestamps in your answer. "
            "If the logs do not contain the answer, say so clearly."
        )
        return _call_gemini(prompt, timeout_s=DEFAULT_TEXT_TIMEOUT_S)
    except Exception:
        return _fallback_answer_question(question, frame_records, alerts)


def _load_telemetry_event(clip_id: str, frame_id: int, telemetry_dir: Path) -> dict[str, Any]:
    """Load one TelemetryEvent from data/telemetry/{clip_id}.json if present."""
    path = telemetry_dir / f"{clip_id}.json"
    if not path.is_file():
        return {"clip_id": clip_id, "frame_id": frame_id, "zone": "main_gate"}
    events = json.loads(path.read_text(encoding="utf-8"))
    for event in events:
        if int(event.get("frame_id", -1)) == frame_id:
            return event
    return {"clip_id": clip_id, "frame_id": frame_id, "zone": "main_gate"}


def main(argv: list[str] | None = None) -> int:
    """Lightweight CLI smoke test running analyze_frame on 2 sample frames."""
    parser = argparse.ArgumentParser(
        description="Smoke test vlm_client.analyze_frame on 2 sample thumbnails."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline fallback without calling Gemini.",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("data/frames"),
        help="Directory containing saved JPEG thumbnails (default: data/frames).",
    )
    parser.add_argument(
        "--telemetry-dir",
        type=Path,
        default=Path("data/telemetry"),
        help="Directory containing telemetry JSON files (default: data/telemetry).",
    )
    args = parser.parse_args(argv)

    _, model = _load_config()
    mode = "offline" if args.offline else f"online ({model})"
    print(f"Running analyze_frame smoke test in {mode} mode...")

    samples = [
        ("day_gate", 5),
        ("night_gate", 10),
    ]
    for clip_id, frame_id in samples:
        thumb = args.frames_dir / f"{clip_id}_{frame_id:04d}.jpg"
        telemetry = _load_telemetry_event(clip_id, frame_id, args.telemetry_dir)
        result = analyze_frame(
            thumb,
            telemetry,
            yolo_objects=[],
            offline=args.offline,
        )
        print(f"=== {thumb.as_posix()} ===")
        print(json.dumps(result, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
