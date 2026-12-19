"""Layered security alert engine with LLM analyst refinement, fallback, and ntfy."""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any

from dotenv import load_dotenv

from src.vlm_client import assess_security_window

DEFAULT_WINDOW_SIZE = 6
DEFAULT_NTFY_TIMEOUT_S = 5.0
NTFY_BASE_URL = "https://ntfy.sh"
LOW_BATTERY_THRESHOLD_PCT = 20.0
NIGHT_LOITER_MIN_FRAMES = 5
REPEAT_VISIT_MIN_EMPTY_GAP = 2

VALID_SEVERITIES: frozenset[str] = frozenset({"LOW", "MEDIUM", "HIGH"})
SEVERITY_RANK: dict[str, int] = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
VEHICLE_CLASSES: frozenset[str] = frozenset(
    {"vehicle", "bicycle", "car", "motorcycle", "bus", "truck"}
)
PLACEHOLDER_NTFY_TOPICS: frozenset[str] = frozenset(
    {"", "your_private_ntfy_topic", "your_ntfy_topic", "replace_me"}
)
TRUE_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_ENV_LOADED = False


def _load_env_once() -> None:
    """Load environment variables from .env once per process."""
    global _ENV_LOADED
    if not _ENV_LOADED:
        load_dotenv()
        _ENV_LOADED = True


def _resolve_phone_config(
    enable_phone_alerts: bool | None,
    topic: str | None,
) -> tuple[bool, str | None]:
    """Resolve (enabled, topic_or_none) from explicit args or .env defaults."""
    _load_env_once()
    if enable_phone_alerts is None:
        raw_flag = os.getenv("ENABLE_PHONE_ALERTS", "false").strip().lower()
        enabled = raw_flag in TRUE_ENV_VALUES
    else:
        enabled = bool(enable_phone_alerts)

    raw_topic = (topic if topic is not None else os.getenv("NTFY_TOPIC", "")).strip()
    resolved_topic = (
        None if raw_topic.lower() in PLACEHOLDER_NTFY_TOPICS else raw_topic
    )
    return enabled, resolved_topic


def _is_night_hour(timestamp: str) -> bool:
    """Return True when an ISO timestamp falls between 00:00 and 04:59."""
    if not timestamp:
        return False
    try:
        hour = datetime.fromisoformat(timestamp).hour
    except ValueError:
        return False
    return 0 <= hour < 5


def _short_time(timestamp: str) -> str:
    """Format an ISO timestamp as HH:MM for concise alert messages."""
    if not timestamp:
        return "unknown time"
    try:
        return datetime.fromisoformat(timestamp).strftime("%H:%M")
    except ValueError:
        return timestamp


def _extract_battery_pct(frame: dict[str, Any]) -> float | None:
    """Read battery_pct from top-level fields, telemetry dict, or telemetry_json."""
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


def _has_token(labels: list[str], target_tokens: frozenset[str] | set[str]) -> bool:
    """Check whether any label contains a word from target_tokens."""
    for label in labels:
        tokens = set(re.findall(r"[a-z]+", label))
        if tokens.intersection(target_tokens):
            return True
    return False


def _make_alert(
    frame: dict[str, Any],
    *,
    severity: str,
    alert_type: str,
    message: str,
    engine: str,
) -> dict[str, Any]:
    """Build an AlertRecord dict matching SPEC.md Section 3."""
    normalized_severity = severity.strip().upper()
    if normalized_severity not in VALID_SEVERITIES:
        normalized_severity = "LOW"
    return {
        "clip_id": str(frame.get("clip_id", "")),
        "frame_id": int(frame.get("frame_id", 0)),
        "timestamp": str(frame.get("timestamp", "")),
        "zone": str(frame.get("zone", "")),
        "severity": normalized_severity,
        "alert_type": alert_type.strip().upper(),
        "message": message.strip(),
        "engine": engine,
        "phone_notified": False,
    }


def send_phone_alert(
    alert_record: dict[str, Any],
    *,
    enable_phone_alerts: bool | None = None,
    topic: str | None = None,
    timeout_s: float = DEFAULT_NTFY_TIMEOUT_S,
) -> bool:
    """Send an ntfy.sh push notification for HIGH alerts when explicitly enabled."""
    severity = str(alert_record.get("severity", "")).strip().upper()
    if severity != "HIGH":
        return False

    enabled, resolved_topic = _resolve_phone_config(enable_phone_alerts, topic)
    if not enabled or not resolved_topic:
        return False

    url = f"{NTFY_BASE_URL}/{urllib.parse.quote(resolved_topic, safe='')}"
    alert_type = str(alert_record.get("alert_type", "ALERT"))
    zone = str(alert_record.get("zone", "unknown_zone"))
    message = str(alert_record.get("message", "High-severity drone alert."))
    body = f"[{severity}] {alert_type} at {zone}: {message}".encode("utf-8")

    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Title": f"Drone Security Alert: {alert_type}",
            "Priority": "high",
            "Tags": "warning",
            "Content-Type": "text/plain; charset=utf-8",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = int(getattr(response, "status", 200))
            return 200 <= status < 300
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _evaluate_single_clip(
    clip_frames: list[dict[str, Any]],
    *,
    offline: bool,
    enable_phone_alerts: bool | None,
    window_size: int,
) -> list[dict[str, Any]]:
    """Run Layer 1 guardrails, rate-limited Layer 2 analyst, and ntfy for one clip."""
    alerts: list[dict[str, Any]] = []
    active_episodes: dict[tuple[str, str], dict[str, Any]] = {}
    layer2_custom_keys: set[tuple[str, str]] = set()

    # Layer 1 episode state.
    low_battery_active = False
    night_loiter_streak = 0
    night_loiter_alerted = False
    last_occupied_by_zone: dict[str, int] = {}
    empty_streak_by_zone: dict[str, int] = {}
    active_streak = 0

    for idx, frame in enumerate(clip_frames):
        zone = str(frame.get("zone", ""))
        timestamp = str(frame.get("timestamp", ""))
        labels = _frame_objects(frame)
        has_active_detection = bool(labels)
        has_person = _has_token(labels, {"person"})
        has_person_or_vehicle = _has_token(labels, VEHICLE_CLASSES | {"person"})
        battery = _extract_battery_pct(frame)

        layer1_triggered_on_frame: list[dict[str, Any]] = []

        # Rule 1: LOW_BATTERY (MEDIUM) deduplicated per continuous episode.
        if battery is not None and battery < LOW_BATTERY_THRESHOLD_PCT:
            if not low_battery_active:
                alert = _make_alert(
                    frame,
                    severity="MEDIUM",
                    alert_type="LOW_BATTERY",
                    message=f"Drone battery low at {battery:.1f}%.",
                    engine="deterministic_guardrail",
                )
                alerts.append(alert)
                active_episodes[(zone, "LOW_BATTERY")] = alert
                layer1_triggered_on_frame.append(alert)
                low_battery_active = True
        else:
            low_battery_active = False
            for key in [k for k in active_episodes if k[1] == "LOW_BATTERY"]:
                active_episodes.pop(key, None)

        # Rule 2: NIGHT_LOITERING (HIGH) deduplicated per continuous episode.
        if zone == "main_gate" and _is_night_hour(timestamp) and has_person:
            night_loiter_streak += 1
            if night_loiter_streak >= NIGHT_LOITER_MIN_FRAMES and not night_loiter_alerted:
                alert = _make_alert(
                    frame,
                    severity="HIGH",
                    alert_type="NIGHT_LOITERING",
                    message=(
                        f"Person loitering at {zone}, {_short_time(timestamp)} "
                        f"({night_loiter_streak} consecutive frames)."
                    ),
                    engine="deterministic_guardrail",
                )
                alerts.append(alert)
                active_episodes[(zone, "NIGHT_LOITERING")] = alert
                layer1_triggered_on_frame.append(alert)
                night_loiter_alerted = True
        else:
            night_loiter_streak = 0
            night_loiter_alerted = False
            for key in [k for k in active_episodes if k[1] == "NIGHT_LOITERING"]:
                active_episodes.pop(key, None)

        # Rule 3: REPEAT_VISIT (LOW) after >= 2 empty frames in the same zone.
        if has_person_or_vehicle:
            if (
                zone in last_occupied_by_zone
                and empty_streak_by_zone.get(zone, 0) >= REPEAT_VISIT_MIN_EMPTY_GAP
            ):
                alert = _make_alert(
                    frame,
                    severity="LOW",
                    alert_type="REPEAT_VISIT",
                    message=(
                        f"Repeat visit detected at {zone}, {_short_time(timestamp)}."
                    ),
                    engine="deterministic_guardrail",
                )
                alerts.append(alert)
                active_episodes[(zone, "REPEAT_VISIT")] = alert
                layer1_triggered_on_frame.append(alert)
            last_occupied_by_zone[zone] = idx
            empty_streak_by_zone[zone] = 0
        else:
            empty_streak_by_zone[zone] = empty_streak_by_zone.get(zone, 0) + 1
            if empty_streak_by_zone[zone] >= REPEAT_VISIT_MIN_EMPTY_GAP:
                active_episodes.pop((zone, "REPEAT_VISIT"), None)

        # Track consecutive active detection frames for rate-limited Layer 2 calls.
        if has_active_detection:
            active_streak += 1
        else:
            active_streak = 0
            for key in list(layer2_custom_keys):
                active_episodes.pop(key, None)
            layer2_custom_keys.clear()

        should_call_layer2 = has_active_detection and (
            bool(layer1_triggered_on_frame)
            or (active_streak - 1) % window_size == 0
        )
        if not should_call_layer2:
            continue

        window_start = max(0, idx - window_size + 1)
        window = clip_frames[window_start : idx + 1]
        try:
            verdict = assess_security_window(window, offline=offline)
        except Exception:
            verdict = {
                "alert_triggered": False,
                "severity": "LOW",
                "alert_type": "NONE",
                "message": "",
                "engine": "deterministic_fallback",
            }

        engine = str(verdict.get("engine") or "deterministic_fallback")
        if engine not in {"llm_analyst", "deterministic_fallback"}:
            engine = "deterministic_fallback"

        if bool(verdict.get("alert_triggered", False)):
            alert_type = str(verdict.get("alert_type") or "NONE").strip().upper()
            severity = str(verdict.get("severity") or "LOW").strip().upper()
            if severity not in VALID_SEVERITIES:
                severity = "LOW"
            message = str(verdict.get("message") or "").strip()
            ep_key = (zone, alert_type)

            if ep_key in active_episodes:
                existing = active_episodes[ep_key]
                existing["engine"] = engine
                if engine == "llm_analyst" and message:
                    existing["message"] = message
                    if SEVERITY_RANK.get(severity, 0) > SEVERITY_RANK.get(existing["severity"], 0):
                        existing["severity"] = severity
            elif alert_type != "NONE":
                new_alert = _make_alert(
                    frame,
                    severity=severity,
                    alert_type=alert_type,
                    message=message or f"{alert_type} detected at {zone}.",
                    engine=engine,
                )
                alerts.append(new_alert)
                active_episodes[ep_key] = new_alert
                layer2_custom_keys.add(ep_key)
        elif engine == "deterministic_fallback":
            for l1_alert in layer1_triggered_on_frame:
                l1_alert["engine"] = "deterministic_fallback"

    # Send at most one phone push per final HIGH alert after Layer 2 refinement.
    for alert in alerts:
        if alert["severity"] == "HIGH":
            alert["phone_notified"] = send_phone_alert(
                alert, enable_phone_alerts=enable_phone_alerts
            )

    return alerts


def evaluate_clip_alerts(
    frame_records: list[dict[str, Any]],
    *,
    offline: bool = False,
    enable_phone_alerts: bool | None = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> list[dict[str, Any]]:
    """Evaluate layered alerts for one or more clips and return AlertRecord dicts."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if not frame_records:
        return []

    sorted_frames = sorted(
        frame_records,
        key=lambda f: (str(f.get("clip_id", "")), int(f.get("frame_id", 0))),
    )
    clips: dict[str, list[dict[str, Any]]] = {}
    for frame in sorted_frames:
        clip_id = str(frame.get("clip_id", ""))
        clips.setdefault(clip_id, []).append(frame)

    all_alerts: list[dict[str, Any]] = []
    for clip_frames in clips.values():
        all_alerts.extend(
            _evaluate_single_clip(
                clip_frames,
                offline=offline,
                enable_phone_alerts=enable_phone_alerts,
                window_size=window_size,
            )
        )
    return all_alerts


def _build_synthetic_frames() -> list[dict[str, Any]]:
    """Create offline synthetic clips exercising all rules and fallback paths."""
    frames: list[dict[str, Any]] = []

    # 1) Nighttime main_gate: 5 consecutive person frames -> 1 HIGH NIGHT_LOITERING.
    for fid in range(5):
        frames.append(
            {
                "clip_id": "night_gate",
                "frame_id": fid,
                "timestamp": f"2026-12-19T00:01:{fid:02d}",
                "zone": "main_gate",
                "yolo_objects": ["person"],
                "vlm_objects": ["person in dark hoodie"],
                "activity": "loitering",
                "description": "Person standing near closed gate.",
                "thumbnail_path": f"data/frames/night_gate_{fid:04d}.jpg",
                "telemetry_json": json.dumps({"battery_pct": 89.0 - fid * 0.1}),
            }
        )

    # 2) Daytime main_gate: car, 2 empty frames, car returns -> 1 LOW REPEAT_VISIT.
    day_layout = [
        (0, ["car"], 92.0),
        (1, [], 91.9),
        (2, [], 91.8),
        (3, ["car"], 91.7),
        # Continuous low-battery episode on empty frames -> 1 MEDIUM LOW_BATTERY.
        (4, [], 18.5),
        (5, [], 17.8),
    ]
    for fid, objs, battery in day_layout:
        frames.append(
            {
                "clip_id": "day_gate",
                "frame_id": fid,
                "timestamp": f"2026-12-19T12:00:{fid:02d}",
                "zone": "main_gate",
                "yolo_objects": objs,
                "vlm_objects": objs,
                "activity": "passing" if objs else "clear",
                "description": "Vehicle near gate." if objs else "Empty gate.",
                "thumbnail_path": f"data/frames/day_gate_{fid:04d}.jpg",
                "telemetry_json": json.dumps({"battery_pct": battery}),
            }
        )

    return frames


def main(argv: list[str] | None = None) -> int:
    """Offline CLI smoke test proving all guardrails and fallback paths work."""
    parser = argparse.ArgumentParser(
        description="Run offline smoke tests for src.alert_engine."
    )
    parser.add_argument(
        "--send-phone",
        action="store_true",
        help="Explicitly attempt a live ntfy.sh push for the synthetic HIGH alert.",
    )
    args = parser.parse_args(argv)

    frames = _build_synthetic_frames()
    alerts = evaluate_clip_alerts(
        frames,
        offline=True,
        enable_phone_alerts=args.send_phone,
        window_size=6,
    )

    alert_types = {alert["alert_type"] for alert in alerts}
    engines = {alert["engine"] for alert in alerts}
    assert "NIGHT_LOITERING" in alert_types, f"Missing NIGHT_LOITERING: {alerts}"
    assert "REPEAT_VISIT" in alert_types, f"Missing REPEAT_VISIT: {alerts}"
    assert "LOW_BATTERY" in alert_types, f"Missing LOW_BATTERY: {alerts}"
    assert "deterministic_fallback" in engines, f"Missing fallback engine: {alerts}"
    assert "deterministic_guardrail" in engines, f"Missing guardrail engine: {alerts}"
    assert len(alerts) == 3, f"Expected 3 deduplicated alerts, got {len(alerts)}: {alerts}"

    print(f"PASS: generated {len(alerts)} deduplicated alerts (offline=True):")
    print(json.dumps(alerts, indent=2))
    if args.send_phone:
        pushed = any(a["phone_notified"] for a in alerts if a["severity"] == "HIGH")
        print(f"Phone push attempted (--send-phone): notified={pushed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
