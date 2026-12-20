"""Offline unit tests for src.alert_engine and fallback paths in src.vlm_client."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import src.alert_engine as alert_engine
import src.vlm_client as vlm_client

EXPECTED_ALERT_KEYS = [
    "clip_id",
    "frame_id",
    "timestamp",
    "zone",
    "severity",
    "alert_type",
    "message",
    "engine",
    "phone_notified",
]


def _make_frame(
    clip_id: str,
    frame_id: int,
    *,
    timestamp: str,
    zone: str = "main_gate",
    yolo_objects: list[str] | None = None,
    battery_pct: float = 90.0,
) -> dict:
    objects = list(yolo_objects or [])
    return {
        "clip_id": clip_id,
        "frame_id": frame_id,
        "timestamp": timestamp,
        "zone": zone,
        "yolo_objects": objects,
        "vlm_objects": objects,
        "activity": "presence" if objects else "clear",
        "description": "Test frame.",
        "thumbnail_path": f"data/frames/{clip_id}_{frame_id:04d}.jpg",
        "telemetry_json": json.dumps({"battery_pct": battery_pct}),
    }


def _night_person_frames(count: int, *, hour: str = "00:01") -> list[dict]:
    return [
        _make_frame(
            "night_gate",
            fid,
            timestamp=f"2026-12-19T{hour}:{fid:02d}",
            yolo_objects=["person"],
            battery_pct=89.0 - fid * 0.1,
        )
        for fid in range(count)
    ]


def test_low_battery_alert_dedup_and_recovery() -> None:
    batteries = [25.0, 19.9, 18.0, 22.0, 19.0]
    frames = [
        _make_frame(
            "day_gate",
            idx,
            timestamp=f"2026-12-19T12:00:{idx:02d}",
            yolo_objects=[],
            battery_pct=bat,
        )
        for idx, bat in enumerate(batteries)
    ]

    alerts = alert_engine.evaluate_clip_alerts(
        frames, offline=True, enable_phone_alerts=False
    )

    assert len(alerts) == 2
    assert [a["frame_id"] for a in alerts] == [1, 4]
    for alert in alerts:
        assert list(alert.keys()) == EXPECTED_ALERT_KEYS
        assert alert["alert_type"] == "LOW_BATTERY"
        assert alert["severity"] == "MEDIUM"
        assert alert["engine"] == "deterministic_guardrail"
        assert alert["phone_notified"] is False


def test_night_loitering_requires_five_consecutive_night_frames() -> None:
    four_frames = _night_person_frames(4)
    assert (
        alert_engine.evaluate_clip_alerts(
            four_frames, offline=True, enable_phone_alerts=False
        )
        == []
    )

    eight_frames = _night_person_frames(8)
    alerts = alert_engine.evaluate_clip_alerts(
        eight_frames, offline=True, enable_phone_alerts=False
    )
    assert len(alerts) == 1
    alert = alerts[0]
    assert list(alert.keys()) == EXPECTED_ALERT_KEYS
    assert alert["frame_id"] == 4
    assert alert["alert_type"] == "NIGHT_LOITERING"
    assert alert["severity"] == "HIGH"
    assert alert["engine"] == "deterministic_fallback"
    assert alert["phone_notified"] is False

    # Daytime person streak must not trigger NIGHT_LOITERING.
    day_streak = _night_person_frames(8, hour="12:00")
    assert (
        alert_engine.evaluate_clip_alerts(
            day_streak, offline=True, enable_phone_alerts=False
        )
        == []
    )


def test_repeat_visit_requires_gap_of_at_least_two_empty_frames() -> None:
    one_gap_frames = [
        _make_frame("day_gate", 0, timestamp="2026-12-19T12:00:00", yolo_objects=["car"]),
        _make_frame("day_gate", 1, timestamp="2026-12-19T12:00:01", yolo_objects=[]),
        _make_frame("day_gate", 2, timestamp="2026-12-19T12:00:02", yolo_objects=["car"]),
    ]
    assert (
        alert_engine.evaluate_clip_alerts(
            one_gap_frames, offline=True, enable_phone_alerts=False
        )
        == []
    )

    two_gap_frames = [
        _make_frame("day_gate", 0, timestamp="2026-12-19T12:00:00", yolo_objects=["car"]),
        _make_frame("day_gate", 1, timestamp="2026-12-19T12:00:01", yolo_objects=[]),
        _make_frame("day_gate", 2, timestamp="2026-12-19T12:00:02", yolo_objects=[]),
        _make_frame("day_gate", 3, timestamp="2026-12-19T12:00:03", yolo_objects=["car"]),
    ]
    alerts = alert_engine.evaluate_clip_alerts(
        two_gap_frames, offline=True, enable_phone_alerts=False
    )
    assert len(alerts) == 1
    assert alerts[0]["frame_id"] == 3
    assert alerts[0]["alert_type"] == "REPEAT_VISIT"
    assert alerts[0]["severity"] == "LOW"
    assert alerts[0]["engine"] == "deterministic_fallback"


def test_layer2_cannot_downgrade_layer1_high_severity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_analyst(window: list[dict], *, offline: bool = False) -> dict:
        if len(window) < 5:
            return {
                "alert_triggered": False,
                "severity": "LOW",
                "alert_type": "NONE",
                "message": "",
                "engine": "llm_analyst",
            }
        return {
            "alert_triggered": True,
            "severity": "LOW",
            "alert_type": "NIGHT_LOITERING",
            "message": "Person lingering near closed main gate.",
            "engine": "llm_analyst",
        }

    monkeypatch.setattr(alert_engine, "assess_security_window", fake_analyst)

    alerts = alert_engine.evaluate_clip_alerts(
        _night_person_frames(5), offline=False, enable_phone_alerts=False
    )
    assert len(alerts) == 1
    assert alerts[0]["severity"] == "HIGH"
    assert alerts[0]["engine"] == "llm_analyst"
    assert alerts[0]["message"] == "Person lingering near closed main gate."


def test_mocked_llm_timeout_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_timeout(window: list[dict], *, offline: bool = False) -> dict:
        raise TimeoutError("Gemini request timed out")

    monkeypatch.setattr(alert_engine, "assess_security_window", raise_timeout)

    alerts = alert_engine.evaluate_clip_alerts(
        _night_person_frames(5), offline=False, enable_phone_alerts=False
    )
    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "NIGHT_LOITERING"
    assert alerts[0]["severity"] == "HIGH"
    assert alerts[0]["engine"] == "deterministic_fallback"


def test_vlm_client_timeout_and_malformed_json_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vlm_client, "_load_config", lambda: ("fake-key", "test-model"))

    def raise_timeout(*args, **kwargs) -> str:
        raise TimeoutError("timed out")

    monkeypatch.setattr(vlm_client, "_call_gemini", raise_timeout)
    window_result = vlm_client.assess_security_window(
        _night_person_frames(5), offline=False
    )
    assert window_result["engine"] == "deterministic_fallback"
    assert window_result["alert_triggered"] is True
    assert window_result["alert_type"] == "NIGHT_LOITERING"

    thumb = tmp_path / "night_gate_0001.jpg"
    thumb.write_bytes(b"\xff\xd8\xff\xd9")
    monkeypatch.setattr(vlm_client, "_call_gemini", lambda *args, **kwargs: "{bad json")
    frame_result = vlm_client.analyze_frame(
        thumb,
        {"zone": "main_gate", "timestamp": "2026-12-19T00:01:01"},
        ["person"],
        offline=False,
    )
    assert frame_result["vlm_objects"] == ["person"]
    assert frame_result["activity"] == "night_presence"
    assert "offline fallback" in frame_result["description"].lower()


def test_send_phone_alert_safety_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(alert_engine, "_ENV_LOADED", True)
    monkeypatch.delenv("ENABLE_PHONE_ALERTS", raising=False)
    monkeypatch.setenv("NTFY_TOPIC", "unit-test-topic")

    calls: list[urllib.request.Request] = []

    class FakeResponse:
        status = 200

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args) -> None:
            return None

    def fake_urlopen(request: urllib.request.Request, timeout: float = 5.0):
        calls.append(request)
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    high_alert = {
        "severity": "HIGH",
        "alert_type": "NIGHT_LOITERING",
        "zone": "main_gate",
        "message": "Person loitering.",
    }
    medium_alert = {**high_alert, "severity": "MEDIUM", "alert_type": "LOW_BATTERY"}

    # Default OFF and non-HIGH never send.
    assert alert_engine.send_phone_alert(high_alert) is False
    assert (
        alert_engine.send_phone_alert(medium_alert, enable_phone_alerts=True) is False
    )
    assert calls == []

    # Explicit ON + HIGH sends exactly once.
    assert (
        alert_engine.send_phone_alert(
            high_alert, enable_phone_alerts=True, topic="unit-test-topic"
        )
        is True
    )
    assert len(calls) == 1

    # Network failure returns False without raising.
    def raise_network_error(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", raise_network_error)
    assert (
        alert_engine.send_phone_alert(
            high_alert, enable_phone_alerts=True, topic="unit-test-topic"
        )
        is False
    )
