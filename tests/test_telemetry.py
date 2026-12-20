"""Offline unit tests for src.telemetry_sim."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import src.telemetry_sim as telemetry_sim

EXPECTED_KEYS = [
    "clip_id",
    "frame_id",
    "timestamp",
    "zone",
    "lat",
    "lon",
    "altitude_m",
    "battery_pct",
    "status",
]


def _assert_valid_telemetry_sequence(
    events: list[dict],
    *,
    clip_id: str,
    start_iso: str,
) -> None:
    """Validate schema, sequential 1s timestamps, and monotonic battery drain."""
    assert len(events) >= 1
    start_dt = datetime.fromisoformat(start_iso)

    for idx, event in enumerate(events):
        assert list(event.keys()) == EXPECTED_KEYS
        assert event["clip_id"] == clip_id
        assert event["frame_id"] == idx
        assert event["timestamp"] == (start_dt + timedelta(seconds=idx)).isoformat(
            timespec="seconds"
        )
        assert event["zone"] == "main_gate"
        assert isinstance(event["lat"], float)
        assert isinstance(event["lon"], float)
        assert isinstance(event["altitude_m"], float)
        assert 0.0 <= event["battery_pct"] <= 100.0
        assert isinstance(event["status"], str) and event["status"]

    batteries = [event["battery_pct"] for event in events]
    assert all(
        curr <= prev for prev, curr in zip(batteries, batteries[1:])
    ), "battery_pct must be monotonically non-increasing"


def test_day_gate_generation_and_schema() -> None:
    events = telemetry_sim.generate_telemetry("day_gate", 33.060, seed=42)
    assert len(events) == 34
    _assert_valid_telemetry_sequence(
        events,
        clip_id="day_gate",
        start_iso="2026-12-19T12:00:00",
    )
    assert events[-1]["timestamp"] == "2026-12-19T12:00:33"


def test_night_gate_matches_spec_example() -> None:
    events = telemetry_sim.generate_telemetry("night_gate", 32.759, seed=42)
    assert len(events) == 33
    _assert_valid_telemetry_sequence(
        events,
        clip_id="night_gate",
        start_iso="2026-12-19T00:01:00",
    )
    assert events[12]["timestamp"] == "2026-12-19T00:01:12"
    assert events[12]["battery_pct"] == 88.5


def test_generation_is_deterministic_with_same_seed() -> None:
    first = telemetry_sim.generate_telemetry("day_gate", 10.0, seed=42)
    second = telemetry_sim.generate_telemetry("day_gate", 10.0, seed=42)
    assert first == second


def test_short_clip_and_battery_floor_clamp() -> None:
    short = telemetry_sim.generate_telemetry("custom_clip", 0.2, seed=7)
    assert len(short) == 1
    assert short[0]["frame_id"] == 0
    assert short[0]["zone"] == "main_gate"

    drained = telemetry_sim.generate_telemetry(
        "day_gate",
        5.0,
        start_battery_pct=0.3,
        battery_drain_per_sec=0.2,
    )
    assert drained[-1]["battery_pct"] == 0.0
    assert all(0.0 <= e["battery_pct"] <= 100.0 for e in drained)


@pytest.mark.parametrize("bad_duration", [0.0, -5.0, math.nan, math.inf])
def test_invalid_duration_raises_value_error(bad_duration: float) -> None:
    with pytest.raises(ValueError):
        telemetry_sim.generate_telemetry("day_gate", bad_duration)


def test_missing_video_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        telemetry_sim.get_video_duration_seconds(tmp_path / "missing.mp4")


def test_write_telemetry_for_video_uses_tmp_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_video = tmp_path / "day_gate.mp4"
    fake_video.write_bytes(b"")
    monkeypatch.setattr(telemetry_sim, "get_video_duration_seconds", lambda _: 5.2)

    out_dir = tmp_path / "telemetry"
    out_path = telemetry_sim.write_telemetry_for_video(fake_video, output_dir=out_dir)

    assert out_path == out_dir / "day_gate.json"
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(loaded) == 6
    _assert_valid_telemetry_sequence(
        loaded,
        clip_id="day_gate",
        start_iso="2026-12-19T12:00:00",
    )
