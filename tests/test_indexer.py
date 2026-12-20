"""Offline unit tests for src.indexer using isolated tmp_path SQLite databases."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import src.indexer as indexer


def _sample_frames() -> list[dict]:
    return [
        {
            "clip_id": "day_gate",
            "frame_id": 5,
            "timestamp": "2026-12-19T12:00:05",
            "zone": "main_gate",
            "yolo_objects": ["car"],
            "vlm_objects": ["white sedan"],
            "activity": "passing",
            "description": "White sedan approaching the main gate.",
            "thumbnail_path": "data/frames/day_gate_0005.jpg",
            "telemetry_json": {"battery_pct": 91.8, "altitude_m": 12.0},
        },
        {
            "clip_id": "night_gate",
            "frame_id": 12,
            "timestamp": "2026-12-19T00:01:12",
            "zone": "main_gate",
            "yolo_objects": ["person"],
            "vlm_objects": ["person in dark hoodie"],
            "activity": "loitering",
            "description": "Person standing near the closed main gate looking around.",
            "thumbnail_path": "data/frames/night_gate_0012.jpg",
            "telemetry_json": '{"battery_pct": 88.5, "altitude_m": 12.1}',
        },
    ]


def test_init_db_matches_spec_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "test_security_index.db"
    indexer.init_db(db_path)
    assert db_path.is_file()

    with closing(sqlite3.connect(db_path)) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"frames", "frames_fts", "alerts", "summaries"}.issubset(tables)

        frame_cols = [
            row[1] for row in conn.execute("PRAGMA table_info(frames)").fetchall()
        ]
        alert_cols = [
            row[1] for row in conn.execute("PRAGMA table_info(alerts)").fetchall()
        ]
        summary_cols = [
            row[1] for row in conn.execute("PRAGMA table_info(summaries)").fetchall()
        ]

    assert frame_cols == [
        "id",
        "clip_id",
        "frame_id",
        "timestamp",
        "zone",
        "yolo_objects",
        "vlm_objects",
        "activity",
        "description",
        "thumbnail_path",
        "telemetry_json",
    ]
    assert alert_cols == [
        "id",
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
    assert summary_cols == ["clip_id", "one_sentence_summary", "generated_at"]


def test_upsert_frames_is_idempotent_and_syncs_fts(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    indexer.init_db(db_path)
    frames = _sample_frames()

    assert indexer.upsert_frames(db_path, frames) == 2
    original_id = indexer.get_frames(db_path, clip_id="night_gate")[0]["id"]

    updated_id = indexer.upsert_frame(
        db_path,
        {
            **frames[1],
            "vlm_objects": ["person in black jacket"],
            "description": "Person in black jacket pacing near the closed gate.",
        },
    )
    assert updated_id == original_id

    stored = indexer.get_frames(db_path)
    assert len(stored) == 2
    night = indexer.get_frames(db_path, clip_id="night_gate")[0]
    assert night["yolo_objects"] == ["person"]
    assert night["vlm_objects"] == ["person in black jacket"]

    # FTS5 reflects the update and drops stale tokens.
    assert indexer.search_frames(db_path, "looking") == []
    hits = indexer.search_frames(db_path, "pacing jacket")
    assert len(hits) == 1 and hits[0]["clip_id"] == "night_gate"


def test_search_frames_handles_special_chars_empty_and_filters(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "test.db"
    indexer.init_db(db_path)
    indexer.upsert_frames(db_path, _sample_frames())

    special_hits = indexer.search_frames(db_path, 'person: ("hoodie") AND * - !?')
    assert len(special_hits) == 1
    assert special_hits[0]["clip_id"] == "night_gate"

    assert len(indexer.search_frames(db_path, "   !!!   ")) == 2

    night_filtered = indexer.get_frames(
        db_path,
        zone="main_gate",
        start_time="2026-12-19T00:00:00",
        end_time="2026-12-19T05:00:00",
    )
    assert len(night_filtered) == 1
    assert night_filtered[0]["clip_id"] == "night_gate"

    assert (
        indexer.search_frames(db_path, "sedan", clip_id="night_gate") == []
    )
    assert (
        len(indexer.search_frames(db_path, "sedan", clip_id="day_gate")) == 1
    )


def test_alerts_and_summaries_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    indexer.init_db(db_path)

    indexer.insert_alert(
        db_path,
        {
            "clip_id": "night_gate",
            "frame_id": 12,
            "timestamp": "2026-12-19T00:01:12",
            "zone": "main_gate",
            "severity": "HIGH",
            "alert_type": "NIGHT_LOITERING",
            "message": "Person loitering at main_gate, 00:01.",
            "engine": "llm_analyst",
            "phone_notified": True,
        },
    )
    indexer.insert_alert(
        db_path,
        {
            "clip_id": "day_gate",
            "frame_id": 10,
            "timestamp": "2026-12-19T12:00:10",
            "zone": "main_gate",
            "severity": "LOW",
            "alert_type": "REPEAT_VISIT",
            "message": "Repeat visit at main_gate.",
            "engine": "deterministic_fallback",
            "phone_notified": False,
        },
    )

    high_alerts = indexer.get_alerts(db_path, clip_id="night_gate", severity="high")
    assert len(high_alerts) == 1
    assert high_alerts[0]["phone_notified"] is True

    low_alerts = indexer.get_alerts(db_path, clip_id="day_gate", severity="low")
    assert len(low_alerts) == 1
    assert low_alerts[0]["phone_notified"] is False

    assert indexer.clear_clip_alerts(db_path, "night_gate") == 1
    assert indexer.get_alerts(db_path, clip_id="night_gate") == []
    assert len(indexer.get_alerts(db_path, clip_id="day_gate")) == 1

    indexer.upsert_summary(
        db_path,
        "night_gate",
        "Initial summary.",
        generated_at="2026-12-19T01:00:00",
    )
    indexer.upsert_summary(
        db_path,
        "night_gate",
        "Updated summary with HIGH alert.",
        generated_at="2026-12-19T01:05:00",
    )
    summary = indexer.get_summary(db_path, "night_gate")
    assert summary == {
        "clip_id": "night_gate",
        "one_sentence_summary": "Updated summary with HIGH alert.",
        "generated_at": "2026-12-19T01:05:00",
    }
    assert indexer.get_summary(db_path, "unknown_clip") is None
