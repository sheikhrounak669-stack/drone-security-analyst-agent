"""SQLite + FTS5 indexer for drone frame records, alerts, and clip summaries."""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/security_index.db")
FTS_OPERATORS: frozenset[str] = frozenset({"and", "or", "not", "near"})

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY,
    clip_id TEXT NOT NULL,
    frame_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    zone TEXT NOT NULL,
    yolo_objects TEXT NOT NULL,
    vlm_objects TEXT NOT NULL,
    activity TEXT NOT NULL,
    description TEXT NOT NULL,
    thumbnail_path TEXT NOT NULL,
    telemetry_json TEXT NOT NULL,
    UNIQUE(clip_id, frame_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
    clip_id,
    zone,
    yolo_objects,
    vlm_objects,
    activity,
    description,
    content='frames',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS frames_ai AFTER INSERT ON frames BEGIN
    INSERT INTO frames_fts(
        rowid, clip_id, zone, yolo_objects, vlm_objects, activity, description
    ) VALUES (
        new.id, new.clip_id, new.zone, new.yolo_objects, new.vlm_objects,
        new.activity, new.description
    );
END;

CREATE TRIGGER IF NOT EXISTS frames_ad AFTER DELETE ON frames BEGIN
    INSERT INTO frames_fts(
        frames_fts, rowid, clip_id, zone, yolo_objects, vlm_objects, activity, description
    ) VALUES (
        'delete', old.id, old.clip_id, old.zone, old.yolo_objects, old.vlm_objects,
        old.activity, old.description
    );
END;

CREATE TRIGGER IF NOT EXISTS frames_au AFTER UPDATE ON frames BEGIN
    INSERT INTO frames_fts(
        frames_fts, rowid, clip_id, zone, yolo_objects, vlm_objects, activity, description
    ) VALUES (
        'delete', old.id, old.clip_id, old.zone, old.yolo_objects, old.vlm_objects,
        old.activity, old.description
    );
    INSERT INTO frames_fts(
        rowid, clip_id, zone, yolo_objects, vlm_objects, activity, description
    ) VALUES (
        new.id, new.clip_id, new.zone, new.yolo_objects, new.vlm_objects,
        new.activity, new.description
    );
END;

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY,
    clip_id TEXT NOT NULL,
    frame_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    zone TEXT NOT NULL,
    severity TEXT NOT NULL,
    alert_type TEXT NOT NULL,
    message TEXT NOT NULL,
    engine TEXT NOT NULL,
    phone_notified INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS summaries (
    clip_id TEXT PRIMARY KEY,
    one_sentence_summary TEXT NOT NULL,
    generated_at TEXT NOT NULL
);
"""

UPSERT_FRAME_SQL = """
INSERT INTO frames (
    clip_id, frame_id, timestamp, zone, yolo_objects, vlm_objects,
    activity, description, thumbnail_path, telemetry_json
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(clip_id, frame_id) DO UPDATE SET
    timestamp = excluded.timestamp,
    zone = excluded.zone,
    yolo_objects = excluded.yolo_objects,
    vlm_objects = excluded.vlm_objects,
    activity = excluded.activity,
    description = excluded.description,
    thumbnail_path = excluded.thumbnail_path,
    telemetry_json = excluded.telemetry_json
"""

INSERT_ALERT_SQL = """
INSERT INTO alerts (
    clip_id, frame_id, timestamp, zone, severity, alert_type,
    message, engine, phone_notified
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with dict-like Row access."""
    target = str(db_path)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    return conn


def _serialize_list(value: Any) -> str:
    """Serialize a list/tuple/set or JSON list string into a JSON array string."""
    if value is None:
        return "[]"
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return "[]"
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return json.dumps([str(item) for item in parsed])
        except ValueError:
            pass
        return json.dumps([stripped])
    if isinstance(value, (list, tuple, set)):
        return json.dumps([str(item) for item in value])
    return json.dumps([str(value)])


def _deserialize_list(raw: Any) -> list[str]:
    """Deserialize a stored JSON array string back into a Python list of strings."""
    if isinstance(raw, list):
        return [str(item) for item in raw]
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
    except ValueError:
        return []
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return []


def _serialize_telemetry(value: Any) -> str:
    """Serialize telemetry dict/JSON string into a JSON object string."""
    if value is None:
        return "{}"
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else "{}"
    return json.dumps(value)


def _frame_params(frame_record: dict[str, Any]) -> tuple[Any, ...]:
    """Convert a FrameRecord dict into ordered SQL parameters for frames."""
    return (
        str(frame_record["clip_id"]),
        int(frame_record["frame_id"]),
        str(frame_record.get("timestamp", "")),
        str(frame_record.get("zone", "")),
        _serialize_list(frame_record.get("yolo_objects")),
        _serialize_list(frame_record.get("vlm_objects")),
        str(frame_record.get("activity", "")),
        str(frame_record.get("description", "")),
        str(frame_record.get("thumbnail_path", "")),
        _serialize_telemetry(frame_record.get("telemetry_json")),
    )


def _row_to_frame(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite frames row back into a Python FrameRecord dict."""
    return {
        "id": int(row["id"]),
        "clip_id": str(row["clip_id"]),
        "frame_id": int(row["frame_id"]),
        "timestamp": str(row["timestamp"]),
        "zone": str(row["zone"]),
        "yolo_objects": _deserialize_list(row["yolo_objects"]),
        "vlm_objects": _deserialize_list(row["vlm_objects"]),
        "activity": str(row["activity"]),
        "description": str(row["description"]),
        "thumbnail_path": str(row["thumbnail_path"]),
        "telemetry_json": str(row["telemetry_json"]),
    }


def _row_to_alert(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite alerts row back into a Python AlertRecord dict."""
    return {
        "id": int(row["id"]),
        "clip_id": str(row["clip_id"]),
        "frame_id": int(row["frame_id"]),
        "timestamp": str(row["timestamp"]),
        "zone": str(row["zone"]),
        "severity": str(row["severity"]),
        "alert_type": str(row["alert_type"]),
        "message": str(row["message"]),
        "engine": str(row["engine"]),
        "phone_notified": bool(row["phone_notified"]),
    }


def _build_filter_clauses(
    *,
    prefix: str = "",
    clip_id: str | None = None,
    zone: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> tuple[list[str], list[Any]]:
    """Build parameterized WHERE clauses for frame queries."""
    col = f"{prefix}." if prefix else ""
    clauses: list[str] = []
    params: list[Any] = []
    if clip_id is not None:
        clauses.append(f"{col}clip_id = ?")
        params.append(clip_id)
    if zone is not None:
        clauses.append(f"{col}zone = ?")
        params.append(zone)
    if start_time is not None:
        clauses.append(f"{col}timestamp >= ?")
        params.append(start_time)
    if end_time is not None:
        clauses.append(f"{col}timestamp <= ?")
        params.append(end_time)
    return clauses, params


def _build_fts_query(raw_query: str) -> str:
    """Sanitize free text into a safe FTS5 MATCH expression."""
    tokens = [
        tok
        for tok in re.findall(r"[A-Za-z0-9_]+", raw_query)
        if tok.lower() not in FTS_OPERATORS
    ]
    if not tokens:
        return ""
    return " AND ".join(f'"{tok}"*' for tok in tokens)


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Create parent folder (when file-backed), tables, and FTS5 sync triggers."""
    target = str(db_path)
    path = Path(target)
    if target != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)

    with closing(_connect(db_path)) as conn:
        with conn:
            conn.executescript(SCHEMA_SQL)
    return path


def upsert_frame(db_path: str | Path, frame_record: dict[str, Any]) -> int:
    """Insert or update one FrameRecord while keeping frames_fts synced."""
    params = _frame_params(frame_record)
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(UPSERT_FRAME_SQL, params)
            row = conn.execute(
                "SELECT id FROM frames WHERE clip_id = ? AND frame_id = ?",
                (params[0], params[1]),
            ).fetchone()
            return int(row["id"])


def upsert_frames(db_path: str | Path, frame_records: list[dict[str, Any]]) -> int:
    """Insert or update multiple FrameRecords in one atomic transaction."""
    if not frame_records:
        return 0
    rows = [_frame_params(record) for record in frame_records]
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.executemany(UPSERT_FRAME_SQL, rows)
    return len(rows)


def insert_alert(db_path: str | Path, alert_record: dict[str, Any]) -> int:
    """Insert one AlertRecord and return its row id."""
    params = (
        str(alert_record["clip_id"]),
        int(alert_record["frame_id"]),
        str(alert_record.get("timestamp", "")),
        str(alert_record.get("zone", "")),
        str(alert_record.get("severity", "LOW")).upper(),
        str(alert_record.get("alert_type", "UNKNOWN")).upper(),
        str(alert_record.get("message", "")),
        str(alert_record.get("engine", "deterministic_guardrail")),
        1 if bool(alert_record.get("phone_notified", False)) else 0,
    )
    with closing(_connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(INSERT_ALERT_SQL, params)
            return int(cursor.lastrowid)


def clear_clip_alerts(db_path: str | Path, clip_id: str) -> int:
    """Delete all alerts for a clip before re-running alert generation."""
    with closing(_connect(db_path)) as conn:
        with conn:
            cursor = conn.execute("DELETE FROM alerts WHERE clip_id = ?", (clip_id,))
            return int(cursor.rowcount)


def upsert_summary(
    db_path: str | Path,
    clip_id: str,
    one_sentence_summary: str,
    *,
    generated_at: str | None = None,
) -> None:
    """Insert or update a clip's one-sentence summary."""
    ts = generated_at or datetime.now().isoformat(timespec="seconds")
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO summaries (clip_id, one_sentence_summary, generated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(clip_id) DO UPDATE SET
                    one_sentence_summary = excluded.one_sentence_summary,
                    generated_at = excluded.generated_at
                """,
                (clip_id, one_sentence_summary, ts),
            )


def get_summary(db_path: str | Path, clip_id: str) -> dict[str, Any] | None:
    """Fetch the saved summary row for a clip, or None if not found."""
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            "SELECT clip_id, one_sentence_summary, generated_at "
            "FROM summaries WHERE clip_id = ?",
            (clip_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "clip_id": str(row["clip_id"]),
        "one_sentence_summary": str(row["one_sentence_summary"]),
        "generated_at": str(row["generated_at"]),
    }


def get_frames(
    db_path: str | Path,
    clip_id: str | None = None,
    zone: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> list[dict[str, Any]]:
    """Query indexed FrameRecords with optional clip, zone, and ISO time filters."""
    clauses, params = _build_filter_clauses(
        clip_id=clip_id, zone=zone, start_time=start_time, end_time=end_time
    )
    sql = (
        "SELECT id, clip_id, frame_id, timestamp, zone, yolo_objects, vlm_objects, "
        "activity, description, thumbnail_path, telemetry_json FROM frames"
    )
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY clip_id, frame_id"

    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_frame(row) for row in rows]


def search_frames(
    db_path: str | Path,
    query: str,
    clip_id: str | None = None,
    zone: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
) -> list[dict[str, Any]]:
    """Search indexed frames via FTS5 with sanitized input and metadata filters."""
    fts_query = _build_fts_query(query or "")
    if not fts_query:
        return get_frames(
            db_path,
            clip_id=clip_id,
            zone=zone,
            start_time=start_time,
            end_time=end_time,
        )

    clauses, params = _build_filter_clauses(
        prefix="f",
        clip_id=clip_id,
        zone=zone,
        start_time=start_time,
        end_time=end_time,
    )
    all_clauses = ["frames_fts MATCH ?", *clauses]
    all_params = [fts_query, *params]

    sql = (
        "SELECT f.id, f.clip_id, f.frame_id, f.timestamp, f.zone, f.yolo_objects, "
        "f.vlm_objects, f.activity, f.description, f.thumbnail_path, f.telemetry_json "
        "FROM frames_fts "
        "JOIN frames f ON f.id = frames_fts.rowid "
        f"WHERE {' AND '.join(all_clauses)} "
        "ORDER BY frames_fts.rank, f.clip_id, f.frame_id"
    )
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql, all_params).fetchall()
    return [_row_to_frame(row) for row in rows]


def get_alerts(
    db_path: str | Path,
    clip_id: str | None = None,
    severity: str | None = None,
) -> list[dict[str, Any]]:
    """Query indexed AlertRecords filtered optionally by clip_id and severity."""
    clauses: list[str] = []
    params: list[Any] = []
    if clip_id is not None:
        clauses.append("clip_id = ?")
        params.append(clip_id)
    if severity is not None:
        clauses.append("severity = ?")
        params.append(severity.strip().upper())

    sql = (
        "SELECT id, clip_id, frame_id, timestamp, zone, severity, alert_type, "
        "message, engine, phone_notified FROM alerts"
    )
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY timestamp, id"

    with closing(_connect(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_row_to_alert(row) for row in rows]


def main() -> int:
    """Smoke test indexer operations using a temporary SQLite database."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "nested" / "test_security_index.db"
        init_db(db_path)

        sample_frames = [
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
        count = upsert_frames(db_path, sample_frames)
        assert count == 2

        # Re-upsert night_gate frame 12 with an updated description (no duplicate rows).
        updated_id = upsert_frame(
            db_path,
            {
                **sample_frames[1],
                "description": "Person in dark hoodie pacing near the closed gate.",
            },
        )
        all_frames = get_frames(db_path)
        assert len(all_frames) == 2
        assert isinstance(all_frames[0]["yolo_objects"], list)

        # Verify time and zone filters.
        night_only = get_frames(
            db_path,
            zone="main_gate",
            start_time="2026-12-19T00:00:00",
            end_time="2026-12-19T05:00:00",
        )
        assert len(night_only) == 1 and night_only[0]["id"] == updated_id

        # Verify FTS5 search synced with updated text, punctuation safety, and empty query.
        hoodie_hits = search_frames(db_path, "pacing hoodie!")
        assert len(hoodie_hits) == 1 and hoodie_hits[0]["clip_id"] == "night_gate"
        assert search_frames(db_path, "looking") == []
        safe_hits = search_frames(db_path, 'person: ("hoodie") AND *')
        assert len(safe_hits) == 1
        assert len(search_frames(db_path, "   !!!  ")) == 2

        # Verify alert insert, filtering, bool conversion, and clear_clip_alerts.
        insert_alert(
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
                "phone_notified": False,
            },
        )
        high_alerts = get_alerts(db_path, clip_id="night_gate", severity="high")
        assert len(high_alerts) == 1 and high_alerts[0]["phone_notified"] is False
        assert clear_clip_alerts(db_path, "night_gate") == 1
        assert get_alerts(db_path, clip_id="night_gate") == []

        # Verify summary upsert and read.
        upsert_summary(
            db_path,
            "night_gate",
            "A person loitered near the main gate at 00:01 and triggered a HIGH alert.",
        )
        summary = get_summary(db_path, "night_gate")
        assert summary is not None and "HIGH alert" in summary["one_sentence_summary"]
        assert get_summary(db_path, "missing_clip") is None

        print("PASS: init_db (auto-created parent dir + tables + FTS5 triggers)")
        print("PASS: upsert_frames / upsert_frame (0 duplicates, FTS5 updated)")
        print("PASS: get_frames (zone + ISO timestamp filters)")
        print("PASS: search_frames (FTS5 keyword, updated text, escaping, empty query)")
        print("PASS: insert_alert / get_alerts / clear_clip_alerts (bool conversion)")
        print("PASS: upsert_summary / get_summary")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
