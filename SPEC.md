# Technical Specification: Drone Security Analyst Agent

## 1. Goal & Scope
A working prototype of an autonomous docked-drone security analyst that ingests synchronized video frames and simulated telemetry, detects objects and activities, raises real-time security/safety alerts with offline fallback, indexes every frame in SQLite, and exposes an interactive Streamlit dashboard with video summary and follow-up Q&A.

## 2. Folder Structure
```text
FLYTBASE_ASS/
├── GEMINI.md
├── SPEC.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── app.py                     # Module 5: Streamlit dashboard + Q&A + summary
├── src/
│   ├── __init__.py
│   ├── telemetry_sim.py       # Module 1: Synthetic telemetry generator per video
│   ├── detector.py            # Module 2a: OpenCV 1 FPS extractor + YOLOv8n filter
│   ├── vlm_client.py          # Module 2b: VLM frame analysis + LLM analyst/Q&A/summary
│   ├── indexer.py             # Module 3: SQLite + FTS5 frame-by-frame store & search
│   ├── alert_engine.py        # Module 4: Layered rules + LLM analyst + fallback + ntfy
│   └── pipeline.py            # End-to-end runner to pre-process clips into SQLite
├── data/
│   ├── videos/
│   │   ├── day_gate.mp4       # Daytime main_gate (normal + repeat entry)
│   │   └── night_gate.mp4     # Nighttime main_gate (midnight loitering alert)
│   ├── telemetry/             # Generated JSON files per clip
│   ├── frames/                # Saved JPEG thumbnails per sampled frame
│   └── security_index.db      # Pre-populated SQLite DB for instant demo load
└── tests/                     # Module 6: Offline pytest suite (mocked LLM)
    ├── test_telemetry.py
    ├── test_alert_engine.py
    └── test_indexer.py
```

## 3. Data Contracts (JSON Schemas)

### `TelemetryEvent` (1 per second of video)
```json
{
  "clip_id": "night_gate",
  "frame_id": 12,
  "timestamp": "2026-12-19T00:01:12",
  "zone": "main_gate",
  "lat": 26.47120,
  "lon": 90.56110,
  "altitude_m": 12.1,
  "battery_pct": 88.5,
  "status": "hovering"
}
```
- Simulated start clocks: `day_gate` -> `12:00:00` (`main_gate`), `night_gate` -> `00:01:00` (`main_gate`).

### `FrameRecord` (Output of YOLO + VLM, stored in SQLite)
```json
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
  "telemetry_json": "{...}"
}
```

### `AlertRecord` (Output of `alert_engine.py`, stored in SQLite)
```json
{
  "clip_id": "night_gate",
  "frame_id": 12,
  "timestamp": "2026-12-19T00:01:12",
  "zone": "main_gate",
  "severity": "HIGH",
  "alert_type": "NIGHT_LOITERING",
  "message": "Person loitering at main_gate, 00:01.",
  "engine": "llm_analyst",
  "phone_notified": false
}
```
- `severity`: `"LOW" | "MEDIUM" | "HIGH"`
- `engine`: `"deterministic_guardrail" | "llm_analyst" | "deterministic_fallback"`

## 4. SQLite Schema (`data/security_index.db`)
- **`frames`**: `id INTEGER PRIMARY KEY, clip_id TEXT, frame_id INTEGER, timestamp TEXT, zone TEXT, yolo_objects TEXT, vlm_objects TEXT, activity TEXT, description TEXT, thumbnail_path TEXT, telemetry_json TEXT`
- **`frames_fts`** (Virtual `FTS5` table): indexes `clip_id, zone, yolo_objects, vlm_objects, activity, description` for fast keyword search.
- **`alerts`**: `id INTEGER PRIMARY KEY, clip_id TEXT, frame_id INTEGER, timestamp TEXT, zone TEXT, severity TEXT, alert_type TEXT, message TEXT, engine TEXT, phone_notified INTEGER`
- **`summaries`**: `clip_id TEXT PRIMARY KEY, one_sentence_summary TEXT, generated_at TEXT`

## 5. Alert Rules (Layered + Fallback)
1. **Layer 1 — Deterministic Guardrails (always on, <1 ms):**
   - `LOW_BATTERY` (`MEDIUM`): `battery_pct < 20.0`
   - `NIGHT_LOITERING` (`HIGH`): `person` detected in `main_gate` between `00:00` and `05:00` for `>= 5` consecutive sampled frames.
   - `REPEAT_VISIT` (`LOW` log): `person` or `vehicle` re-enters the same zone after an empty gap of `>= 2` frames.
2. **Layer 2 — LLM Security Analyst (timeout 4s, max 2 retries):**
   - Triggered on active detection windows (last 5-8 frames + telemetry) to flag nuanced suspicious behavior and refine explanations.
   - On timeout/error/offline toggle: log `engine = "deterministic_fallback"` and rely cleanly on Layer 1 without crashing.
3. **Phone Notification (`ntfy.sh`):**
   - Sends `POST https://ntfy.sh/{NTFY_TOPIC}` on `HIGH` alerts **only** when `ENABLE_PHONE_ALERTS` is turned ON.

## 6. UI & Standout Features (`app.py`)
- Clip selector (`day_gate`, `night_gate`) + video player + telemetry cards (zone, altitude, battery, status).
- Sidebar toggles: **Simulate LLM Offline** (demos fallback live) and **Send Phone Alerts** (default OFF).
- **One-sentence AI Video Summary** banner at top.
- **Alerts & Event Logs** feed (color-coded by severity, showing `engine` badge).
- **Searchable Frame Index** (filter by object, zone, or keyword; displays matching thumbnails & timestamps).
- **Follow-up Q&A Query Box** (answers natural-language questions from indexed SQLite logs; falls back to SQLite FTS5 keyword results if offline).
