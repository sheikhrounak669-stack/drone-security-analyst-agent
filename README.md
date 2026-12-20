# Drone Security Analyst Agent

Autonomous docked-drone security prototype that synchronizes 1 FPS video frames with simulated telemetry, filters detections locally with pretrained YOLOv8s, enriches active frames with Gemini 3.5 Flash-Lite, and raises layered security alerts with deterministic offline fallback. Pre-indexed SQLite + FTS5 storage powers an interactive Streamlit dashboard with fast startup, searchable frame history, and grounded follow-up Q&A.

**Live Demo:** https://drone-security-analyst-agent-wmen27wrjw67uf78mvswjt.streamlit.app/

---

## Features

- **1 FPS Video & Telemetry Sync:** Pairs each sampled frame (`0..N-1`) with a deterministic `TelemetryEvent` (`clip_id`, `frame_id`, `timestamp`, `zone`, `lat`, `lon`, `altitude_m`, `battery_pct`, `status`), starting `day_gate` at `12:00:00` and `night_gate` at `00:01:00`.
- **YOLOv8s Gatekeeper + Dark-Frame Retry:** Extracts resized JPEG thumbnails to `data/frames/`, runs CPU-friendly pretrained `yolov8s.pt` (`conf=0.15`) filtered to 11 security-relevant COCO classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `backpack`, `handbag`, `suitcase`, `dog`, `cat`), and retries empty dark frames (`mean luma < 60`) once with CLAHE contrast enhancement.
- **Gemini 3.5 Flash-Lite Visual & Window Analysis:** Uses the `google-genai` SDK for structured frame descriptions (`vlm_objects`, `activity`, `description`), sliding-window threat review, one-sentence clip summaries, and grounded Q&A citing exact `frame_id` values and timestamps.
- **Layered Alerting with Offline Fallback:**
  - _Layer 1 (`deterministic_guardrail`):_ `LOW_BATTERY` (`MEDIUM`, `< 20.0%`), `NIGHT_LOITERING` (`HIGH`, `person` in `main_gate` between `00:00–04:59` for `>= 5` consecutive frames), and `REPEAT_VISIT` (`LOW`, `person`/vehicle returning after `>= 2` empty frames).
  - _Layer 2 (`llm_analyst`):_ Rate-limited sliding-window review (`window_size=6`) triggered on Layer 1 events or every 6th active frame; can add alerts or upgrade severity, never downgrade a Layer 1 `HIGH` alert.
  - _Fallback (`deterministic_fallback`):_ Explicit timeouts, max 2 retries, and automatic rule-based fallback on timeout, API error, missing key, or `--offline` / UI offline mode.
- **SQLite + FTS5 Searchable Frame Index:** Stores `frames`, external-content `frames_fts` (synced via `AFTER INSERT`/`DELETE`/`UPDATE` triggers), `alerts`, and `summaries` in `data/security_index.db`, with safe FTS5 query escaping.
- **Streamlit Dashboard (`app.py`):** Three tabs — **Video & Alerts** (clip playback, non-truncating telemetry bar, synced frame preview, severity-colored alerts), **Search Frames** (paginated 3-column FTS5 grid, 9 cards per page), and **Q&A** (sample prompts, session caching, formatted offline results) — plus an **Offline simulation** toggle and an opt-in **Send phone alerts** toggle.
- **Optional Phone Push (`ntfy.sh`):** Disabled by default (`ENABLE_PHONE_ALERTS=false`). Enabling the toggle reveals an explicit **Send High Alert to Phone** button (never triggered on reruns) that sends `POST https://ntfy.sh/{NTFY_TOPIC}` with a `5 s` timeout.

---

## Architecture

```mermaid
flowchart LR
    subgraph Pipeline["Video Processing & Indexing Pipeline"]
        V["data/videos/*.mp4"] --> P["src/pipeline.py (online default / --offline)"]
        T["src/telemetry_sim.py (1 Hz JSON)"] --> P
        D["src/detector.py (1 FPS + YOLOv8s + CLAHE)"] --> P
        P -- "non-empty frames only" --> VLM["src/vlm_client.py (Gemini 3.5 Flash-Lite)"]
        P --> AE["src/alert_engine.py (L1 + L2 + Fallback)"]
        VLM --> AE
        AE --> IX["src/indexer.py (SQLite + FTS5)"]
        P --> F["data/frames/*.jpg"]
        IX --> DB["data/security_index.db"]
    end

    subgraph Runtime["Interactive Dashboard Runtime"]
        DB --> APP["app.py (Video & Alerts / Search Frames / Q&A)"]
        F --> APP
        V --> APP
        APP -- "on-demand Q&A + Offline simulation" --> VLM2["src/vlm_client.py (or fallback)"]
        APP -- "opt-in button (HIGH only)" --> NTFY["ntfy.sh push"]
    end
```

---

## Engineering Trade-offs & Design Decisions

- **Local YOLOv8s gatekeeper before Gemini:** Empty frames never hit the VLM API, skipping **31 / 67 clear frames** across the two sample clips (~46% fewer frame-analysis calls and lower latency). Running `yolov8s.pt` (`conf=0.15`) with a single CLAHE retry on dark empty frames recovers low-light silhouettes in `night_gate.mp4` without altering daytime thumbnails.
- **`gemini-3.5-flash-lite` with `4.0 s` pacing and `>= 10 s` deadlines:** Free-tier endpoints throttle burst traffic and reject short client deadlines. Enforcing `DEFAULT_API_DELAY_S = 4.0` between consecutive online calls in `src/pipeline.py` and a `>= 10 s` SDK timeout floor (`15.0 s` image / `12.0 s` text, max 2 retries with backoff) in `src/vlm_client.py` produced reliable end-to-end indexing runs.
- **Monotonic upgrade-only layered alerting:** Deterministic guardrails always run first so critical incidents are never missed during outages. Layer 2 (`llm_analyst`) can add nuanced alerts or upgrade severity, while `SEVERITY_RANK` prevents downgrading a Layer 1 `HIGH` alert; timeouts or errors fall back cleanly to `engine="deterministic_fallback"`.
- **Pre-indexed SQLite + FTS5 for lightweight runtime:** Persisting `data/security_index.db` and resized JPEG thumbnails decouples heavy inference from the UI. `app.py` starts fast on any CPU-only host with zero YOLO weights and zero startup API calls.

---

## Verified Dataset & Results

| Clip         | Sampled Frames (1 FPS) | Frames with Detections | Clear Frames Skipped (VLM) | Alerts Indexed |
| ------------ | ---------------------: | ---------------------: | -------------------------: | -------------: |
| `day_gate`   |                     34 |                     15 |                         19 |              2 |
| `night_gate` |                     33 |                     21 |                         12 |              2 |
| **Total**    |                 **67** |                 **36** |                     **31** |          **4** |

- **Automated tests:** `21 / 21` passing in the offline `pytest` suite (`tests/test_telemetry.py`, `tests/test_alert_engine.py`, `tests/test_indexer.py`) — zero live Gemini calls, zero live `ntfy.sh` calls, isolated `tmp_path` SQLite databases.

---

## Project Structure

```text
drone_security_analyst_agent/
├── app.py                     # Streamlit dashboard (Video & Alerts, Search Frames, Q&A)
├── pytest.ini                 # Sets pythonpath = . for bare pytest runs
├── requirements.txt           # Project dependencies
├── SPEC.md                    # Data contracts, SQLite schema, and alert rules
├── GEMINI.md                  # Technical invariants and project guidelines
├── .env.example               # Template for API and notification env vars
├── .streamlit/
│   └── config.toml            # Dark graphite theme and teal primary accent
├── src/
│   ├── __init__.py
│   ├── telemetry_sim.py       # 1 Hz synthetic telemetry generator
│   ├── detector.py            # OpenCV 1 FPS extractor + YOLOv8s + CLAHE retry
│   ├── vlm_client.py          # Gemini 3.5 Flash-Lite client + offline fallbacks
│   ├── alert_engine.py        # Layered guardrails, rate-limited analyst, ntfy
│   ├── indexer.py             # SQLite + FTS5 store and sanitized search
│   └── pipeline.py            # End-to-end processing and indexing runner
├── data/
│   ├── videos/                # day_gate.mp4, night_gate.mp4
│   ├── telemetry/             # day_gate.json, night_gate.json
│   ├── frames/                # Saved JPEG thumbnails per sampled frame
│   └── security_index.db      # Pre-populated SQLite + FTS5 database
└── tests/
    ├── test_telemetry.py
    ├── test_alert_engine.py
    └── test_indexer.py
```

---

## Key Modules & Files

- **`src/telemetry_sim.py`:** Reads video duration via OpenCV and generates reproducible 1 Hz `TelemetryEvent` JSON files (`data/telemetry/*.json`) with seeded GPS/altitude jitter, monotonic battery drain, and clip-specific start clocks (`day_gate` at `12:00:00`, `night_gate` at `00:01:00`).
- **`src/detector.py`:** Extracts 1 FPS frames synced to telemetry `frame_id` (`0..N-1`), writes resized JPEG thumbnails (`data/frames/`), runs pretrained `yolov8s.pt` filtered to 11 security-relevant COCO classes, and retries empty low-light frames once using CLAHE luminance enhancement.
- **`src/vlm_client.py`:** Wraps the `google-genai` SDK (`gemini-3.5-flash-lite` by default) for frame analysis, sliding-window security assessment, one-sentence clip summaries, and follow-up Q&A. Enforces explicit timeouts (`15.0 s` image / `12.0 s` text, `>= 10 s` SDK floor), up to 2 retries with backoff, and deterministic fallbacks when offline or on error.
- **`src/alert_engine.py`:** Combines episode-deduplicated Layer 1 guardrails (`LOW_BATTERY`, 5-frame `NIGHT_LOITERING`, `REPEAT_VISIT`) with rate-limited, upgrade-only Layer 2 window analysis via `src.vlm_client`. Includes `send_phone_alert()` for opt-in `ntfy.sh` push notifications on `HIGH` alerts (disabled by default, `5 s` timeout).
- **`src/indexer.py`:** Manages `data/security_index.db` (`frames`, `frames_fts` with `AFTER INSERT`/`DELETE`/`UPDATE` sync triggers, `alerts`, and `summaries`), providing idempotent frame upserts, clip alert replacement, ISO time/zone filters, and sanitized FTS5 keyword search.
- **`src/pipeline.py`:** Orchestrates telemetry loading/generation, shared-model YOLOv8s detection, empty-frame VLM skipping, `4.0 s`-paced online Gemini calls (or `--offline` fallback mode), alert evaluation, summary generation, and idempotent SQLite persistence across one or all `.mp4` clips.
- **`app.py`:** Serves the three-tab Streamlit dashboard (**Video & Alerts**, **Search Frames**, **Q&A**) directly from pre-indexed SQLite with zero YOLO/pipeline execution on load. Mirrors unset Streamlit secrets into `os.environ`, supports live **Offline simulation**, paginates FTS5 cards at 9 per page, and keeps phone alerts strictly opt-in.
- **`SPEC.md` and `tests/`:** `SPEC.md` defines the exact folder layout, JSON data contracts, SQLite schema, and layered alert rules used across modules. `tests/` contains the 21-test offline `pytest` suite (`test_telemetry.py`, `test_alert_engine.py`, `test_indexer.py`) covering schemas, guardrails, upgrade-only severity, mocked LLM/network failures, and FTS5 indexing in isolated `tmp_path` databases.

---

## Quickstart

### 1. Create a virtual environment & install dependencies

**PowerShell (Windows):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**bash (macOS / Linux):**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your values (never commit `.env`):

**PowerShell:**

```powershell
Copy-Item .env.example .env
```

**bash:**

```bash
cp .env.example .env
```

```env
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
NTFY_TOPIC=your_private_ntfy_topic
ENABLE_PHONE_ALERTS=false
```

### 3. Run the processing pipeline (optional — DB is pre-populated)

Run `pip install -r requirements-pipeline.txt` first if re-running the YOLO pipeline locally.

```bash
# Online run using Gemini 3.5 Flash-Lite (4.0 s pacing between API calls)
python -m src.pipeline

# Optional offline run (0 API calls, deterministic fallbacks)
python -m src.pipeline --offline
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

### 5. Run the offline test suite

```bash
pytest -v
```
