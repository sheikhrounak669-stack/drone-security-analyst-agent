# Project Rules: Drone Security Analyst Agent

## Collaboration & Control Rules (Strict)
1. **Plan Before Coding:** Never create or edit any code file until you present a short plan (5–8 bullets: target files, function signatures, core logic, error handling, and one verification command) and I explicitly reply `"approved"`.
2. **One Module at a Time:** Only touch the exact module I ask for. Never refactor or rewrite unrelated files.
3. **Follow `SPEC.md`:** Always read `SPEC.md` before proposing a plan. Match every folder path, JSON key, and SQLite column name exactly.
4. **Explain After Coding:** After every edit, give a brief plain-English walkthrough of what each function does, why key choices were made, and one terminal command I can run to verify it.
5. **No Blind Assumptions:** If a requirement or schema detail is unclear, ask one short question instead of guessing.

## Technical & Safety Invariants
- **Language & Stack:** Python 3.11+, `opencv-python-headless`, pretrained `ultralytics` (`yolov8n.pt`, zero custom training), `sqlite3` (with FTS5), `streamlit`, `pytest`, `requests`.
- **Single LLM/VLM API:** Use one LLM/VLM API (Gemini Flash via `google-genai`) for frame context, smart alert reasoning, video summary, and query box Q&A.
- **Mandatory Fault Tolerance:** Every external LLM/VLM call must have an explicit timeout, retry limit (max 2 retries), and automatic fallback to deterministic logic (`engine: "deterministic_fallback"`). The app must never crash when offline.
- **Secrets:** Load all keys (`GEMINI_API_KEY`, `NTFY_TOPIC`) from `.env` or Streamlit secrets. Never hardcode credentials.
- **Phone Alerts Default OFF:** `ntfy.sh` phone notifications must be disabled by default unless explicitly toggled ON in the UI or via env flag.