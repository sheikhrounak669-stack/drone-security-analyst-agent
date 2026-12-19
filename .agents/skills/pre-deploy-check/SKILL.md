---
name: pre-deploy-check
description: Audits the repository for Streamlit Community Cloud deployment readiness and FlytBase assignment rubric completeness. Use before deploying or submitting the project.
---

# Pre-Deploy & Rubric Audit

Run through every check below and output a clear **PASS / FAIL** table with exact fixes for any failed item. Do not modify files until the user approves the fixes.

## 1. Deployment & Dependencies
- `requirements.txt` uses `opencv-python-headless` (not `opencv-python`, which can fail on headless cloud servers).
- Every third-party import in the codebase is listed in `requirements.txt`.
- `.env` is listed in `.gitignore`, `.env.example` documents all required variables, and no secrets are committed.

## 2. Demo & Cold-Start Reliability
- Pre-indexed SQLite database for the 2 demo clips (`day_gate`, `night_gate`) loads cleanly on startup without requiring live VLM calls.
- The UI's **"Simulate LLM Offline"** toggle switches cleanly to `deterministic_fallback` without crashing.
- Phone notifications (`ntfy.sh` / Telegram) default to **OFF** on startup so reviewers don't trigger unwanted alerts.

## 3. Automated Tests
- Run `pytest -v` and confirm 100% pass rate offline.

## 4. Assignment Rubric Check
Verify each item is present and clearly documented in `README.md` or the app:
- Feature Spec (value to property owner + 2–3 key requirements)
- Architecture overview / diagram (telemetry + video pipeline, storage, alerting)
- Working prototype (YOLO + VLM hybrid, layered alerting with fallback)
- Frame-by-frame SQLite index queryable by time, zone, or object
- Automated test suite
- Interactive dashboard, one-sentence AI video summary, and follow-up Q&A query box