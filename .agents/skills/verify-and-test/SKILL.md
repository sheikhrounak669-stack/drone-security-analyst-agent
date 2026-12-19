---
name: verify-and-test
description: Writes and runs isolated pytest unit tests, validates schema compliance against SPEC.md, and tests offline/fallback paths. Use after building or modifying a module.
---

# Verify and Test Module

## Step 1: Propose Test Cases
Inspect the target module and `SPEC.md`, then list the exact `pytest` cases to add under `tests/`:
- **Happy path:** Expected behavior on valid inputs (e.g., day gate normal entry, night gate loitering alert, index query by object/time/zone).
- **Edge cases:** Empty frames, malformed JSON from VLM, low drone battery (< 20%).
- **Fault tolerance:** Mocked LLM API timeout/failure proving automatic fallback to deterministic rules (`engine == "deterministic_fallback"`).

Keep all tests fast and 100% offline using mocks/fixtures (never hit live paid/rate-limited APIs in `pytest`). Wait for user approval if creating a new test file.

## Step 2: Run & Verify
- Execute `pytest -v` and share the full pass/fail summary.
- If a test fails, explain the root cause before proposing a fix.

## Step 3: Quick Sanity Audit
Confirm and report on three checks:
1. No hardcoded API keys, tokens, or personal phone/topic secrets.
2. Output keys and DB columns match `SPEC.md` exactly.
3. All external API calls have explicit timeouts and exception handling.