---
name: build-module
description: Builds one project module at a time with a strict pre-code plan, user approval gate, and post-edit walkthrough. Use when implementing or updating any module in the Drone Security Analyst Agent.
---

# Build Module (Human-in-the-Loop)

Follow these four steps strictly for every module. Never skip the approval gate.

## Step 1: Context Check
- Read `SPEC.md` and inspect only the files directly connected to the requested module.
- Confirm exact field names, JSON schemas, and SQLite column names from `SPEC.md` so nothing drifts.

## Step 2: Pre-Code Plan (STOP and wait for approval)
Before creating or editing any file, present a concise brief (5–8 bullets max) covering:
- **Target files:** Exact file paths to create or modify.
- **Interfaces:** Function/class names, parameters, and return types.
- **Core logic:** How data flows through the module.
- **Resilience:** Timeout, retry, or fallback behavior (if calling an external API or I/O).
- **Verification:** The exact command that will verify this module works.

End Step 2 by asking: *"Reply 'approved' to proceed, or tell me what to adjust."* Do not write code until the user approves.

## Step 3: Scoped Implementation
- Write clean, readable, type-hinted Python strictly for the approved module.
- Do **not** refactor or modify unrelated files.
- Keep secrets in environment variables (`.env`), never hardcoded.

## Step 4: Walkthrough & Handoff
After writing the code:
- Run the verification command (or provide it if user action is needed) and confirm the output.
- Give a short plain-English walkthrough of what each function does and why key choices were made.
- Suggest a concise `git commit` message for this checkpoint.