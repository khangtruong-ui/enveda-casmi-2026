---
name: kaggle-offline-packaging
description: >-
  Validates that submission.ipynb is clean, readable, offline-compatible for
  Kaggle Code Competition reruns, under Kaggle's 1 MB source limit, and free
  of local paths or obfuscated cells. Use after rebuilding submission.ipynb or
  before committing and opening a Pull Request.
---

# Kaggle Offline Packaging & Verification

Ensure `submission.ipynb` compiles cleanly, runs without internet, stays under Kaggle's size limits, and produces a valid `submission.csv`.

## Steps

1. Run the static notebook validator:
   ```bash
   python3 .agents/skills/kaggle-offline-packaging/scripts/validate_notebook_offline.py submission.ipynb
   ```
   This asserts:
   - Valid `nbformat` v4 JSON schema
   - File size strictly `< 1,048,576` bytes (Kaggle notebook source limit)
   - `ast.parse` passes on every code cell
   - Zero obfuscated `exec(compile(_v66ag_body...))` cells
   - Zero local paths (`/workspace/`, `/root/`, `/dev/shm/`, `massbank_no_val`)
   - Presence of an input/environment pre-flight verification cell
2. Execute `submission.ipynb` end-to-end offline on `smoke24` (using a temporary `/kaggle/input` mirror) and verify the generated CSV:
   ```bash
   python3 -m src.verify_submission --sub path/to/submission.csv --sample path/to/sample_submission.csv
   ```
