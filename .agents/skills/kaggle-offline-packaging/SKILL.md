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

## Hand-off notebooks for a notebook-only user (Phase 7)

When the user can only submit notebooks (no extra datasets, no reading outputs), the inputs must live **inside the ipynb**:

1. `metadata.kaggle.dataSources` pinned (competition + dataset versions + kernel version). Copy the block from a public notebook that ran
   the same pipeline (`phase7/kaggle_notebook_metadata_0531.json`); Kaggle's API exposes dataset ids, **not version ids**, so a dataset you
   upload yourself cannot be pinned. Do not ship anything that needs one.
2. A **strict pre-flight** cell that raises on a missing input. Report-only pre-flights hid a 7-dataset loss (0.531 -> 0.519).
3. Check before committing:
   ```bash
   python3 .agents/skills/kaggle-offline-packaging/scripts/check_pinned_inputs.py submission/submission_1.ipynb ...
   ```
   (the old `validate_notebook_offline.py` rule "zero obfuscated cells" does not apply to notebooks built on the packed public 0.531 base).
4. Put manual steps (anything the user must click) at the top of the PR. Build with `src/build_phase7_notebooks.py`.
