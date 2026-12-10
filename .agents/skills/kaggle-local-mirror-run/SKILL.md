---
name: kaggle-local-mirror-run
description: >-
  Run a CASMI26 Kaggle submission notebook end-to-end on a rented instance under a local /kaggle mirror,
  on the scoring-rerun path, and A/B late-stage arms from one pipeline run. Use when Kaggle cannot run
  kernels (queue outage), or before handing the user a variant notebook to push.
---

# Local /kaggle mirror run

## Needs
≥ 200 GB disk (inputs 104 GB), ≥ 12 GB VRAM (peak 11.8 GB seen), ~22 GB RAM is enough. Kaggle creds in `~/.kaggle/kaggle.json`.

## Steps
1. `pip install kaggle six lightgbm scikit-learn scipy numba matplotlib rdkit seaborn nbclient ipykernel "pandas<3"`
   (Kaggle's image has seaborn; pandas 3 changes string dtype/CoW semantics → keep < 3).
2. `bash phase6/scripts/fetch_kaggle_inputs.sh <kernel-metadata.json>` from the repo root (background it; ~25 min).
   Then check every dataset dir is non-empty (`du -sh /kaggle/input/*`) and run
   `python phase6/scripts/fix_input_layout.py <owner/slug> ...` (report mode) for each per-file dataset: it must say `missing 0`.
3. `python phase6/scripts/run_local.py --nb <nb> --n-mol 80 --out <dir> --arms "name={...}" ...`
   - subset ⇒ signature mismatch ⇒ `IS_RERUN` (the path Kaggle scores); `--exclude <old subset_ids.json>` for disjoint reruns.
   - arms replay the swap cell from the same kernel state (seconds each); `|VAR=value` overrides are diagnostics only.
4. Background watcher, not polling: wait on `'ok': False` / `'event': 'end'` in `driver.log` and on
   **anon** memory (`/sys/fs/cgroup/memory.stat`). `memory.current` includes page cache (the 75 GB PubChem
   prior inflates it) and gives false alarms.
5. Verify outputs with `src/verify_submission.py --submission ... --sample <subset sample>`.

## Interpreting
- Visible-test molecules are library-matched and their structures are excluded from the pools
  (rank-1 truth 0/200 pre-swap), and the neural scorers saw them in training. A local run proves
  **execution safety and determinism**, never LB gain. Decisions stay LB-only (results/VAL_AUDIT.md).
- Do not push/submit the result yourself while the Kaggle queue outage is suspected
  (`.agents/skills/kaggle-queue-outage`); commit the notebook + metadata and hand off commands.

## Phase 7 measurements and fixes
- Check `cat /sys/fs/cgroup/cpu.max` first: the 48 visible cores were a 7.7-core quota here. 80 molecules took 62 min; RDKit-heavy prep is 3x slower than the 24-vCPU Phase 6 box.
- `run_local.py` arm replay used to assert when the arm equalled the notebook's own `C2_ARMS`; fixed (it now compares with the current line).
- A finished run leaves `/kaggle/working` intact (pipeline state, `frozen_candidate_evidence.parquet`, ...), so extra scorers can be smoke-tested on it without re-running the pipeline. The next `run_local.py` wipes it.
- Do not `pkill -f run_local.py` from a Bash tool call: the pattern matches the tool's own shell and kills it.

## Phase 8 measurements and fixes (2026-12-10, 140 GB disk / 16 vCPU / RTX 3060)
- 140 GB disk is enough (inputs 104 GB + working dir); the 165 GB estimate assumed zip + unzip headroom, but per-file downloads arrive raw.
- `fetch_kaggle_inputs.sh` is single-stream (~14 MB/s → ~2 h). A 12-way per-file fetch reached ~90 MB/s but drew HTTP 429, then
  **404 on every download (even files that worked minutes before) for ~10 min**. Use ≤ 3-way with a 1.5 s pace and retry/backoff; retry list calls too.
- 80 molecules ran in 44-51 min on 16 vCPU (vs 62 min on a 7.7-core quota).
- Late-stage variants: run the pipeline ONCE to the e160 cell, then replay each notebook's tail cells from that state
  (`phase8/scripts/run_variants_local.py`; it pickles `_C2_E160_STATE` so `phase8/scripts/replay_tail.py` can replay later in-process, in seconds).
- No visible list is ever in the STRAT weak group (all are library-matched AND the external library moved their rank 1). STRAT paths need
  `replay_tail.py --modes weakdiag`.
- Never `pkill -f` / `pgrep -f ... | kill` with a pattern that also appears in your own command line; it kills the tool's shell (exit 144). Kill by PID from a separate call.
