---
name: kaggle-queue-outage
description: >-
  Kaggle "indefinite queuing" bug (active since Dec 2026): kernel commits sit in QUEUED for up to
  ~12 h, so pushing/submitting Kaggle kernels from an agent session yields nothing. Use BEFORE any
  `kaggle kernels push`, `kaggle competitions submit -k`, or plan that waits on a Kaggle run.
---

# Kaggle indefinite-queue outage: do not push or submit kernels

## The bug
Since early Dec 2026, Kaggle kernel commits (GPU **and** CPU, T4 or P100) can sit in `QUEUED` for
**up to ~12 hours** before they start, then take another 6.5–8.8 h for this pipeline. A code-competition
submission needs a version that has finished running, so an agent session of a few hours **cannot
get an LB score**. Phase 6 (PR #7) lost its whole LB factorial this way. Every mitigation failed
(`results/phase6_trials.json`): Quick Save + submit gives HTTP 400, P100 maps to the same queue, and
deleting kernels to free slots did not help.

## Rule (while the bug is suspected, which is the default until the user says it is fixed)
1. **Do not `kaggle kernels push` and do not `kaggle competitions submit`.** The user runs Kaggle
   from the **pushed git commits**, so make every variant notebook ready to push:
   - its `kernel-metadata.json`;
   - the exact push and submit commands in the PR body;
   - the decision rule for adopting it.
2. **Do not wait on Kaggle.** No queue watchers, no sleeping until a kernel runs. Waiting on Kaggle
   leaves the rented GPU idle and burns the session budget.
3. **Do all verification locally instead.** Mirror the inputs with `phase6/scripts/fetch_kaggle_inputs.sh`
   (≥ 200 GB disk, see `phase6/README.md`), then run the decoded notebook end-to-end under
   `/kaggle/{input,working}`.
4. Read-only Kaggle API calls are fine: dataset downloads, `kernels status`, `kernels output` of
   finished public kernels, and reading leaderboards and notebooks.
5. You may suspect the bug is fixed only when the user says so, or when a trivial CPU kernel
   is observed going QUEUED → RUNNING in minutes. Even then, ask the user before pushing.

## Quick check (read-only)
```bash
kaggle kernels status <owner>/<slug>    # QUEUED for > 30 min => assume the outage is still on
```

## Second failure mode: silently missing inputs (found 2026-12-09)
A 0.531 copy scored 0.519 twice because its Kaggle kernel had 16 of the 23 datasets attached; the pipeline degrades silently. Before
spending a scarce submission, diff the kernel's `dataset_sources` against `phase6/base_0531/kernel-metadata.json` (read-only:
`kaggle kernels pull <owner>/<slug> -m`) and run `kaggle-offline-packaging/scripts/check_pinned_inputs.py`. The user can only submit
notebooks, so inputs must be pinned in the ipynb (see AGENTS.md rule 8).
