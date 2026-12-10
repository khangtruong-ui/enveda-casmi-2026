# Phase 7 (2026-12-09): fix the 0.519, four hand-off notebooks

> Phase 8 (2026-12-10) moved the notebooks to `submission/` and added eight bolder variants: see [`phase8/README.md`](../phase8/README.md).

## Manual steps (read first)

**None of the four notebooks needs an extra dataset.** All 25 inputs are pinned *inside each `.ipynb`*
(`metadata.kaggle.dataSources`: the competition, 23 dataset versions and the `popwenman/casmi26-scorer-train-v80`
kernel version, copied from the public 0.531 notebook that ran with exactly this set). Importing from GitHub should
attach them. What you still have to do:

1. **Import / open the notebook and look at the first code cell's output** (`[preflight] 25/25 sources found`).
   The strict pre-flight cell raises, in the commit run, if any input is missing. If it names a missing input,
   add that one input (Add Input → search the slug) and re-run. A 404 on import shows up here, not as a silent 0.519.
2. Use a **T4 GPU, internet off** (already in the pinned metadata).
3. Submit the four notebooks and report the public LB; decision rules below.

The pinned block was **not** tested against a real GitHub import (the queue outage forbids pushing kernels from an agent).
`phase7/kernels/submission_N/kernel-metadata.json` holds the same 25 inputs for `kaggle kernels push` as an alternative:
```bash
for N in 1 2 3 4; do d=/tmp/p7_$N; mkdir -p $d; cp submission/submission_$N.ipynb phase7/kernels/submission_$N/kernel-metadata.json $d; kaggle kernels push -p $d; done
```
(then Submit the finished version). Do not run all four at once if the queue outage is still on: at most 2 concurrent GPU sessions.

## Why 0.519 (the finding)

`submission.ipynb` (rebased on the public 0.531 in Phase 6) scored **0.519 twice** (Kaggle submissions 59533168 and
59547882), not 0.531, although the code is cell-for-cell identical to the public notebook. The Kaggle kernel
`khangtruong1108/submission` still had its **old 16-dataset input list**. Missing: `jnliang/casmi26-scorer-v7-crossphys`,
`-v7-xinst`, `-v9-fwdfrag`, `-v10-fwdfrag`, `-v11-isomercross`, `ahmedberatozer/casmi26-glacier`, `-iceberg`.
Those are the e160 six-model fusion members and exactly the four voters of the neural rank-1 swap (V10, V9, CrossPhys, V11),
so the pipeline silently fell back to ≈ the 0.520 lineage. The Phase 6 pre-flight only *reported* missing inputs and never failed.

## The four notebooks (public 0.531 code, cell for cell, plus only what is listed)

| File | Change vs the scored 0.531 | Purpose | Expected |
|---|---|---|---|
| `submission/submission_1.ipynb` (= `submission.ipynb`) | pinned inputs + strict pre-flight. Swap cell **verbatim**. | control, the fix | 0.531 |
| `submission/submission_2.ipynb` | swap arms `{'a': 15, 'b': 15}` | does arm b (ICE-covered lists, never the STRAT weak group) add? | 0.531 ± 0.004 |
| `submission/submission_3.ipynb` | `{'a': 30, 'b': 15}` | a-cap dose + b | ≈ submission_2 |
| `submission/submission_4.ipynb` | `{'a': 15, 'b': 30}` | b-cap dose-response vs submission_2 | ≈ submission_2 |

`C2_ARMS = {'a': 15}` is byte-identical to the scored cell (`src/test_phase6_swap.py`). Public arm-a cap tests by others
(30, 20, 8) showed no gain, so 3 vs 2 mostly measures arm b.

**Decision rule** (public LB ≈ 130 molecules, one rank-1 flip ≈ 0.0076; ±0.002 is noise): if `submission_1` < 0.528 the inputs
are still wrong, check the pre-flight line. Adopt a variant only if it beats `submission_1` by ≥ 0.004; ties → keep `submission_1`.
The private board uses other spectra, so a tied knob is not evidence.

## What was tried and not shipped: own vNext-A/B scorers

vNext (Phase 4 architecture, `src/vnext_model.py`) was **never on the leaderboard**: the Phase 4 notebook looked for
`khangtruong1108/casmi26-vnext-scorers`, which was never uploaded, and silently fell back to v1+v80 (this is the 0.502).
Retrained here from scratch on `train.parquet` only (RTX 3060, `src/train_vnext_scorer.py`, holdout split by molecule):

| Model | epochs | wall | diag MRR@25 (holdout) | np-holdout MRR@25 | GPU p50 / ≤5 % idle |
|---|---|---|---|---|---|
| vNext-A (6L, 384) | 40 (best 33) | 79 min | 0.7369 | 0.6839 | 98 % / 1.7 % |
| vNext-B (8L, 512, 2-view) | 30 | 120 min | 0.7746 | 0.7008 | 100 % / 0.8 % |

(Phase 4, longer runs: A 0.756, B 0.779.) The blend into the 0.531 primary neural ensemble
(`0.5 z(0.531 ensemble) + 0.25 z(A) + 0.25 z(B)`) is implemented (`src/build_phase7_notebooks.py: VNEXT_BLOCK`, `vnext_w`),
unit-tested (`src/test_phase7_vnext_blend.py`) and its scoring stage ran on the local pipeline state (80 molecules in 28 s; ≈ 10 min
on Kaggle for 400), but **it cannot ship**: the weights must be a Kaggle dataset input, the API does not expose a dataset's
version id for the pinned metadata block, and the user can only submit notebooks. The private dataset
`khangtruong1108/casmi26-vnext-scorers-p7` (156 MB, v1) exists; weights are not committed (`*.pt` is git-ignored).
Re-enable with `--vnext-dataset khangtruong1108/casmi26-vnext-scorers-p7` after setting `vnext_w` in `VARIANTS`.
Phase 4's early-stage screen suggested only ≈ +0.004 from vNext at the primary-ensemble stage, on a leaky panel.

## Local verification (this instance: RTX 3060 12 GB, 7.7-core cgroup quota, 107 GB input mirror)
See METHODOLOGY §14. Control pipeline run (submission_2 notebook, 80 visible molecules, rerun path): all cells OK, 62 min,
arm a15 fires 0 (library guard, as in Phase 6). Final-notebook run (submission_3 notebook, seed 11): all arms replayed, guard-open arm wrote 35 valid swaps, verify_submission PASSED.
