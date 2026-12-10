# Phase 8 (2026-12-10): eight bolder hand-off notebooks

## Manual steps (read first)

Same as Phase 7: **no notebook needs an extra dataset.** All 25 inputs are pinned inside each `.ipynb`
(`metadata.kaggle.dataSources`), and the first code cell raises if one is missing.

1. Open / import `submission/submission_N.ipynb`, T4 GPU, internet off. The first code cell must print `[preflight] 25/25 sources found`.
2. Submit. The commit run is a smoke run on the visible file. The Phase 8 cells run as **dry runs** there (they print
   `[p8-unlock] commit dry run` / `[p8-dedup] commit dry run`). They act only in the scoring rerun.
3. Report the public LB per notebook. Decision rules are below.

Do not run more than 2 at once while the queue outage lasts. Kernel metadata for `kaggle kernels push` is in
`phase8/kernels/submission_N/kernel-metadata.json`:
```bash
for N in 5 6 7 8 9 10 11 12; do d=/tmp/p8_$N; mkdir -p $d; cp submission/submission_$N.ipynb phase8/kernels/submission_$N/kernel-metadata.json $d; kaggle kernels push -p $d; done
```

## Why bolder

The Phase 7 notebooks (`submission_1..4`) only move the neural rank-1 swap's caps. banany338's public ledger tested
seven such knobs on the same 0.531 code: cap 20, cap 40 + 3-of-4, arm b, arm c, library guard 0.70 and 0.95, and 3-of-4 scorers.
**Every one scored exactly 0.531.** Each touches 1-2 of the ~130 public molecules, and one rank-1 flip is about 0.0076. So
`submission_2..4` will very likely tie `submission_1`.

alexchilton's 231-submission ledger says the board moved through **new signals and changes in who decides rank 1**, not
through threshold tuning. Phase 8 therefore changes **who decides rank 1** on many lists at once. All changes come
after the six-model e160 fusion, so:

* no stage is re-run and no input is added;
* Kaggle runtime grows by seconds, and both new cells skip themselves after 8.80 / 8.85 session hours;
* any error in the scoring rerun keeps the 0.531 list (fail closed). The commit run raises instead, so a code error shows up before you submit.

## The levers

| Lever | Where | What it does |
|---|---|---|
| **UNLOCK** (new cell, `P8_UNLOCK_W`) | after e160, before STRAT | e160 fuses same-formula isomers with ICEBERG, GLACIER, V10, V9, V7-CrossPhys and V11, but **locks rank 1** (KEEP1). UNLOCK re-runs that fusion over the whole top 25 with the scorer block scaled by W. It uses GLACIER's own `gl_fuse.rerank_multi`, e160's member scores and its per-branch weights, and re-simulates nothing. If an isomer with another InChIKey-14 comes out first, it becomes rank 1 and the old leader moves to rank 2. In a two-isomer group the rank prior's z is ±1, so W = 1 can never flip it (unit-tested). W = 1.5 needs > 83 % weighted scorer agreement and W = 3 needs > 67 %. Lists with a library match ≥ 0.825 are skipped, and so is the STRAT weak group unless stated. |
| **SWAP** (`C2_ARMS`, Phase 6 patch) | last pipeline cell | The 0.531 neural rank-1 swap with arms a (ICE-blind) and b (ICE-covered, never on the weak group) **uncapped**. Every list where all four neural scorers agree (and, for b, the e160 fused margin is > 0) swaps. |
| **STRAT off** | STRAT cell | The weak group (no library match, positive mode, external library left rank 1 alone) keeps its final list instead of the pre-overlay snapshot. |
| **WEAK all modes** (`P8_WEAK_ALL_MODES`) | weak-group helper | The weak group is no longer positive-mode only. Library-free negative/mixed-mode lists whose rank 1 the external library left alone also get their pre-overlay list from STRAT. ishankarnick's "answer is at rank 1 or absent" probes covered positive mode only. |

## The eight notebooks

| File | Change vs `submission_1` (0.531) | Hypothesis | Direction |
|---|---|---|---|
| `submission_5` | UNLOCK W = 1.5 | the six-model fusion is right about rank 1 when almost all scorers agree | small ±, sign unknown |
| `submission_6` | UNLOCK W = 3.0 | dose: a two-thirds weighted majority is enough | larger ± |
| `submission_7` | SWAP a + b uncapped | the swap's +0.004 at cap 15 keeps going when it acts everywhere it agrees | ± |
| `submission_8` | `submission_5` + `submission_7` | additivity of fused and unanimous neural authority | ± |
| `submission_9` | STRAT off | with the six-model fusion (0.526), late re-rankers may now help the weak group too. STRAT added +0.002–0.003 before the six-model fusion existed | likely ≤ 0 |
| `submission_10` | STRAT off + UNLOCK 3.0 on all lists + SWAP a + b uncapped, b also on weak | the far end: in-silico scorers decide rank 1 wherever no library match exists | widest spread |
| `submission_11` | UNLOCK 3.0 + SWAP a + b uncapped | strongest rank-1 authority with STRAT and the weak group untouched (= `submission_10` minus STRAT off) | wide ± |
| `submission_12` | WEAK all modes | do the late re-rankers also hurt library-free negative-mode lists? | small ± |

**Reading the results** (public ≈ 130 molecules; one rank-1 flip ≈ 0.0076; ±0.002 is noise):
- Compare each with `submission_1` (expected 0.531). A variant **must beat it by ≥ 0.008** (one molecule) to be adopted.
  A tie means the lever does not matter on the public third. It does not mean the lever is safe on the private board.
- 5 → 6 (unlock dose) and 7 → 8 → 11 → 10 (swap, then + unlock 1.5, + unlock 3.0, + STRAT off) are dose ladders. A monotone trend across a ladder is more convincing than any single score.
- 10 vs 11 isolates STRAT off and the weak group under maximal rank-1 authority; 9 isolates it on the 0.531 code.
- If 9 (STRAT off) wins, retire STRAT.

**Suggested order if slots are short** (widest expected spread first): `submission_10`, `submission_11`, `submission_6`,
`submission_7`, `submission_8`, `submission_5`, `submission_9`, `submission_12`. In the local diagnostic, STRAT changes rank 1
on only 3 of 60 weak lists, so 9 and 12 mostly move ranks 2-25 and are the most likely to tie.

**Tested, not shipped:**
- **DEDUP** (`DEDUP_CELL` in the builder; unit-tested). It is a new final cell: lists that share a rank-1 InChIKey-14 keep it only where it is strongest. 0 of 80 visible lists share a leader, so it would almost surely tie.
- **SWAP uncapped without the library guard** (first draft of `submission_11`). It flipped rank 1 on 43 of 80 *library-matched* visible lists, as shipped. That is a likely large loss with no upside, so it was replaced.

## Local verification (2026-12-10, this instance: RTX 3060 12 GB, 16 vCPU, 62 GB RAM, inputs mirrored 104 GB)

`phase8/scripts/run_variants_local.py` runs `submission_1` once on an 80-molecule visible subset. The changed signature puts
it on the scoring-rerun path (`IS_RERUN`), the path Kaggle scores. It runs through the six-model e160 fusion, then replays every
notebook's tail cells (weak helper → end) from that same state in three passes:
- **shipped**: as written;
- **open**: library guards opened, as a diagnostic;
- **strict**: commit path, where every Phase 8 cell and the swap raise on a code error.

`phase8/scripts/replay_tail.py` then reruns the tails in-process with a **weak-group diagnostic**. It forces every
weak-group condition open, because no visible list is ever weak (they are all library-matched), so this is the only way to run the STRAT paths.

| Run | Molecules | Wall | Pipeline cells | Variant passes | Fail-closed markers | `verify_submission` |
|---|---:|---:|---|---|---|---|
| seed 21 | 80 | 51 min | 37/37 OK | 27/27 OK (first draft of 11/12) | 0 | all PASS |
| seed 22 (10 overlap) | 80 | 44 min | 37/37 OK | 27/27 OK (final 5-12) | 0 | all PASS |
| seed 22 tail replay, weak diagnostic | 80 | < 1 min | – | 18/18 OK | 0 | – |

Lists whose rank 1 differs from `submission_1`, out of 80 (seed 21 / seed 22):

| Notebook | shipped | guards open | weak diagnostic (seed 22) |
|---|---|---|---|
| 5 unlock 1.5 | 0 / 0 | 24 / 19 | 4 |
| 6 unlock 3.0 | 0 / 0 | 36 / 35 | 7 |
| 7 swap a+b all | 0 / 0 | 41 / 47 | 9 |
| 8 = 5 + 7 | 0 / 0 | 42 / 48 | 9 |
| 9 STRAT off | 0 / 0 | 0 / 0 | 3 (60 lists change, mostly ranks 2-25) |
| 10 all in | 0 / 0 | 43 / 50 | 51 |
| 11 = 6 + 7 | – / 0 | – / 50 | 10 |
| 12 weak all modes | – / 0 | – / 0 | 0 (20 lists change in ranks 2-25) |

What this shows:
- **Safe to submit.** Every new path runs on the rerun path. The commit path raises nothing. Each written list is a pure
  rank-1 ↔ challenger swap (asserted in-cell), every output passes `verify_submission`, and the new cells take ≤ 0.5 s.
- **Shipped = 0 changes locally.** All 80 visible lists are library-matched (`library_max` ≥ 0.825, `lib_guarded: 80`).
  The hidden biological-extract test has far fewer library matches, so the guard-open column is the better guide to how much
  each lever moves on the hidden test. The unlock flips 25-48 % of open lists and the uncapped swap 51-59 %.
- **Not shown: precision.** The visible truths are train structures that the pools exclude, and the scorers trained on them.
  As in Phase 6/7, only the LB can rank these variants.
- GPU: the third-party pipeline is CPU/RDKit-bound. Utilisation is ≤ 5 % in 87-89 % of samples, active-window p50 is 48-61 %, and peak VRAM is 11.5 GB.
  Phase 8 adds no GPU work, so nothing was tuned (`results/gpu_telemetry_summary.json`: `p8_local_seed21_n80`, `p8_local_seed22_n80`).

Reproduce:
```bash
python -m src.build_phase8_notebooks --base submission/submission_1.ipynb --meta phase6/base_0531/kernel-metadata.json --out-dir submission --owner <kaggle user>
python -m src.test_phase8_cells <dir with GLACIER gl_fuse.py> submission/submission_1.ipynb
python phase8/scripts/run_variants_local.py --base submission/submission_1.ipynb --variants submission/submission_{1,5,6,7,8,9,10,11,12}.ipynb --n-mol 80 --seed 22 --out /workspace/p8run
python phase8/scripts/summarize_run.py /workspace/p8run --json /workspace/p8run/summary.json
python phase8/scripts/replay_tail.py submission/submission_{1,5,6,7,8,9,10,11,12}.ipynb --snap /workspace/p8run/submission_post_e160.csv --subset /workspace/p8run/subset_ids.json --out /workspace/p8replay --modes shipped weakdiag
```
Input mirroring: `phase6/scripts/fetch_kaggle_inputs.sh` is single-stream (about 14 MB/s here). Parallel per-file fetching at 12-way reached about
90 MB/s but triggered Kaggle 429s, then 404s on every file, for about 10 minutes. 3-way with a 1.5 s pace and backoff finished the rest
with 0 failures.
