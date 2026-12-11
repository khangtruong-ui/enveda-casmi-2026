# Phase 9 (2026-12-11): sixteen bold hand-off notebooks on submission_6 (public LB 0.535)

## Manual steps (read first)

1. Open / import `submission/submission_N.ipynb` (N = 13 … 28), T4 GPU, internet off. The first code cell must print
   `[preflight] 25/25 sources found` (or `26/26` for the NEON notebooks, which need one more input).
2. **NEON notebooks (21-26, 28) need one more input: `cosmorin/casmi26-neon-3neural-scorers`.** It is pinned in the
   notebook metadata (`datasetVersion 23626163`, the version the public 0.532 notebooks use), so importing the `.ipynb`
   should attach it. If the pre-flight reports it missing, add it with *Add Input* before saving.
3. Submit. The commit run is a smoke run on the visible file: the unlock and DEDUP cells are dry runs there, and NEON17
   runs its own 4-molecule self-test with all eight of its models. They act only in the scoring rerun.
4. Report the public LB per notebook (decision rules below). Do not run more than 2 at once while the queue outage lasts.

Kernel metadata for `kaggle kernels push` is in `phase9/kernels/submission_N/kernel-metadata.json`:
```bash
for N in $(seq 13 28); do d=/tmp/p9_$N; mkdir -p $d; cp submission/submission_$N.ipynb phase9/kernels/submission_$N/kernel-metadata.json $d; kaggle kernels push -p $d; done
```

## What the LB said about Phase 7/8

The notebooks were submitted as versions of the kernel `khangtruong1108/submission`. Each version was matched to a
notebook by the hash of its code cells (`kaggle kernels pull khangtruong1108/submission/<v>`):

| Version | Notebook | Change vs 0.531 | Public LB |
|---|---|---|---|
| V6-V9 | submission_1-4 | swap caps | 0.531 each |
| V10 | submission_5 | UNLOCK W 1.5 | 0.531 |
| **V11** | **submission_6** | **UNLOCK W 3.0** | **0.535** |
| V12 | submission_7 | SWAP a+b uncapped | 0.527 |
| V13 | submission_8 | UNLOCK 1.5 + SWAP uncapped | 0.527 |
| V14 | submission_9 | STRAT off | pending at hand-off |
| V15 | submission_10 | all in | pending at hand-off |

One public molecule is worth about 1/130 ≈ 0.0077 at rank 1, and a rank 2 → 1 move is worth about 0.004. So
submission_6 gained about one molecule (or two half-moves), and the uncapped swap lost about the same amount.
The direction is clear: **giving the six-model same-formula fusion more say over rank 1 helps, and giving the unanimous
four-neural swap more say hurts.** Phase 9 pushes the first lever further (dose, scope, full order), removes the second,
and adds one new public signal.

## The levers

| Lever | Knob | What it does |
|---|---|---|
| UNLOCK dose | `P8_UNLOCK_W` | weight of the scorer block in the fused rank-1 decision. In a two-isomer group, a flip needs weighted scorer agreement > (1 + 1/W)/2: W 3 → 67 %, **W 6 → 58 %**, **W 1000 → 50 %** (the scorers decide, the rank prior only breaks ties). |
| UNLOCK FULL | `P9_UNLOCK_FULL` | writes the whole fused order of every same-formula group (ranks 2-25 at weight W, not only e160's W = 1), not only the rank-1 swap. Rank-1 decisions are identical to the swap mode (unit-tested), and a displaced leader stays at rank 2. |
| UNLOCK guard | `P8_UNLOCK_LIB_GUARD` | 0.825 → 0.95: lists with a moderate library match are unlocked too. |
| UNLOCK weak pass | `P9_UNLOCK_WEAK_POST` | a second unlock pass **after STRAT**, on the STRAT weak group only. STRAT itself is unchanged; s10 instead turned STRAT off. |
| UNLOCK XFORM | `P9_UNLOCK_XFORM` | one fusion group over the whole top 25 (cross-formula). ICE/GL cover only isomers. The four neural scorers cover all 25. |
| SWAP off | `C2_CAP = 0` | the 0.531 neural rank-1 swap (arm a, cap 15) never fires. |
| **NEON17** | new last cell; `NEON17_W_LOG`, `P9_NEON_KEEP1` | cosmorin's public **0.532** cell (0.531 → 0.532 on the very same base): eight self-trained models (fingerprint transformers, a spectrum ResNet, cross-attention and graph models) + the four cached e160 scorers, fused by hybrid z/RRF over ranks 2-25, library shield 0.80. Ported byte for byte (sha256 checked), then patched. `P9_NEON_KEEP1 = False` lets this 12-model, **cross-formula** signal also change rank 1 (it must beat `log(1+j)/w_log`), with the old leader hedged at rank 2. |
| DEDUP | Phase 8 cell | lists sharing a rank-1 InChIKey-14 keep it only where it is strongest. Built and tested in Phase 8 but not shipped there. |

## The sixteen notebooks

All are submission_6 plus the change listed.

| File | Change | Hypothesis |
|---|---|---|
| `submission_13` | UNLOCK W 6 | the dose ladder 1.5 (0) → 3 (+0.004) continues |
| `submission_14` | UNLOCK W 1000 | the six scorers alone should decide rank 1 inside an isomer group |
| `submission_15` | UNLOCK 3 FULL | the same authority also helps ranks 2-25 (truth at rank 2 is worth 0.5) |
| `submission_16` | UNLOCK 3, guard 0.95 | the fusion also beats weak library matches |
| `submission_17` | UNLOCK 3 + weak-group pass after STRAT | the fusion helps the weak group too (STRAT stays) |
| `submission_18` | UNLOCK 3 XFORM | the fusion should also choose across formulas |
| `submission_19` | UNLOCK 3, swap off | the remaining cap-15 neural swap now costs as much as the uncapped one did |
| `submission_20` | UNLOCK 6 FULL + guard 0.95 + weak pass | the far end of the unlock family |
| `submission_21` | + NEON17 as published | additive: 0.535 + the 0.532 signal's +0.001 |
| `submission_22` | + NEON17 w_log 0.62 | dose of the 12-model rank 2-25 signal |
| `submission_23` | + NEON17 rank 1 unlocked | the 12-model signal also decides rank 1 (strong margin only) |
| `submission_24` | + NEON17 rank 1 unlocked, w_log 0.62 | same at double weight: many rank-1 flips |
| `submission_25` | UNLOCK 6 + NEON17 | the two most likely gains together |
| `submission_26` | NEON17 + DEDUP | DEDUP on a biological-extract test, where isomer-rich lists can share a leader |
| `submission_27` | UNLOCK 1000 FULL, swap off | the six-model fusion alone orders every isomer group |
| `submission_28` | s20 + NEON17 rank 1 unlocked at 0.62 + DEDUP | everything bold at once (widest spread) |

**Reading the results.** The public split has about 130 molecules, and ±0.002 is noise. Compare each notebook with **0.535**:
- Dose ladders: 6 (W3) → 13 (W6) → 14 (W1000). 6 → 15 (FULL) → 27 (FULL + W1000 + no swap). 21 → 22 (NEON dose). 21 → 23 → 24 (NEON rank 1). A monotone trend is worth more than any single score.
- One-factor contrasts on W3: 16 (guard), 17 (weak), 18 (XFORM), 19 (swap off).
- Adopt a variant only if it beats 0.535 by ≥ 0.004 (one rank 2 → 1 move). If two adopted levers come from different families (UNLOCK / NEON), their combination is already shipped as 25 / 28, or is a one-line change in `VARIANTS`.

**Suggested order if slots are short.** 21, 13, 25, 23, 15, 14, 28, 19, then the rest.

## Local verification (2026-12-11, this instance: RTX 3060 12 GB, 24 vCPU, 31 GB RAM, inputs mirrored 105 GB in 23 min)

`phase9/scripts/run_variants_local.py` (the Phase 8 runner plus NEON17's library shield in open mode) ran `submission_6`
**once** on an 80-molecule visible subset (seed 23) on the scoring-rerun path, through the six-model e160 fusion
(50 min). Then it replayed every notebook's tail cells (weak helper → end) from that same state in three modes:
**shipped** (as written), **open** (library guards and NEON17's shield opened, a diagnostic) and **strict** (the commit path:
every new cell raises on error, and NEON17 runs its 4-molecule self-test).

| | Result |
|---|---|
| Pipeline cells | 41/41 OK (`phase9/local_runs/seed23_n80_run_log.jsonl`) |
| Variant passes | **51/51 OK**, 0 fail-closed markers, `verify_submission` PASS on all 51 outputs |
| NEON17 commit self-test | all eight models load and score (`all_eight_self_ok: true`, cross_attn_v3 / fragdiff_v2 / molgraph_2d_v2 …), ~15 s per tail on the 80 lists |
| Unit tests (`src/test_phase9_cells.py`) | the Phase 9 unlock cell with its knobs off is output-identical to the shipped submission_6 cell (W 1.5/3/6/1000, 2,880 synthetic lists). FULL keeps the swap mode's rank-1 decisions. XFORM, weak pass, NEON17 patch and hedge, and the notebook metadata are all checked. |

Lists that differ from `submission_6` (same mode), out of 80:

| Notebook | shipped | open: lists changed | open: rank 1 changed |
|---|---:|---:|---:|
| 13 unlock W6 | 0 | 2 | 2 |
| 14 unlock W1000 | 0 | 9 | 9 |
| 15 unlock 3 FULL | 0 | 27 | 0 |
| 16 unlock 3 guard 0.95 | 0 | 0 (open = all guards off) | 0 |
| 17 unlock 3 + weak pass | 0 | 20 | 20 |
| 18 unlock 3 XFORM | 0 | 4 | 4 |
| 19 swap off | 0 | 1 | 1 |
| 20 unlock all in | 0 | 80 | 30 |
| 21 NEON17 | 0 | 80 | 0 |
| 22 NEON17 w 0.62 | 0 | 80 | 0 |
| 23 NEON17 rank 1 | 0 | 80 | 2 |
| 24 NEON17 rank 1, w 0.62 | 0 | 80 | 9 |
| 25 unlock W6 + NEON17 | 0 | 80 | 2 |
| 26 NEON17 + DEDUP | 0 | 80 | 0 (0 shared leaders) |
| 27 unlock W1000 FULL, swap off | 0 | 27 | 9 |
| 28 all in | 0 | 80 | 34 |

What this shows:
- **Safe to submit.** Every new path runs on both the rerun path and the commit path without error. New cells cost < 2 s,
  NEON17 ~15 s on 80 lists on GPU (the upstream 0.532 notebook runs it on the 400 hidden lists within the Kaggle limit).
- **Shipped = 0 changes locally, as in Phase 8.** All 80 visible lists are library-matched (≥ 0.825), so every guard holds.
  The hidden biological-extract test has far fewer library matches, so the open column is the better guide to how much
  each lever moves there. With the guards open, s6 itself already flips 13 of the 27 unguarded non-weak lists. W6 adds 2, W1000 adds 9.
  The weak pass flips 20 of the 53 weak lists, several from deep ranks (17-25: candidates the pre-overlay list kept).
  NEON17 rank 1 flips 2 (w 0.31) or 9 (w 0.62).
- **Not shown: precision.** The visible truths are train structures that the pools exclude, and the scorers were trained on them. Only the LB can rank these.
- GPU: the third-party pipeline is CPU/RDKit-bound (`results/gpu_telemetry_summary.json` → `p9_local_seed23_n80`: ≤ 5 % in 89 % of samples, peak VRAM 10.5 GB). Phase 9 adds only seconds of GPU work, so nothing was tuned.

Reproduce:
```bash
python -m src.build_phase9_notebooks --base submission/submission_6.ipynb --meta phase8/kernels/submission_6/kernel-metadata.json \
    --neon phase9/upstream/neon17_cell_0532.py --out-dir submission --owner <kaggle user>
python -m src.test_phase9_cells <dir with GLACIER gl_fuse.py> submission/submission_6.ipynb phase9/upstream/neon17_cell_0532.py
python phase9/scripts/run_variants_local.py --base submission/submission_6.ipynb --variants submission/submission_{6,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28}.ipynb --n-mol 80 --seed 23 --out /workspace/p9run
python phase9/scripts/summarize_run.py /workspace/p9run --json /workspace/p9run/summary.json
```
Input mirroring: a 4-worker per-file fetcher (whole small datasets, per file above 2 GB, exponential backoff) reached
about 110 MB/s with no 429s. The only failure was the known whole-zip 404 of `casmi26-fold-safe-fpnet`, which fell back to per file.
Run `phase6/scripts/fix_input_layout.py --fix` afterwards: 250 files were nested one level too deep.
`phase9/upstream/neon17_cell_0532.py` is cosmorin's cell verbatim (sha256 `205b3a94…`, checked by the builder).
