# Enveda CASMI 2026 — Molecule ID From Mass Spectra

A modular multi-stage **dual-engine retrieve, forward-simulate, and multi-layer rerank** pipeline for Kaggle's [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (`MRR@25`), validated on leak-free identity-disjoint and 100%-unseen multi-library benchmarks (`2× NVIDIA Tesla T4`).

> ⚠️ **Validation audit (2026-12-07, [`results/VAL_AUDIT.md`](./results/VAL_AUDIT.md)):** the `ext_unseen_300` panel (N=271) behind the PR #3–#5 gains is **not** leak-free. 33% of its molecules have an identical spectrum in the unfiltered GNPS ExtLib, and 0% are timsTOF. Its `val_all` shows no evidence of tracking the Public LB (post-ExtLib Spearman −0.67, p ≈ 0.10): `P5_CombF` scored +0.0145 locally but **0.520 LB** against the 0.524 base. Treat the local numbers below as library-lookup-inflated.

> 🔧 **Phase 7 (2026-12-09):** the repo's 0.531 rebase scored **0.519** because its Kaggle kernel was missing 7 of 23 inputs (e160 scorers + ICEBERG/GLACIER); the pipeline degrades silently. Four hand-off notebooks [`submission/submission_1..4.ipynb`](./phase7/README.md) now pin all inputs inside the ipynb and fail fast on a missing one (`submission_1` = verbatim 0.531, expected 0.531; 2-4 test swap arm b). No LB score yet. See [METHODOLOGY §14](./METHODOLOGY.md).
>
> 🎯 **Phase 8 (2026-12-10):** eight bolder notebooks [`submission/submission_5..12.ipynb`](./phase8/README.md). Swap-knob tweaks of the 0.531 all tie publicly, so these change *who decides rank 1* on many lists: six-model fusion rank-1 unlock, the neural swap uncapped, STRAT off, and combinations. All are verified locally on the rerun path; no LB score yet. See [METHODOLOGY §15](./METHODOLOGY.md).

> ✅ **Phase 6 (2026-12-08, current [`submission.ipynb`](./submission.ipynb)):** rebased on the public **0.531** pipeline (`sanpier/casmi26-lb-0-531-neural-rank-1-swap`, +0.011 LB over our 0.520). The swap cell is parametrised (`C2_ARMS`) and byte-equivalent to the scored cell (`src/test_phase6_swap.py`). Three swap arms were tested on the **public LB** only, not on a local panel; see [METHODOLOGY §13](./METHODOLOGY.md) and [`results/phase6_trials.json`](./results/phase6_trials.json). All Phase 6 artifacts (0.531 base, pushed variants, reviewed public notebooks, scripts, and the **≥ 200 GB disk** budget for a local end-to-end run) are in [`phase6/`](./phase6/README.md).

👉 **Full technical write-up, equations, failures/pivots, error analysis, and GPU telemetry:** [METHODOLOGY.md](./METHODOLOGY.md)

## Pipeline Architecture (Phase 3 Production — [`submission.ipynb`](./submission.ipynb))

1. **Identity-Disjoint Validation & Phase 3 Multi-Regime Suite (`src/prepare_data.py`, `src/eval_v2_suite.py`):** Stratifies `275,810` molecules (`2,539,608` spectra) into 5 identity-disjoint folds and benchmarks on **`746` leak-free queries (`5,033` spectra)** (`np_hold`, `nplib_hold`, `timstof_np_250`, and `276`-molecule 100%-unseen `ext_unseen_large`).
2. **Engine 1 + PR #1 Fixes (`src/run_phase3_engine1_fixes.py`, `src/pubchem_channel.py`):** `A+B+D` FP Trio -> `V1FE + ranker_v4b` -> `106M` PubChem `FingerprintIndex` (`lock_pool_pop_on_lib=True`, `rel_th=150`, `w_lsyn=0.5`, 6 interleave slots, continuous margin preservation).
3. **Engine 2 on `B4+` Pool (`src/engine2.py`):** Dual-GPU FPNet + `8 pv` & `12 ours` `HistGradientBoostingClassifier` rankers across `1.14M` `COCONUT + ChEBI/LMSD + PubChemLite CC0 + Train` structures (lifting `ext_unseen_large` pool recall from `25.0%` -> `65.9%`, `80.8%` with PubChem).
4. **Adaptive-$\alpha$ RRF + Dual-GPU `GLACIER`/`ICEBERG` + Uncovered MetFrag (`src/fusion.py`, `src/run_phase3_engine2_fusion.py`):** Dynamically weights Engine 1 at $\alpha=0.85$ when generative (`|gen`) or uncertain Engine-2 queries appear (else $\alpha=0.60$), reranks Top-40 with sharded dual-GPU `GLACIER + ICEBERG` (`gl_ice_avg`), and breaks ties with MetFrag-lite on simulator-uncovered (`[M-H]-`-only) spectra.
5. **Clean `ExtLib` + 4× Cross-Modal Neural Scorers + `D-L1` + `FR 3-25` + Chemical Hygiene (`src/post_layers.py`, `src/neural_scorers.py`, `src/chemical_priors.py`):** NIST-free GNPS + MassBank overlay (`0.85/0.75/ov0.95`, self-held-out during `massbank_unseen` evaluation), GPU `bits_lut` 4-model neural ensemble (`v8`, `own`, `x1full`, `timstof`), `D-L1` spectral network propagation, `FR 3-25` GPU fragment re-ranker (`W=2.0`), `Formula Guard`, `E180X 1.1`, `UNIQ 1.1`, and dual-IK14 canonical deduplication.

## Headline Validation Results

### Phase 3: Dual-Engine SOTA + Multi-Layer Reranking (`exp/phase3-sota-051-pipeline`, [`submission.ipynb`](./submission.ipynb))

| Pipeline Stage / Variant | `np_hold_c2` | `np_hold_c3` | `nplib_hold_c2` | `ext_unseen_large` (`N=276`) | `ext_c4` | `LB_PROXY` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3-1a` PR #1 Exact Repro (`0.337` LB baseline) | 0.9336 | 0.5265 | 0.7713 | `0.4091` (`R@1=28.6%, R@25=64.5%`) | 0.0000 | `0.7220` |
| `P3-2e` Adaptive-$\alpha$ Dual-Engine (`GLACIER+ICEBERG`) | 0.8930 | 0.6618 | 0.8262 | `0.4984` (`R@1=42.4%, R@25=67.8%`) | 0.0000 | `0.7598` |
| **Track A Final (No `ExtLib`, Pure Algorithmic Core)** | **0.9035** | **0.6962** | **0.8837** | **`0.5258` (`R@1=43.1%, R@25=69.2%`)** | 0.0000 | **`0.7773`** |
| **Track B Final (Full Production + Clean `ExtLib`)** | **0.9165** | **0.7453** | **0.8765** | **`0.6816` (`R@1=59.1%, R@25=83.3%`)** | **0.5000** | **`0.8297`** |

*E2E offline execution of rebuilt 8-cell [`submission.ipynb`](./submission.ipynb) on a **30-molecule (`166`-spectra) unseen smoke test** (`results/submission_smoke_test.json`) finished cleanly in `1,158.4s` (`7.44 GB` peak VRAM), passed `src/verify_submission.py` (`30/30` rows, `750` unique valid SMILES, `25.00/mol`), and scored **`0.7548` MRR@25 (`R@1=70.0%`, `R@5=83.3%`, `R@25=86.7%`)** (`ext_unseen_np=0.5144`, `fraghub_unseen=0.7500`, `massbank_unseen=1.0000`).*

### Phase 2: Pretrained Multi-Stage SOTA Baseline (`exp/pretrained-sota-baseline`, [`submission.ipynb`](./submission.ipynb))
Leveraging public CASMI26 pretrained checkpoints, 106M PubChem popularity priors, and dual-GPU forward fragmentation simulators (`GLACIER` + `ICEBERG`), evaluated strictly on leak-free identity-disjoint and 100%-unseen test splits:

| Benchmark Split | `v4b` Baseline | `+ Pool Pop (0.15)` | `+ PubChem 106M & Relaxed Merge` | **+ Sharded `GLACIER` + `ICEBERG`** |
| :--- | :---: | :---: | :---: | :---: |
| **`ext_unseen_np` (`N=69`, 100% unseen)** | `0.1422` | `0.1615` | `0.2771` | **`0.3910` MRR@25 (`2.75×`, R@1 29.0% / R@5 53.6%)** |
| **`c3_np` (`np_hold`, DB-dropped unseen)** | `0.2010` | — | `0.6020` | **`0.7307` MRR@25 (`+0.5297`, `GLACIER`)** |
| **`c2_np` (`np_hold`, pool-present)** | `0.9368` | `0.9572` | `0.9569` | **`0.9440–0.9523` MRR@25** |
| **`e180_unseen` (local capped vs full-window probe)** | `0.0022` | `0.0022` | `0.0092` | `0.0261` local / **`0.1464` full-window (`N=30`)** |

*E2E offline verification of [`submission.ipynb`](./submission.ipynb) on a 50-molecule unseen smoke test passed `src/verify_submission.py` (`50/50` rows, `25.00` valid unique SMILES/mol, `296.1s` runtime) and scored **`0.2869` MRR@25** (`r1=24.0%, r5=36.0%, r25=44.0%`) on `ext_unseen_np_25` despite local CPU PubChem scan caps.*

### Phase 1: From-Scratch Prototype v1 (Fold 0 Identity-Disjoint Panel, `N = 5,000`)

| Method | `val_all` MRR@25 | `val_np_lib` MRR@25 | `val_in_pool` MRR@25 (`N=908`) | `val_in_pool` R@1 / R@5 / R@25 |
| :--- | :---: | :---: | :---: | :---: |
| Method 0: Exact-Mass + NP Prior | 0.0103 | 0.0200 | 0.0568 | 2.5% / 7.7% / 25.2% |
| Method 1: GPU Spectral Analog FP | 0.0299 | 0.0467 | 0.1648 | 9.9% / 24.1% / 41.7% |
| Model 2A: `SpecBinResNet` (Bayesian LLR) | 0.0313 | 0.0527 | 0.1722 | 9.4% / 24.9% / 54.5% |
| Model 2B: `PeakSetTransformer` (Dual-Encoder) | 0.0520 | 0.0793 | 0.2862 | 17.0% / 41.5% / 73.5% |
| Stage-1 Ensemble + `MultiSpecSetNet` | 0.0641 | 0.1029 | 0.3530 | 22.7% / 49.5% / 79.7% |
| **Stage-2 Final Ensemble (`LGBM + CatBoost + NN`)** | **0.0849** | **0.1373** | **0.4676** | **33.9% / 62.6% / 86.6%** |

*Note: `val_all` is capped by the `0.1816` (`val_np_lib` `0.2997`) candidate-pool recall ceiling caused by `max_pc_val=300` subsampling inside median-12,802 PubChem isomer buckets; see [METHODOLOGY.md](./METHODOLOGY.md) for full details and the Phase-2 roadmap.*

## Repository Layout

```text
├── README.md
├── METHODOLOGY.md
├── submission.ipynb               # Self-contained offline Kaggle SOTA inference notebook (8 cells)
├── results/
│   ├── phase3_trials.json         # Complete 121-entry Phase 3–6 ablation & dual-track ledger
│   ├── submission_smoke_test.json # 30-molecule unseen E2E smoke test & stage runtime verification
│   ├── gpu_telemetry_summary.json # Continuous nvidia-smi telemetry across Phases 1–7
│   ├── pretrained_trials.json     # Phase 2 baseline trials
│   ├── metrics.json               # Prototype v1 identity-disjoint validation metrics
│   ├── eda_summary.json / candidate_recall.json / error_analysis.json
│   └── train_history_{resnet,transformer}_fold0.json / reranker_feature_importance.csv
└── src/
    ├── fetch_v2_assets.py         # Offline asset locator & verifier across 17+ Kaggle datasets
    ├── eval_v2_suite.py           # 746-query / 5,033-spectra zero-overlap multi-regime validator
    ├── run_phase3_engine1_fixes.py# PR #1 reproduction, bug fixes (#1/#2/pop-lock) & E1 simulators
    ├── engine2.py                 # B4+ 1.14M pool, dual-GPU FPNet & 20 LightGBM rankers (pv+ours)
    ├── fusion.py                  # Adaptive-alpha RRF fusion & simulator score/MetFrag integration
    ├── run_phase3_engine2_fusion.py# Phase 3B dual-engine fusion & delta simulator sweep
    ├── post_layers.py             # Clean ExtLib, D-L1 spectral network & FR 3-25 fragment re-ranker
    ├── chemical_priors.py         # 298-dim RDKit/SMARTS featurizer, Formula Guard, E180X 1.1 & UNIQ 1.1
    ├── neural_scorers.py          # GPU bits_lut 4-model neural scorers (v8/own/x1full/timstof) & VT0 pilot
    ├── run_phase4_5_6_layers.py   # Orchestrator for Phases 3b, 4, 5, 6 & Dual-Track A/B cumulative stack
    ├── build_submission_notebook.py# Reproducible generator for offline Kaggle submission.ipynb
    ├── verify_submission.py       # Strict RDKit, IK14 uniqueness & alignment checks
    ├── gpu_monitor.py             # nvidia-smi telemetry logger & summarizer
    └── ...                        # Phase 1 & Phase 2 modules (chemistry, candidates, models, pretrained_pipeline)
```

## Quick Reproduction

```bash
python3 -m src.metrics
python3 -m src.chemistry
python3 -m src.eda
python3 -m src.prepare_data
python3 -m src.candidates --max-pc-val 300 --max-pc-test 1500
python3 -m src.baselines
# Parallel Dual-GPU Training:
CUDA_VISIBLE_DEVICES=0 python3 -m src.train_neural --arch resnet --fold 0 --epochs 8 --steps-per-epoch 1200 &
CUDA_VISIBLE_DEVICES=1 python3 -m src.train_neural --arch transformer --fold 0 --epochs 8 --steps-per-epoch 1500 &
wait
python3 -m src.infer_neural
python3 -m src.multi_spec_net --backbone transformer --epochs 4 --gpu 0
python3 -m src.reranker
python3 -m src.predict && python3 -m src.verify_submission
```

---

## Phase 4: `vNext-A + vNext-B` Physics-Aware Multi-View Neural Ensemble (`0.512` -> Phase 4)

Building on the `0.512` Parent-Spectrum Evidence layered pipeline, Phase 4 introduced two diverse from-scratch physics-aware spectrum-structure neural scorers (`src/vnext_model.py`, `src/train_vnext_scorer.py`) trained on `2,430,332` spectra (`273,833` molecules) with zero-stall 100% on-GPU batching (`gpu_1` `p50=94–95%`, `<=5%` idle `< 1.5%`):
- **`vNext-A` (`width=384, layers=6, embedding=384, np_sample_weight=2.0`):** `diag_mrr25 = 0.75596`, `np_holdout_mrr25 = 0.69957`.
- **`vNext-B` (`width=384, layers=8, embedding=512, mol_hidden=1536, n_views=2, T=0.07, soft_tani=0.50`):** `diag_mrr25 = 0.77914`, `np_holdout_mrr25 = 0.71582`.
- **`0.50*vNext-A + 0.50*vNext-B` Holdout Ensemble:** `diag_mrr25 = 0.78312` (`top1 = 67.0%`), `np_holdout_mrr25 = 0.72236`.

On our strict zero-overlap external benchmark (`ext_unseen_300`, `N = 271` molecules across `massbank_unseen=106`, `fraghub_unseen=100`, `ext_unseen_np=65`, with MassBank validation molecules withheld from ExtLib):
- **`0.512` Reproduced Baseline (`P4-0_full_0512`):** `MRR@25 = 0.6495` (`mb=0.7747`, `fh=0.6226`, `np=0.4867`, `non_extlib=0.6141`).
- **Phase 4 Winning Stack (`P4-2_best_pre_vt`: `0.50*z(vNext-A) + 0.50*z(vNext-B)`, `ENABLE_NPX=False`, `VT_ENABLE=False`):** **`MRR@25 = 0.6843`** (`+0.0348`, `95% CI [+0.0194, +0.0523]`, `p <= 0 = 0.0000`), lifting all three cohorts (`mb=0.8093`, `fh=0.6586`, `np=0.5199`) and non-ExtLib molecules (`0.6379`, `+0.0237`).

Full trial logs and GPU telemetry are recorded in [`results/phase4_trials.json`](./results/phase4_trials.json), [`results/p4_8_final_audit.json`](./results/p4_8_final_audit.json), and [`results/gpu_telemetry_summary.json`](./results/gpu_telemetry_summary.json), and deployed in [`submission.ipynb`](./submission.ipynb).

---

## Phase 5: Forensic Public-Notebook Audit & Stratum-Aware Late Reranking (`P5_CombF`, [`submission.ipynb`](./submission.ipynb))

Forensically decompressed, audited (`sha_mismatches=0`), and empirically benchmarked **`xuchentao/casmi26-0524-strat-nobg`** (`0.524` LB), **`banany338/casmi26-v66ag-explained-public-inputs-only`** (`0.522` LB), and the prior repo **`submission.ipynb`** (`0.502` LB) on our strict zero-overlap NP-aware benchmark (`N = 271` molecules, `1,219` MS/MS spectra, `106` true Natural Products, `massbank_no_val` held-out library):

| Pipeline / Reference Notebook | `val_all` MRR@25 | `val_true_np` (`106`) | `ext_unseen_np` (`65`) | `weak` / `nonweak` | Paired Δ vs `0.524` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `repo_0502` effective (`ENABLE_NPX=False, VT_ENABLE=False`) | `0.6777` *(synthetic skew)* | `0.6583` | `0.5082` | `0.6703 / 0.6825` | Disqualified (silent `vnext` fallback + lost LB biological recall) |
| `banany338_0522` (`0.522` LB) | `0.6436` | `0.6338` | `0.4702` | `0.6631 / 0.6308` | `-0.0009` (`p = 0.594`) |
| `xuchentao_0524` (`0.524` LB, chosen base) | `0.6445` | `0.6356` | `0.4728` | `0.6631 / 0.6323` | Reference |
| **`Phase 5 P5_CombF` ([`submission.ipynb`](./submission.ipynb))** | **`0.6589`** | **`0.6500`** | **`0.4942`** | **`0.6727 / 0.6500`** | **`+0.0145` (`95% CI [+0.0044, +0.0264]`, `p = 0.0035`)** |

### Key Upgrades in [`submission.ipynb`](./submission.ipynb)
- **Clean, De-Obfuscated Offline Packaging (`1,030,084` B < 1 MB):** Replaced all 21 `_v66ag_lz` cells with readable AST-verified Python (`0` obfuscated cells), added preflight `REQUIRED_SOURCES` / `verify_kaggle_inputs()` dataset checks & offline RDKit installer, and kept compact size via `FROZEN_LZ_B85` + `MODULES_LZ_B85` + `analog_ranker3` tree compression (`SHA-256` verified).
- **Stratum-Aware Late Reranking (`P5_CombF`):** Eliminated `STRAT`'s destructive rollback on `weak` molecules (`keep1=True` in `ICE+GL` reranks Ranks 2–25 while locking Rank 1, `+0.0096`), replaced `formula_consensus` Overlay on `nonweak` with strict Rank-1-preserving `source_agreement` + `AN2` Rank-2 analog insertion, and added numba-accelerated `frag_rescore` (`lam=0.25`) fallback strictly on GL-uncovered (`< 2` candidates) molecules.
- **GPU Engineering:** Fork-safe `vt_fpnet_sub.py` CUDA subprocess + post-fork CUDA `VT0` neural reranking, dual-GPU (`cuda:0` ICE / `cuda:1` GL) + 1-GPU sequential fallback with explicit `torch.cuda.empty_cache()`, and `_analog_logits` zero-std guard.
- **Verification:** Passed `validate_notebook_offline.py` (`passed=True`), `N=271` late-stage notebook parity (`0.6589`, exact `+0.0000` delta vs `P5_CombF`), and full offline `smoke24` E2E (`verify_submission PASSED: 24 molecules, 600 valid unique SMILES`, `val_all=0.6146`, `1,365.3s`).

### Reusable Workspace Agent Skills (`.agents/skills/`)
- [`kaggle-notebook-audit`](./.agents/skills/kaggle-notebook-audit/SKILL.md) — Lossless lzma/base85 inspection, SHA-256 verification, and Kaggle leakage/architecture auditing (`scripts/audit_kaggle_notebook.py`).
- [`casmi-zero-leak-eval`](./.agents/skills/casmi-zero-leak-eval/SKILL.md) — Identity-disjoint & MassBank-held-out 2,000-resample paired bootstrap evaluator (`scripts/compare_submissions_bootstrap.py`).
- [`gpu-telemetry-guard`](./.agents/skills/gpu-telemetry-guard/SKILL.md) — `nvidia-smi` active-window saturation & peak VRAM audit (`scripts/check_gpu_health.py`).
- [`kaggle-offline-packaging`](./.agents/skills/kaggle-offline-packaging/SKILL.md) — Checks `< 1 MB` source limit, zero obfuscated cells, AST syntax, preflight verification, and zero local paths (`scripts/validate_notebook_offline.py`).
- [`kaggle-queue-outage`](./.agents/skills/kaggle-queue-outage/SKILL.md) — **Read before any Kaggle push/submit.** Kaggle commits can queue for up to ~12 h (Dec 2026). Agents do not push or submit; the user runs the committed notebooks.
- [`kaggle-local-mirror-run`](./.agents/skills/kaggle-local-mirror-run/SKILL.md) — Mirror the inputs to `/kaggle/input` and run the notebook on the scoring-rerun path locally. Arms are A/B-tested from one pipeline run (`phase6/scripts/run_local.py`).

