# Enveda CASMI 2026 — Molecule ID From Mass Spectra (Prototype v1)

A modular, end-to-end two-stage **retrieve-and-rerank** prototype for Kaggle's [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) (`MRR@25`), trained strictly from scratch on `train.parquet` using 2× NVIDIA Tesla T4 GPUs.

👉 **Full technical write-up, equations, failures/pivots, error analysis, and GPU telemetry:** [METHODOLOGY.md](./METHODOLOGY.md)

## Pipeline Architecture

1. **Identity-Disjoint Validation & Caching (`src/prepare_data.py`):** Stratifies `275,810` unique `inchikey14` molecules (`2,539,608` spectra) into 5 identity-disjoint folds and caches top-96 peaks + `3,239`-bit composite fingerprints (Morgan r=2 + Morgan r=3 + MACCS) + `24` RDKit descriptors + `12` neutral-loss SMARTS flags.
2. **Tiered Exact-Mass Candidate Retrieval (`src/candidates.py`):** Queries Train Reference, COCONUT 2.0 (`436k`), Natural Products Knowledge Table (`154k`), and memmapped PubChem 106M (`105.88M`) via exact adduct mass physics (`29` adducts in `src/chemistry.py`).
3. **Stage-1 Neural Models & Cross-Spectrum Fusion (`src/models.py`, `src/train_neural.py`, `src/multi_spec_net.py`):**
   - `SpecBinResNet` (16.09M params, 0.25 Da GPU-scattered fragment + neutral-loss ResNet-1D with SE).
   - `PeakSetTransformer` (22.60M params, continuous milli-Dalton Fourier mass-defect Set Transformer).
   - `MultiSpecSetNet` (2-layer cross-spectrum Transformer fusing multiple spectra/adducts/CEs per molecule).
   - Multi-task loss (`src/losses.py`): `BCE + Soft-Tanimoto + molecule-masked InfoNCE + Descriptor Huber`.
4. **Stage-2 GBDT Reranker (`src/reranker.py`):** 5-fold `GroupKFold(inchikey14)` ensemble of **LightGBM `LambdaRank`** + **CatBoost `YetiRank`** over **88 features** (sub-FPs, OOF CSI:FingerID Bayesian LLR, Dual-Encoder cosines, listwise z-scores/gaps, descriptor residuals, neutral-loss SMARTS consistency, GPU spectral analog networking, and NP priors).

## Headline Validation Results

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
├── results/
│   ├── eda_summary.json
│   ├── candidate_recall.json
│   ├── metrics.json
│   ├── train_history_{resnet,transformer}_fold0.json
│   ├── reranker_feature_importance.csv
│   ├── error_analysis.json
│   ├── gpu_telemetry_summary.json
│   └── test_submission_stats.json
└── src/
    ├── chemistry.py           # Adduct mass physics, 3239-bit FPs, 24 descriptors, 12 NL SMARTS
    ├── metrics.py             # Deduplication & MRR@25 evaluation (+ self-tests)
    ├── eda.py                 # Fast Polars/PyArrow EDA
    ├── prepare_data.py        # Identity-disjoint 5-fold split & binary peak caching
    ├── candidates.py          # Tiered exact-mass candidate engine (Train/COCONUT/NP/PubChem)
    ├── baselines.py           # Mass+NP prior & GPU 1-Da spectral analog consensus FP
    ├── dataset.py             # In-memory vectorized batch sampler
    ├── losses.py              # Multi-task BCE + Soft-Tanimoto + masked InfoNCE + Huber
    ├── models.py              # SpecBinResNet & PeakSetTransformer + MoleculeTower
    ├── train_neural.py        # AMP FP16 + EMA neural trainer
    ├── infer_neural.py        # Pooling, Dual-Encoder, OOF Bayesian LLR & ensemble ablations
    ├── multi_spec_net.py      # Cross-spectrum Set Transformer fusion
    ├── reranker.py            # 88-feature Stage-2 LightGBM + CatBoost reranker
    ├── predict.py             # Generates verified submission.csv
    ├── verify_submission.py   # Strict RDKit, IK14 uniqueness & alignment checks
    ├── gpu_monitor.py         # nvidia-smi telemetry logger & summarizer
    └── kaggle_inference.py    # Offline Kaggle Notebook submission template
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
