# Enveda CASMI 2026 — First Prototype Methodology & Engineering Report

**Competition:** [Enveda CASMI 2026 - Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)  
**Metric:** Mean Reciprocal Rank @ 25 (`MRR@25`), evaluated on up to 25 semicolon-separated candidate SMILES per `molecule_id` (2D structural identity via 14-character InChIKey).  
**Prototype Window:** `2026-11-28 01:34 UTC` to `05:55 UTC` (~4h 21m total, well inside the 6-hour budget on 2× NVIDIA Tesla T4 15 GB, 4 vCPU, 31 GB RAM).  
**Model Integrity:** All neural networks and GBDT rankers were trained **100% from scratch** on `train.parquet`. External datasets (`coconut-casmi26-candidates`, `casmi26-natural-product-knowledge-table`, `casmi26-pubchem-tier`) were used strictly as chemical candidate structure pools and literature/NP priors—no external pretrained model weights were loaded.

---

## 1. Executive Summary & Quantitative Progression

Our first prototype implements a **two-stage retrieve-and-rerank architecture** combining:
1. **Tiered Exact-Mass Candidate Retrieval** across the training reference library, COCONUT 2.0, the Natural Products Knowledge Table, and a 105.88M-structure memmapped PubChem index.
2. **Stage-1 Multi-Modal Neural Fingerprint & Dual-Encoder Models** trained in parallel on 2× T4 GPUs:
   - **Model 2A (`SpecBinResNet`)**: 16.09M-param multi-scale 1D ResNet with Squeeze-and-Excitation over GPU-binned 0.25 Da fragment + neutral-loss spectra.
   - **Model 2B (`PeakSetTransformer`)**: 22.60M-param 6-layer continuous set Transformer encoding exact milli-Dalton Fourier mass/neutral-loss embeddings without binning quantization loss.
   - **Method 3 (`MultiSpecSetNet`)**: 2-layer cross-spectrum attention fusion aggregating multiple spectra (adducts, polarities, collision energies) per `molecule_id`.
3. **Stage-2 Feature-Rich GBDT Reranker**: 5-fold identity-disjoint `GroupKFold` ensemble of **LightGBM `lambdarank`** and **CatBoost `YetiRank`** over **88 engineered features** (sub-fingerprint similarities, CSI:FingerID-style OOF Bayesian Log-Likelihood Ratios, Dual-Encoder cosines, within-query listwise z-scores/gaps, predicted-vs-exact RDKit physicochemical residuals, 12 diagnostic neutral-loss SMARTS consistency scores, GPU spectral analog networking, and NP priors).

### Complete Ablation Table (Strict Identity-Disjoint Fold 0 Validation Panel, `N = 5,000` molecules)

> **Important Validation Context:** Due to `max_pc_val=300` subsampling inside median-12,802 PubChem exact-mass isomer buckets and `coco_candidates` excluding `train.parquet`, **908 / 5,000 (`18.16%`)** of `val_all` molecules (`29.97%` on `val_np_lib`, `6.07%` on `val_synth`) are present in the Val Panel candidate pool. Therefore, we report **both unconditional** (`val_all`, `val_np_lib`) **and conditional-on-pool-hit** (`val_in_pool`, `N = 908`) metrics to separate Stage-1/2 ranking quality from Stage-0 candidate-pool recall.

| Stage / Method | `val_all` MRR@25 | `val_all` R@1 | `val_all` R@25 | `val_np_lib` MRR@25 | `val_np_lib` R@25 | `val_in_pool` MRR@25 | `val_in_pool` R@1 | `val_in_pool` R@5 | `val_in_pool` R@25 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Pool Recall Ceiling (Full Pool)* | *0.1816* | *—* | *0.1816* | *0.2997* | *0.2997* | *1.0000* | *—* | *—* | *1.0000* |
| *Stage-1 Top-200 Cutoff Ceiling* | *0.1794* | *—* | *0.1794* | *—* | *—* | *0.9879* | *—* | *—* | *0.9879* |
| **Method 0:** Exact-Mass + NP Prior | 0.0103 | 0.0046 | 0.0458 | 0.0200 | 0.0858 | 0.0568 | 0.0253 | 0.0771 | 0.2522 |
| **Method 1:** GPU 1-Da Spectral Analog FP | 0.0299 | 0.0180 | 0.0758 | 0.0467 | 0.1166 | 0.1648 | 0.0991 | 0.2412 | 0.4174 |
| **Model 2A (`SpecBinResNet`):** Soft Tanimoto | 0.0239 | 0.0112 | 0.0808 | 0.0412 | 0.1317 | 0.1315 | 0.0617 | 0.2037 | 0.4449 |
| **Model 2A (`SpecBinResNet`):** Bayesian LLR | 0.0313 | 0.0170 | 0.0990 | 0.0527 | 0.1605 | 0.1722 | 0.0936 | 0.2489 | 0.5452 |
| **Model 2A (`SpecBinResNet`):** Dual-Encoder | 0.0313 | 0.0154 | 0.1000 | 0.0484 | 0.1586 | 0.1724 | 0.0848 | 0.2720 | 0.5507 |
| **Model 2B (`PeakSetTransformer`):** Soft Tanimoto | 0.0410 | 0.0226 | 0.1128 | 0.0689 | 0.1843 | 0.2256 | 0.1244 | 0.3381 | 0.6211 |
| **Model 2B (`PeakSetTransformer`):** Bayesian LLR | 0.0478 | 0.0264 | 0.1280 | 0.0788 | 0.2096 | 0.2634 | 0.1454 | 0.4064 | 0.7048 |
| **Model 2B (`PeakSetTransformer`):** Dual-Encoder | 0.0520 | 0.0308 | 0.1334 | 0.0793 | 0.2123 | 0.2862 | 0.1696 | 0.4152 | 0.7346 |
| **Ensemble (2A + 2B):** Weighted Blend | 0.0557 | 0.0342 | 0.1370 | 0.0908 | 0.2230 | 0.3067 | 0.1883 | 0.4416 | 0.7544 |
| **Method 3 (`MultiSpecSetNet`):** Soft Tanimoto | 0.0485 | 0.0276 | 0.1244 | — | — | 0.2669 | 0.1520 | 0.4042 | 0.6850 |
| **Method 3 (`MultiSpecSetNet`):** Dual-Encoder | 0.0494 | 0.0288 | 0.1300 | 0.0774 | 0.2076 | 0.2721 | 0.1586 | 0.3987 | 0.7159 |
| **Method 3 (`MultiSpecSetNet`):** Bayesian LLR | 0.0587 | 0.0358 | 0.1366 | 0.0958 | 0.2254 | 0.3231 | 0.1971 | 0.4725 | 0.7522 |
| **Stage-1 Ensemble + `MultiSpecSetNet`** | 0.0641 | 0.0412 | 0.1448 | 0.1029 | 0.2365 | 0.3530 | 0.2269 | 0.4945 | 0.7974 |
| **Stage-2:** CatBoost `YetiRank` (88 features) | 0.0837 | 0.0598 | 0.1568 | 0.1356 | 0.2566 | 0.4610 | 0.3293 | 0.6233 | 0.8634 |
| **Stage-2:** LightGBM `LambdaRank` (88 features) | 0.0847 | **0.0626** | 0.1566 | 0.1366 | 0.2566 | 0.4666 | **0.3447** | 0.6145 | 0.8623 |
| **Final Ensemble (`0.5 LGB + 0.4 CAT + 0.1 NN`)** | **0.0849** | 0.0616 | **0.1572** | **0.1373** | **0.2578** | **0.4676** | 0.3392 | **0.6256** | **0.8656** |

**Key Takeaway:** On unseen molecules present in the candidate pool, the full pipeline achieves **MRR@25 = `0.4676`**, placing the exact 2D structure at **Rank #1 in `33.9%` of cases**, **Top-5 in `62.6%`**, and **Top-25 in `86.6%`**. The single biggest gap to top leaderboard (`0.52–0.56`) is **Stage-0 candidate pool recall** (`18.16%` / `29.97%` under our 6-hour PubChem subsampling cap), which is cleanly solved in Phase 2 (Section 8).

---

## 2. Dataset EDA & Identity-Disjoint Validation Strategy

### 2.1 Competition Dataset Characteristics (`results/eda_summary.json`)
- **`train.parquet`**: `2,539,608` tandem mass spectra across **`275,810` unique `inchikey14` skeletons** (`277,566` unique SMILES), drawn from 11 source libraries:
  - `enveda-180` (1,153,785 spectra / 182,941 mols, `timsTOF`), `pluskal_ms2` (527,581 / 46,821), `riken` (347,171), `gnps` (220,849 / 45,750), `massbank` (101,727 / 9,180), `mona` (92,416 / 11,681), `spectraverse` (50,933 / 9,631), `msdial` (40,765 / 9,127), `drug_plus` (2,545 / 2,539), `enveda-np-examples` (1,184 / 250, `timsTOF`), `masaryk` (652 / 416).
  - Polarity: `74.8%` positive, `25.2%` negative. Mean `9.21` spectra per `inchikey14` (median 6, p90 14, `93.8%` multi-spectrum).
  - Precursor mass accuracy: median `precursor_error_ppm = 1.51 ppm` (p95 `17.18 ppm`). Note that `train.parquet` includes ~13.3% dimer adducts (`[2M+Na]+`, `[2M+H]+`, `[2M-H]-`) and multiply-charged ions (`[M+2H]2+`).
- **`test.parquet` (Public Placeholder Audit)**:
  - `1,213` spectra across **`400` unique `molecule_id`s**, 100% `timsTOF`, `81.4%` positive / `18.6%` negative, strictly 7 clean monomer adducts (`[M+H]+` 959, `[M-H]-` 193, `[M+CH2O2-H]-` 31, `[M+Na]+` 22, `[M+NH4]+` 4, `[M+K]+` 2, `[M+Cl]-` 2), `precursor_mz` in `[245.09, 460.16]` Da, mean `3.03` spectra/molecule (`86.25%` multi-spectrum, max 9).
  - **Placeholder Discovery:** During Phase 2 GPU analog networking (`baselines.py`), **100% of the 400 public `test.parquet` molecules achieved cosine similarity = `1.0000`** against `enveda-180` spectra in `train.parquet`. As standard in Kaggle Code Competitions, the public `test.parquet` serves as an inference smoke test and is swapped for hidden biological-extract spectra at evaluation rerun time. Consequently, **we never tuned or validated on `test.parquet`** and anchored all decisions on an identity-disjoint validation split.

### 2.2 Identity-Disjoint 5-Fold Split & Validation Panel (`src/prepare_data.py`)
Random spectrum-level splitting leaks molecular identity (a molecule has median 6 spectra across CEs/adducts). Therefore:
1. All `275,810` unique `inchikey14` molecules were stratified by `(ingest_lib, precursor_mass_decile, multi_spec_flag)` into **5 identity-disjoint folds** (`55,162` molecules per fold).
2. All neural models were trained strictly on **Folds 1–4 (`2,000,427` spectra)**, with **Fold 0 (`493,498` spectra)** held out completely. Descriptor standardization statistics (`desc_stats.npz`) were computed strictly on Folds 1–4.
3. For tractable end-to-end candidate retrieval and reranking benchmarks, we constructed a deterministic **5,000-molecule Validation Panel (`26,397` spectra)** from Fold 0 matching `test.parquet` constraints (only the 7 test adducts, neutral mass `180–520` Da, `<= 9` spectra/molecule), balanced between natural-product/reference libraries (`val_np_lib`, `N = 2,529`) and synthetic `enveda-180` (`val_synth`, `N = 2,471`).

---

## 3. Candidate Pool Design, Leakage Traps & Recall Ceiling Analysis

### 3.1 Tiered Retrieval (`src/candidates.py`)
For each query molecule, neutral mass is computed using exact adduct mass physics (`neutral_mass = (z * precursor_mz - delta) / n_mer` across 29 adducts in `src/chemistry.py`) and median-pooled across the molecule's spectra:
- **Tier 1 (Train Reference):** Folds 1–4 (`220,648` mols) for Val Panel; Folds 0–4 (`275,810` mols) for Test (`±15 ppm`).
- **Tier 2A (COCONUT 2.0):** `436,389` natural products (`±15 ppm`).
- **Tier 2B (Natural Products Knowledge Table):** `153,964` curated NPs (`±15 ppm`), supplying literature/database priors (`in_lotus`, `in_npatlas`, `n_organisms`, `n_references`, `pubmed_articles`, `pubchem_substances`).
- **Tier 3 (PubChem 106M):** `105,875,489` structures queried via `O(log N)` memmapped binary search (`pc_mass.npy`, `pc_off.npy`, `pc_smiles.npy`) within `±10 ppm` (`±25 ppm` fallback if `<25` hits), capped at `max_pc_val=300` (`1,425,600` unique Val candidates, mean `392.5`/mol) and `max_pc_test=1500` (`553,701` unique Test candidates, mean `1,489.2`/mol), deduplicated strictly by `inchikey14`.

### 3.2 Two Critical Findings & Pitfalls
1. **Why `val_all` Pool Recall Capped at `18.16%` (`29.97%` on `val_np_lib`):**
   - `PubChem 106M` has a **median of `12,802` structures within `±10 ppm`** (`8,019` within `±5 ppm`, max `39,377`) for `test.parquet`-range masses.
   - Structural isomers sharing the exact same molecular formula have **identical exact monoisotopic mass (`delta_mass == 0.000000`)**. Thus, taking the closest `max_pc_val=300` by `|mass_diff|` selects an arbitrary subset of ~300 isomers from buckets of ~10,000+ isomers, discarding ~70% of PubChem hits on `val_np_lib` (plus synthetic `enveda-180` molecules are mostly absent from PubChem, explaining `6.07%` recall on `val_synth`).
2. **Database Leakage Trap Avoided (`coco_candidates` & `in_train_ref`):**
   - Exploratory overlap analysis revealed `coco_candidates.parquet` was pre-filtered by its creator to have **0.00% overlap with `train.parquet`** (`0 / 275,810` molecules).
   - Had we included `in_coconut` as a Stage-2 GBDT feature on Fold 0 validation, the GBDT would have learned `in_coconut == 1 => negative label`, actively penalizing true natural products on the real test set! Similarly, `in_train_ref` is `0` for all unseen Fold 0 targets.
   - Therefore, we **explicitly excluded `in_train_ref`, `in_coconut`, and `in_pubchem`** from the Stage-2 GBDT feature matrix, relying only on `natural_products.parquet` (`in_np_table`, which genuinely overlaps `train.parquet` on 11,945 compounds) and intrinsic RDKit priors.

---

## 4. Neural Architectures, Multi-Task Loss & Scoring Heads

### 4.1 Molecular Target Representation (`src/chemistry.py`)
Each molecule is represented by a **3,239-bit composite structural fingerprint** packed into 405 `uint8` bytes:
- Morgan radius-2 (`2,048` bits) + Morgan radius-3 (`1,024` bits) + MACCS keys (`167` bits),
- Plus **24 standardized RDKit physicochemical + elemental descriptors** (`ExactMolWt`, `MolLogP`, `TPSA`, `HBD`, `HBA`, `RotatableBonds`, `AromaticRings`, `AliphaticRings`, `RingCount`, `FractionCSP3`, `HeavyAtoms`, `Heteroatoms`, `MolMR`, `BertzCT`, and counts of `C, H, N, O, P, S, F, Cl, Br, I`),
- Plus **12 diagnostic neutral-loss SMARTS flags** (`H2O`, `CO2`, `CO`, `NH3`, `CH3`, `CH3OH`, `C2H2O`, `Hexose`, `Deoxyhexose`, `Pentose`, `Glucuronide`, `SO3`).

### 4.2 Zero-Stall GPU Pipeline & Augmentation (`src/dataset.py`, `src/models.py`)
All 2.54M spectra (top `K=96` peaks by intensity, `float32` m/z + `float16` normalized intensity, total ~1.6 GB) and bit-packed fingerprints (`107 MB`) are held in RAM with vectorized `__getitems__` batch slicing. All spectral augmentations run **on GPU** inside `forward()`:
- Peak dropout (`p = 0.10`, preserving base peak),
- Multiplicative log-normal intensity jitter (`exp(N(0, 0.25))`),
- Random power scaling (`I ^ U(0.4, 0.7)`),
- Mass jitter (`N(0, 0.003)` Da).

### 4.3 Dual Architectures (`src/models.py`)
1. **Model 2A — `SpecBinResNet` (`16,089,935` params):**
   - Uses vectorized GPU `scatter_add_` to project peaks into 0.25 Da bins across `[0, 1000)` Da fragments (`4,000` bins × 3 channels: `sqrt(I)`, `log1p(100*I)`, `presence`) and `[0, 500)` Da neutral losses (`2,000` bins × 3 channels).
   - Dual multi-scale 1D convolutional stems (`k = 3, 7, 15`) followed by 4 Squeeze-and-Excitation residual stages, global avg+max pooling, and metadata MLP fusion (`Fourier(precursor_mz, neutral_mass)`, `adduct_emb`, `polarity`, `collision_energy`).
   - Converged in 8 epochs (`1,200` steps/ep, batch 512) to **`val_soft_tani = 0.3616`**, `val_bce = 0.1286`.
2. **Model 2B — `PeakSetTransformer` (`22,601,536` params):**
   - Eliminates binning quantization by encoding each of the top-96 peaks continuously with **32 log-spaced sinusoidal Fourier frequencies** (`0.002–500` Da) on both exact `m/z` and `neutral_loss`, plus fractional mass defect (`mz - round(mz)`, `sin`, `cos`), precursor ratios, and intensity/rank features (`137 -> 384` dims).
   - Prepends a metadata-conditioned `[CLS]` token, runs a 6-layer Pre-Norm Transformer (`d_model=384, nhead=8, FFN=1536`) with Flash/SDPA attention and padding masks, and fuses `[CLS]` with attention-weighted peak pooling.
   - Converged in 8 epochs (`1,500` steps/ep, batch 512) to **`val_soft_tani = 0.3994`**, `val_bce = 0.1252` (**+0.0378 Soft Tanimoto over ResNet**), translating to a **+66% MRR@25 jump** (`0.0313 -> 0.0520` `val_all`).
3. **Molecule Tower (`MoleculeTower`):** Each model jointly trains a residual MLP (`3,263 -> 1,024 -> 512`, L2-normalized) mapping candidate `[fp_3239, std_desc_24]` into the spectrum embedding space.

### 4.4 Multi-Task Loss (`src/losses.py`)
Computed in FP32 outside AMP autocast for numerical stability:
$$\mathcal{L} = 1.0\,\mathcal{L}_{\text{BCE}} + 0.5\,\mathcal{L}_{\text{SoftTanimoto}} + 0.25\,\mathcal{L}_{\text{InfoNCE}} + 0.10\,\mathcal{L}_{\text{SmoothL1(desc)}}$$
where $\mathcal{L}_{\text{InfoNCE}}$ ($\tau = 0.07$) **masks off-diagonal same-molecule pairs** (`mol_idx_i == mol_idx_j`) so multiple spectra of the same compound in a batch are not treated as false negatives.

### 4.5 Multi-Spectrum Fusion (`MultiSpecSetNet`) & Scoring Heads (`src/infer_neural.py`, `src/multi_spec_net.py`)
- **Heuristic Pooling Ablation:** On `SpecBinResNet`, `sharp_weighted` marginally beat `mean_prob` (`0.0239` vs `0.0238`); on `PeakSetTransformer`, `mean_prob` beat `sharp_weighted` (`0.0410` vs `0.0405`) and `mean_logit` (`0.0394`).
- **Learned Cross-Spectrum Fusion (`MultiSpecSetNet`):** A 2-layer Set Transformer (`d_model=512, nhead=8`) over up to `S=8` spectra per molecule (taking frozen `PeakSetTransformer` `[e_spec, fp_logits, desc_pred]` + per-spectrum `adduct, polarity, ce, pmz, n_peaks, sharpness`) trained for 4 epochs across all `220,565` training molecules (`soft_tani = 0.4354`). It improved Soft-Tanimoto MRR@25 by **+18.3% relative** (`0.0410 -> 0.0485`) and Bayesian LLR MRR@25 by **+22.8% relative** (`0.0478 -> 0.0587`)!
- **Scoring Head Comparison:** Across all models, **Dual-Encoder Cosine** and **5-Fold OOF CSI:FingerID Bayesian Log-Likelihood Ratio** ($\text{LLR}_{ij} = r_j [\text{logit}(p_{ij}) - \text{logit}(\pi_j)]$, where $\pi_j$ is empirical bit base-rate and $r_j$ is out-of-fold Pearson bit reliability) substantially outperformed raw Soft Tanimoto (`+27–31%` relative MRR@25).

---

## 5. Stage-2 Feature-Rich GBDT Reranker (`src/reranker.py`)

Using the Stage-1 weighted ensemble (`0.25 dual_ms + 0.25 llr_ms + 0.20 dual_trf + 0.15 llr_trf + 0.08 dual_res + 0.07 llr_res`), we retained the top `M=200` candidates per query (`98.8%` of in-pool true structures retained: `897 / 908`) and built **88 engineered features** across `995,252` Val rows and `80,000` Test rows:
1. **Multi-model & Sub-FP Similarity:** Soft Tanimoto (full, Morgan-r2, Morgan-r3, MACCS), Cosine, Dice, Expected Precision/Recall, Dual-Encoder, and Bayesian LLR across `SpecBinResNet`, `PeakSetTransformer`, and `MultiSpecSetNet`.
2. **Within-Query Listwise Context:** Per-query z-scores (`_qz`), gaps to query max (`_gap_max`) and 2nd-max (`blend_gap_2nd`), query score std, `stage1_rank`, `1/rank`, and `log1p(window_size)`.
3. **Mass & Acquisition Metadata:** `delta_ppm`, `|delta_ppm|`, Gaussian 5-ppm likelihood, `q_n_spec`, `q_has_pos`, `q_has_both_pol`.
4. **Physicochemical Residual Agreement:** Mean L1/L2 error and 11 per-property absolute residuals between neural-predicted descriptors and candidate RDKit descriptors (`MolLogP`, `TPSA`, `HBD`, `HBA`, `AromaticRings`, `FracCSP3`, `HeavyAtoms`, `N, O, S, Cl`).
5. **Diagnostic Neutral-Loss Consistency:** Observed spectrum peak intensity at `precursor_mz - loss_da` (±0.10 Da) multiplied by candidate SMARTS presence (`nl_match_sum`, `nl_mismatch_sum`, `nl_net_score`).
6. **Spectral Analog / Molecular Networking:** Max, top-3 mean, and similarity-weighted structural Tanimoto against the top-20 GPU cosine spectral neighbors in Folds 1–4.
7. **NP & Intrinsic Chemical Priors:** `in_np_table`, `np_in_lotus`, `np_in_npatlas`, `log1p(n_organisms / n_references / pubmed / substances)`, `BertzCT`, `FractionCSP3`, `chnops_only`.

### Top-15 LightGBM Gain Feature Importances (`results/reranker_feature_importance.csv`)
1. `blend_qz` (29,490) · 2. `stage1_rank` (12,887) · 3. `blend_gap_2nd` (10,845) · 4. `blend_gap_max` (6,558) · 5. `np_log_substances` (6,525) · 6. `analog_max_tani` (4,572) · 7. `stage1_rr` (3,558) · 8. `dual_ens_gap_max` (3,352) · 9. `np_log_pubmed` (2,742) · 10. `analog_sim_x_tani` (2,038) · 11. `dual_ens_qz` (1,562) · 12. `llr_trf_gap_max` (1,555) · 13. `tani_ens_gap_max` (840) · 14. `blend` (821) · 15. `tani_maccs_ens` (802). *(Note also `desc_abs_err_logp` #22 and `abs_delta_ppm` #25 in the top 25.)*

Trained via 5-fold `GroupKFold(inchikey14)` (filtering training/early-stopping to queries with a positive candidate in top-200 while evaluating full OOF across all 5,000 queries), the **Final Ensemble (`0.5 LGB + 0.4 CAT + 0.1 NN`)** boosted `val_all` MRR@25 from `0.0641 -> 0.0849` (**+32.5% relative**) and `val_in_pool` MRR@25 from `0.3530 -> 0.4676`.

---

## 6. Bottlenecks, Failures, Pivots & Error Analysis

### Engineering Pivots Driven by Profiling & Time Budget
1. **RDKit Featurization Bottleneck (`QED.qed`):** Profiling 2,000 PubChem SMILES revealed `QED.qed()` took 2.36s—nearly half of total featurization time! Replacing `QED` with `rdMolDescriptors.CalcCrippenDescriptors()` (`MolLogP` + `MolMR` in one C++ call) and `ConvertToNumpyArray` for MACCS yielded a ~2.5× speedup, enabling 275,810 molecules in 371s.
2. **Candidate Pool Subsampling (`max_pc_val` 600 -> 300):** At `max_pc_val=600`, `candidates.py` produced 2.49M unique candidates (~55 min featurization), exceeding our Phase 1 time budget. We cancelled and pivoted to `max_pc_val=300` (1.43M unique candidates, 35 min) and documented the resulting 18.16% recall ceiling.
3. **4 CUDA OOM Traps Prevented:** Initial vectorized scoring scripts attempted to unpack 1.43M × 3,239 FP matrices (`~9.7 GB`) or materialize `(100k, 20, 3239)` tensors (`25.9 GB`) on 15 GB T4s. We refactored all scoring in `baselines.py`, `infer_neural.py`, and `reranker.py` into 32k/4k CPU-to-GPU streaming chunks (<1 GB peak VRAM).
4. **Full-Epoch Runtime vs. Step Budget:** A 250-step micro-benchmark showed 1 full epoch of 2.0M spectra took `27.9 min` (`PeakSetTransformer`) and `35.3 min` (`SpecBinResNet`)—making 12 full epochs impossible in 6 hours. Adding rotating-window `--steps-per-epoch` (`1,200` ResNet, `1,500` Transformer × 8 epochs) delivered smooth 8-epoch cosine convergence in **100.1 min wall-clock** while still visiting the entire 2.0M-spectrum pool.
5. **Naïve 50/50 Model Blending Failure:** Equal 50/50 averaging of ResNet (`0.0313`) + Transformer (`0.0520`) dropped MRR@25 to `0.0443`. Re-weighting toward the stronger continuous Transformer + Dual-Encoder/LLR heads (`0.0557`) and adding `MultiSpecSetNet` (`0.0641`) + GBDT reranking (`0.0849`) resolved this cleanly.
6. **GBDT Positive-Query Filtering:** Training LambdaRank/YetiRank on all 5,000 queries (82% all-zero labels) would waste 5× compute and dilute NDCG early stopping; filtering fit/eval-stop folds strictly to queries with `label.sum() >= 1` while scoring all 5,000 OOF queries resolved both.
7. **Kaggle CLI Submission Check:** `kaggle competitions submit` returned `400 Bad Request` on `CreateSubmission`, confirming this competition strictly enforces offline Kaggle Notebook execution (`src/kaggle_inference.py` provides the template). Our generated `submission.csv` (`400` rows, `10,000` unique valid SMILES, `25.00`/row) passed `src/verify_submission.py` 100%.

### Error Analysis (`results/error_analysis.json`)
- **Primary Failure Mode (~81.8% of `val_all` errors):** `not_in_stage1_top200`—driven almost entirely by Stage-0 retrieval misses (`80.7%` of all Val molecules absent from the `max_pc_val=300` pool, vs only `1.2%` of in-pool molecules lost by Stage-1 Top-200!).
- **Secondary Failure Mode (~13.4% of `val_in_pool` errors):** `ranked_gt_25` inside large isomeric pools (266–443 candidates in the `max_pc=300` bucket) where positional/stereochemical isomers share nearly identical Tanimoto (`0.28–0.38`) and `< 0.5 ppm` mass error (e.g. `val_1237` rank 26/322, `val_1310` rank 32/340, `val_8784` rank 127/376).

---

## 7. GPU Utilization Telemetry (`results/gpu_telemetry_summary.json`)

Continuous 10-second `nvidia-smi` logging confirmed smooth, non-erratic GPU saturation across all neural training runs:

| Run | GPU | Model | Samples | Mean Util | Std | P10 / P50 / P90 | `<=5%` Frac | Peak VRAM | Mean Power |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Micro-benchmark | 0 | `SpecBinResNet` | 29 | 90.52% | 26.22% | 86.8 / 99.0 / 100.0 | 0.069 | 6,969 MB | 61.77 W |
| Micro-benchmark | 1 | `PeakSetTransformer` | 29 | 71.86%* | 44.36% | 0.0 / 99.0 / 100.0 | 0.276* | 6,069 MB | 53.47 W |
| **Dual Train (100m)** | **0** | **`SpecBinResNet`** | **600** | **88.72%\*** | **30.27%** | **0.0 / 99.0 / 100.0** | **0.103\*** | **6,651 MB** | **60.14 W** |
| **Dual Train (100m)** | **1** | **`PeakSetTransformer`** | **600** | **99.00%** | **4.08%** | **99.0 / 99.0 / 100.0** | **0.002** | **7,093 MB** | **65.15 W** |
| **MultiSpec (37m)** | **0** | **`MultiSpecSetNet`** | **218** | **93.98%** | **6.69%** | **91.0 / 95.0 / 96.0** | **0.005** | **1,381 MB** | **64.16 W** |

*\*Note: GPU 1 finished 28s before GPU 0 in the micro-benchmark; GPU 0 finished ~10 min before GPU 1 in the 100m full run, accounting for the trailing 0% idle tail after exit. While active, both GPUs stayed pinned at 98–100% (`p50 = 99%`).*

---

## 8. Continuation Roadmap (Next Steps Toward `0.52–0.56+` LB)

1. **Fix Stage-0 Candidate Pool Recall (Highest Leverage, `+0.15–0.25` LB):**
   - Replace arbitrary `max_pc=300` slicing with **PubChem Popularity Prior + Molecular Formula Prediction**: predict elemental formula / counts from MS2 + precursor mass, pre-rank or filter the 106M PubChem bucket by PubChem substance/patent popularity (`casmi26-pubchem-popularity-prior`), or score all ~10k candidates in-memory using fast packed-bit `popcount` / CUDA kernels + `Dual-Encoder` FP16 `matmul` (which takes `<0.5 ms` per query even for 15,000 candidates!).
2. **Scale `PeakSetTransformer` & Train All 5 Folds:**
   - `PeakSetTransformer` outperformed `SpecBinResNet` by **+66% MRR@25** and was still improving at Epoch 8 (`val_soft_tani = 0.3994`). Scaling to `d_model=512`, `10–12` layers, **pair-wise m/z difference attention bias** (DreaMS-style), and 20+ full epochs across 5 folds will substantially boost fingerprint & dual-encoder accuracy.
3. **End-to-End Joint `MultiSpecSetNet` Fine-Tuning:**
   - Unfreeze the top 2 Transformer blocks during `MultiSpecSetNet` training so cross-spectrum attention directly adapts peak representations across complementary positive/negative modes and stepped collision energies.
4. **In-Silico Fragmentation & Isomer Disambiguation:**
   - Add bond-dissociation / subformula-tree peak matching features (MIST/ICEBERG-style) in Stage-2 to resolve the ~13% of structural isomers that currently tie on coarse Morgan/MACCS bits.
5. **Deploy Offline Kaggle Notebook:**
   - Upload trained EMA checkpoints + GBDT rankers + offline PubChem/COCONUT/NP indices as private Kaggle Datasets and run `src/kaggle_inference.py` in a Kaggle submission notebook.

---

## 9. Phase 2: Pretrained Multi-Stage SOTA Baseline (`exp/pretrained-sota-baseline`)

With explicit permission to leverage shared public Kaggle checkpoints, datasets, and forward fragmentation simulators, Phase 2 systematically diagnosed and upgraded every stage of the retrieve-and-rerank pipeline within a 6-hour budget — lifting held-out unseen natural-product performance (`ext_unseen_np`) from **`0.1422 -> 0.3910` MRR@25 (`2.75x`)** and DB-dropped `np_hold` (`c3_np`) from **`0.2010 -> 0.7307` MRR@25**, while delivering an offline-ready Kaggle submission notebook in [submission.ipynb](submission.ipynb).

### 9.1 Zero-Leakage Validation Design (`src/eval_pretrained_pipeline.py`)
Because public checkpoints (`v4b`, `D2`, `full1`, `hardneg`, `spec2mol`, `GLACIER`, `ICEBERG`) were trained on overlapping subsets of `train.parquet`, we built three strictly leak-clean evaluation suites:
1. **Benchmark 1 (Holdout Panel, `N = 300`):** Holdout-clean models (`A/B/D` `v4b` Trio + `fold0..4` + 5-fold structure-grouped OOF LightGBM `oof_lgb_160`) across `np_hold` (`120`), `nplib_hold` (`100`), and `syn_hold` (`80`) evaluated in three regimes: `c1` (library-present), `c2` (library-blinded / pool-present), and `c3` (DB-dropped simulated unseen).
2. **Benchmark 2 (100% Externally Unseen Spectra, `N = 219`):** Zero `inchikey14` / `score_key` overlap with `train.parquet`, leak-free for ALL pretrained models:
   - `ext_unseen_np` (`N = 69`): Unseen external NP reference compounds (`external_delta.parquet`).
   - `e180_unseen` (`N = 150`): Unseen `enveda-180` compounds (`e180_not_in_train.parquet`; `0` in `v2_pool`, `93.3%` present in PubChem `+-10 ppm`).
3. **Benchmark 3 (NP Panel Replay, `N = 250`):** Re-confirms public popularity prior calibration on natural products (`0.5115` `fz` only -> `0.9481` `+0.15 pop` -> `0.9690` `+0.25 pop`).

### 9.2 Complete Phase-2 Experimental Trial Log

| Trial | Component / Hypothesis Tested | Scale | Key Metrics (`mrr25`) & Delta vs. Baseline | Outcome |
| :--- | :--- | :---: | :--- | :--- |
| **Trial 0** | Infrastructure smoke + dual-GPU GLACIER/ICEBERG `--any-rdkit` compatibility (`src/smoke_pilot.py`) | Pilot | `710,701` pool aligned; 11 FP ckpts finite; GLACIER `22.8 pred/s`, ICEBERG `16.1 pred/s` (`5/5` mols) | **Promoted** |
| **Trial 1** | `v4b` Baseline (`A+B+D`, `V1FE` 160 feats, `ranker_v4b` vs `oof_lgb_160`) (`src/run_ablation_trials.py`) | Full B1/B2 | `ranker_v4b`: `c1_np=0.9095`, `c2_np=0.9368`, `c3_np=0.2010`, `ext=0.1422`, `e180=0.0022` | **Baseline** |
| **Trial 1b** | Test `-1.5 ppm` timsTOF drift correction | Diagnostic | Empirical `median_ppm`: `-0.145` (`np_hold`), `+0.497` (`e180_unseen`), `-0.244` (`ext`) (`0/150` >10 ppm) | **Discarded** |
| **Trial 2a** | Upgraded FP bank (`D2`, `full1`, `hardneg`, `fold0..4`) blend `w_ens_fz` on `ranker_v4b` | Full B1/B2 | `w_ens=0.25` diluted `c2_np` (`0.9368 -> 0.9218`), tiny `ext` bump (`0.1422 -> 0.1463`) | **Discarded `w_ens>0`** |
| **Trial 2b** | Pool popularity prior `mu_pool_pop` on `v4b` (`w_ens=0.0`) | Full B1/B2 | `mu=0.15`: `c2_np` `0.9368 -> 0.9572` (`+0.0204`), `ext` `0.1422 -> 0.1615` (`+0.0193`) | **Promoted (`mu=0.15`)** |
| **Trial 3** | PubChem 106M (`pop_only_0.15/0.25`, `pop_np_0.20/0.25`) + gated merge | Full B1/B2 | `pop_np_0.25`: `c3_np` `0.2010 -> 0.5133`, `c3_nplib` `0.1199 -> 0.2667`, `ext` `0.1615 -> 0.2698` | **Promoted (`pop_np_0.25`)** |
| **Trial 3b** | ChEBI + LIPID MAPS (`bio_structures.parquet`) extra recall check | Full B1/B2 | `1/1` (`c3_np`), `3/27` (`c3_nplib`), `0/21` (`ext`), `0/142` (`e180`) | **Logged only** |
| **Trial 3c** | Merge threshold sweep (`default_s6_pop5` vs `strict_s6.5_pop6` vs `relaxed_s5.5_pop4`) | Full B1/B2 | `relaxed_s5.5_pop4`: `c3_np` `0.5133 -> 0.6020` (`+0.0887`), `ext` `0.2698 -> 0.2771`, `c1/c2` unchanged (`0.9506`/`0.9569`) | **Promoted** |
| **Trial 3d** | Full-window PubChem probe (`e180_unseen`, `N=30`, `n_win<=12000`, `ABD_3models` vs `11models`) (`src/probe_e180_fullwindow.py`) | Pilot (`N=30`) | `ABD_3models | pop_np_0.25`: `mrr25=0.1464`, `r1=13.3%`, `r25=20.0%` vs `11models` `0.1192` (`-0.0272`) | **Promoted `A+B+D` Trio** |
| **V1FE MP** | 1-worker sequential vs 2-worker `fork` V1FE benchmark | Pilot (`N=20`) | 2-worker `fork()` deadlocked on OpenMP/LightGBM `futex_do_wait`; sequential clean in ~90s | **Discarded MP (`seq` kept)** |
| **Trial 4/4b** | Cross-modal `spec2mol` + `spec2mol-r` Top-60/45 reranking + non-GLACIER fallback | Full B1/B2 | `spec2mol` hurt `c2_np` or failed to beat `GLACIER`; non-GL fallback dropped `ext` `0.3671 -> 0.3491` | **Discarded** |
| **Trial 5** | Parallel `GLACIER` (`gpu0`, 376.7s, `298/298`) + `ICEBERG` (`gpu1`, 900.9s budget, `84/298`) with dummy ranks `60..1` | Full B1/B2 | `GLACIER` pushed `c3_np=0.6814, ext=0.3653`; linear rank overwrite dropped `c2_np` `0.9569 -> 0.9099` | **Root-caused & fixed** |
| **Trial 5b** | Continuous `raw_scores` vs `cont_scores` + `lib_max` gating + **Dual-GPU Sharded `ICEBERG`** (`src/run_trial4b_5b_score_fix.py`) | Full + `ext` (`N=69`) | `raw_scores` `GLACIER` (`top40_gl0.5`): `c2_np=0.9440, c3_np=0.7307, ext=0.3671`; **Sharded `GLACIER+ICEBERG` (`top40, 0.5/0.5`, 89.9s)**: **`ext=0.3910` (`r1=29.0%, r5=53.6%`)** | **Promoted (`top40, 0.5/0.5`)** |
| **Trial 6** | Principled z-fusion vs 5-fold GroupKFold `Ridge` meta-reranker | Full B1/B2 | Principled z-fusion (`0.3441` ext) beat OOF Ridge (`0.3277` ext) | **Promoted z-fusion** |

### 9.3 Critical Engineering Bugs Caught by End-to-End Verification
1. **`FingerprintIndex` Symlink Escape on Kaggle:** Passing a symlinked directory to `FingerprintIndex` fails `p.is_relative_to(self.root)`. `PubChemChannel` now resolves `fp_index_dir` to its real directory and streams `tier_rows` in 16,384-row chunks.
2. **Linear Rank Overwrite Before Simulators (`Trial 5 -> 5b`):** Replacing ranker/PubChem margin scores with dummy ranks `[60..1]` erased confident `ranker_v4b` margins on `c2_np`. Keeping `raw_scores` lifted `c2_np` (`0.9099 -> 0.9523` @ `top30`) AND `c3_np` (`0.6813 -> 0.7307`).
3. **Zero-Mean Logit Subtraction Bug (`submission.ipynb` Smoke Test Catch):** Centering `z_trio` to zero mean destroyed negative log-odds sparsity bias (`f @ z`) and calibrated `rel_th` thresholds, dropping `ext_unseen_np_25` from `0.2269` -> `0.0867`. Matching `query_logit_vec` (`v / std` scaled to `(A, B)` reference std) restored and boosted E2E `ext_unseen_np_25` to **`0.2869` (`r1=24%, r5=36%, r25=44%`)** (`results/submission_smoke_test.json`).
4. **Kaggle `sample_submission.csv` Header & Runtime APIs:** Verified `smiles` (not `predicted_smiles`), `fpnet6.ModelBank`, `Pool.smiles` / `C.smiles`, and `LookupBank.logits_el` directly against live competition schema and `src/verify_submission.py`.

### 9.4 Phase-2 GPU Utilization Telemetry (`results/gpu_telemetry_summary.json`)
- **Batched FP Pass (`phase2_eval_neural_pass`, 519 queries, 82.4s):** GPU 0 `mean=87.24%, p50=99.0%, p90=100.0%, peak=1,381 MB`; GPU 1 `mean=85.50%, p50=99.0%, p90=100.0%, peak=1,893 MB`.
- **Sharded Dual-GPU `ICEBERG` (`phase2_trial5b_iceberg_ext`, 44 covered queries, 89.9s):** GPU 0 `p50=82.0%, p90=100.0%, peak=8,823 MB`; GPU 1 `p50=63.0%, p90=100.0%, peak=7,239 MB`.
- **E2E `submission.ipynb` Active GPU Windows (`phase2_submission_e2e_active_gpu_phase`, 50 queries):** GPU 0 `mean=66.32%, p50=81.0%, p90=100.0%, peak=6,739 MB`; GPU 1 `mean=66.11%, p50=87.0%, p90=100.0%, peak=7,161 MB` (full notebook runtime `296.1s` including CPU `V1FE` extraction `197.7s`, Stage 1 `4.17s`, and dual-GPU sharded `ICEBERG` `52.7s`).



---

## 10. Phase 3: Dual-Engine SOTA (`0.509` Lineage), Bug Remediation, Multi-Layer Reranking & Offline Kaggle Pipeline (`exp/phase3-sota-051-pipeline`)

Building on Phase 2 (`0.337` Kaggle LB on PR #1), Phase 3 audited high-scoring public `0.50+` notebooks, diagnosed three concrete bottlenecks holding back PR #1, and systematically engineered, benchmarked, and assembled an 8-stage dual-engine + multi-layer reranking architecture on branch `exp/phase3-sota-051-pipeline`.

### 10.1 Lineage Audit & PR #1 Root-Causes (`src/run_phase3_engine1_fixes.py`)
1. **Un-locked `pool_pop` on Library Hits (`P3-1a` -> `P3-1b`):** PR #1 added `mu_pool_pop=0.15` even when Engine 1's spectral library search (`c1/c2/c3` overlap) already had high confidence, slightly shifting top library margins and distorting DB-dropped PubChem merges. Enabling `lock_pool_pop_on_lib=True` + Bug #1 (`rel_th=150`, `w_lsyn=0.5`, 6 interleave slots) lifted `np_hold_c3` from `0.5265 -> 0.7428` (`+0.2163`), `ext_unseen_large` from `0.4091 -> 0.4473` (`+0.0382`), and overall `LB_PROXY` from `0.7220 -> 0.7631`.
2. **Engine-1 Candidate Pool Recall Ceiling (`25.0%`):** On the expanded `ext_unseen_large` panel (`N = 276`), Engine 1's native pool covered only `69/276` (`25.0%`), leaving `75.0%` of unseen molecules dependent on capped PubChem streaming or zero-coverage (`ext_c4 = 47/276 = 17.0%`). Adding **Engine 2** (`B4+`: `COCONUT + ChEBI/LMSD + PubChemLite CC0 + Train`, `1.14M` compounds) raised candidate coverage from **`25.0% -> 65.9%` (`182/276`)** before PubChem (`223/276 = 80.8%` union).
3. **Engine 2 Pool Composition Check (`P3-2a`):** Swapping Engine 2's pool from `B4+` (`ChEBI/LMSD + PubChemLite`) to a `COCONUT + Train`-only blend collapsed `ext_unseen_large` from `0.4323 -> 0.1778` and `np_hold_c2` from `0.5788 -> 0.0497`, proving `ChEBI/LMSD + PubChemLite` coverage in `B4+` is essential (`8 pv + 12 ours` `HistGradientBoostingClassifier` rankers with `wpv=0.88`).

### 10.2 Leak-Free Multi-Regime Validation Suite (`src/eval_v2_suite.py`)
`work/v2_eval_cache/queries.pkl` (`zero_overlap_verified: true`) contains **`746` queries (`5,033` spectra)** across four distinct validation panels:
- **`np_hold` (`N = 120`):** Evaluated in `c1` (library-present), `c2` (library-blinded / pool-present), and `c3` (DB-dropped simulated unseen).
- **`nplib_hold` (`N = 100`):** Evaluated in `c1` and `c2`.
- **`timstof_np_250` (`N = 250`):** Public timsTOF NP panel calibration check.
- **`ext_unseen_large` (`N = 276`, 0.00% `train.parquet` overlap):** `ext_unseen_np` (`69`) + `massbank_unseen` (`107`) + `fraghub_unseen` (`100`). Partitioned by Stage-0 retrieval coverage: `ext_c2` (`185` in Engine 1/2 pools, `67.0%`), `ext_c3` (`44` in PubChem 106M only, `15.9%`), and `ext_c4` (`47` outside both pools, `17.0%`).

**Strict Leakage Hygiene:**
- **Clean `ExtLib` (`src/post_layers.py`):** Excludes NIST entries (`117` dropped from `198,327` GNPS spectra) and **excludes MassBank (`89,958` spectra) whenever evaluating `massbank_unseen`** so self-matches never inflate validation.
- **Model Scope Distinction:** Neural scorers `v8`, `own`, `x1full` and `FR 3-25` are full-train refits — their true generalization signal is measured strictly on 100%-unseen `ext_unseen_large`, whereas `timstof` (`val_identity_fold=0`) is holdout-clean across all panels. Dual tracks (**Track A** Algorithmic Core without `ExtLib` vs. **Track B** Full Production with Clean `ExtLib`) isolate neural/reranking gains from spectral-library lookup gains.
- **`APRIOR` / `NPX` Holdout Exclusion (`src/chemical_priors.py`):** 220 `np_hold`/`nplib_hold` `sid`s and 496 `ik14` keys are excluded before fitting meta-priors.

### 10.3 Headline Progression & Dual-Track Cumulative Ablation (`results/phase3_trials.json`)

| Trial / Stage | `np_hold_c1` | `np_hold_c2` | `np_hold_c3` | `nplib_hold_c2` | `ext_unseen_large` (`N=276`) | `ext69` | `mb` | `fh` | `ext_c4` | `LB_PROXY` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P3-1a_PR1_exact_repro`** (PR #1 Baseline) | 0.9374 | 0.9336 | 0.5265 | 0.7713 | 0.4091 `[0.359, 0.458]` | 0.3486 | — | — | 0.0000 | **0.7220** |
| `P3-1b_fix_bug1_bug2_lock` | 0.9498 | 0.9028 | 0.7052 | 0.7708 | 0.4198 | 0.3688 | — | — | 0.0000 | 0.7543 |
| `P3-1c_trio_rel150_syn05_6slots` | 0.9442 | 0.8888 | 0.7428 | 0.7502 | 0.4473 | 0.3807 | — | — | 0.0000 | 0.7631 |
| `P3-2a_E2_coco_train_blend` (Negative) | 0.0494 | 0.0497 | 0.0080 | 0.4975 | 0.1778 | — | — | — | 0.0000 | 0.0733 |
| `P3-2a_E2_B4plus_pv` | 0.8196 | 0.5788 | 0.0076 | 0.7875 | 0.4323 | — | — | — | 0.0000 | 0.4881 |
| `P3-2c_Fused_gl_ice_avg_w05` (`a=0.60`, `+mf015` = `0.5078`) | 0.9424 | 0.8786 | 0.5218 | 0.8412 | 0.5059 | 0.4545 | 0.6634 | 0.3727 | 0.0000 | 0.7300 |
| **`P3-2e_adapt_e2_035_gen_a060_085`** (Adaptive-$\alpha$) | 0.9397 | 0.8930 | 0.6618 | 0.8262 | 0.4984 | 0.4336 | 0.6600 | 0.3701 | 0.0000 | 0.7598 |
| **Track A:** `+ NeuralEns4 (lam=0.6)` | 0.9390 | 0.8940 | 0.6931 | 0.8710 | 0.5096 | 0.4222 | 0.6738 | 0.3941 | 0.0000 | 0.7690 |
| **Track A:** `+ D-L1 Network (lock=1)` | 0.9382 | 0.8933 | 0.6949 | 0.8745 | 0.5116 | 0.4219 | 0.6775 | 0.3960 | 0.0000 | 0.7694 |
| **Track A:** `+ FR 3-25 (W=2.0, keep1)` | 0.9373 | 0.8986 | 0.6917 | 0.8787 | 0.5230 | 0.4298 | 0.6842 | 0.4148 | 0.0000 | 0.7730 |
| **Track A:** `+ Formula Guard (P,S,F,Cl,Br,I)` | 0.9415 | 0.9028 | 0.6959 | 0.8787 | 0.5239 | 0.4322 | 0.6850 | 0.4149 | 0.0000 | 0.7764 |
| **Track A:** `+ E180X 1.1` | 0.9422 | 0.9035 | 0.6962 | 0.8837 | 0.5240 | 0.4323 | 0.6850 | 0.4149 | 0.0000 | 0.7768 |
| **Track A Final (`StackA_NoExtLib_8_UNIQ11`)** | **0.9422** | **0.9035** | **0.6962** | **0.8837** | **0.5258** `[0.470, 0.580]` | **0.4323** | **0.6896** | **0.4149** | 0.0000 | **0.7773** |
| **Track B:** `+ Clean ExtLib (0.85/0.75/ov0.95)` | 0.9397 | 0.9097 | 0.7379 | 0.8454 | 0.6644 | 0.6698 | 0.6581 | 0.6673 | 0.5106 | 0.8215 |
| **Track B:** `+ NeuralEns4 (lam=0.4)` | 0.9392 | 0.9137 | 0.7485 | 0.8701 | 0.6662 | 0.6492 | 0.6654 | 0.6789 | 0.5000 | 0.8252 |
| **Track B:** `+ D-L1 Network (lock=1)` | 0.9383 | 0.9114 | 0.7534 | 0.8740 | 0.6698 | 0.6582 | 0.6680 | 0.6797 | 0.5000 | 0.8261 |
| **Track B:** `+ FR 3-25 (W=2.0, keep1)` | 0.9413 | 0.9165 | 0.7453 | 0.8765 | 0.6786 | 0.6517 | 0.6790 | 0.6967 | 0.5000 | 0.8290 |
| **Track B:** `+ Formula Guard` | 0.9413 | 0.9165 | 0.7453 | 0.8765 | 0.6798 | 0.6530 | 0.6808 | 0.6972 | 0.5000 | 0.8293 |
| **Track B:** `+ E180X 1.1` | 0.9417 | 0.9169 | 0.7455 | 0.8815 | 0.6798 | 0.6530 | 0.6808 | 0.6973 | 0.5000 | 0.8295 |
| **Track B Final (`StackB_FullProd_8_UNIQ11`)** | **0.9413** | **0.9165** | **0.7453** | **0.8765** | **0.6816** `[0.632, 0.731]` | **0.6530** | **0.6855** | **0.6972** | **0.5000** | **0.8297** |

- **Track A Recall Gains (`ext_unseen_large`):** `R@1 28.62% -> 43.12%`, `R@5 56.52% -> 64.86%`, `R@25 64.49% -> 69.20%` (`ext_c2 = 0.7170`, `ext_c3 = 0.2834`).
- **Track B Recall Gains (`ext_unseen_large`):** `R@1 28.62% -> 59.06%`, `R@5 56.52% -> 78.26%`, `R@25 64.49% -> 83.33%` (`ext_c2 = 0.7486`, `ext_c3 = 0.5940`, `ext_c4 = 0.5000`).
- *(Note: `submission.ipynb` Stage 6 retains both `E180X 1.1` and `UNIQ 1.1` sequentially.)*

### 10.4 Discarded & Deferred Trials (Verified Negative Results)
1. **`tims_ft3` ICEBERG Simulator (`src/run_tims_ft3_pilot.py`, `work/v2_eval_cache/_tims_ft3_pilot`):** On `120 np_hold + 69 external_delta` (`sub_in` `0.8786 / 0.3138`), `tims_ft3` regressed or flat-lined `np_hold` (`safe_w0.5 = 0.8776`, `safe_w1.0 = 0.8605`, `free_w0.5 = 0.8665`, `ext69 = 0.3302–0.3592`), underperforming standard sharded `GLACIER + ICEBERG`. **Discarded.**
2. **`APRIOR` (`P5-A_APRIOR_*`, 9 LightGBM chemical-prior classifiers):** Across `lam in [0.35, 0.70]`, regressed `LB_PROXY` from `0.7576 -> 0.7512 / 0.7449 / 0.7178` (`np_hold_c3` dropped `0.6586 -> 0.6497 / 0.6017`). **Discarded.**
3. **`NPX` (`P5-B_NPX_*`, 298-dim LightGBM NP probability prior, `auc=0.9938`):** Neither standalone (`LB_PROXY = 0.7575` vs `0.7576`) nor in-stack (`StackA_NoExtLib_7_NPX = 0.7768`, `-0.0002` on `ext`) improved MRR@25 because downstream biological/NP signals were already saturated by `B4+` + `Ranker` + `E180X`. **`NPX` discarded; `E180X 1.1` retained.**
4. **`VT0 + VTLP` (`47.7M` Virtual Natural Products, `P6-B_VT0_*`):** Pool recall on genuinely outside-pool molecules (`ext_c4 = 47`) was only `1/47` (`0/47` in neural top-10!) and `2/120` on `np_hold_c3` (`0/120` in top-10). Appending VT0 fill candidates diluted R@25 and dropped `ext_unseen_large` `0.4816 -> 0.4602` (`np_hold_c3` `0.6586 -> 0.6471`, `LB_PROXY` `0.7576 -> 0.7500`). **Discarded.**
5. **`P5 Tail` (`P4-D_P5Tail_Pilot_c3_ext`, `634.2s` for `167` queries):** Lifted `np_hold_c3` (`+0.0097` -> `0.6683`, `R@25 -> 0.9000`) and `ext_unseen_large` (`+0.0019` on `ext_c3`), adding `+0.0019 LB_PROXY` (`0.7595` vs `0.7576`). Omitted from `submission.ipynb` to protect the Kaggle wall-clock safety margin against ~25 min extra Stage-1 re-runs at full competition scale.

### 10.5 GPU Telemetry & Bottleneck Remediation (`results/gpu_telemetry_summary.json`)
| Stage / Run | GPU | Samples | Mean Util | Std | P10 / P50 / P90 | `<=5%` Frac | Peak VRAM | Mean Power | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `phase3_e1_fp_cache` | 0 / 1 | 44 / 44 | 79.5% / 54.3% | 38.5 / 49.0 | 0 / 99 / 100 · 0 / 97 / 100 | 0.136 / 0.432 | 1,381 / 1,323 MB | 60.4 / 49.9 W | E1 FP bank |
| `phase3_e1_simulators` | 0 / 1 | 1175 / 1175 | 52.5% / 46.8% | 38.9 / 39.1 | 0 / 54 / 100 · 0 / 43 / 100 | 0.250 / 0.306 | 14,087 / 13,605 MB | 54.6 / 47.9 W | Dual-GPU `GLACIER+ICEBERG` |
| `phase3_fused_delta_sims` | 0 / 1 | 153 / 153 | 48.8% / 43.6% | 34.7 / 36.7 | 0 / 45 / 99 · 0 / 41 / 100 | 0.203 / 0.294 | 7,631 / 8,563 MB | 54.6 / 52.4 W | Delta candidates |
| `phase6_vt0_pilot` (after `bits_lut` fix) | 0 | 11 | **71.64%** | 32.35 | **28 / 78 / 98** | **0.0909** | 923 MB | 58.3 W | `333,695` pairs in `10.5s` |
| `phase7_submission_smoke` (full E2E) | 0 / 1 | 577 / 577 | 3.54% / 2.08% | 16.3 / 12.3 | 0 / 0 / 0 · 0 / 0 / 0 | 0.950 / 0.967 | 6,975 / 7,435 MB | 33.1 / 31.3 W | Incl. `547s` CPU GBM fit |
| `phase7_submission_smoke` (active >0%) | 0 / 1 | 35 / 21 | **58.3% / 57.1%** | — | **55 / 100 · 66 / 99** (p50/p90) | — | **6,975 / 7,435 MB** | — | Active GPU bursts only |

- **Critical GPU Utilization Remediation (`bits_lut` On-GPU Unpacking):** Initial VT0 + neural scorer profiling hit an erratic `0% <-> 100%` GPU stall (`le_5pct_frac = 0.9177`) caused by per-chunk CPU `np.unpackbits` + host-to-device float32 FP transfers (`~3.3 GiB` traffic) and eager RDKit `TautomerEnumerator(maxTautomers=64)` on all `333,695` virtual hits. Replacing CPU unpack with a constant `(256, 8)` `bits_lut` tensor on GPU (`torch.uint8` -> unpacked inside CUDA memory) and deferring canonical tautomer deduplication strictly to top-40 surviving hits eliminated host stalling (`le_5pct_frac: 0.9177 -> 0.0909`, `p50=78%, p90=98%`, `10.5s` GPU pass). `submission.ipynb` Stage 4b uses the same `bits_lut` GPU kernel.

### 10.6 Offline Kaggle `submission.ipynb` E2E Verification (`results/submission_smoke_test.json`)
`src/build_submission_notebook.py` compiles a self-contained, zero-`/root/`-path 8-cell [`submission.ipynb`](./submission.ipynb) with explicit pre-flight checks across all 17 Kaggle dataset sources (`CASMI_MAX_RUNTIME_S=36000s`). Executing every cell offline inside `work/smoke_e2e_v2` (**30 unseen molecules**, `166` spectra: `10 ext_unseen_np` + `10 fraghub_unseen` + `10 massbank_unseen`) completed cleanly in **`1,158.39s`** (`19.3 min`) and passed `src/verify_submission.py` **`30/30` rows (`750` valid unique SMILES, `25.00/mol`)**:
- **E2E Unseen Smoke Scores (`results/submission_smoke_test.json`):** **`overall` `MRR@25 = 0.7548` (`R@1 = 70.0%`, `R@5 = 83.33%`, `R@25 = 86.67%`)** — `ext_unseen_np = 0.5144`, `fraghub_unseen = 0.7500`, `massbank_unseen = 1.0000` *(noting production MassBank ExtLib lookup is enabled during `submission.ipynb` inference, vs. withheld on `massbank_unseen` in Track B's `0.6855` leak-free eval)*.
- **Stage Runtime Breakdown & Kaggle Projection:** `preflight 0.32s` + `stage1_e1_pubchem 150.52s` + `stage2_engine2 697.07s` (`1.7s` GPU FPNet + `547.2s` CPU 20-GBM fit) + `stage3_fusion_sims 98.04s` + `stage4a_extlib 13.69s` + `stage4b_neural_scorers 12.27s` + `stage5a_dl1 148.73s` + `stage5b_fr325 11.47s` + `stage6_hygiene_write 23.50s`. Because Engine 2's 20-GBM fit (`547s`), `D-L1` cache build (`~135s`), and model initialization (`~75s`) are fixed one-time costs (`~758s`), conservative linear extrapolation for 400 molecules estimates **`~5,758s` (`~96.0 min`)** — well inside Kaggle's 12-hour GPU quota (`7,435 MB` peak VRAM < `15 GB` T4 limit).

---

## 11. Phase 4: Physics-Aware Multi-View `vNext` Scorers & Zero-Overlap Ablation Audit

### 11.1 `vNext` Architecture & Zero-Stall On-GPU Training (`src/vnext_model.py`, `src/train_vnext_scorer.py`)
- **Physics-Aware Peak & Pairwise Neutral-Loss Transformer:** Replaces discrete 10-octave binary frequencies with 16 log-spaced continuous Fourier features (`0.005–500.0 Da`) for `m/z` and neutral loss, exact mass-defect `sin/cos` embeddings, precursor-normalized `m/z` & squared relative intensity, and a 15-neutral-loss RBF pairwise `|m/z_i - m/z_j|` attention bias (`CH2`, `CH3`, `NH3`, `H2O`, `CO`, `CH4O`, `C2H2O`, `CO2`, `HCOOH`, `SO3`, `HPO3`, `Pentose`, `Deoxyhexose`, `Hexose`, `Glucuronide`), followed by `[CLS]`+attention pooling and a residual molecule tower trained with InfoNCE + BCE + Soft-Tanimoto loss.
- **GPU Bottleneck Remediation:** Eliminated host-to-device batch loop stalls (`gpu_util_mean = 27.94%`, `p50 = 19.0%`, `le_5pct_frac = 0.3695`) by keeping compact fp16 peaks, metadata, CSR molecule->spectrum offsets, and hard-negative pools resident on GPU (`~2.01 GB` base) with 100% vectorized GPU sampling, reaching `p50 = 94.0%` (`le_5pct_frac = 0.0142`) for `vNext-A` and `p50 = 95.0%` (`le_5pct_frac = 0.0086`) for `vNext-B`.

### 11.2 Zero-Overlap Benchmark (`ext_unseen_300`, `N = 271`) & Paired Bootstrap (`results/p4_8_final_audit.json`)
| Configuration | Overall `MRR@25` | `massbank_unseen` (`106`) | `fraghub_unseen` (`100`) | `ext_unseen_np` (`65`) | Non-ExtLib (`174`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `P4-0_full_0512` (Reproduced `0.512`) | `0.6495` | `0.7747` | `0.6226` | `0.4867` | `0.6141` |
| `P4-0` `17_before_vt` | `0.6648` | `0.7870` | `0.6372` | `0.5080` | `0.6233` |
| `P4-1e` (`0.5*vNextA + 0.5*vNextB`, full post) | `0.6770` | `0.8030` | `0.6468` | `0.5181` | — |
| **`P4-2_best_pre_vt` (`ENABLE_NPX=False`, `VT_ENABLE=False`)** | **`0.6843`** | **`0.8093`** | **`0.6586`** | **`0.5199`** | **`0.6379`** |
| **Paired Delta vs `P4-0_full_0512` (95% CI)** | **`+0.0348`** `[+0.0194, +0.0523]` | **`+0.0346`** | **`+0.0360`** | **`+0.0331`** | **`+0.0237`** |

---

## 12. Phase 5: Forensic Verification of Public Notebooks (`0.502` vs `0.522` vs `0.524`) & Stratum-Aware Late Reranking (`P5_CombF`)

### 12.1 Forensic Notebook Comparison (`results/notebook_verification_report.json`)
All 21 `_v66ag_body` lzma+base85-compressed code cells in both public reference notebooks (`nb_xu_0524.ipynb` and `nb_ba_0522.ipynb`) were losslessly expanded and SHA-256 verified (`sha_mismatches = 0`) using `src/audit_notebooks.py` and `.agents/skills/kaggle-notebook-audit`:

1. **`repo_0502` (Existing repo `submission.ipynb`, `0.502` Public LB — Disqualified as LB base):**
   - `_discover_vnext_bundles` searched `/kaggle/input` for un-uploaded `vnext_full_a/b` checkpoints and silently fell back to `0.5*v1 + 0.5*v80`.
   - `ENABLE_NPX=False` and `VT_ENABLE=False` were tuned on a validation panel where ~61% of unseen structures skewed synthetic/non-NP (`fraghub_unseen`), stripping real biological-extract recall (`ext_unseen_np` / `VT0`), and omitted the entire `0.512 -> 0.524` stack (Analog channel, `VT x Analog`, Overlay, `AN2`, `ICE+GL`, `STRAT`).
   - Consequently it scores high on synthetic-heavy local replay (`val_all=0.6777`, `fraghub_unseen=0.6617`) while underperforming by `-0.022` on Kaggle hidden biological extracts (`0.502` vs `0.524` LB).
2. **`banany338/casmi26-v66ag-explained-public-inputs-only` (`0.522` Public LB):**
   - 100% public inputs, zero label leakage, identical through `Cell 33`. However, it contains three regressions relative to `xuchentao_0524`: (a) re-introduces `casmi26-scorer-v2-model` (`0.125`) inside CPU `VT0`; (b) locks Rank 1 in Cell 40 (`ICEGL_KEEP1=True`) even on `nonweak` molecules; and (c) stores `AN2` winners in an **unkeyed global set** `_AN2_SET` (raw SMILES colliding across `molecule_id`) with `AN2_LOSER_TO_END=True` demoting non-AN2 Rank-2 candidates to Rank 25 (`val_all=0.6436`, `val_true_np=0.6338`, `nonweak=0.6308`).
3. **`xuchentao/casmi26-0524-strat-nobg` (`0.524` Public LB — Chosen Base):**
   - Reliable, 100% public inputs, zero leakage, clean `nobg` `VT0` (`x1full 0.50 + v80 0.15`). Remaining flaws diagnosed: (a) 21 obfuscated `_v66ag_lz` cells and missing preflight input check; (b) CPU `VT0` FPNet/neural scoring and sequential single-GPU `ICE+GL`; (c) `_analog_logits` divides by zero when reference std is `0`; (d) crude all-or-nothing `STRAT` rollback discarding beneficial `ICE+GL` Ranks 2–25 isomer reranking on `weak` molecules (`-0.0096` loss on `weak`); and (e) unconditional `formula_consensus` Overlay hurting `nonweak` (`-0.0129`).

### 12.2 Zero-Overlap NP-Aware Benchmark (`ext_unseen_300`, `N = 271` / `1,219` spectra, `massbank_no_val`)
Strict identity-disjoint validation (`106` true natural products: `ext_unseen_np=65`, `massbank_unseen=39`, `fraghub_unseen=2`; strata `weak=107`, `nonweak=164`; with all `1,508` MassBank validation rows removed from MassBank `spectra.parquet`):

| Pipeline | `val_all` | `val_true_np` (`106`) | `val_in_pool` (`194`) | `ext_unseen_np` (`65`) | `ext_c3` (`58`) | `ext_c4` (`77`) | `weak` (`107`) | `nonweak` (`164`) | Paired Δ vs `0.524` (95% CI, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `banany338_0522` | `0.6436` | `0.6338` | `0.6588` | `0.4702` | `0.5294` | `0.6052` | `0.6631` | `0.6308` | `-0.0009` (`p=0.594`) |
| `xuchentao_0524` | `0.6445` | `0.6356` | `0.6627` | `0.4728` | `0.5328` | `0.5986` | `0.6631` | `0.6323` | Reference |
| `P5_CombE` (`corroborated_challenger`) | `0.6570` | **`0.6520`** | **`0.6793`** | **`0.4983`** | **`0.5623`** | `0.6007` | **`0.6727`** | `0.6467` | `+0.0125` `[+0.0043, +0.0224]` (`p=0.0000`) |
| **`P5_CombF` (Promoted Final)** | **`0.6589`** | **`0.6500`** | `0.6767` | **`0.4942`** | **`0.5574`** | **`0.6143`** | **`0.6727`** | **`0.6500`** | **`+0.0145` `[+0.0044, +0.0264]` (`p=0.0035`)** |

*Vs `banany338_0522`: `P5_CombF` achieves `+0.0154` `val_all` (`95% CI [+0.0060, +0.0264]`, `p=0.0000`) and `+0.0162` `val_true_np` (`p=0.0120`), winning every single cohort and stratum (`R@1=58.7%`, `R@5=75.3%`, `R@25=85.2%`). Live notebook late-stage execution (`work/full271_nb_parity`) matched `P5_CombF` to exact `0.0000` delta (`val_all=0.6589`, `val_true_np=0.6500`).*

### 12.3 Complete Phase-5 Experimental Ledger & Negative Results (`results/phase5_trials.json`)
Across `41` documented entries in `results/phase5_trials.json`:
- **Kept Upgrades:**
  1. `E1a_weak_keep1_icegl` (`0.6482`, `+0.0038`, `p=0.0005`): On `weak`, retain `submission_pre_overlay.csv` and run `ICE+GL` with Rank-1 locked (`keep1=True`) instead of `STRAT` discarding Ranks 2–25 (`+0.0096` on `weak`).
  2. `E1d2_nonweak_ov_srcagree` (`0.6545`, `+0.0100`, `p=0.0255`; alternative `E1d_nonweak_ov_corrob` `0.6526`, `+0.0081`): Replace `formula_consensus` Overlay on `nonweak` with strict Rank-1-preserving `source_agreement` (`assert order[0] == 0`), plus `AN2` Rank-2 insertion (`nonweak` only).
  3. `E2c_frag_gluncov_l0.25` (`0.6451`, `+0.0007`, `p=0.023`; `+0.0007` when added cleanly on top of `CombB -> CombF`, `p=0.0035`): Apply `frag_rescore` (`lam=0.25`, numba-accelerated subformula matching) strictly as a fallback on GL-uncovered (`<2` scored candidates) molecules rather than diluting already-covered `ICE+GL` (`CombC`/`CombD` regressed `-0.0029`/`-0.0026` vs `CombA`/`CombB`).
- **Discarded Trials (Evidence-Gated):**
  - `E1b/E1b2` (`an3` on weak: `-0.0001`), `E1c` (keyed AN2 Rank-6 challenger: `true_np -0.0008`), `E1e` (`nonweak keep1=True`: `-0.0015`).
  - `E2a_N1 / H1N1` GLACIER `[M+NH4]+/[M-H2O+H]+` proxy relabelling (`+0.0000` across all 271 benchmark molecules).
  - `E3a_v1_v80_x1full_eq`: Promising isolated Stage-2 gain (`+0.0034`), **rejected in full E2E verification (`src/run_phase5_e3a_e2e.py`, with `p5tail` properly applied)** because `P5_E3a_CombF` scored `0.6584` (`-0.0006` vs 2-scorer `P5_CombF=0.6589`) while adding inference runtime.
  - `E4a_agree_tower` (`+0.0000`) & `E4b_vt_3scorers` (`-0.0001`).
  - `E5a_weak_free_icegl` (`val_all=0.6602` overall, **rejected** by multi-cohort NP gate because `val_true_np` regressed `-0.0011` and `ext_unseen_np` regressed `-0.0019`), `E5b_weak_conc_r1_t0.02/0.05` (`0` swaps triggered), `E6a` rank decay `k=1.5/2.0` (`-0.0045`/`-0.0084`), `E6b` `AN2_TOP_SHARE=0.35/0.65` (`true_np +0.0000`, `p=0.383`).

### 12.4 Clean Packaging, Agent Skills & GPU Telemetry (`results/gpu_telemetry_summary.json`)
- **Rebuilt [`submission.ipynb`](./submission.ipynb):** `1,030,084 bytes` (`< 1,048,576 B` Kaggle limit), `34` cells (`32` code, `0` obfuscated `_v66ag_lz` cells, `Cell 1` preflight `REQUIRED_SOURCES` + offline RDKit check), fork-safe pre-fork `vt_fpnet_sub.py` CUDA subprocess + post-fork CUDA VT0 neural reranking, dual-GPU (`cuda:0` ICE / `cuda:1` GL) + 1-GPU sequential fallback, and postflight invariance audit. Passed `validate_notebook_offline.py`, `N=271` late-stage parity (`0.6589`, exact `+0.0000` diff), and full cell-by-cell offline `smoke24` E2E (`1,365.3s`, `verify_submission PASSED: 24 molecules, 600 valid unique SMILES`, `val_all=0.6146`).
- **Workspace Agent Skills (`.agents/skills/`):** Added `kaggle-notebook-audit`, `casmi-zero-leak-eval`, `gpu-telemetry-guard`, and `kaggle-offline-packaging`.
- **GPU Telemetry:** Continuous `nvidia-smi` monitoring across `phase5_full271_0524` (`1,037` samples, peak `14,965 MB` VRAM), `phase5_e3a_e2e_clean` (peak `6,022 MB`), `phase5_final_nb_parity271_late` (`active_mean=51.58%`, `p90=95.0%`, `active_le_5pct_frac=0.0208`, peak `9,652 MB`), and `phase5_final_nb_smoke24` (peak `7,619 MB`).


## 13. Phase 6: Rebase on the 0.531 Public Pipeline & a Public-LB Factorial on the Neural Rank-1 Swap

### 13.1 Why the method changed
The PR #6 audit (`results/VAL_AUDIT.md`) showed that `ext_unseen_300` does not track the public LB. Phase 6 therefore makes **no decision from a local panel**. Two facts frame every number below:
- The hidden test has 400 molecules and about 1/3 of them are public (from the cap comment in the 0.531 swap cell). One molecule moving from rank 2 to rank 1 is therefore about **0.004**, and differences of ±0.002 are noise.
- alexchilton's public ledger of **231 LB submissions** (`alexchilton/casmi26-0-527-what-moved-the-board-79-arms`) shows that of 79 one-knob arms, 5 gained more than +0.002 and 42 lost. The board moved through **new signals, then guards on where they act** (analog channel → overlay + guarded fusion → KEEP1 → STRAT → 6-model fusion → 12 analog neighbours → neural rank-1 swap).

### 13.2 Base: `sanpier/casmi26-lb-0-531-neural-rank-1-swap` (0.531, +0.011 over our 0.520)
| Step | Public LB |
|---|---:|
| repo PR #5 `P5_CombF` (previous `submission.ipynb`) | 0.520 |
| jnliang e160: STRAT + KEEP1 + six-model isomer fusion (ICEBERG, GLACIER, V10, V9, V7-CrossPhys, V11) | 0.526 |
| + analog channel `TOP_NEIGHBOURS` 8 → 12 | 0.527 |
| + **neural rank-1 swap** on ICE-blind lists (cap 15) | **0.531** |

The swap targets ICE-blind lists, where ICEBERG and GLACIER score no candidate (mostly negative mode). On these lists, a same-formula candidate that **all four** neural scorers rate above the leader becomes rank 1 and the old leader moves to rank 2. Only the 15 lists with the largest agreed z-margin change, and library-matched lists (`library_max ≥ 0.825`) are skipped.

We checked the forks `ozertuu/...-0-531-...` and `mizeroluckygall/casmi26-six-model-fusion-neural-rank-1-swap`: their code cells are identical to sanpier's apart from a final proof cell. `submission.ipynb` is now the 0.531 notebook with two changes:
1. A **report-only preflight cell** (`REQUIRED_SOURCES`, `verify_kaggle_inputs()`). It never raises, so a mount-layout difference cannot break a scoring rerun.
2. The swap cell is **parametrised** (`C2_ARMS = {'a': 15}`). `src/test_phase6_swap.py` runs the scored cell and the patched cell on the same synthetic e160 state (5 seeds × 80/400 molecules) and confirms a **byte-identical** `submission.csv`.

The 22 packed cells stay packed. They are lossless lzma/zlib payloads that are SHA-256-checked before `exec`, and unpacking them (cell 5 alone is 529 KB raw) would exceed Kaggle's 1 MB source limit. `python -m src.decode_notebook_cells submission.ipynb <dir>` writes them out readably. `validate_notebook_offline.py --allow-obfuscated` passes: 942,069 B, preflight present, no local paths.

### 13.3 LB factorial on the swap (`src/build_phase6_variants.py`, `results/phase6_trials.json`)
The swap is the only fresh LB-positive signal, so Phase 6 spends its three submissions on a 2×2 around it. The known corner is a15 / b off = 0.531.

| Arm | Change | Hypothesis | Public LB |
|---|---|---|---:|
| P6-S1 | arm a cap 15 → 30 | Dose-response: does the 4-scorer agreement keep > 50 % precision beyond the top-15 margins? | pending |
| P6-S2 | a15 + **arm b** cap 15 | On ICE-covered lists KEEP1 locks rank 1 even when all four neural scorers and the six-model fused margin prefer a same-formula isomer. Arm b swaps those, **but never on the STRAT weak group**. STRAT exists because late re-rankers hurt that group, and in it the answer is at rank 1 or absent (ishankarnick's probes). | pending |
| P6-S3 | a30 + b15 | Additivity of S1 and S2 | pending |

Robustness: an error in arm b during the scoring rerun drops only arm b (arm a still writes), and an unavailable weak group drops arm b rather than letting it fire unguarded. Any arm-a error keeps the list byte-identical, as in the scored cell.

### 13.4 Negative result: the visible test cannot validate late stages
All 400 visible test molecules map to a unique `enveda-180` train structure (spectral cosine ≥ 0.95, 0 ambiguous). That suggests a free check of the swap. It isn't one. On the 12 molecules that the commit run processes, the early `baseline_submission.csv` has the truth at rank 1 for 11/12, but the final list scores MRR 0.06. The production pools exclude train structures, because the hidden test is novel, so the visible set cannot be ranked correctly by design and says nothing about a late re-ranker.

### 13.5 Execution status (Kaggle queue outage)
Kaggle's GPU queue held every pushed commit run in `QUEUED` for hours, a Kaggle-side problem that has persisted for days. A code submission needs a version that has *run*, so the three arms could not be submitted inside the session. Mitigations tried are logged in `results/phase6_trials.json` (`kaggle_queue_mitigation`):
- Quick Save + submit: rejected with HTTP 400.
- P100 accelerator: retired, mapped back to the same T4 queue.
- `COMMIT_MODE='fast'`: not used, because late cells assert on stage files.
- Slot reallocation: S1 was dropped. Its knob, cap 30, is already measured publicly by `listenj/casmi26-s2cap30`.

The first local reproduction failed on disk: the PubChem prior is over 20 GB zipped. S2 and S3 later ended `CANCEL_ACKNOWLEDGED` without running, so **no arm has an LB score**. The queue bug is now treated as persistent (up to ~12 h per commit). Agents do not push or submit (AGENTS.md rule 7, `.agents/skills/kaggle-queue-outage`); the user runs the committed variants. Adopt an arm only if it beats 0.531 by ≥ 0.004.

### 13.6 Local verification of the arms (200 GB instance, `phase6/local_runs/`)
Inputs (104 GB) were mirrored under `/kaggle/input`. `phase6/scripts/run_local.py` runs `submission.ipynb` in one Jupyter kernel on an N-molecule subset of the visible test. The changed spectrum signature sends the notebook down the **scoring-rerun path** (`IS_RERUN`), which is the path Kaggle scores. The harness snapshots `submission.csv` before the swap cell and replays that cell once per arm (`C2_ARMS`) against the same e160 state. Each variant notebook differs from `submission.ipynb` only in its `C2_ARMS` line, plus the report-only preflight, so these runs cover S1/S2/S3 exactly.

| Run | Molecules | Wall-clock | Result |
|---|---:|---:|---|
| 1 | 80 (seed 0) | 54 min | All cells OK. a15/a30/a15b15/a30b15: **no fire, byte-identical**. All 80 lists are library-guarded (`library_max ≥ 0.825`), because the visible molecules are in the libraries. |
| 2 | same 80 | 53 min | Pre-swap file **byte-identical to run 1** (deterministic). Guarded arms: as run 1. Guard opened (`C2_LIB_GUARD=None`, diagnostic): a fires 1/7, **b has 41/73 lists eligible** (cap 15 binds). Every swap assert passes, and `verify_submission` PASSED. |
| 3 | 120 new (seed 1, disjoint) | 65 min | Guarded arms: no fire, byte-identical. Guard open, no cap: a 2/5 eligible, **b 65/115 eligible**. |

What this does and does not show:
- **Shown:** S1/S2/S3 are crash-safe on the rerun path, deterministic, fail-closed (an unfired arm leaves `submission.csv` byte-identical), and when they fire they write valid lists. Arm b finds a 4-scorer-agreed same-formula challenger on **~57 %** of ICE-covered lists, so on the hidden test the b cap of 15 keeps only the top margins.
- **Not shown: precision.** With the guard open, b's swaps score 4 wins / 0 losses (run 2, cap 15) and 33 / 0 (run 3, all 65). Two reasons make this uninformative. First, before the swap **0 of 200** visible lists have the truth at rank 1 (pools exclude train structures, §13.4), so a swap cannot lose. Second, the neural scorers were trained on `train.parquet`, which contains these enveda-180 spectra, so their agreement is optimistic. **Only the LB can decide S2/S3.**

Engineering findings for reproducers (`phase6/README.md`):
- The whole-dataset endpoint 404s for `dmitriigluzdov/casmi26-fold-safe-fpnet`, while per-file downloads work.
- Kaggle CLI 2.x nests per-file downloads one directory too deep: 230 of 237 v4g files and 20 of 129 PubChem-prior files. The v4g MANIFEST check then fails. `fix_input_layout.py` repairs this.
- The pipeline is CPU-bound: GPU ≤ 5 % in 86–90 % of samples, peak VRAM 11.8 GB, under 15.9 GB of anonymous RAM.
- Runtime is about 32 min + 0.27 min/molecule on 24 vCPUs, so about 2.1 h for 400, against 6.5–8.8 h on Kaggle's 4 vCPUs.

---

## 14. Phase 7 (2026-12-09): why the 0.531 rebase scored 0.519, and four notebook-only hand-offs

Full detail, manual steps and decision rules: [`phase7/README.md`](./phase7/README.md); trial ledger: [`results/phase7_trials.json`](./results/phase7_trials.json).

**14.1 Root cause of 0.519.** The Kaggle kernel `khangtruong1108/submission` (versions 4 and 5, both 0.519) carried the 16-dataset input list of an older notebook. The code was identical to the public 0.531 (44/44 cells present in the repo notebook). Missing: jnliang V7-CrossPhys, V7-xinst, V9, V10, V11 (the e160 six-model fusion and the four voters of the neural rank-1 swap) and ahmedberatozer ICEBERG and GLACIER. The pipeline finishes without them, and the Phase 6 pre-flight only printed. Local runs confirm the dependence: with all inputs the e160 cell scores 80/80 molecules with V10, V9, CP and V11.

**14.2 Fix.** All 25 inputs are pinned in `metadata.kaggle.dataSources` of each ipynb (copied from the public 0.531 notebook that ran them), a **strict** pre-flight raises on a missing input, and each `kernel-metadata.json` has the full list. `check_pinned_inputs.py` passes the five new notebooks and fails the old kernel.

**14.3 Hand-off notebooks** (`submission_1..4.ipynb`): control, arm b (cap 15), a30+b15, a15+b30. See `phase7/README.md`. No LB score exists. Public LB noise: one rank-1 flip ≈ 0.0076.

**14.4 vNext retrain (not shipped).** vNext-A/B retrained from scratch (A diag 0.737 / np 0.684, 79 min; B 0.775 / 0.701, 120 min; GPU p50 98-100 %, ≤5 % idle 0.8-1.7 %). The blend into the primary neural ensemble is implemented and unit-tested, but weights would have to be a Kaggle dataset input. The API gives no dataset version id for the pinned block and the user can only submit notebooks, so it was dropped from the deliverables. Phase 4's own screen put the primary-ensemble gain at ≈ +0.004 on a leaky panel.

**14.5 Local verification** (RTX 3060 12 GB, 7.7-core CPU quota, 62-71 min per 80 molecules): see `results/phase7_trials.json` P7-L1/L2. Execution safety only; the visible test is library-matched, so guarded arms fire nothing and the guard-open diagnostic cannot measure precision.

---

## 15. Phase 8 (2026-12-10): eight bolder hand-offs that change who decides rank 1

Full detail, decision rules and reproduce commands: [`phase8/README.md`](./phase8/README.md); ledger: [`results/phase8_trials.json`](./results/phase8_trials.json).

**15.1 Why.** banany338 publicly tested seven swap knobs on the 0.531 code (cap 20/40, arm b, arm c, guard 0.70/0.95, 3-of-4). All seven scored exactly 0.531, because each moves 1-2 of the ~130 public molecules. Phase 7's `submission_2..4` are the same kind of change and are expected to tie. Phase 8 instead changes *who decides rank 1* on many lists. Every change comes after the six-model e160 fusion, so nothing is re-run, no input is added, and every change fails closed in the scoring rerun.

**15.2 Levers.**
- **UNLOCK**: a new cell re-runs e160's own fusion (`gl_fuse.rerank_multi`, member scores, per-branch weights) over the full top 25 with the scorer block scaled by W. In a two-isomer group the rank prior's z is ±1, so W = 1 can never flip rank 1. That explains why the KEEP1 lock mattered so little on the board. W = 1.5 needs > 83 % weighted scorer agreement and W = 3 needs > 67 %.
- **Uncapped swap**: arms a + b, cap 400.
- **STRAT off.**
- **Weak group in all ionisation modes.**

Notebooks: 5 unlock 1.5 · 6 unlock 3 · 7 swap all · 8 = 5+7 · 9 STRAT off · 10 all in · 11 = 6+7 · 12 weak all modes (`submission/`, built by `src/build_phase8_notebooks.py`). The Phase 7 notebooks moved to `submission/` as well.

**15.3 Local verification** (two 80-molecule rerun-path runs, 44-51 min each, plus an in-process weak-group replay):
- All pipeline cells and 72 tail passes ran with 0 fail-closed markers, and `verify_submission` passed throughout.
- As shipped, 0 visible lists change, because every visible list is library-matched.
- With the guards open, rank 1 changes on 19-36 of 80 lists for unlock and 41-50 for the uncapped swap and its combinations.
- STRAT reverts 60 weak lists but moves rank 1 on only 3, so 9 and 12 are the variants most likely to tie.

Two drafts were discarded:
- swap without the library guard: it flipped 43/80 library-matched leaders as shipped;
- cross-list rank-1 dedup: 0 shared leaders.

Precision cannot be measured locally (§13.4, §13.6). Only the LB decides. Adopt a variant only if it beats `submission_1` by ≥ 0.008.

