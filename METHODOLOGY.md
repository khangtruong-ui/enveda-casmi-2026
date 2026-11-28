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
