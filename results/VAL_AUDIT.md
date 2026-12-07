# Validation Audit: `ext_unseen_300` (N = 271) does not predict the Public LB

**Date:** 2026-12-07 · **Script:** `.agents/skills/casmi-val-leakage-audit/scripts/audit_val_benchmark.py` · **Raw output:** `results/val_audit.json`, `results/val_clean_subset_ids.json`

## TL;DR

The panel used for every decision in PR #3–#5 is dominated by **spectral-library lookup**, not by the
de-novo/re-ranking ability that the hidden Kaggle test rewards. Specifically:

1. **Identical-spectrum leakage:** the benchmark only scrubbed MassBank (`massbank_no_val`). The unfiltered GNPS ExtLib (`casmi26-extlib-gnps-full`, Source A) still contains an essentially *identical* spectrum (correct hit at cosine ≥ 0.99) for **90/271 (33%)** of the panel, and the truth structure for 46%. Both hidden-test proxies (`enveda-np-examples`, `enveda-180`; all timsTOF) have **0%** identical-spectrum hits. ExtLib *can* legitimately help on biological NPs: `enveda-np-examples` gets 55.6% correct hits, all at cosine 0.80–0.99. The panel, though, rewards "find my own recording", which the hidden test cannot offer.
2. **No evidence that local val tracks the LB.** On the post-ExtLib pipelines, where all PR #3–#5 tuning happened, the point estimate is negative: Spearman ρ = −0.67, p ≈ 0.10, n = 7. The points share most of their pipeline and are not independent, so this is weak evidence. It is still the wrong sign for a selection criterion.
3. **Severe distribution shift:** 0% timsTOF (hidden test is 100% timsTOF), collision energy unknown for 79–100% of spectra (test: 0%), median 19–46 peaks/spectrum (test: 230).
4. Late-stage "wins" of +0.001 to +0.015 were selected out of ~40 variants on the same 271 molecules, and the paired-bootstrap p-values are not corrected for this selection. About 99 molecules (36.5%) are pinned at rank 1 by a correct ExtLib hit. The late stack can only affect the rest, so about 172 is an upper bound.

**Implication:** PR #5's `P5_CombF` (+0.0145 local, p = 0.0035) scored **0.520 on the LB, below the 0.524 base**, and PR #3/#4's `0.6843 / 0.6777` local scores became **0.502 on the LB**. Neither outcome is surprising given the findings above. (The −0.004 LB delta may itself be within public-LB noise; what matters is that the local "+0.0145, p = 0.0035" did not predict any LB gain.)

## 1. Local val vs Public LB concordance

| Pipeline | Local `val_all` | Public LB |
|---|---:|---:|
| lineage 01 baseline (0.465 nb) | 0.4369 | 0.465 |
| lineage 02 public (0.466 nb) | 0.4361 | 0.466 |
| lineage 18 before_agree (0.512 nb) | 0.6490 | 0.512 |
| lineage 19 pre_overlay (0.517 nb) | 0.6490 | 0.517 |
| lineage 22 pre_strat (0.521 nb) | 0.6510 | 0.521 |
| xuchentao 0524 final | 0.6445 | **0.524** |
| banany338 0522 | 0.6436 | 0.522 |
| repo PR3/PR4 submission | **0.6777** | 0.502 |
| repo PR5 `P5_CombF` | 0.6589 | 0.520 |

* All 9 points: Spearman +0.21 (p = 0.59), i.e. no signal.
* The 7 post-ExtLib points (where every PR #3–#5 decision was made): Spearman −0.67 (p ≈ 0.10), Kendall −0.49. Of the 20 informative pairs, 5 are ordered the same way by local val and LB. These pairs are not independent, so this is not a formal test, and LB differences of a few thousandths may themselves be within public-LB noise. The conclusion is limited to "no evidence of positive concordance, point estimate negative".
* The 0.465 → 0.512 step is +0.047 on the LB but +0.21 locally. The local gain comes almost entirely from the ExtLib stage (`09_pre_extlib` 0.430 → `10_pre_p5tail` 0.675; `fraghub_unseen` 0.16 → 0.65).

## 2. Leakage through the inference-time spectral libraries

The panel is "public-library molecules **not** in `train.parquet`". The GNPS ExtLib is also 97% non-train (4,887 of 147,414 structures are in train), so the two sets are drawn from the same population and overlap heavily by construction.

Truth-structure overlap (raw or canonical ik14):

| Cohort | n | in GNPS ExtLib (unfiltered) | in full MassBank | in `massbank_no_val` | in FragHub refs |
|---|---:|---:|---:|---:|---:|
| `ext_unseen_np` | 65 | 13 | 23 | 0 | 11 |
| `fraghub_unseen` | 100 | **75** | 0 | 0 | 100 |
| `massbank_unseen` | 106 | **37** | 106 | 0 | 11 |

Emulation of the notebook's ExtLib overlay (verbatim `calc_cosine`, 10 ppm + 0.002 Da precursor window, same polarity, K ≥ 4, TAU = 0.80 → rank 1). The validation rows use the local library (GNPS + `massbank_no_val`); the proxy rows use the Kaggle library (GNPS + full MassBank):

| Query set | n | truth in lib | correct hit ≥ 0.80 | **correct hit ≥ 0.99 (duplicate spectrum)** | wrong hit ≥ 0.80 |
|---|---:|---:|---:|---:|---:|
| val `ext_unseen_np` | 65 | 20.0% | 18.5% | 16.9% | 6.2% |
| val `fraghub_unseen` | 100 | 75.0% | 54.0% | **50.0%** | 21.0% |
| val `massbank_unseen` | 106 | 34.9% | 31.1% | 27.4% | 11.3% |
| **val all** | 271 | 46.1% | **36.5%** | **33.2%** | 13.7% |
| proxy `enveda-180` (300 random mols, timsTOF) | 300 | 0.0% | **0.0%** | 0.0% | 0.3% |
| proxy `enveda-np-examples` (timsTOF NPs) | 250 | 86.0% | 55.6% | 0.0% | 4.4% |

Where the leaked hits come from:
- **fraghub_unseen:** all 54 correct hits come from `MULTIPLEX-SYNTHESIS-LIBRARY` (GNPS). FragHub aggregates GNPS, so these are the same records.
- **massbank_unseen:** the hits come from MassBank sub-libraries (EAWAG, mFam, MLU, NILU) that were re-ingested inside the GNPS ExtLib. Scrubbing `massbank_no_val` therefore did not remove them.

How to read the proxies:
- **The discriminating statistic is the ≥ 0.99 identical-spectrum rate:** 33% on the panel versus 0% on both timsTOF proxies. A new measurement on a different instrument never reproduces a library spectrum at cosine ≥ 0.99. The panel's spectra *are* library records.
- **The `enveda-180` 0% is close to circular, so don't over-read it.** Those molecules are in train, and the GNPS ExtLib is 97% train-disjoint by construction.
- **`enveda-np-examples` shows ExtLib has real value for biological NPs:** 55.6% correct hits, all at cosine 0.80–0.99, mostly from MassBank. The overall ExtLib *hit rate* is therefore not the problem. The problem is that a third of the panel is solved by an identical record, which inflates every pipeline equally and leaves the late-stage comparisons to a small, unrepresentative remainder.

## 3. Distribution shift

| Set | spectra/mol | % CE known | median peaks | instruments |
|---|---:|---:|---:|---|
| public `test.parquet` | 3.03 | 100% | 230 | timsTOF 100% |
| `enveda-np-examples` | 4.71 | 100% | 142 | timsTOF 100% |
| val `ext_unseen_np` | 1.25 | 21% | 46 | Orbitrap / QTOF |
| val `fraghub_unseen` | 1.77 | 0% | 32 | unknown (assumed QTOF) |
| val `massbank_unseen` | 9.07 | 0% | 19 | QTOF / QFT |

Multi-spectrum fusion, CE-aware scorers, and peak-count-sensitive heuristics (e.g. `weak`/`nonweak` strata, `frag_rescore`, ICE+GL) all behave differently on this input than on timsTOF spectra with known CE and ~200 peaks.

## 4. Statistical power and selection

- **Effective N is well below 271.** About 99 molecules (36.5%) get a correct ExtLib rank-1 promotion that the late stack (overlay, AN2, ICE+GL, STRAT, frag) mostly leaves alone. At most about 172 molecules can change, including the 13.7% with a *wrong* ExtLib hit.
- **The gain is a winner's curse.** PR #5 tried about 40 variants on the same molecules and promoted the maximum. The reported gains (+0.0007 to +0.0145) are about 1–4 molecules changing rank. A paired bootstrap on the selected winner does not account for the selection.
- **The LB disagreed.** It measured the promoted `P5_CombF` at −0.004 versus its base.

## 5. Things checked and ruled out

- **Tautomer leniency of the local scorer:** only 2/271 truths have canonical ik14 ≠ raw ik14, so the effect is negligible. (The claim in the old `leakage_traps.md` that the official metric is tautomer-canonical remains **unverified**. Since the difference is tiny, it doesn't matter here.)
- **Panel reproducibility:** the rebuild reproduces exactly N = 271 / 1,219 spectra (65/106/100).
- **Scorer provenance (partially checked):**
  - `casmi-scorer-x1full`: `config_used.json` has `train_path=train.parquet` and `external_paths=[]`, so no external spectra.
  - `casmi26-fr3to25-clean`: `SOURCE.md` and `train_provenance.json` say it was trained on the competition train set only. Public structure DBs (COCONUT, PubChemLite, …) supplied *negatives*, not spectra.
  - **Not checked:** v1, v80, timsTOF, fpnet and v3/v4b rankers (provenance not downloaded). These remain a possible second source of inflation.

## 6. Recommendations

1. **Stop using `ext_unseen_300` `val_all` for decisions.** If you keep using it, fix it in two ways:
   - **Primary scrub (realistic):** from every inference-time library (GNPS ExtLib Source A, MassBank, ExtLib2), remove only the reference spectra with cosine ≥ 0.99 to a panel spectrum. Legitimate 0.80–0.99 cross-instrument matches stay in, as they would on the hidden test.
   - **Pessimistic variant:** the 146-molecule clean subset (`results/val_clean_subset_ids.json`: 69 MB / 52 ext / 25 FH), where every same-ik14 entry is absent. This also removes legitimate hits, so it will make ExtLib look useless. Use it for late-stage comparisons, not to judge ExtLib.
2. **Build a timsTOF panel that matches the hidden test:** an identity-disjoint hold-out from `enveda-180` + `enveda-np-examples` (`casmi26-natural-product-panel-benchmark/casmi26-identity-disjoint-validation-folds` already provides folds). Use only fold-safe scorers (`casmi26-fold-safe-fpnet`), because public scorers trained on all of `train.parquet` will have seen the hold-out. Caveat: a train hold-out gets almost no ExtLib signal (the GNPS ExtLib is 97% train-disjoint), so it will understate ExtLib's value. Judge ExtLib separately, for example on `enveda-np-examples` against MassBank.
3. **Treat changes under about ±0.01 on any panel of a few hundred molecules as noise** unless they are pre-registered (one hypothesis, one test) or confirmed on a second, independent panel.
4. **Use public LB history as a sanity check.** A new panel should rank the known lineage (0.465 < 0.512 < 0.517 < 0.521 < 0.524 and 0.502 < 0.522) in LB order before anyone trusts it.
