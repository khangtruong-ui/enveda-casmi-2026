"""Leak-free Phase-4 Benchmark Suite & Exact Competition Evaluator.

Builds Panel A (`ext_unseen_300`: 100% zero inchikey14 overlap with train.parquet) from:
  - ext_unseen_np (external_delta.parquet)
  - massbank_unseen (MassBank harmonized)
  - fraghub_unseen (FragHub novel refs)

Also creates:
  - smoke24 (24-molecule fast pilot subset, 8 per cohort)
  - massbank_no_val/spectra.parquet (leakage-free MassBank with val ik14s removed)
  - Exact competition MRR@25 evaluator (canonical tautomer-free IK14 deduplication)
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

TEST_ADDUCTS = {
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M+Cl]-",
}

ADDUCT_DELTAS = {
    "[M+H]+": (1.007276466812, 1),
    "[M-H]-": (-1.007276466812, -1),
    "[M+CH2O2-H]-": (44.998201, -1),
    "[M+Na]+": (22.989220702, 1),
    "[M+NH4]+": (18.033825553, 1),
    "[M+K]+": (38.963158, 1),
    "[M+Cl]-": (34.969402, -1),
}

_TAUT = rdMolStandardize.TautomerEnumerator()


def canonical_ik14(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        mol = _TAUT.Canonicalize(mol)
        ik = Chem.MolToInchiKey(mol)[:14]
        return ik if len(ik) == 14 else None
    except Exception:
        return None


def raw_ik14(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        ik = Chem.MolToInchiKey(mol)[:14]
        return ik if len(ik) == 14 else None
    except Exception:
        return None


def neutral_mass_from_adduct(prec_mz: float, adduct: str) -> float:
    d = ADDUCT_DELTAS.get(adduct)
    if d is None:
        return float("nan")
    return float(prec_mz) - d[0]


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> List[float]:
    if len(vals) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def score_predictions(
    preds_by_mid: Dict[str, List[str]],
    gt_df: pd.DataFrame,
    use_canonical_ik14: bool = True,
) -> dict:
    """Compute exact MRR@25, R@1, R@5, R@25 overall, by cohort, and by regime."""
    ik_fn = canonical_ik14 if use_canonical_ik14 else raw_ik14
    cache_path = REPO_ROOT / "work" / "phase4_eval" / "canonical_ik14_cache.json"
    ik_cache: Dict[str, Optional[str]] = {}
    if use_canonical_ik14 and cache_path.is_file():
        try:
            ik_cache = json.loads(cache_path.read_text())
        except Exception:
            ik_cache = {}
    initial_size = len(ik_cache)

    def get_ik(s: str) -> Optional[str]:
        if s not in ik_cache:
            ik_cache[s] = ik_fn(s)
        return ik_cache[s]

    rrs = []
    r1s = []
    r5s = []
    r25s = []
    cohorts = gt_df["cohort"].tolist()
    regimes = gt_df["regime"].tolist()

    for row in gt_df.itertuples(index=False):
        mid = str(row.molecule_id)
        truth_keys = {str(row.truth_ik14)}
        if getattr(row, "truth_score_key", None):
            truth_keys.add(str(row.truth_score_key))

        cands = preds_by_mid.get(mid, [])
        seen: Set[str] = set()
        dedup: List[str] = []
        for smi in cands:
            k = get_ik(smi)
            if not k or k in seen:
                continue
            seen.add(k)
            dedup.append(k)
            if len(dedup) >= 25:
                break

        rank = None
        for idx, k in enumerate(dedup, 1):
            if k in truth_keys:
                rank = idx
                break
        if rank is not None:
            rrs.append(1.0 / rank)
            r1s.append(1.0 if rank == 1 else 0.0)
            r5s.append(1.0 if rank <= 5 else 0.0)
            r25s.append(1.0)
        else:
            rrs.append(0.0)
            r1s.append(0.0)
            r5s.append(0.0)
            r25s.append(0.0)

    if use_canonical_ik14 and len(ik_cache) > initial_size:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_cache = cache_path.with_suffix(".tmp")
        tmp_cache.write_text(json.dumps(ik_cache))
        tmp_cache.replace(cache_path)

    rr_arr = np.asarray(rrs, dtype=np.float64)
    r1_arr = np.asarray(r1s, dtype=np.float64)
    r5_arr = np.asarray(r5s, dtype=np.float64)
    r25_arr = np.asarray(r25s, dtype=np.float64)

    def _agg(mask: np.ndarray) -> dict:
        if not mask.any():
            return {"n": 0, "mrr25": 0.0, "mrr25_ci95": [0.0, 0.0], "r1": 0.0, "r5": 0.0, "r25": 0.0}
        return {
            "n": int(mask.sum()),
            "mrr25": round(float(rr_arr[mask].mean()), 4),
            "mrr25_ci95": _bootstrap_ci(rr_arr[mask]),
            "r1": round(float(r1_arr[mask].mean()), 4),
            "r5": round(float(r5_arr[mask].mean()), 4),
            "r25": round(float(r25_arr[mask].mean()), 4),
        }

    out = {
        "overall": _agg(np.ones(len(gt_df), dtype=bool)),
        "by_cohort": {c: _agg(np.array([x == c for x in cohorts])) for c in sorted(set(cohorts))},
        "by_regime": {r: _agg(np.array([x == r for x in regimes])) for r in sorted(set(regimes))},
    }
    return out


def evaluate_submission(sub_csv: Path, gt_parquet: Path) -> dict:
    sub = pd.read_csv(sub_csv, dtype=str, keep_default_na=False)
    gt = pd.read_parquet(gt_parquet)
    preds = {
        str(m): [x for x in str(s).split(";") if x]
        for m, s in zip(sub["molecule_id"], sub["smiles"])
    }
    res = score_predictions(preds, gt, use_canonical_ik14=True)
    # Add pool recall ceilings from GT
    res["pool_recall_ceiling"] = {
        "in_e1_pool": round(float(gt["in_e1_pool"].mean()), 4),
        "in_e2_pool": round(float(gt["in_e2_pool"].mean()), 4),
        "in_e1_or_e2": round(float((gt["in_e1_pool"] | gt["in_e2_pool"]).mean()), 4),
        "in_pubchem_or_pool": round(float((gt["in_e1_pool"] | gt["in_e2_pool"] | gt["in_pubchem"]).mean()), 4),
    }
    return res


def build_benchmark(out_dir: Path, seed: int = 42) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = json.loads((REPO_ROOT / "work" / "phase4_asset_paths.json").read_text())

    comp_dir = Path(paths["competition"])
    repro_dir = Path(paths["repro_assets"])
    pop_dir = Path(paths["pop_prior"])
    pc_tier_dir = Path(paths["pubchem_tier"])
    np_know_dir = Path(paths["np_knowledge"])
    mb_dir = Path(paths["extlib_massbank"])
    fh_dir = Path(paths["fraghub_novel"])

    # 1. Load ALL train.parquet inchikey14s for strict zero-overlap guard
    print("[1/5] Loading train.parquet inchikey14s...", flush=True)
    tr_tbl = pq.read_table(comp_dir / "train.parquet", columns=["inchikey14"]).to_pandas()
    train_iks: Set[str] = set(tr_tbl["inchikey14"].dropna().astype(str))
    # Also include train_structs.parquet keys if present
    ts_path = repro_dir / "casmi26-v2-pool" / "train_structs.parquet"
    if ts_path.is_file():
        ts_df = pd.read_parquet(ts_path, columns=["key", "inchikey14"])
        train_iks.update(ts_df["key"].dropna().astype(str))
        train_iks.update(ts_df["inchikey14"].dropna().astype(str))
    print(f"  train_iks={len(train_iks):,}", flush=True)

    # 2. Load E1/E2 pool keys and PubChem 106M index for regime classification
    print("[2/5] Loading E1/E2 pool keys & PubChem 106M mmap...", flush=True)
    pm = pd.read_parquet(repro_dir / "casmi26-v2-pool" / "pool_meta.parquet", columns=["key"])
    e1_keys: Set[str] = set(pm["key"].dropna().astype(str))

    e2_keys: Set[str] = set()
    for pkl_p in [
        repro_dir / "coconut-casmi26-candidates" / "coco_meta.pkl",
        repro_dir / "casmi-chebi-lmsd-structures" / "bio_meta.pkl",
        repro_dir / "casmi26-pubchemlite-cc0-candidate-fingerprints" / "pubchemlite_meta.pkl",
    ]:
        if pkl_p.is_file():
            meta_d = pickle.load(open(pkl_p, "rb"))
            e2_keys.update(str(k) for k in meta_d["keys"])
    e2_keys.update(train_iks)

    pc_mass = np.load(pc_tier_dir / "pc_mass.npy", mmap_mode="r")
    pc_ik14 = np.load(pop_dir / "pc_ik14.npy", mmap_mode="r")

    def in_pubchem_window(target_mass: float, ik14: str) -> bool:
        lo = int(np.searchsorted(pc_mass, target_mass * (1.0 - 15e-6), side="left"))
        hi = int(np.searchsorted(pc_mass, target_mass * (1.0 + 15e-6), side="right"))
        if hi <= lo:
            return False
        raw_hits = pc_ik14[lo:hi]
        target_b = ik14.encode("ascii", errors="ignore")
        return bool(np.any(raw_hits == target_b))

    # 3. Collect 3 zero-overlap cohorts
    seen_iks: Set[str] = set()
    records: List[dict] = []  # spectrum rows
    gt_rows: List[dict] = []

    def add_molecule(mid: str, cohort: str, smi: str, specs: List[dict], target_mass: float, sk_hint: Optional[str] = None) -> bool:
        ik_raw = raw_ik14(smi)
        ik_can = canonical_ik14(smi)
        if not ik_raw or not ik_can:
            return False
        if ik_raw in train_iks or ik_can in train_iks or (sk_hint and sk_hint in train_iks):
            return False
        if ik_can in seen_iks or ik_raw in seen_iks:
            return False
        seen_iks.add(ik_can)
        seen_iks.add(ik_raw)

        in_e1 = (ik_can in e1_keys) or (ik_raw in e1_keys)
        in_e2 = (ik_can in e2_keys) or (ik_raw in e2_keys)
        in_pc = in_pubchem_window(target_mass, ik_raw) or in_pubchem_window(target_mass, ik_can)
        if in_e1 or in_e2:
            regime = "ext_c2"
        elif in_pc:
            regime = "ext_c3"
        else:
            regime = "ext_c4"

        for s_idx, sp in enumerate(specs):
            records.append(
                {
                    "molecule_id": mid,
                    "spectrum_id": f"{mid}_sp{s_idx}",
                    "ms2_mzs": np.asarray(sp["mz"], dtype=np.float64).tolist(),
                    "ms2_normalized_intensities": np.asarray(sp["it"], dtype=np.float64).tolist(),
                    "base_peak_intensity": 10000.0,
                    "adduct": str(sp["adduct"]),
                    "ionization_mode": "positive" if sp["mode"] > 0 else "negative",
                    "instrument_type": str(sp.get("instrument", "timsTOF")),
                    "precursor_mz": float(sp["prec"]),
                    "collision_energy_ev": [float(sp["ce"])] if np.isfinite(sp.get("ce", np.nan)) else [],
                }
            )
        gt_rows.append(
            {
                "molecule_id": mid,
                "truth_ik14": ik_can,
                "truth_score_key": ik_raw,
                "truth_smiles": smi,
                "cohort": cohort,
                "regime": regime,
                "in_e1_pool": bool(in_e1),
                "in_e2_pool": bool(in_e2),
                "in_pubchem": bool(in_pc),
                "target_mass": float(target_mass),
                "n_spectra": len(specs),
            }
        )
        return True

    # 3A: external_delta.parquet (~69)
    print("[3/5] Collecting ext_unseen_np, massbank_unseen, fraghub_unseen...", flush=True)
    df_ext = pd.read_parquet(np_know_dir / "external_reference_spectra" / "external_delta.parquet")
    df_ext = df_ext[(~df_ext["in_train_structure"]) & df_ext["adduct"].isin(TEST_ADDUCTS)].copy()
    for sk, grp in df_ext.groupby("scorer_key", sort=True):
        smi0 = str(grp["smiles"].iloc[0])
        specs, masses = [], []
        for _, r in grp.iloc[:12].iterrows():
            ad = str(r["adduct"])
            prec = float(r["precursor_mz"])
            nm = neutral_mass_from_adduct(prec, ad)
            if not np.isfinite(nm) or nm <= 0:
                continue
            mz_a = np.asarray(r["ms2_mzs"], dtype=np.float64)
            it_a = np.asarray(r["ms2_normalized_intensities"], dtype=np.float64)
            if len(mz_a) < 3 or it_a.max() <= 0:
                continue
            it_a = it_a / it_a.max()
            masses.append(nm)
            pol = 1 if str(r["ionization_mode"]).lower().startswith("pos") else -1
            ce = float(r["collision_energy_ev"]) if pd.notna(r["collision_energy_ev"]) else np.nan
            specs.append(
                dict(mz=mz_a, it=it_a, mode=pol, adduct=ad, prec=prec, ce=ce, instrument=str(r["instrument_type"]))
            )
        if specs:
            add_molecule(f"ext_{sk}", "ext_unseen_np", smi0, specs, float(np.median(masses)), sk_hint=str(sk))

    # 3B: MassBank harmonized (up to 120)
    mb = pd.read_parquet(mb_dir / "spectra.parquet")
    mb["adduct_norm"] = mb["adduct"].replace(
        {
            "[M+HCOO]-": "[M+CH2O2-H]-",
            "[M+CH3COO]-": "[M+C2H4O2-H]-",
            "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
        }
    )
    mb["ik14"] = mb["inchikey"].astype(str).str[:14]
    mb_sub = mb[
        (~mb["ik14"].isin(train_iks))
        & mb["adduct_norm"].isin(TEST_ADDUCTS)
        & mb["exact_mass"].between(180.0, 600.0)
        & (mb["num_peaks"] >= 4)
    ].copy()
    mb_iks = sorted(mb_sub["ik14"].unique().tolist())
    rng_mb = np.random.default_rng(seed + 101)
    rng_mb.shuffle(mb_iks)
    mb_by_ik = {k: g for k, g in mb_sub.groupby("ik14", sort=False)}
    mb_added = 0
    val_mb_raw_iks: Set[str] = set()
    for ik in mb_iks:
        if mb_added >= 120:
            break
        grp = mb_by_ik[ik]
        smi0 = str(grp["smiles"].iloc[0])
        specs, masses = [], []
        for _, r in grp.iloc[:12].iterrows():
            ad = str(r["adduct_norm"])
            prec = float(r["precursor_mz"])
            nm = neutral_mass_from_adduct(prec, ad)
            em = float(r["exact_mass"])
            if not np.isfinite(nm) or nm <= 0 or abs(nm - em) / max(em, 1.0) * 1e6 > 20.0:
                continue
            mz_a = np.asarray(r["mzs"], dtype=np.float64)
            it_a = np.asarray(r["intensities"], dtype=np.float64)
            if len(mz_a) < 4 or it_a.max() <= 0:
                continue
            it_a = it_a / it_a.max()
            masses.append(nm)
            pol = 1 if str(r["ion_mode"]).upper().startswith("POS") else -1
            specs.append(
                dict(mz=mz_a, it=it_a, mode=pol, adduct=ad, prec=prec, ce=np.nan, instrument=str(r["instrument_type"]))
            )
        if specs and add_molecule(f"mb_{ik}", "massbank_unseen", smi0, specs, float(np.median(masses)), sk_hint=ik):
            mb_added += 1
            val_mb_raw_iks.add(ik)

    # 3C: FragHub novel refs (up to 100)
    fh_meta = pd.read_parquet(fh_dir / "meta.parquet")
    fh_peaks = np.load(fh_dir / "peaks.npz")
    fh_mz, fh_it, fh_off = fh_peaks["flat_mz"], fh_peaks["flat_it"], fh_peaks["offsets"]
    fh_meta["row_idx"] = np.arange(len(fh_meta), dtype=np.int64)
    fh_sub = fh_meta[
        (~fh_meta["inchikey14"].astype(str).isin(train_iks))
        & (fh_meta["npeaks"] >= 4)
        & fh_meta["precursor_mz"].between(180.0, 600.0)
    ]
    fh_iks = sorted(fh_sub["inchikey14"].astype(str).unique().tolist())
    rng_fh = np.random.default_rng(seed + 202)
    sample_pool_iks = rng_fh.choice(fh_iks, size=min(2500, len(fh_iks)), replace=False).tolist()
    fh_by_ik = {k: g for k, g in fh_sub[fh_sub["inchikey14"].astype(str).isin(set(sample_pool_iks))].groupby("inchikey14", sort=False)}
    proton = 1.00727645217
    fh_added = 0
    for ik in sample_pool_iks:
        if fh_added >= 100:
            break
        grp = fh_by_ik.get(ik)
        if grp is None:
            continue
        smi0 = str(grp["smiles"].iloc[0])
        mol0 = Chem.MolFromSmiles(smi0)
        if mol0 is None:
            continue
        em = float(Descriptors.ExactMolWt(mol0))
        if not (180.0 <= em <= 600.0):
            continue
        specs = []
        for _, r in grp.iloc[:12].iterrows():
            pol = 1 if str(r["ionmode"]).lower().startswith("pos") else -1
            ad = "[M+H]+" if pol > 0 else "[M-H]-"
            prec = float(r["precursor_mz"])
            exp_prec = em + (proton if pol > 0 else -proton)
            if abs(prec - exp_prec) / exp_prec * 1e6 > 10.0:
                continue
            ridx = int(r["row_idx"])
            a, b = int(fh_off[ridx]), int(fh_off[ridx + 1])
            if b - a < 4:
                continue
            mz_a = np.asarray(fh_mz[a:b], dtype=np.float64)
            it_a = np.asarray(fh_it[a:b], dtype=np.float64)
            if it_a.max() <= 0:
                continue
            it_a = it_a / it_a.max()
            specs.append(dict(mz=mz_a, it=it_a, mode=pol, adduct=ad, prec=prec, ce=np.nan, instrument="QTOF"))
        if specs and add_molecule(f"fh_{ik}", "fraghub_unseen", smi0, specs, em, sk_hint=ik):
            fh_added += 1

    # 4. Save ext_unseen_300 + smoke24
    print("[4/5] Writing ext_unseen_300 & smoke24 parquets + sample submissions...", flush=True)
    test_df = pd.DataFrame(records)
    gt_df = pd.DataFrame(gt_rows)
    sample_df = pd.DataFrame({"molecule_id": gt_df["molecule_id"], "smiles": "C"})

    test_df.to_parquet(out_dir / "ext_unseen_test.parquet", index=False)
    gt_df.to_parquet(out_dir / "ext_unseen_ground_truth.parquet", index=False)
    sample_df.to_csv(out_dir / "ext_unseen_sample_submission.csv", index=False)

    # Deterministic smoke24 (8 per cohort, covering c2/c3/c4)
    smoke_mids: List[str] = []
    for coh in ("ext_unseen_np", "massbank_unseen", "fraghub_unseen"):
        sub_gt = gt_df[gt_df["cohort"] == coh]
        picked: List[str] = []
        for reg in ("ext_c4", "ext_c3", "ext_c2"):
            cand = sub_gt[sub_gt["regime"] == reg]["molecule_id"].tolist()
            picked.extend(cand[: (2 if reg != "ext_c2" else 4)])
        for m in sub_gt["molecule_id"].tolist():
            if len(picked) >= 8:
                break
            if m not in picked:
                picked.append(m)
        smoke_mids.extend(picked[:8])

    smoke_set = set(smoke_mids)
    gt_df[gt_df["molecule_id"].isin(smoke_set)].to_parquet(out_dir / "smoke24_ground_truth.parquet", index=False)
    test_df[test_df["molecule_id"].isin(smoke_set)].to_parquet(out_dir / "smoke24_test.parquet", index=False)
    sample_df[sample_df["molecule_id"].isin(smoke_set)].to_csv(out_dir / "smoke24_sample_submission.csv", index=False)

    # 5. Create leakage-free MassBank (drop all val_mb_raw_iks and gt truth_ik14s)
    print("[5/5] Writing leakage-free massbank_no_val/spectra.parquet...", flush=True)
    drop_iks = val_mb_raw_iks | set(gt_df["truth_ik14"]) | set(gt_df["truth_score_key"])
    mb_clean = mb[~mb["ik14"].isin(drop_iks)].drop(columns=["adduct_norm", "ik14"])
    mb_out = out_dir / "massbank_no_val"
    mb_out.mkdir(parents=True, exist_ok=True)
    mb_clean.to_parquet(mb_out / "spectra.parquet", index=False)

    summary = {
        "n_molecules": int(len(gt_df)),
        "n_spectra": int(len(test_df)),
        "by_cohort": gt_df["cohort"].value_counts().to_dict(),
        "by_regime": gt_df["regime"].value_counts().to_dict(),
        "in_e1_pool": int(gt_df["in_e1_pool"].sum()),
        "in_e2_pool": int(gt_df["in_e2_pool"].sum()),
        "in_pubchem": int(gt_df["in_pubchem"].sum()),
        "massbank_dropped_rows": int(len(mb) - len(mb_clean)),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "phase4_eval")
    ap.add_argument("--score", type=Path, default=None)
    ap.add_argument("--gt", type=Path, default=None)
    args = ap.parse_args()

    if args.build:
        build_benchmark(args.out_dir)
    if args.score is not None:
        gt = args.gt or (args.out_dir / "ext_unseen_ground_truth.parquet")
        res = evaluate_submission(args.score, gt)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
