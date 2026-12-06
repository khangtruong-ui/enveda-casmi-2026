"""Leak-free Phase-5 Benchmark Suite, NP-Aware Evaluator & Paired Bootstrap.

Extends Phase 4's `ext_unseen_300` (100% zero overlap with train.parquet) by:
  - Adding `is_true_np` (ext_unseen_np OR in natural_products.parquet OR in COCONUT)
    so biological natural-product gains are never obscured by synthetic MassBank drugs.
  - Reporting val_all, val_true_np, val_in_pool (ext_c2 + ext_c3), ext_c4, cohorts,
    regimes, weak vs nonweak strata (when weak_ids provided), and pool recall ceilings.
  - Providing 2,000-resample paired bootstrap comparisons (95% CI, p_le_0).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase4_benchmark import (
    build_benchmark as _build_p4_benchmark,
    canonical_ik14,
    raw_ik14,
    score_predictions,
)


def _bootstrap_delta(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap of mean(a - b) across aligned molecules."""
    if len(a) == 0:
        return {"n": 0, "a_mean": 0.0, "b_mean": 0.0, "delta": 0.0, "ci95": [0.0, 0.0], "p_le_0": 1.0}
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    return {
        "n": int(len(diff)),
        "ref_mrr25": round(float(b.mean()), 4),
        "new_mrr25": round(float(a.mean()), 4),
        "delta": round(float(diff.mean()), 4),
        "delta_ci95": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
        "p_le_0": round(float(np.mean(boot <= 0.0)), 4),
    }


def build_phase5_benchmark(out_dir: Path, seed: int = 42) -> None:
    """Build ext_unseen_300 + smoke24 + massbank_no_val, enriched with `is_true_np`."""
    _build_p4_benchmark(out_dir, seed=seed)
    paths = json.loads((REPO_ROOT / "work" / "phase5_asset_paths.json").read_text())
    repro_dir = Path(paths["repro_assets"])
    np_know_dir = Path(paths["np_knowledge"])

    # Load COCONUT keys + natural_products.parquet ik14s
    np_keys: Set[str] = set()
    coco_pkl = repro_dir / "coconut-casmi26-candidates" / "coco_meta.pkl"
    if coco_pkl.is_file():
        meta_d = pickle.load(open(coco_pkl, "rb"))
        np_keys.update(str(k) for k in meta_d.get("keys", []))

    np_pq = np_know_dir / "natural_products.parquet"
    if np_pq.is_file():
        np_df = pd.read_parquet(np_pq)
        for col in ("inchikey14", "ik14", "key", "scorer_key"):
            if col in np_df.columns:
                np_keys.update(np_df[col].dropna().astype(str).str[:14])
        if "inchikey" in np_df.columns:
            np_keys.update(np_df["inchikey"].dropna().astype(str).str[:14])

    for gt_name in ("ext_unseen_ground_truth.parquet", "smoke24_ground_truth.parquet"):
        gt_p = out_dir / gt_name
        gt_df = pd.read_parquet(gt_p)
        is_np = (
            (gt_df["cohort"] == "ext_unseen_np")
            | gt_df["truth_ik14"].astype(str).isin(np_keys)
            | gt_df["truth_score_key"].astype(str).isin(np_keys)
        )
        gt_df["is_true_np"] = is_np.astype(bool)
        gt_df.to_parquet(gt_p, index=False)

    gt_full = pd.read_parquet(out_dir / "ext_unseen_ground_truth.parquet")
    summary_p = out_dir / "benchmark_summary.json"
    summary = json.loads(summary_p.read_text()) if summary_p.is_file() else {}
    summary["is_true_np_count"] = int(gt_full["is_true_np"].sum())
    summary["is_true_np_by_cohort"] = gt_full.groupby("cohort")["is_true_np"].sum().astype(int).to_dict()
    summary_p.write_text(json.dumps(summary, indent=2) + "\n")
    print("[phase5_bench] enriched with is_true_np:", summary["is_true_np_count"], summary["is_true_np_by_cohort"], flush=True)


def _per_molecule_metrics(sub_csv: Path, gt_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    sub = pd.read_csv(sub_csv, dtype=str, keep_default_na=False)
    preds = {str(m): [x for x in str(s).split(";") if x] for m, s in zip(sub["molecule_id"], sub["smiles"])}
    cache_path = REPO_ROOT / "work" / "phase4_eval" / "canonical_ik14_cache.json"
    ik_cache: Dict[str, Optional[str]] = {}
    if cache_path.is_file():
        try:
            ik_cache = json.loads(cache_path.read_text())
        except Exception:
            ik_cache = {}
    init_sz = len(ik_cache)

    def get_ik(s: str) -> Optional[str]:
        if s not in ik_cache:
            ik_cache[s] = canonical_ik14(s)
        return ik_cache[s]

    rr, r1, r5, r25 = [], [], [], []
    for row in gt_df.itertuples(index=False):
        mid = str(row.molecule_id)
        truth_keys = {str(row.truth_ik14)}
        if getattr(row, "truth_score_key", None):
            truth_keys.add(str(row.truth_score_key))
        seen: Set[str] = set()
        dedup: List[str] = []
        for smi in preds.get(mid, []):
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
        rr.append(1.0 / rank if rank is not None else 0.0)
        r1.append(1.0 if rank == 1 else 0.0)
        r5.append(1.0 if (rank is not None and rank <= 5) else 0.0)
        r25.append(1.0 if rank is not None else 0.0)

    if len(ik_cache) > init_sz:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ik_cache))
        tmp.replace(cache_path)

    return {
        "rr": np.asarray(rr, dtype=np.float64),
        "r1": np.asarray(r1, dtype=np.float64),
        "r5": np.asarray(r5, dtype=np.float64),
        "r25": np.asarray(r25, dtype=np.float64),
    }


def _agg_mask(m: Dict[str, np.ndarray], mask: np.ndarray) -> dict:
    if not mask.any():
        return {"n": 0, "mrr25": 0.0, "r1": 0.0, "r5": 0.0, "r25": 0.0}
    return {
        "n": int(mask.sum()),
        "mrr25": round(float(m["rr"][mask].mean()), 4),
        "r1": round(float(m["r1"][mask].mean()), 4),
        "r5": round(float(m["r5"][mask].mean()), 4),
        "r25": round(float(m["r25"][mask].mean()), 4),
    }


def evaluate_phase5(
    sub_csv: Path,
    gt_parquet: Path,
    weak_ids: Optional[Set[str]] = None,
) -> dict:
    gt = pd.read_parquet(gt_parquet)
    m = _per_molecule_metrics(sub_csv, gt)
    n = len(gt)
    ones = np.ones(n, dtype=bool)
    is_np = gt["is_true_np"].to_numpy(bool) if "is_true_np" in gt.columns else (gt["cohort"] == "ext_unseen_np").to_numpy(bool)
    in_pool = gt["regime"].isin(["ext_c2", "ext_c3"]).to_numpy(bool)
    out = {
        "val_all": _agg_mask(m, ones),
        "val_true_np": _agg_mask(m, is_np),
        "val_non_np": _agg_mask(m, ~is_np),
        "val_in_pool": _agg_mask(m, in_pool),
        "by_cohort": {c: _agg_mask(m, (gt["cohort"] == c).to_numpy(bool)) for c in sorted(gt["cohort"].unique())},
        "by_regime": {r: _agg_mask(m, (gt["regime"] == r).to_numpy(bool)) for r in sorted(gt["regime"].unique())},
        "pool_recall_ceiling": {
            "in_e1_pool": round(float(gt["in_e1_pool"].mean()), 4),
            "in_e2_pool": round(float(gt["in_e2_pool"].mean()), 4),
            "in_e1_or_e2": round(float((gt["in_e1_pool"] | gt["in_e2_pool"]).mean()), 4),
            "in_pubchem_or_pool": round(float((gt["in_e1_pool"] | gt["in_e2_pool"] | gt["in_pubchem"]).mean()), 4),
        },
    }
    if weak_ids is not None:
        w_mask = gt["molecule_id"].astype(str).isin(weak_ids).to_numpy(bool)
        out["by_stratum"] = {
            "weak": _agg_mask(m, w_mask),
            "nonweak": _agg_mask(m, ~w_mask),
        }
    return out


def paired_compare(
    cand_csv: Path,
    ref_csv: Path,
    gt_parquet: Path,
    weak_ids: Optional[Set[str]] = None,
    n_boot: int = 2000,
) -> dict:
    gt = pd.read_parquet(gt_parquet)
    mc = _per_molecule_metrics(cand_csv, gt)
    mr = _per_molecule_metrics(ref_csv, gt)
    is_np = gt["is_true_np"].to_numpy(bool) if "is_true_np" in gt.columns else (gt["cohort"] == "ext_unseen_np").to_numpy(bool)
    in_pool = gt["regime"].isin(["ext_c2", "ext_c3"]).to_numpy(bool)

    res = {
        "val_all": _bootstrap_delta(mc["rr"], mr["rr"], n_boot=n_boot),
        "val_true_np": _bootstrap_delta(mc["rr"][is_np], mr["rr"][is_np], n_boot=n_boot),
        "val_in_pool": _bootstrap_delta(mc["rr"][in_pool], mr["rr"][in_pool], n_boot=n_boot),
        "by_cohort": {
            c: _bootstrap_delta(mc["rr"][(gt["cohort"] == c).to_numpy(bool)], mr["rr"][(gt["cohort"] == c).to_numpy(bool)], n_boot=n_boot)
            for c in sorted(gt["cohort"].unique())
        },
        "by_regime": {
            r: _bootstrap_delta(mc["rr"][(gt["regime"] == r).to_numpy(bool)], mr["rr"][(gt["regime"] == r).to_numpy(bool)], n_boot=n_boot)
            for r in sorted(gt["regime"].unique())
        },
    }
    if weak_ids is not None:
        wm = gt["molecule_id"].astype(str).isin(weak_ids).to_numpy(bool)
        res["by_stratum"] = {
            "weak": _bootstrap_delta(mc["rr"][wm], mr["rr"][wm], n_boot=n_boot),
            "nonweak": _bootstrap_delta(mc["rr"][~wm], mr["rr"][~wm], n_boot=n_boot),
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "phase5_bench")
    ap.add_argument("--score", type=Path, default=None)
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--gt", type=Path, default=None)
    args = ap.parse_args()

    if args.build:
        build_phase5_benchmark(args.out_dir)
    if args.score is not None:
        gt = args.gt or (args.out_dir / "ext_unseen_ground_truth.parquet")
        res = evaluate_phase5(args.score, gt)
        if args.ref is not None:
            res["paired_vs_ref"] = paired_compare(args.score, args.ref, gt)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
