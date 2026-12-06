"""Evaluate combined Phase-5 winning stack & compile complete Phase-5 trial log.

Tests clean combinations of verified E1 + E2 winners (and optional E3/E4 winners
if promoted) against xuchentao_0524, banany338_0522, and repo_0502 on N=271
zero-overlap benchmark with 2,000-resample paired bootstrap.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase5_suite import evaluate_phase5, paired_compare
from src.run_phase5_comparisons_and_experiments import (
    apply_an2_to_lists,
    apply_icegl_rerank,
    compute_frag_scores_for_work,
    compute_overlay_dict,
    compute_weak_group,
    write_lists_csv,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work" / "full271_0524")
    ap.add_argument("--gt-parquet", type=Path, default=REPO_ROOT / "work" / "phase5_bench" / "ext_unseen_ground_truth.parquet")
    ap.add_argument("--nb-xu", type=Path, default=REPO_ROOT / "work" / "ref_notebooks" / "nb_xu_0524.ipynb")
    args = ap.parse_args()

    wd = args.work_dir.resolve()
    gt = args.gt_parquet.resolve()
    nb_xu = args.nb_xu.resolve()
    input_view = wd / "_input_view"
    comp_dir = input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"

    out_dir = wd / "final_stack"
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_df = pd.read_csv(wd / "submission.csv", dtype=str, keep_default_na=False)
    pre_ov_df = pd.read_csv(wd / "submission_pre_overlay.csv", dtype=str, keep_default_na=False)
    pre_ov_lists = {str(m): [t for t in s.split(";") if t] for m, s in zip(pre_ov_df.molecule_id, pre_ov_df.smiles)}
    weak_ids = compute_weak_group(wd, comp_dir)

    analog_cands = json.loads((wd / "analog_cands.json").read_text())
    ice_out = json.loads((wd / "ice_work" / "ice_out.json").read_text())
    gl_out = json.loads((wd / "gl_work" / "gl_out.json").read_text())
    frag_sc = compute_frag_scores_for_work(wd, comp_dir, pre_ov_lists, wd / "e1_e2" / "frag_scores.json")
    frag_uncov = {
        mid: sc
        for mid, sc in frag_sc.items()
        if sum(v is not None for v in (gl_out.get(mid) or {}).values()) < 2
    }

    ov_cc = compute_overlay_dict(pre_ov_df, nb_xu, input_view, comp_dir, mode="corroborated_challenger", scale=1.35)
    ov_sa = compute_overlay_dict(pre_ov_df, nb_xu, input_view, comp_dir, mode="source_agreement", scale=1.35)
    an2_cc, _ = apply_an2_to_lists(ov_cc, analog_cands, wd, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)
    an2_sa, _ = apply_an2_to_lists(ov_sa, analog_cands, wd, direct_tau=0.80, min_pred=-0.5, top_share=0.5, slot=2)

    combos = {
        "P5_CombA_weakKeep1_nonweakCorrob_icegl": (
            apply_icegl_rerank(pre_ov_lists, input_view, [ice_out, gl_out], [0.5, 0.5], keep1_mids=weak_ids),
            apply_icegl_rerank(an2_cc, input_view, [ice_out, gl_out], [0.5, 0.5]),
        ),
        "P5_CombB_weakKeep1_nonweakSrcAgree_icegl": (
            apply_icegl_rerank(pre_ov_lists, input_view, [ice_out, gl_out], [0.5, 0.5], keep1_mids=weak_ids),
            apply_icegl_rerank(an2_sa, input_view, [ice_out, gl_out], [0.5, 0.5]),
        ),
        "P5_CombC_weakKeep1_nonweakCorrob_icegl_frag035": (
            apply_icegl_rerank(pre_ov_lists, input_view, [ice_out, gl_out, frag_sc], [0.5, 0.5, 0.35], keep1_mids=weak_ids),
            apply_icegl_rerank(an2_cc, input_view, [ice_out, gl_out, frag_sc], [0.5, 0.5, 0.35]),
        ),
        "P5_CombD_weakKeep1_nonweakSrcAgree_icegl_frag035": (
            apply_icegl_rerank(pre_ov_lists, input_view, [ice_out, gl_out, frag_sc], [0.5, 0.5, 0.35], keep1_mids=weak_ids),
            apply_icegl_rerank(an2_sa, input_view, [ice_out, gl_out, frag_sc], [0.5, 0.5, 0.35]),
        ),
        "P5_CombE_weakKeep1_nonweakCorrob_icegl_fragUncov025": (
            apply_icegl_rerank(pre_ov_lists, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], keep1_mids=weak_ids),
            apply_icegl_rerank(an2_cc, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25]),
        ),
        "P5_CombF_weakKeep1_nonweakSrcAgree_icegl_fragUncov025": (
            apply_icegl_rerank(pre_ov_lists, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], keep1_mids=weak_ids),
            apply_icegl_rerank(an2_sa, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25]),
        ),
    }

    xu_csv = wd / "submission.csv"
    ba_csv = wd / "_replay_ba0522" / "submission_ba0522.csv"
    results = {}
    for name, (wk_d, nw_d) in combos.items():
        merged = {m: (wk_d[m] if m in weak_ids else nw_d[m]) for m in pre_ov_lists}
        p = write_lists_csv(sample_df, merged, out_dir / f"{name}.csv")
        ev = evaluate_phase5(p, gt, weak_ids=weak_ids)
        pb_xu = paired_compare(p, xu_csv, gt, weak_ids=weak_ids, n_boot=2000)
        pb_ba = paired_compare(p, ba_csv, gt, weak_ids=weak_ids, n_boot=2000) if ba_csv.is_file() else {}
        results[name] = {
            "csv": str(p),
            "eval": ev,
            "paired_vs_xuchentao_0524": pb_xu,
            "paired_vs_banany338_0522": pb_ba,
        }
        va, vn = ev["val_all"], ev["val_true_np"]
        da, dn = pb_xu["val_all"], pb_xu["val_true_np"]
        print(
            f"  [{name:<52s}] val_all={va['mrr25']:.4f} ({da['delta']:+.4f}, p={da['p_le_0']:.3f})"
            f" | true_np={vn['mrr25']:.4f} ({dn['delta']:+.4f}, p={dn['p_le_0']:.3f})"
            f" | weak={ev['by_stratum']['weak']['mrr25']:.4f} nonweak={ev['by_stratum']['nonweak']['mrr25']:.4f}",
            flush=True,
        )

    (out_dir / "final_combos.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
