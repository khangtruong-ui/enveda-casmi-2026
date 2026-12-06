"""Targeted zero-leakage late-stage trials E5 & E6 on N=271:

E5 (weak stratum): Test keep1=False vs concordant dual-simulator Rank-1 swap gate
   (require fms[j]==fms[0], both ICE & GL covering 0 and j with margin > tau)
   vs strict keep1=True, audited across val_true_np, ext_unseen_np, and val_all.

E6 (ICE+GL rank prior decay & AN2 share):
   - E6a: smoother rank-prior decay 1/(i+k) for k in {1.5, 2.0} vs 1.0 in rerank_multi.
   - E6b: AN2 top_share in {0.35, 0.65} on nonweak (direct < 0.80).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase5_suite import evaluate_phase5, paired_compare
from src.run_phase5_comparisons_and_experiments import (
    _formula_of,
    apply_an2_to_lists,
    compute_frag_scores_for_work,
    compute_overlay_dict,
    compute_weak_group,
    write_lists_csv,
)


def _apply_icegl_custom(
    lists: Dict[str, List[str]],
    input_view: Path,
    score_dicts_by_mid: List[Dict[str, Dict[str, float]]],
    lams: List[float],
    keep1_mids: Optional[Set[str]] = None,
    concordant_mids: Optional[Set[str]] = None,
    concordant_tau: float = 0.02,
    decay_k: float = 1.0,
) -> Dict[str, List[str]]:
    gl_hits = sorted(input_view.rglob("gl_fuse.py"), key=lambda p: len(str(p)))
    gl_pkg = str(gl_hits[0].parent)
    if gl_pkg not in sys.path:
        sys.path.insert(0, gl_pkg)
    import gl_fuse

    f_cache: Dict[str, str] = {}
    out: Dict[str, List[str]] = {}
    for mid, cands in lists.items():
        if len(cands) < 2:
            out[mid] = list(cands)
            continue
        top25 = list(cands[:25])
        fms = [_formula_of(s, f_cache) for s in top25]
        base_scores = [1.0 / (i + decay_k) for i in range(len(top25))]
        s_dicts = [sd.get(mid, {}) for sd in score_dicts_by_mid]

        is_keep1 = keep1_mids is not None and mid in keep1_mids
        is_conc = concordant_mids is not None and mid in concordant_mids

        if not is_keep1 and not is_conc:
            order = gl_fuse.rerank_multi(top25, None, base_scores, fms, s_dicts, lams, top_n=25, min_covered=2)
        elif is_conc:
            # First run full rerank to find candidate order; allow Rank-1 swap ONLY if
            # candidate j has same formula and strictly beats leader 0 on BOTH ICE and GL by > tau.
            free_ord = gl_fuse.rerank_multi(top25, None, base_scores, fms, s_dicts, lams, top_n=25, min_covered=2)
            allow_swap = False
            if free_ord and free_ord[0] != 0:
                j = free_ord[0]
                if fms[j] and fms[j] == fms[0]:
                    ice_d = s_dicts[0] if len(s_dicts) > 0 else {}
                    gl_d = s_dicts[1] if len(s_dicts) > 1 else {}
                    i0, ij = ice_d.get(top25[0]), ice_d.get(top25[j])
                    g0, gj = gl_d.get(top25[0]), gl_d.get(top25[j])
                    if (
                        i0 is not None and ij is not None
                        and g0 is not None and gj is not None
                        and float(ij) > float(i0) + concordant_tau
                        and float(gj) > float(g0) + concordant_tau
                    ):
                        allow_swap = True
            if allow_swap:
                order = free_ord
            else:
                rest = list(range(1, len(top25)))
                sub_sd = [{top25[i]: d.get(top25[i]) for i in rest if top25[i] in d} for d in s_dicts]
                sub_ord = gl_fuse.rerank_multi(
                    [top25[i] for i in rest], None,
                    [base_scores[i] for i in rest], [fms[i] for i in rest],
                    sub_sd, lams, top_n=len(rest), min_covered=2,
                )
                order = [0] + [rest[i] for i in sub_ord]
        else:
            rest = list(range(1, len(top25)))
            sub_sd = [{top25[i]: d.get(top25[i]) for i in rest if top25[i] in d} for d in s_dicts]
            sub_ord = gl_fuse.rerank_multi(
                [top25[i] for i in rest], None,
                [base_scores[i] for i in rest], [fms[i] for i in rest],
                sub_sd, lams, top_n=len(rest), min_covered=2,
            )
            order = [0] + [rest[i] for i in sub_ord]
        out[mid] = [top25[i] for i in order] + list(cands[25:])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--base-work-dir", type=Path, default=REPO_ROOT / "work" / "full271_0524")
    ap.add_argument("--gt-parquet", type=Path, default=REPO_ROOT / "work" / "phase5_bench" / "ext_unseen_ground_truth.parquet")
    ap.add_argument("--nb-xu", type=Path, default=REPO_ROOT / "work" / "ref_notebooks" / "nb_xu_0524.ipynb")
    ap.add_argument("--ov-mode", type=str, default="source_agreement", choices=["source_agreement", "corroborated_challenger"])
    args = ap.parse_args()

    wd = args.work_dir.resolve()
    base = args.base_work_dir.resolve()
    gt = args.gt_parquet.resolve()
    nb_xu = args.nb_xu.resolve()
    input_view = wd / "_input_view"
    comp_dir = input_view / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    out_dir = wd / "e5_e6"
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_ov_df = pd.read_csv(wd / "submission_pre_overlay.csv", dtype=str, keep_default_na=False)
    pre_ov_lists = {str(m): [t for t in s.split(";") if t] for m, s in zip(pre_ov_df.molecule_id, pre_ov_df.smiles)}
    weak_ids = compute_weak_group(wd, comp_dir)
    analog_cands = json.loads((wd / "analog_cands.json").read_text())

    # Load merged ICE/GL maps
    if (wd / "ice_out_merged.json").is_file() and (wd / "gl_out_merged.json").is_file():
        ice_out = json.loads((wd / "ice_out_merged.json").read_text())
        gl_out = json.loads((wd / "gl_out_merged.json").read_text())
    else:
        ice_out = json.loads((base / "ice_work" / "ice_out.json").read_text())
        gl_out = json.loads((base / "gl_work" / "gl_out.json").read_text())

    ov_nw = compute_overlay_dict(pre_ov_df, nb_xu, input_view, comp_dir, mode=args.ov_mode, scale=1.35)
    an2_50, _ = apply_an2_to_lists(ov_nw, analog_cands, wd, direct_tau=0.80, min_pred=-0.5, top_share=0.50, slot=2)
    an2_35, _ = apply_an2_to_lists(ov_nw, analog_cands, wd, direct_tau=0.80, min_pred=-0.5, top_share=0.35, slot=2)
    an2_65, _ = apply_an2_to_lists(ov_nw, analog_cands, wd, direct_tau=0.80, min_pred=-0.5, top_share=0.65, slot=2)

    # Score any newly surfaced isomers for an2_65
    ice_hits = sorted(input_view.rglob("fuse.py"), key=lambda p: len(str(p)))
    gl_hits = sorted(input_view.rglob("gl_runner.py"), key=lambda p: len(str(p)))
    ice_pkg, gl_pkg = str(ice_hits[0].parent), str(gl_hits[0].parent)
    for p in (ice_pkg, gl_pkg):
        if p not in sys.path:
            sys.path.insert(0, p)
    import fuse as ice_fuse
    import gl_fuse
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as rdmd

    missing_cands: Dict[str, List[str]] = {}
    for mid, cands in an2_65.items():
        if mid in weak_ids:
            continue
        top25 = cands[:25]
        if len(top25) < 2:
            continue
        fms = [rdmd.CalcMolFormula(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else "" for s in top25]
        ic = ice_fuse.ice_candidates(top25, fms, top_n=25)
        if ic and any(s not in ice_out.get(mid, {}) or s not in gl_out.get(mid, {}) for s in ic):
            missing_cands[mid] = ic
    if missing_cands:
        print(f"[e5_e6] Scoring {len(missing_cands)} molecules for an2_65 in ICE+GL...", flush=True)
        test_df = pd.read_parquet(comp_dir / "test.parquet")
        items = ice_fuse.build_ice_input(test_df, missing_cands, covered_only=True)
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        ice_ex = ice_fuse.run_ice(ice_pkg, items, workdir=str(out_dir / "ice_ex"), device=dev, budget_s=300.0, site=str(base / "ice_site"))
        gl_ex = gl_fuse.run_gl(gl_pkg, items, workdir=str(out_dir / "gl_ex"), device=dev, budget_s=300.0, site=str(base / "ice_site"), wheels=os.path.join(ice_pkg, "wheels"))
        for mid, d in (ice_ex or {}).items():
            if isinstance(d, dict):
                ice_out.setdefault(mid, {}).update(d)
        for mid, d in (gl_ex or {}).items():
            if isinstance(d, dict):
                gl_out.setdefault(mid, {}).update(d)

    frag_in = {m: list(dict.fromkeys(pre_ov_lists[m][:25] + an2_65[m][:25])) for m in pre_ov_lists}
    frag_sc = compute_frag_scores_for_work(wd, comp_dir, frag_in, out_dir / "frag_scores.json")
    frag_uncov = {
        mid: sc
        for mid, sc in frag_sc.items()
        if sum(v is not None for v in (gl_out.get(mid) or {}).values()) < 2
    }

    # Fixed baseline stack components
    wk_keep1 = _apply_icegl_custom(pre_ov_lists, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], keep1_mids=weak_ids, decay_k=1.0)
    nw_base = _apply_icegl_custom(an2_50, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], decay_k=1.0)

    trials: Dict[str, Tuple[Dict[str, List[str]], Dict[str, List[str]]]] = {
        "E5_base_keep1": (wk_keep1, nw_base),
        "E5a_weak_free_icegl": (
            _apply_icegl_custom(pre_ov_lists, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], decay_k=1.0),
            nw_base,
        ),
        "E5b_weak_conc_r1_t0.02": (
            _apply_icegl_custom(pre_ov_lists, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], concordant_mids=weak_ids, concordant_tau=0.02, decay_k=1.0),
            nw_base,
        ),
        "E5b_weak_conc_r1_t0.05": (
            _apply_icegl_custom(pre_ov_lists, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], concordant_mids=weak_ids, concordant_tau=0.05, decay_k=1.0),
            nw_base,
        ),
        "E6a_decay_k1.5": (
            _apply_icegl_custom(pre_ov_lists, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], keep1_mids=weak_ids, decay_k=1.5),
            _apply_icegl_custom(an2_50, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], decay_k=1.5),
        ),
        "E6a_decay_k2.0": (
            _apply_icegl_custom(pre_ov_lists, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], keep1_mids=weak_ids, decay_k=2.0),
            _apply_icegl_custom(an2_50, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], decay_k=2.0),
        ),
        "E6b_an2_share_0.35": (
            wk_keep1,
            _apply_icegl_custom(an2_35, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], decay_k=1.0),
        ),
        "E6b_an2_share_0.65": (
            wk_keep1,
            _apply_icegl_custom(an2_65, input_view, [ice_out, gl_out, frag_uncov], [0.5, 0.5, 0.25], decay_k=1.0),
        ),
    }

    sample_df = pd.read_csv(base / "submission.csv", dtype=str, keep_default_na=False)
    ref_csv = out_dir / "E5_base_keep1.csv"
    xu_csv = base / "submission.csv"
    results = {}

    for name, (wk_d, nw_d) in trials.items():
        merged = {m: (wk_d[m] if m in weak_ids else nw_d[m]) for m in pre_ov_lists}
        p = write_lists_csv(sample_df, merged, out_dir / f"{name}.csv")
        ev = evaluate_phase5(p, gt, weak_ids=weak_ids)
        pb_ref = paired_compare(p, ref_csv, gt, weak_ids=weak_ids, n_boot=2000)
        pb_xu = paired_compare(p, xu_csv, gt, weak_ids=weak_ids, n_boot=2000)
        results[name] = {
            "csv": str(p),
            "eval": ev,
            "paired_vs_base_stack": pb_ref,
            "paired_vs_xuchentao_0524": pb_xu,
        }
        va, vn = ev["val_all"], ev["val_true_np"]
        da, dn = pb_ref["val_all"], pb_ref["val_true_np"]
        ext_np = ev["by_cohort"]["ext_unseen_np"]["mrr25"]
        mb_np = ev["by_cohort"]["massbank_unseen"]["mrr25"]
        fh_syn = ev["by_cohort"]["fraghub_unseen"]["mrr25"]
        print(
            f"  [{name:<24s}] val_all={va['mrr25']:.4f} ({da['delta']:+.4f}, p={da['p_le_0']:.3f})"
            f" | true_np={vn['mrr25']:.4f} ({dn['delta']:+.4f}, p={dn['p_le_0']:.3f})"
            f" | extNP={ext_np:.4f} mb={mb_np:.4f} syn={fh_syn:.4f}"
            f" | wk={ev['by_stratum']['weak']['mrr25']:.4f} nw={ev['by_stratum']['nonweak']['mrr25']:.4f}",
            flush=True,
        )

    (out_dir / "e5_e6_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
