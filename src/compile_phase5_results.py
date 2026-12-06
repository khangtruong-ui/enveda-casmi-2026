"""Compile Phase-5 complete trial log (results/phase5_trials.json) and 2,000-resample final audit (results/p5_final_audit.json)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_phase5_suite import evaluate_phase5, paired_compare
from src.run_phase5_comparisons_and_experiments import compute_weak_group


def _extract_summary(ev: dict, paired_xu: dict | None = None) -> dict:
    va = ev.get("val_all", {})
    vn = ev.get("val_true_np", {})
    vp = ev.get("val_in_pool", {})
    bs = ev.get("by_stratum", {})
    bc = ev.get("by_cohort", {})
    br = ev.get("by_regime", {})
    out = {
        "val_all": va,
        "val_true_np": vn,
        "val_in_pool": vp,
        "weak": bs.get("weak"),
        "nonweak": bs.get("nonweak"),
        "ext_unseen_np": bc.get("ext_unseen_np"),
        "massbank_unseen": bc.get("massbank_unseen"),
        "fraghub_unseen": bc.get("fraghub_unseen"),
        "ext_c2": br.get("ext_c2"),
        "ext_c3": br.get("ext_c3"),
        "ext_c4": br.get("ext_c4"),
        "pool_recall_ceiling": ev.get("pool_recall_ceiling"),
    }
    if paired_xu:
        out["delta_vs_xu0524_val_all"] = (paired_xu.get("val_all") or {}).get("delta")
        out["ci95_vs_xu0524_val_all"] = (paired_xu.get("val_all") or {}).get("delta_ci95")
        out["p_vs_xu0524_val_all"] = (paired_xu.get("val_all") or {}).get("p_le_0")
        out["delta_vs_xu0524_true_np"] = (paired_xu.get("val_true_np") or {}).get("delta")
        out["p_vs_xu0524_true_np"] = (paired_xu.get("val_true_np") or {}).get("p_le_0")
    return out


def main() -> None:
    wd = REPO_ROOT / "work" / "full271_0524"
    e2e_wd = REPO_ROOT / "work" / "full271_e3a_e2e"
    gt = REPO_ROOT / "work" / "phase5_bench" / "ext_unseen_ground_truth.parquet"
    comp_dir = wd / "_input_view" / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra"
    weak_ids = compute_weak_group(wd, comp_dir)

    xu_csv = wd / "submission.csv"
    ba_csv = wd / "_replay_ba0522" / "submission_ba0522.csv"
    r0502_csv = wd / "_replay_0502" / "submission_0502.csv"
    comb_f_csv = wd / "final_stack" / "P5_CombF_weakKeep1_nonweakSrcAgree_icegl_fragUncov025.csv"
    comb_e_csv = wd / "final_stack" / "P5_CombE_weakKeep1_nonweakCorrob_icegl_fragUncov025.csv"

    nb_ver = json.loads((REPO_ROOT / "results" / "notebook_verification_report.json").read_text())
    e12 = json.loads((wd / "e1_e2" / "e1_e2_trials.json").read_text())
    e3 = json.loads((wd / "e3_multiscorer" / "e3_stage2_sweep.json").read_text())
    e4 = json.loads((wd / "e4_vt_agree" / "e4_trials.json").read_text())
    combos = json.loads((wd / "final_stack" / "final_combos.json").read_text())
    e3a_e2e = json.loads((e2e_wd / "e3a_e2e_results.json").read_text())
    e56 = json.loads((wd / "e5_e6" / "e5_e6_results.json").read_text())

    trials = []

    def add_trial(tid: str, scale: str, hypothesis: str, summary: dict, outcome: str, wall_s: float | None = None, note: str = "") -> None:
        trials.append({
            "trial_id": tid,
            "scale": scale,
            "hypothesis": hypothesis,
            "metrics": summary,
            "wall_clock_s": wall_s,
            "outcome": outcome,
            "note": note,
        })

    # Pilot 0
    smoke_0524 = json.loads((REPO_ROOT / "results" / "p5_smoke24_0524.json").read_text())
    add_trial(
        "Pilot0_smoke24_0524",
        "pilot (N=24, 127 spectra)",
        "Verify fork-safe VT0 GPU acceleration, 1-GPU sequential ICE+GL fallback, zero-overlap massbank_no_val, and Phase-4 parity on smoke24 before full N=271 run.",
        {"val_all": smoke_0524["23_final_xu_0524"]["val_all"], "18_before_agree_0512": smoke_0524["18_before_agree_0512"]["val_all"]},
        "kept (validation harness verified)",
        wall_s=210.0,
    )

    # Baselines / Reference Notebooks
    emp = nb_ver["empirical_benchmark_n271"]
    add_trial(
        "Base_repo_0502_effective",
        "full benchmark (N=271)",
        "Existing repo submission.ipynb (v1+v80, ENABLE_NPX=False, VT_ENABLE=False): tuned on synthetic-heavy panel; loses PubChem/VT biological-extract recall.",
        _extract_summary(emp["repo_0502_effective"]["eval"], paired_compare(r0502_csv, xu_csv, gt, weak_ids=weak_ids, n_boot=2000)),
        "baseline (disqualified for LB: synthetic-overfit, silent vnext fallback)",
    )
    add_trial(
        "Base_banany338_0522",
        "full benchmark (N=271)",
        "banany338/casmi26-v66ag-explained-public-inputs-only: fork of 0.524 with v2 (0.125) in VT0 and unkeyed _AN2_SET bug in Cell 40.",
        _extract_summary(emp["banany338_0522"]["eval"], paired_compare(ba_csv, xu_csv, gt, weak_ids=weak_ids, n_boot=2000)),
        "baseline (outperformed by xuchentao_0524 & Phase 5)",
    )
    add_trial(
        "Base_xuchentao_0524",
        "full benchmark (N=271)",
        "xuchentao/casmi26-0524-strat-nobg (chosen base): public 0.524 LB, zero leakage, clean non-backgrounded VT0.",
        _extract_summary(emp["xuchentao_0524"]["eval"], paired_compare(xu_csv, xu_csv, gt, weak_ids=weak_ids, n_boot=2000)),
        "chosen base",
        wall_s=5176.4,
    )

    # E1/E2 descriptions
    e12_meta = {
        "E1a_weak_keep1_icegl": ("kept", "On weak (N=107), keep pre_overlay pool and run ICE+GL with Rank-1 locked (keep1=True) rather than STRAT dropping Ranks 2-25 simulator fusion."),
        "E1b_weak_keep1_icegl_an3": ("discarded", "Insert top analog at Rank 3 on weak before keep1 ICE+GL reranking."),
        "E1b2_weak_preov_an3": ("discarded", "Insert top analog at Rank 3 on weak without ICE+GL reranking."),
        "E1c_nonweak_keyed_chall_r6": ("discarded", "Allow AN2 challenger swap on keep1 with Rank-6 fallback if ICE+GL rejects it (keyed per molecule_id)."),
        "E1d_nonweak_ov_corrob": ("kept (alternative)", "Replace unconditional formula_consensus Overlay on nonweak with corroborated_challenger (Rank-1 protected except <=2 corroborated hops)."),
        "E1d2_nonweak_ov_srcagree": ("kept", "Replace formula_consensus Overlay on nonweak with strict Rank-1-preserving source_agreement."),
        "E1d3_nonweak_ov_fc_isomerguard": ("discarded", "Same-formula guard on formula_consensus Overlay."),
        "E1e_nonweak_keep1_icegl": ("discarded", "Lock Rank-1 on nonweak during ICE+GL."),
        "E2a_gl_N1_strat": ("discarded", "GLACIER N1 proxy inputs ([M+NH4]+/[M-H2O+H]+ relabelled when uncovered). Zero change across all 271 benchmark molecules."),
        "E2a_gl_H1N1_strat": ("discarded", "GLACIER H1N1 proxy inputs (drop non-[M+H]+ when [M+H]+ exists). Zero change across all 271 benchmark molecules."),
        "E2b_frag_both_l0.35": ("kept (superseded by fragUncov025)", "Add MetFrag-lite subformula score (frag_rescore, lam=0.35) alongside ICE+GL in rerank_multi (after removing broken STRAT weak rollback)."),
        "E2b_frag_both_l0.25": ("discarded", "MetFrag-lite lam=0.25 alongside ICE+GL."),
        "E2b_frag_both_l0.15": ("discarded", "MetFrag-lite lam=0.15 alongside ICE+GL."),
        "E2b_frag_all_l0.35": ("discarded", "MetFrag-lite lam=0.35 keeping STRAT weak rollback."),
        "E2c_frag_gluncov_l0.25": ("kept", "Apply MetFrag-lite (lam=0.25) strictly on molecules with <2 GLACIER-covered candidates as zero-cost fallback alongside ICE+GL."),
        "E2c_frag_gluncov_l0.4": ("discarded", "Uncovered MetFrag-lite fallback at lam=0.40."),
    }
    for k, (outc, hyp) in e12_meta.items():
        if k in e12:
            v = e12[k]
            add_trial(k, "full benchmark (N=271)", hyp, _extract_summary(v["eval"], v.get("paired_vs_xu0524")), outc)

    # E3 Stage-2 sweep + E3a E2E
    for k, hyp in [
        ("E3_base_v1_v80", "Stage-2 baseline blend 0.5*v1 + 0.5*v80 on CUSTOM variant."),
        ("E3a_v1_v80_x1full_eq", "Stage-2 3-scorer blend 1/3*v1 + 1/3*v80 + 1/3*x1full."),
        ("E3b_v1_v80_x1full_433", "Stage-2 3-scorer blend 0.4*v1 + 0.3*v80 + 0.3*x1full."),
        ("E3c_v1_v80_x1full_ts", "Stage-2 4-scorer blend adding timsTOF weights (0.25 each)."),
    ]:
        v = e3[k]
        add_trial(k, "Stage-2 CUSTOM ablation (N=271)", hyp, _extract_summary(v["eval"]), "tested E2E (E3a)" if k == "E3a_v1_v80_x1full_eq" else "reference / discarded", note=f"delta vs E3_base={v['paired_vs_base_custom']['val_all']['delta']:+.4f} (p={v['paired_vs_base_custom']['val_all']['p_le_0']:.3f})")

    for k, hyp in [
        ("P5_E3a_CombE_corrob", "E2E validation of E3a Stage-2 (v1+v80+x1full, with p5tail applied) + CombE."),
        ("P5_E3a_CombF_srcagree", "E2E validation of E3a Stage-2 (v1+v80+x1full, with p5tail applied) + CombF."),
    ]:
        v = e3a_e2e[k]
        add_trial(k, "full E2E benchmark (N=271)", hyp, _extract_summary(v["eval"], v["paired_vs_xuchentao_0524"]), "discarded (val_all slightly below 2-scorer CombF/CombE)", wall_s=v["elapsed_s"])

    # E4 VT/Agree
    add_trial("E4a_agree_tower", "full benchmark (N=271)", "Enable AGREE_TOWER=True bonus inside VT0 Agree cell.", _extract_summary(e4["E4a_agree_tower"]["eval"], e4["E4a_agree_tower"]["paired_vs_xu0524"]), "discarded (zero lift)")
    add_trial("E4b_vt_3scorers", "full benchmark (N=271)", "Run VT0 GPU neural reranking with 3 scorers (x1full:0.45 + v80:0.20 + v1:0.15).", _extract_summary(e4["E4b_vt_3scorers"]["eval"], e4["E4b_vt_3scorers"]["paired_vs_xu0524"]), "discarded (-0.0001)")

    # Combined stacks
    comb_outcomes = {
        "P5_CombA_weakKeep1_nonweakCorrob_icegl": ("superseded by CombE", "weakKeep1 + nonweak corroborated_challenger Overlay + AN2 + ICE+GL."),
        "P5_CombB_weakKeep1_nonweakSrcAgree_icegl": ("superseded by CombF", "weakKeep1 + nonweak source_agreement Overlay + AN2 + ICE+GL."),
        "P5_CombC_weakKeep1_nonweakCorrob_icegl_frag035": ("discarded", "CombA + MetFrag lam=0.35 everywhere (worse than CombA when ICE+GL already cover)."),
        "P5_CombD_weakKeep1_nonweakSrcAgree_icegl_frag035": ("discarded", "CombB + MetFrag lam=0.35 everywhere (worse than CombB when ICE+GL already cover)."),
        "P5_CombE_weakKeep1_nonweakCorrob_icegl_fragUncov025": ("strong alternative (+0.0164 true_np)", "CombA + MetFrag lam=0.25 strictly on ICE/GL-uncovered molecules (<2 covered)."),
        "P5_CombF_weakKeep1_nonweakSrcAgree_icegl_fragUncov025": ("PROMOTED FINAL PIPELINE", "CombB (weakKeep1 + nonweak source_agreement Overlay locking Rank-1 + AN2 + ICE+GL) + MetFrag lam=0.25 strictly on uncovered molecules."),
    }
    for k, (outc, hyp) in comb_outcomes.items():
        v = combos[k]
        add_trial(k, "full benchmark (N=271)", hyp, _extract_summary(v["eval"], v["paired_vs_xuchentao_0524"]), outc)

    # E5/E6 trials
    e56_meta = {
        "E5a_weak_free_icegl": ("discarded (regressed true_np -0.0011 & extNP -0.0019)", "Allow unconstrained ICE+GL Rank-1 swaps on weak stratum; caught synthetic-leaning trade-off against unseen NPs."),
        "E5b_weak_conc_r1_t0.02": ("discarded (0 swaps triggered)", "Allow ICE+GL Rank-1 swap on weak only if both ICE and GL strictly agree by > 0.02."),
        "E5b_weak_conc_r1_t0.05": ("discarded (0 swaps triggered)", "Allow ICE+GL Rank-1 swap on weak only if both ICE and GL strictly agree by > 0.05."),
        "E6a_decay_k1.5": ("discarded (-0.0045 val_all)", "Smoother rank-prior 1/(i+1.5) in gl_fuse.rerank_multi."),
        "E6a_decay_k2.0": ("discarded (-0.0084 val_all)", "Smoother rank-prior 1/(i+2.0) in gl_fuse.rerank_multi."),
        "E6b_an2_share_0.35": ("discarded (true_np +0.0000; single synthetic mol noise p=0.383)", "Tighten AN2 top_share from 0.50 to 0.35."),
        "E6b_an2_share_0.65": ("discarded (zero change)", "Widen AN2 top_share from 0.50 to 0.65."),
    }
    for k, (outc, hyp) in e56_meta.items():
        if k in e56:
            v = e56[k]
            add_trial(k, "full benchmark (N=271)", hyp, _extract_summary(v["eval"], v["paired_vs_xuchentao_0524"]), outc)

    (REPO_ROOT / "results" / "phase5_trials.json").write_text(json.dumps({"benchmark": "ext_unseen_np_massbank_fraghub (N=271, 1219 spectra, zero-overlap)", "n_trials": len(trials), "trials": trials}, indent=2) + "\n")

    # Final Audit JSON (2,000-resample paired bootstrap across all baselines)
    audit = {
        "benchmark": {"n_molecules": 271, "n_true_np": 106, "weak_molecules": len(weak_ids), "nonweak_molecules": 271 - len(weak_ids)},
        "promoted_pipeline": "P5_CombF_weakKeep1_nonweakSrcAgree_icegl_fragUncov025",
        "alternative_pipeline": "P5_CombE_weakKeep1_nonweakCorrob_icegl_fragUncov025",
        "evaluations": {
            "P5_CombF_final": evaluate_phase5(comb_f_csv, gt, weak_ids=weak_ids),
            "P5_CombE_alt": evaluate_phase5(comb_e_csv, gt, weak_ids=weak_ids),
            "xuchentao_0524": evaluate_phase5(xu_csv, gt, weak_ids=weak_ids),
            "banany338_0522": evaluate_phase5(ba_csv, gt, weak_ids=weak_ids),
            "repo_0502_effective": evaluate_phase5(r0502_csv, gt, weak_ids=weak_ids),
        },
        "paired_bootstrap_n2000": {
            "P5_CombF_vs_xuchentao_0524": paired_compare(comb_f_csv, xu_csv, gt, weak_ids=weak_ids, n_boot=2000),
            "P5_CombF_vs_banany338_0522": paired_compare(comb_f_csv, ba_csv, gt, weak_ids=weak_ids, n_boot=2000),
            "P5_CombF_vs_repo_0502_effective": paired_compare(comb_f_csv, r0502_csv, gt, weak_ids=weak_ids, n_boot=2000),
            "P5_CombE_vs_xuchentao_0524": paired_compare(comb_e_csv, xu_csv, gt, weak_ids=weak_ids, n_boot=2000),
            "P5_CombE_vs_banany338_0522": paired_compare(comb_e_csv, ba_csv, gt, weak_ids=weak_ids, n_boot=2000),
        },
    }
    (REPO_ROOT / "results" / "p5_final_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Wrote results/phase5_trials.json ({len(trials)} trials) and results/p5_final_audit.json")


if __name__ == "__main__":
    main()
