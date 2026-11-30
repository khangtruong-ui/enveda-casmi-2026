"""Small Pilot: Benchmark timsTOF fine-tuned ICEBERG (tims_ft3) vs default ICEBERG on np_hold_c2 & ext_unseen_np."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_v2_suite import load_v2_asset_paths, score_ranked_lists, setup_v4b_imports
from src.fusion import rerank_with_simulators
from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.pubchem_channel import MergeConfig, PriorConfig
from src.run_phase3_engine1_fixes import _update_gpu_telemetry, build_e1_merged_lists


def main() -> None:
    paths = load_v2_asset_paths(REPO_ROOT)
    setup_v4b_imports(paths["v4b_models"])
    from casmi import chem, pool as poolmod
    from src.pretrained_pipeline import _load_py_module

    cache_dir = REPO_ROOT / "work" / "v2_eval_cache"
    log_dir = REPO_ROOT / "work" / "logs"
    queries = pickle.load(open(cache_dir / "queries.pkl", "rb"))
    raw_df = pd.read_parquet(cache_dir / "raw_spectra.parquet")
    v1fe_cache = pickle.load(open(cache_dir / "e1_v1fe_cache.pkl", "rb"))
    pc_cache = pickle.load(open(cache_dir / "pc106m_cache.pkl", "rb"))
    sims = pickle.load(open(cache_dir / "sims_e1_cache.pkl", "rb"))
    P = poolmod.Pool(str(paths["unified_work"]), load_frag=False, verbose=False)
    pool_keys = set(P.key)
    gl_fuse = _load_py_module("gl_fuse_p3", paths["repro_assets"] / "casmi26-glacier" / "gl_fuse.py")

    best_merged = build_e1_merged_lists(
        queries, v1fe_cache, pc_cache, pool_keys,
        mu_pool_pop=0.15, lock_pool_pop_on_lib=True, pc_vec_name="trio",
        prior_cfg=PriorConfig(lam_pop=0.25, w_lsyn=0.5),
        merge_cfg=MergeConfig(rel_th=150.0, gentle_slots=(4, 8, 12, 16, 20, 24), max_k=45),
    )

    # Target subset: np_hold_c2 (120) + ext_unseen_np (69)
    pilot_mids: List[str] = []
    sub_rows = []
    pilot_map: Dict[str, Tuple[str, int, List[dict]]] = {}
    for sn, cond in [
        ("np_hold_c2", lambda q: True),
        ("ext_unseen_large", lambda q: q.get("subsplit") == "ext_unseen_np"),
    ]:
        for qi, its in best_merged[sn].items():
            q = queries[qi]
            if not cond(q):
                continue
            mid = q["mid"]
            pilot_mids.append(mid)
            pilot_map[mid] = (sn, qi, its)
            sub_rows.append({"molecule_id": mid, "smiles": ";".join([it["smiles"] for it in its[:40]])})

    pilot_dir = cache_dir / "_tims_ft3_pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    sub_csv = pilot_dir / "sub_in.csv"
    pd.DataFrame(sub_rows).to_csv(sub_csv, index=False)

    test_sub = raw_df[raw_df["molecule_id"].isin(set(pilot_mids))].copy()
    test_sub["spectrum_id"] = [f"sp_{i}" for i in range(len(test_sub))]
    if "collision_energy_orig" not in test_sub.columns:
        test_sub["collision_energy_orig"] = [
            f"{v[0]} eV" if isinstance(v, (list, np.ndarray)) and len(v) else "40 eV"
            for v in test_sub["collision_energy_ev"]
        ]
    test_pq = pilot_dir / "pilot_test.parquet"
    test_sub.to_parquet(test_pq, index=False)

    ice_tree = paths["timstof_iceberg"] / "ice_tree"
    out_dir = pilot_dir / "out"
    env = dict(os.environ)
    env["CASMI_MAIN"] = str(ice_tree / "main")
    env["ICE_CKPT"] = "tims_ft3"
    env["ICE_TOPN"] = "40"
    env["ICE_WEIGHTS"] = "0.5,1.0"
    env["CUDA_VISIBLE_DEVICES"] = "0"

    t0 = time.time()
    log_path = log_dir / "gpu_p3_tims_ft3_pilot.csv"
    with GPUMonitor(log_path, interval_sec=2):
        r = subprocess.run(
            [sys.executable, str(ice_tree / "kag" / "ice_rerank.py"), str(test_pq), str(sub_csv), str(out_dir)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
    print(r.stdout[-2000:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"tims_ft3 failed with rc={r.returncode}")

    summ = summarize_gpu_log(log_path)
    _update_gpu_telemetry("phase3_tims_ft3_pilot", summ)

    # Read ice_scores.parquet and evaluate within-formula fusion vs default ICEBERG
    sc_df = pd.read_parquet(out_dir / "ice_scores.parquet")
    tims_ice_by_mid: Dict[str, Dict[str, float]] = {}
    for row in sc_df.itertuples(index=False):
        if np.isfinite(row.ice):
            tims_ice_by_mid.setdefault(str(row.mol), {})[str(row.smiles)] = float(row.ice)

    for sn, label in [("np_hold_c2", "np_hold_c2"), ("ext_unseen_large", "ext_unseen_np_69")]:
        qis = [qi for mid, (s_name, qi, _) in pilot_map.items() if s_name == sn]
        truths = [queries[qi]["key"] for qi in qis]
        res_def, res_tims, res_gl_tims = [], [], []
        for qi in qis:
            mid = queries[qi]["mid"]
            its = pilot_map[mid][2]
            lm = v1fe_cache[sn][qi]["lib_max"]
            # Default ICEBERG only
            r_def = rerank_with_simulators(its, gl_fuse, {}, sims["ice"].get(mid, {}), mode="gl_ice_avg", lam_gl=0.0, lam_ice=1.0, top_n=40, use_rank_base_score=True, lib_max=lm)
            # tims_ft3 ICEBERG only
            r_tm = rerank_with_simulators(its, gl_fuse, {}, tims_ice_by_mid.get(mid, {}), mode="gl_ice_avg", lam_gl=0.0, lam_ice=1.0, top_n=40, use_rank_base_score=True, lib_max=lm)
            # GLACIER-first + tims_ft3 fallback
            r_gl_tm = rerank_with_simulators(its, gl_fuse, sims["gl"].get(mid, {}), tims_ice_by_mid.get(mid, {}), gl_proxy_scores=sims["gl_n1a"].get(mid, {}), mode="n1_challenger", lam_gl=1.0, lam_ice=1.0, top_n=40, use_rank_base_score=True, lib_max=lm)
            res_def.append([x["key"] for x in r_def])
            res_tims.append([x["key"] for x in r_tm])
            res_gl_tims.append([x["key"] for x in r_gl_tm])

        print(f"\n=== {label} (N={len(qis)}) ===")
        print("  default ICEBERG (lam=1.0):", score_ranked_lists(res_def, truths))
        print("  tims_ft3 ICEBERG (lam=1.0):", score_ranked_lists(res_tims, truths))
        print("  GLACIER + tims_ft3 N1-Chal:", score_ranked_lists(res_gl_tims, truths))
    print(f"[Pilot done in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
