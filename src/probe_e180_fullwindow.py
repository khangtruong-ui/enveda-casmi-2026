"""Trial 3d: 30-molecule e180_unseen full-window PubChem probe (no max_ecfp_scan cap)."""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.eval_pretrained_pipeline import score_ranked_lists
from src.pretrained_pipeline import load_asset_paths
from src.pubchem_channel import PriorConfig, PubChemChannel, compute_prior_vector
from src.run_ablation_trials import query_logit_vec

_G_BITS: np.ndarray = np.empty(0, dtype=np.int64)
_G_ECFP_RAW: np.ndarray = np.empty(0, dtype=np.int64)


def _init_worker(v4b_code_dir: str, bits: np.ndarray, raw_ecfp4: np.ndarray) -> None:
    global _G_BITS, _G_ECFP_RAW
    sys.path.insert(0, v4b_code_dir)
    from casmi import chem

    _G_BITS = bits
    _G_ECFP_RAW = raw_ecfp4
    _ = chem._rdkit()
    _ = chem._fp_gens()


def _worker_ecfp4(chunk: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    from casmi import chem

    Chem = chem._rdkit()["Chem"]
    gen = chem._fp_gens()["ecfp4"]
    n = len(chunk)
    E = np.zeros((n, len(_G_ECFP_RAW)), dtype=np.uint8)
    ok = np.zeros(n, dtype=bool)
    for i, s in enumerate(chunk):
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        E[i] = gen.GetFingerprintAsNumPy(m)[_G_ECFP_RAW]
        ok[i] = True
    return E, ok


def _worker_full_fp(chunk: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    from casmi import chem

    n = len(chunk)
    F = np.zeros((n, len(_G_BITS)), dtype=np.uint8)
    ok = np.zeros(n, dtype=bool)
    for i, s in enumerate(chunk):
        rfp = chem.raw_fingerprint(str(s))
        if rfp is not None:
            F[i] = rfp[_G_BITS].astype(np.uint8)
            ok[i] = True
    return F, ok


def main() -> None:
    t0 = time.time()
    paths = load_asset_paths(REPO_ROOT)
    sys.path.insert(0, str(paths["v4b_models"] / "code"))
    from casmi import chem, pool as pool_mod

    P = pool_mod.Pool(str(paths["unified_work"]))
    with open(REPO_ROOT / "work" / "eval_cache" / "queries_meta.pkl", "rb") as f:
        queries = pickle.load(f)
    with open(REPO_ROOT / "work" / "eval_cache" / "fp_preds.pkl", "rb") as f:
        fp_preds = pickle.load(f)

    pc_chan = PubChemChannel(paths["pop_prior_view"], P.bits, set(P.key), device="cuda")

    e180_probe: List[Tuple[int, dict, dict]] = []
    for qi, q in enumerate(queries):
        if q["split"] != "e180_unseen":
            continue
        hits = pc_chan.fetch_window_metadata(q["target"], ppm=10.0, fallback_ppm=25.0)
        n_win = len(hits["mass"])
        if 0 < n_win <= 12000:
            tk = q["key"]
            # Check ik14 OR score_key match in hits
            if tk in set(str(x) for x in hits["ik14"]):
                e180_probe.append((qi, q, hits))
                if len(e180_probe) >= 30:
                    break

    print(f"[Probe] Selected {len(e180_probe)} e180_unseen queries (n_win <= 12000, in PubChem +-10 ppm)", flush=True)
    n_wins = [len(h["mass"]) for _, _, h in e180_probe]
    print(f"  Window sizes: min={min(n_wins)}, median={int(np.median(n_wins))}, max={max(n_wins)}, total={sum(n_wins)}", flush=True)

    # Parallel full-window ECFP4 across 4 CPU workers (no max_ecfp_scan cap)
    t_ecfp = time.time()
    n_workers = min(4, os.cpu_count() or 2)
    tables: Dict[int, dict] = {}
    z3_map = {qi: query_logit_vec(fp_preds, qi, ("A", "B", "D"), standardize_models=True) for qi, _, _ in e180_probe}
    z11_map = {
        qi: query_logit_vec(
            fp_preds,
            qi,
            ("A", "B", "D", "D2", "full1", "hardneg", "fold0", "fold1", "fold2", "fold3", "fold4"),
            standardize_models=True,
        )
        for qi, _, _ in e180_probe
    }

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(paths["v4b_models"] / "code"), P.bits, pc_chan.raw_ecfp4),
    ) as ex:
        # Step A: Full-window ECFP4 screening on all n_win
        for qi, q, hits in e180_probe:
            smis = list(hits["smiles"])
            cs = max(250, (len(smis) + n_workers - 1) // n_workers)
            chunks = [smis[i : i + cs] for i in range(0, len(smis), cs)]
            parts = list(ex.map(_worker_ecfp4, chunks))
            E = np.concatenate([p[0] for p in parts], axis=0).astype(np.float32)
            ok = np.concatenate([p[1] for p in parts], axis=0)
            valid_idx = np.flatnonzero(ok)

            # Take union of top-500 ECFP4 (by z11 AND z3) + top-300 popularity
            sc11 = E[valid_idx] @ z11_map[qi][pc_chan.sel_ecfp4].astype(np.float32)
            sc3 = E[valid_idx] @ z3_map[qi][pc_chan.sel_ecfp4].astype(np.float32)
            pop_v = compute_prior_vector(
                hits["lsid"][valid_idx],
                hits["lpmid"][valid_idx],
                hits["np"][valid_idx],
                hits["lotus_refs"][valid_idx],
                hits["lsynonyms"][valid_idx],
                hits["src_mask"][valid_idx],
                PriorConfig(lam_pop=0.25, w_np=1.0, w_lotus=0.5),
            )
            k_e = min(500, len(valid_idx))
            k_p = min(300, len(valid_idx))
            short = np.unique(
                np.concatenate([
                    valid_idx[np.argpartition(-sc11, k_e - 1)[:k_e]],
                    valid_idx[np.argpartition(-sc3, k_e - 1)[:k_e]],
                    valid_idx[np.argpartition(-pop_v, k_p - 1)[:k_p]],
                ])
            )

            # Full 10,226-bit FP on shortlist
            s_smis = [smis[int(i)] for i in short]
            f_cs = max(64, (len(s_smis) + n_workers - 1) // n_workers)
            f_chunks = [s_smis[i : i + f_cs] for i in range(0, len(s_smis), f_cs)]
            f_parts = list(ex.map(_worker_full_fp, f_chunks))
            F = np.concatenate([p[0] for p in f_parts], axis=0)
            f_ok = np.concatenate([p[1] for p in f_parts], axis=0)
            short = short[f_ok]
            F = F[f_ok]

            tables[qi] = dict(
                n_win=len(smis),
                smiles=np.asarray([smis[int(i)] for i in short], dtype=object),
                ik14=hits["ik14"][short],
                formula=np.asarray([""] * len(short), dtype=object),
                mass=hits["mass"][short],
                fp_packed=np.packbits(F, axis=1),
                lsid=hits["lsid"][short],
                lpmid=hits["lpmid"][short],
                np=hits["np"][short],
                lotus_refs=hits["lotus_refs"][short],
                lsynonyms=hits["lsynonyms"][short],
                src_mask=hits["src_mask"][short],
            )
    print(f"  Full-window screening completed in {time.time() - t_ecfp:.1f}s", flush=True)

    probe_results = {}
    truths = [q["key"] for _, q, _ in e180_probe]
    in_short = sum(1 for qi, q, _ in e180_probe if q["key"] in set(str(x) for x in tables[qi]["ik14"]))
    probe_results["n_queries"] = len(e180_probe)
    probe_results["median_n_win"] = int(np.median(n_wins))
    probe_results["shortlist_recall"] = round(in_short / len(e180_probe), 4)

    for z_name, z_map in [("ABD_3models", z3_map), ("full_11models", z11_map)]:
        for p_name, p_cfg in [
            ("pop_only_0.15", PriorConfig(lam_pop=0.15, w_np=0.0, w_lotus=0.0)),
            ("pop_np_0.25", PriorConfig(lam_pop=0.25, w_np=1.0, w_lotus=0.5)),
        ]:
            preds = []
            for qi, q, _ in e180_probe:
                res = pc_chan.rank_shortlist(
                    tables[qi],
                    z_vec=z_map[qi],
                    prior_cfg=p_cfg,
                    exclude_keys=pc_chan.pool_keys,
                    truth_key=q["key"],
                    top_k=25,
                    compute_sk=True,
                )
                preds.append(res["keys"])
            m = score_ranked_lists(preds, truths)
            probe_results[f"{z_name}__{p_name}"] = m
            print(f"  [Trial 3d] {z_name:14s} | {p_name:14s} -> mrr25={m['mrr25']:.4f} r1={m['r1']:.4f} r5={m['r5']:.4f} r25={m['r25']:.4f}", flush=True)

    trials_path = REPO_ROOT / "results" / "pretrained_trials.json"
    trials = json.loads(trials_path.read_text())
    trials["trial3d_e180_fullwindow_probe"] = probe_results
    trials_path.write_text(json.dumps(trials, indent=2))
    print(f"Saved Trial 3d to {trials_path} in {time.time() - t0:.1f}s (shortlist_recall={in_short}/{len(e180_probe)})")


if __name__ == "__main__":
    main()
