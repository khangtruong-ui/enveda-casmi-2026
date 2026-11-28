"""Stage-2 Feature-Rich GBDT Candidate Reranker (LightGBM LambdaRank + CatBoost YetiRank)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupKFold

from src.chemistry import (
    DIAGNOSTIC_NEUTRAL_LOSSES,
    FP_MACCS_BITS,
    FP_MORGAN2_BITS,
    FP_MORGAN3_BITS,
    FP_TOTAL_BITS,
    unpack_fp_batch,
)
from src.metrics import evaluate_predictions

CACHE_DIR = Path("/kaggle/working/casmi26_work/cache")
OOF_DIR = Path("/kaggle/working/casmi26_work/oof")
MODELS_DIR = Path("/kaggle/working/casmi26_work/models")
RESULTS_DIR = Path("/root/enveda-casmi-2026/results")
TOP_M = 200


def compute_query_nl_observed(
    mol_meta: pd.DataFrame,
    mol_ids: List[str],
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    spec_indices_in_array: np.ndarray | None = None,
) -> np.ndarray:
    """Compute max observed relative intensity near each of 12 diagnostic neutral losses per molecule_id."""
    n_q = len(mol_ids)
    id_to_qi = {m: i for i, m in enumerate(mol_ids)}
    n_nl = len(DIAGNOSTIC_NEUTRAL_LOSSES)
    loss_das = np.array([x[1] for x in DIAGNOSTIC_NEUTRAL_LOSSES], dtype=np.float32)
    out = np.zeros((n_q, n_nl), dtype=np.float32)

    pmzs = mol_meta["precursor_mz"].to_numpy(dtype=np.float32)
    m_ids = mol_meta["molecule_id"].tolist()

    for row_i in range(len(mol_meta)):
        arr_i = int(spec_indices_in_array[row_i]) if spec_indices_in_array is not None else row_i
        mzs = peak_mz[arr_i]
        ints = peak_int[arr_i].astype(np.float32)
        valid = (mzs > 0.0) & (ints > 0.0)
        if not np.any(valid):
            continue
        nl_obs = pmzs[row_i] - mzs[valid]
        in_obs = ints[valid]
        qi = id_to_qi[m_ids[row_i]]
        for j, lda in enumerate(loss_das):
            hits = in_obs[np.abs(nl_obs - lda) <= 0.10]
            if len(hits) > 0:
                val = float(np.max(hits))
                if val > out[qi, j]:
                    out[qi, j] = val
    return out


@torch.no_grad()
def compute_subfp_scores_gpu(
    q_probs_res: np.ndarray,
    q_probs_trf: np.ndarray,
    cand_fps_packed: np.ndarray,
    sub_q: np.ndarray,
    sub_c: np.ndarray,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Compute full & sub-FP (Morgan2, Morgan3, MACCS) Tanimoto, Cosine, Dice, Prec, Rec on top-M."""
    pr_t = torch.from_numpy(q_probs_res.astype(np.float32)).to(device=device)
    pt_t = torch.from_numpy(q_probs_trf.astype(np.float32)).to(device=device)
    pe_t = 0.5 * (pr_t + pt_t)

    n = len(sub_q)
    slices = {
        "all": (0, FP_TOTAL_BITS),
        "m2": (0, FP_MORGAN2_BITS),
        "m3": (FP_MORGAN2_BITS, FP_MORGAN2_BITS + FP_MORGAN3_BITS),
        "maccs": (FP_MORGAN2_BITS + FP_MORGAN3_BITS, FP_TOTAL_BITS),
    }

    res: Dict[str, np.ndarray] = {}
    for key in [
        "tani_m2_ens", "tani_m3_ens", "tani_maccs_ens",
        "cos_all_ens", "dice_all_ens", "prec_all_ens", "rec_all_ens",
        "tani_m2_res", "tani_m2_trf", "cos_all_res", "cos_all_trf",
    ]:
        res[key] = np.zeros(n, dtype=np.float32)

    bs = 32768
    for s in range(0, n, bs):
        e = min(s + bs, n)
        qt = torch.from_numpy(sub_q[s:e]).to(device=device, dtype=torch.long)
        cb_full = torch.from_numpy(unpack_fp_batch(cand_fps_packed[sub_c[s:e]])).to(device=device, dtype=torch.float32)
        pe_full = pe_t[qt]
        pr_full = pr_t[qt]
        pt_full = pt_t[qt]

        inter_e = (pe_full * cb_full).sum(dim=1)
        sum_pe = pe_full.sum(dim=1).clamp(min=1e-6)
        sum_c = cb_full.sum(dim=1).clamp(min=1e-6)
        norm_pe = torch.linalg.norm(pe_full, dim=1).clamp(min=1e-6)
        norm_c = torch.linalg.norm(cb_full, dim=1).clamp(min=1e-6)
        res["cos_all_ens"][s:e] = (inter_e / (norm_pe * norm_c)).cpu().numpy()
        res["dice_all_ens"][s:e] = (2.0 * inter_e / (sum_pe + sum_c)).cpu().numpy()
        res["prec_all_ens"][s:e] = (inter_e / sum_pe).cpu().numpy()
        res["rec_all_ens"][s:e] = (inter_e / sum_c).cpu().numpy()

        inter_r = (pr_full * cb_full).sum(dim=1)
        inter_t = (pt_full * cb_full).sum(dim=1)
        res["cos_all_res"][s:e] = (inter_r / (torch.linalg.norm(pr_full, dim=1).clamp(min=1e-6) * norm_c)).cpu().numpy()
        res["cos_all_trf"][s:e] = (inter_t / (torch.linalg.norm(pt_full, dim=1).clamp(min=1e-6) * norm_c)).cpu().numpy()

        for sname, (a, b) in [("m2", slices["m2"]), ("m3", slices["m3"]), ("maccs", slices["maccs"])]:
            cb_s = cb_full[:, a:b]
            pe_s = pe_full[:, a:b]
            inter = (pe_s * cb_s).sum(dim=1)
            denom = (pe_s.sum(dim=1) + cb_s.sum(dim=1) - inter).clamp(min=1e-6)
            res[f"tani_{sname}_ens"][s:e] = (inter / denom).cpu().numpy()
            if sname == "m2":
                pr_s = pr_full[:, a:b]
                pt_s = pt_full[:, a:b]
                ir = (pr_s * cb_s).sum(dim=1)
                it = (pt_s * cb_s).sum(dim=1)
                res["tani_m2_res"][s:e] = (ir / (pr_s.sum(dim=1) + cb_s.sum(dim=1) - ir).clamp(min=1e-6)).cpu().numpy()
                res["tani_m2_trf"][s:e] = (it / (pt_s.sum(dim=1) + cb_s.sum(dim=1) - it).clamp(min=1e-6)).cpu().numpy()

    return res


@torch.no_grad()
def compute_analog_candidate_features(
    sub_q: np.ndarray,
    sub_c: np.ndarray,
    nbr_mol_idx: np.ndarray,
    nbr_sim: np.ndarray,
    mol_fps_packed: np.ndarray,
    cand_fps_packed: np.ndarray,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Compute structural Tanimoto between each candidate and top-20 spectral analogs in safe 4096 chunks."""
    n = len(sub_q)
    top1_sim = nbr_sim[:, 0]
    top3_sim_mean = nbr_sim[:, :3].mean(axis=1)

    n_q, k_nbr = nbr_mol_idx.shape
    safe_nbr = np.where(nbr_mol_idx >= 0, nbr_mol_idx, 0)
    nbr_bits = torch.from_numpy(
        unpack_fp_batch(mol_fps_packed[safe_nbr.reshape(-1)]).reshape(n_q, k_nbr, FP_TOTAL_BITS)
    ).to(device=device, dtype=torch.float16)
    nbr_valid = torch.from_numpy((nbr_mol_idx >= 0).astype(np.float32)).to(device=device)
    nbr_w = torch.from_numpy(np.maximum(nbr_sim, 0.0)).to(device=device, dtype=torch.float32) * nbr_valid
    nbr_sum = nbr_bits.float().sum(dim=-1)  # (n_q, K)

    max_tani = np.zeros(n, dtype=np.float32)
    top3_tani = np.zeros(n, dtype=np.float32)
    w_tani = np.zeros(n, dtype=np.float32)

    bs = 4096
    for s in range(0, n, bs):
        e = min(s + bs, n)
        qt = torch.from_numpy(sub_q[s:e]).to(device=device, dtype=torch.long)
        cb_f16 = torch.from_numpy(unpack_fp_batch(cand_fps_packed[sub_c[s:e]])).to(device=device, dtype=torch.float16)
        cb_sum = cb_f16.float().sum(dim=1, keepdim=True)  # (bs, 1)
        nb_f16 = nbr_bits[qt]  # (bs, K, D)
        inter = torch.bmm(cb_f16.unsqueeze(1), nb_f16.transpose(1, 2)).squeeze(1).float()  # (bs, K)
        union = (cb_sum + nbr_sum[qt] - inter).clamp(min=1e-6)
        tani = (inter / union) * nbr_valid[qt]

        max_tani[s:e] = tani.amax(dim=1).cpu().numpy()
        top3_tani[s:e] = tani[:, :3].mean(dim=1).cpu().numpy()
        w = nbr_w[qt]
        w_tani[s:e] = ((tani * w).sum(dim=1) / (w.sum(dim=1) + 1e-6)).cpu().numpy()

    return {
        "analog_max_tani": max_tani,
        "analog_top3_tani": top3_tani,
        "analog_w_tani": w_tani,
        "analog_top1_spec_sim": top1_sim[sub_q],
        "analog_top3_spec_sim": top3_sim_mean[sub_q],
        "analog_sim_x_tani": top1_sim[sub_q] * max_tani,
    }


def build_feature_matrix(split_name: str, device: torch.device) -> Tuple[pd.DataFrame, np.ndarray, List[str], pd.DataFrame]:
    t0 = time.time()
    print(f"[{split_name}] Building Stage-2 reranker features (top_M={TOP_M})...")
    queries = pd.read_parquet(CACHE_DIR / f"cand_{split_name}_queries.parquet")
    cand_tbl = pd.read_parquet(CACHE_DIR / f"cand_{split_name}_table.parquet")
    edges = pd.read_parquet(CACHE_DIR / f"cand_{split_name}_edges.parquet")
    cand_fps = np.load(CACHE_DIR / f"cand_{split_name}_fps_packed.npy")
    cand_desc_raw = np.load(CACHE_DIR / f"cand_{split_name}_desc.npy")
    cand_nl = np.load(CACHE_DIR / f"cand_{split_name}_nl.npy")
    cand_np_meta = np.load(CACHE_DIR / f"cand_{split_name}_np_meta.npy")
    desc_stats = np.load(CACHE_DIR / "desc_stats.npz")
    cand_desc_norm = np.clip((cand_desc_raw - desc_stats["mean"]) / desc_stats["std"], -10.0, 10.0).astype(np.float32)

    ns = np.load(OOF_DIR / f"neural_scores_{split_name}.npz")
    edges["tani_res"] = ns["tani_resnet"]
    edges["tani_trf"] = ns["tani_transformer"]
    edges["tani_ens"] = 0.5 * (ns["tani_resnet"] + ns["tani_transformer"])
    edges["dual_res"] = ns["dual_resnet"]
    edges["dual_trf"] = ns["dual_transformer"]
    edges["dual_ens"] = 0.5 * (ns["dual_resnet"] + ns["dual_transformer"])
    edges["llr_res"] = ns["llr_resnet"]
    edges["llr_trf"] = ns["llr_transformer"]
    if "tani_multispec" in ns.files:
        edges["tani_ms"] = ns["tani_multispec"]
        edges["dual_ms"] = ns["dual_multispec"]
        edges["llr_ms"] = ns["llr_multispec"]
    edges["blend"] = ns["blend"]

    # Query candidate window count
    win_cnts = edges.groupby("q_idx")["cand_idx"].transform("count").to_numpy(dtype=np.float32)
    edges["log_win_cands"] = np.log1p(win_cnts)

    # Select top TOP_M per query by Stage-1 blend
    edges_sorted = edges.sort_values(["q_idx", "blend"], ascending=[True, False])
    edges_sorted["stage1_rank"] = edges_sorted.groupby("q_idx").cumcount() + 1
    sub = edges_sorted[edges_sorted["stage1_rank"] <= TOP_M].copy().reset_index(drop=True)

    sub_q = sub["q_idx"].to_numpy(dtype=np.int64)
    sub_c = sub["cand_idx"].to_numpy(dtype=np.int64)
    mol_ids = queries["molecule_id"].tolist()
    n_q = len(mol_ids)

    # Query-level listwise stats on top-M
    for col in ["blend", "tani_ens", "dual_ens", "llr_res", "llr_trf"]:
        g = sub.groupby("q_idx")[col]
        mu = g.transform("mean").to_numpy(dtype=np.float32)
        sd = g.transform("std").fillna(1.0).to_numpy(dtype=np.float32)
        mx = g.transform("max").to_numpy(dtype=np.float32)
        sub[f"{col}_qz"] = (sub[col].to_numpy(dtype=np.float32) - mu) / np.maximum(sd, 1e-4)
        sub[f"{col}_gap_max"] = mx - sub[col].to_numpy(dtype=np.float32)
        if col == "blend":
            # Gap to 2nd best
            second = sub.groupby("q_idx")[col].transform(lambda x: x.nlargest(2).iloc[-1] if len(x) >= 2 else x.iloc[0]).to_numpy(dtype=np.float32)
            sub["blend_gap_2nd"] = second - sub[col].to_numpy(dtype=np.float32)
            sub["blend_qstd"] = sd

    sub["stage1_rr"] = 1.0 / sub["stage1_rank"].to_numpy(dtype=np.float32)
    sub["abs_delta_ppm"] = np.abs(sub["delta_ppm"].to_numpy(dtype=np.float32))
    sub["mass_gauss_5ppm"] = np.exp(-0.5 * (sub["delta_ppm"].to_numpy(dtype=np.float32) / 5.0) ** 2)

    # Query metadata (n_spectra, has_pos, has_neg, has_both)
    if split_name == "val":
        mol_meta = pd.read_parquet(CACHE_DIR / "val_panel_meta.parquet")
        peak_mz = np.load(CACHE_DIR / "train_peak_mz.npy", mmap_mode="r")
        peak_int = np.load(CACHE_DIR / "train_peak_int.npy", mmap_mode="r")
        spec_idx_arr = mol_meta["spec_idx"].to_numpy(dtype=np.int64)
    else:
        mol_meta = pd.read_parquet(CACHE_DIR / "test_meta.parquet")
        peak_mz = np.load(CACHE_DIR / "test_peak_mz.npy")
        peak_int = np.load(CACHE_DIR / "test_peak_int.npy")
        spec_idx_arr = None

    q_meta_grp = mol_meta.groupby("molecule_id").agg(
        n_spec=("polarity", "count"),
        has_pos=("polarity", "max"),
        min_pol=("polarity", "min"),
    )
    q_meta_grp["has_neg"] = 1 - q_meta_grp["min_pol"]
    q_meta_grp["has_both_pol"] = (q_meta_grp["has_pos"] & q_meta_grp["has_neg"]).astype(np.int8)
    q_meta_grp = q_meta_grp.reindex(mol_ids)
    sub["q_n_spec"] = q_meta_grp["n_spec"].to_numpy(dtype=np.float32)[sub_q]
    sub["q_has_pos"] = q_meta_grp["has_pos"].to_numpy(dtype=np.float32)[sub_q]
    sub["q_has_both_pol"] = q_meta_grp["has_both_pol"].to_numpy(dtype=np.float32)[sub_q]

    # Sub-FP scores
    subfp = compute_subfp_scores_gpu(
        ns["probs_resnet"], ns["probs_transformer"], cand_fps, sub_q, sub_c, device
    )
    for k, v in subfp.items():
        sub[k] = v

    # Predicted vs exact RDKit descriptors
    dp_ens = 0.5 * (ns["dp_resnet"] + ns["dp_transformer"])
    dp_q = dp_ens[sub_q]
    dc_c = cand_desc_norm[sub_c]
    diff_d = dp_q - dc_c
    sub["desc_l1"] = np.abs(diff_d).mean(axis=1)
    sub["desc_l2"] = np.sqrt((diff_d ** 2).mean(axis=1))
    # Key individual descriptor residuals: MolLogP(1), TPSA(2), HBD(3), HBA(4), AromRings(6), FracCSP3(9), Heavy(10), N(16), O(17), S(19), Cl(21)
    for idx_d, dname in [(1, "logp"), (2, "tpsa"), (3, "hbd"), (4, "hba"), (6, "arom"), (9, "fsp3"), (10, "heavy"), (16, "N"), (17, "O"), (19, "S"), (21, "Cl")]:
        sub[f"desc_abs_err_{dname}"] = np.abs(diff_d[:, idx_d])

    # Neutral loss substructure consistency
    q_nl_obs = compute_query_nl_observed(mol_meta, mol_ids, peak_mz, peak_int, spec_idx_arr)
    q_nl_e = q_nl_obs[sub_q]
    c_nl_e = cand_nl[sub_c].astype(np.float32)
    sub["nl_match_sum"] = (q_nl_e * c_nl_e).sum(axis=1)
    sub["nl_mismatch_sum"] = (q_nl_e * (1.0 - c_nl_e)).sum(axis=1)
    sub["nl_net_score"] = sub["nl_match_sum"] - 0.3 * sub["nl_mismatch_sum"]
    for j, (nl_name, _, _) in enumerate(DIAGNOSTIC_NEUTRAL_LOSSES[:6]):
        sub[f"nl_match_{nl_name}"] = q_nl_e[:, j] * c_nl_e[:, j]

    # Analog / Molecular Networking features
    nbr_npz = np.load(CACHE_DIR / f"analog_neighbors_{split_name}.npz")
    mol_fps_packed = np.load(CACHE_DIR / "mol_fps_packed.npy")
    analog_feats = compute_analog_candidate_features(
        sub_q, sub_c, nbr_npz["nbr_mol_idx"], nbr_npz["nbr_sim"], mol_fps_packed, cand_fps, device
    )
    for k, v in analog_feats.items():
        sub[k] = v

    # Candidate chemical priors (NOTE: NO in_coconut / in_train_ref due to coco_candidates excluding train.parquet!)
    sub["in_np_table"] = sub["in_np_table"].astype(np.float32)
    np_m = cand_np_meta[sub_c]  # [in_lotus, in_npatlas, n_org, n_ref, pubmed, pubchem_sub]
    sub["np_in_lotus"] = np_m[:, 0]
    sub["np_in_npatlas"] = np_m[:, 1]
    sub["np_log_org"] = np.log1p(np.maximum(np_m[:, 2], 0.0))
    sub["np_log_ref"] = np.log1p(np.maximum(np_m[:, 3], 0.0))
    sub["np_log_pubmed"] = np.log1p(np.maximum(np_m[:, 4], 0.0))
    sub["np_log_substances"] = np.log1p(np.maximum(np_m[:, 5], 0.0))

    raw_d = cand_desc_raw[sub_c]
    sub["cand_logp"] = raw_d[:, 1]
    sub["cand_tpsa"] = raw_d[:, 2]
    sub["cand_rot_bonds"] = raw_d[:, 5]
    sub["cand_ring_count"] = raw_d[:, 8]
    sub["cand_fsp3"] = raw_d[:, 9]
    sub["cand_heavy"] = raw_d[:, 10]
    sub["cand_hetero_ratio"] = raw_d[:, 11] / np.maximum(raw_d[:, 10], 1.0)
    sub["cand_bertz_ct"] = raw_d[:, 13]
    # CHNOPS only (no halogens)
    halogens = raw_d[:, 20] + raw_d[:, 21] + raw_d[:, 22] + raw_d[:, 23]
    sub["cand_chnops_only"] = (halogens == 0).astype(np.float32)

    # Target label for Val
    cand_iks = cand_tbl["inchikey14"].to_numpy()
    sub["cand_ik14"] = cand_iks[sub_c]
    if "true_ik14" in queries.columns:
        true_iks = queries["true_ik14"].to_numpy()[sub_q]
        sub["label"] = (sub["cand_ik14"].to_numpy() == true_iks).astype(np.int32)
        sub["true_ik14"] = true_iks

    exclude_cols = {
        "q_idx", "cand_idx", "cand_ik14", "true_ik14", "label",
        "in_train_ref", "in_coconut", "in_pubchem",
    }
    feat_cols = [c for c in sub.columns if c not in exclude_cols]
    X = sub[feat_cols].to_numpy(dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"[{split_name}] Built {len(sub):,} candidate rows x {len(feat_cols)} features in {time.time() - t0:.1f}s")
    return sub, X, feat_cols, queries


def q_znorm(q_idx: np.ndarray, s: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"q": q_idx, "s": s})
    mu = df.groupby("q")["s"].transform("mean").to_numpy(dtype=np.float32)
    sd = df.groupby("q")["s"].transform("std").fillna(1.0).to_numpy(dtype=np.float32)
    return (s - mu) / np.maximum(sd, 1e-4)


def eval_sub_df(sub_df: pd.DataFrame, score_col: str, queries: pd.DataFrame, true_map: Dict[str, str]) -> Dict[str, float]:
    mol_ids = queries["molecule_id"].tolist()
    sorted_df = sub_df.sort_values(["q_idx", score_col], ascending=[True, False])
    preds: Dict[str, List[str]] = {}
    for qi, grp in sorted_df.groupby("q_idx", sort=False):
        preds[mol_ids[int(qi)]] = grp["cand_ik14"].to_numpy()[:25].tolist()
    return evaluate_predictions(preds, true_map)


def main() -> None:
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    val_sub, X_val, feat_cols, val_queries = build_feature_matrix("val", device)
    test_sub, X_test, _, test_queries = build_feature_matrix("test", device)

    val_meta = pd.read_parquet(CACHE_DIR / "val_panel_meta.parquet")
    mol_is_np = val_meta.groupby("molecule_id")["is_np_lib"].max().to_dict()
    true_map_all = dict(zip(val_queries["molecule_id"], val_queries["true_ik14"]))
    true_map_np = {m: ik for m, ik in true_map_all.items() if mol_is_np.get(m, 0) == 1}
    true_map_synth = {m: ik for m, ik in true_map_all.items() if mol_is_np.get(m, 0) == 0}

    # Queries whose true_ik14 exists anywhere in cand_val_edges (conditional-on-pool-hit evaluation)
    full_edges = pd.read_parquet(CACHE_DIR / "cand_val_edges.parquet", columns=["q_idx", "cand_idx"])
    cand_tbl = pd.read_parquet(CACHE_DIR / "cand_val_table.parquet", columns=["inchikey14"])
    full_edges["cand_ik"] = cand_tbl["inchikey14"].to_numpy()[full_edges["cand_idx"].to_numpy()]
    full_edges["true_ik"] = val_queries["true_ik14"].to_numpy()[full_edges["q_idx"].to_numpy()]
    in_pool_q_set = set(full_edges.loc[full_edges["cand_ik"] == full_edges["true_ik"], "q_idx"].unique().tolist())
    val_mol_ids_list = val_queries["molecule_id"].tolist()
    true_map_in_pool = {val_mol_ids_list[q]: true_map_all[val_mol_ids_list[q]] for q in in_pool_q_set}

    # Report Top-M=200 stage-1 recall ceiling
    hit_200 = val_sub.groupby("q_idx")["label"].max()
    recall_200_all = float(hit_200.sum() / len(val_queries))
    pos_queries = set(hit_200[hit_200 > 0].index.tolist())
    print(f"Stage-1 Top-{TOP_M} Recall Ceiling on Val Panel: {recall_200_all:.4f} ({len(pos_queries)} positive queries / {len(in_pool_q_set)} in full pool)")

    # 5-fold GroupKFold CV on Val Panel grouped by true_ik14
    gkf = GroupKFold(n_splits=5)
    y_val = val_sub["label"].to_numpy(dtype=np.int32)
    q_val_all = val_sub["q_idx"].to_numpy(dtype=np.int32)
    groups = val_sub["true_ik14"].to_numpy()

    oof_lgb = np.zeros(len(val_sub), dtype=np.float32)
    oof_cat = np.zeros(len(val_sub), dtype=np.float32)
    test_lgb = np.zeros(len(test_sub), dtype=np.float32)
    test_cat = np.zeros(len(test_sub), dtype=np.float32)
    feat_imp_gain = np.zeros(len(feat_cols), dtype=np.float64)

    for fold_id, (tr_idx, va_idx) in enumerate(gkf.split(X_val, y_val, groups=groups)):
        # Filter training & early-stopping eval strictly to queries with >=1 positive candidate in top-M
        tr_pos_mask = np.isin(q_val_all[tr_idx], list(pos_queries))
        va_pos_mask = np.isin(q_val_all[va_idx], list(pos_queries))
        tr_pos_idx = tr_idx[tr_pos_mask]
        va_pos_idx = va_idx[va_pos_mask]

        q_tr = q_val_all[tr_pos_idx]
        q_va_pos = q_val_all[va_pos_idx]
        tr_order = np.argsort(q_tr, kind="mergesort")
        va_pos_order = np.argsort(q_va_pos, kind="mergesort")
        tr_idx_s = tr_pos_idx[tr_order]
        va_pos_idx_s = va_pos_idx[va_pos_order]

        grp_tr = np.bincount(pd.factorize(q_tr[tr_order])[0])
        grp_va_pos = np.bincount(pd.factorize(q_va_pos[va_pos_order])[0])

        # LightGBM LambdaRank
        lgb_model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[1, 5, 25],
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_estimators=1500,
            random_state=42 + fold_id,
            n_jobs=4,
            verbose=-1,
        )
        lgb_model.fit(
            X_val[tr_idx_s],
            y_val[tr_idx_s],
            group=grp_tr,
            eval_set=[(X_val[va_pos_idx_s], y_val[va_pos_idx_s])],
            eval_group=[grp_va_pos],
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        # Predict on ALL validation fold rows (including all-zero queries for complete OOF evaluation)
        oof_lgb[va_idx] = lgb_model.predict(X_val[va_idx])
        test_lgb += lgb_model.predict(X_test) / 5.0
        feat_imp_gain += lgb_model.booster_.feature_importance(importance_type="gain") / 5.0

        # CatBoost YetiRank
        tr_pool = Pool(data=X_val[tr_idx_s], label=y_val[tr_idx_s], group_id=q_tr[tr_order])
        va_pool = Pool(data=X_val[va_pos_idx_s], label=y_val[va_pos_idx_s], group_id=q_va_pos[va_pos_order])
        cat_model = CatBoostRanker(
            loss_function="YetiRank",
            iterations=1200,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=42 + fold_id,
            task_type="CPU",
            thread_count=4,
            verbose=False,
        )
        cat_model.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=80, verbose=False)
        oof_cat[va_idx] = cat_model.predict(X_val[va_idx])
        test_cat += cat_model.predict(X_test) / 5.0
        print(f"  Reranker fold {fold_id} done (lgb best_iter={lgb_model.best_iteration_}, cat best_iter={cat_model.get_best_iteration()})")

    val_sub["lgb_score"] = oof_lgb
    val_sub["cat_score"] = oof_cat
    test_sub["lgb_score"] = test_lgb
    test_sub["cat_score"] = test_cat

    # Optimize final blend weights (z-normalized per query)
    vq = val_sub["q_idx"].to_numpy()
    tq = test_sub["q_idx"].to_numpy()
    z_lgb_v = q_znorm(vq, oof_lgb)
    z_cat_v = q_znorm(vq, oof_cat)
    z_nn_v = q_znorm(vq, val_sub["blend"].to_numpy(dtype=np.float32))

    z_lgb_t = q_znorm(tq, test_lgb)
    z_cat_t = q_znorm(tq, test_cat)
    z_nn_t = q_znorm(tq, test_sub["blend"].to_numpy(dtype=np.float32))

    best_w = (0.5, 0.4, 0.1)
    best_mrr = -1.0
    for w_l in [0.3, 0.4, 0.5, 0.6, 0.7]:
        for w_c in [0.2, 0.3, 0.4, 0.5]:
            w_n = round(1.0 - w_l - w_c, 2)
            if w_n < -1e-6 or w_n > 0.35:
                continue
            val_sub["tmp_ens"] = w_l * z_lgb_v + w_c * z_cat_v + w_n * z_nn_v
            res = eval_sub_df(val_sub, "tmp_ens", val_queries, true_map_all)
            if res["mrr@25"] > best_mrr:
                best_mrr = res["mrr@25"]
                best_w = (w_l, w_c, w_n)

    val_sub["final_score"] = best_w[0] * z_lgb_v + best_w[1] * z_cat_v + best_w[2] * z_nn_v
    test_sub["final_score"] = best_w[0] * z_lgb_t + best_w[1] * z_cat_t + best_w[2] * z_nn_t

    # Save metrics
    metrics_path = RESULTS_DIR / "metrics.json"
    metrics = json.load(open(metrics_path)) if metrics_path.exists() else {}
    metrics["stage1_top200_recall_val_all"] = round(recall_200_all, 4)
    for mname, col in [
        ("stage2_lgbm_lambdarank", "lgb_score"),
        ("stage2_catboost_yetirank", "cat_score"),
        ("stage2_final_ensemble", "final_score"),
    ]:
        metrics[mname] = {
            "weights_lgb_cat_nn": list(best_w) if mname == "stage2_final_ensemble" else None,
            "val_all": eval_sub_df(val_sub, col, val_queries, true_map_all),
            "val_np_lib": eval_sub_df(val_sub, col, val_queries, true_map_np),
            "val_synth": eval_sub_df(val_sub, col, val_queries, true_map_synth),
            "val_in_pool": eval_sub_df(val_sub, col, val_queries, true_map_in_pool),
        }
        print(f"[{mname}] val_all: {metrics[mname]['val_all']} | val_in_pool: {metrics[mname]['val_in_pool']}")

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Save feature importances
    imp_df = pd.DataFrame({"feature": feat_cols, "gain_importance": feat_imp_gain}).sort_values(
        "gain_importance", ascending=False
    )
    imp_df.head(25).to_csv(RESULTS_DIR / "reranker_feature_importance.csv", index=False)

    # Save test reranked candidates for predict.py
    test_cand_tbl = pd.read_parquet(CACHE_DIR / "cand_test_table.parquet")
    test_sub["cand_smiles"] = test_cand_tbl["smiles"].to_numpy()[test_sub["cand_idx"].to_numpy()]
    test_sub[["q_idx", "cand_idx", "cand_ik14", "cand_smiles", "final_score", "lgb_score", "cat_score", "blend", "in_coconut", "in_np_table", "in_train_ref"]].to_parquet(
        OOF_DIR / "test_reranked.parquet", index=False
    )

    # Error analysis on 15 hard failure cases
    err_cases = []
    val_sorted = val_sub.sort_values(["q_idx", "final_score"], ascending=[True, False])
    for qi, grp in val_sorted.groupby("q_idx", sort=False):
        if len(err_cases) >= 15:
            break
        q_row = val_queries.iloc[int(qi)]
        t_ik = q_row["true_ik14"]
        ranks = grp["cand_ik14"].tolist()
        if t_ik not in ranks:
            err_cases.append({
                "molecule_id": q_row["molecule_id"],
                "true_ik14": t_ik,
                "neutral_mass": round(float(q_row["query_neutral_mass"]), 4),
                "failure_type": "not_in_stage1_top200",
                "top1_pred_ik14": ranks[0] if ranks else None,
                "top1_score": round(float(grp["final_score"].iloc[0]), 4) if len(grp) else None,
            })
        else:
            r_idx = ranks.index(t_ik) + 1
            if r_idx > 25:
                t_row = grp.iloc[r_idx - 1]
                err_cases.append({
                    "molecule_id": q_row["molecule_id"],
                    "true_ik14": t_ik,
                    "neutral_mass": round(float(q_row["query_neutral_mass"]), 4),
                    "failure_type": "ranked_gt_25",
                    "true_rank": r_idx,
                    "true_tani_ens": round(float(t_row["tani_ens"]), 4),
                    "top1_tani_ens": round(float(grp["tani_ens"].iloc[0]), 4),
                    "true_delta_ppm": round(float(t_row["delta_ppm"]), 2),
                    "n_cands_in_pool": int(np.exp(float(t_row["log_win_cands"])) - 1),
                })

    with open(RESULTS_DIR / "error_analysis.json", "w") as f:
        json.dump({"sample_failures": err_cases}, f, indent=2)

    print(f"Stage-2 reranker & error analysis complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
