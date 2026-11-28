"""Phase 2 Classical & Spectral Analog Baselines (Method 0 & Method 1)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from src.chemistry import FP_TOTAL_BITS, unpack_fp_batch
from src.metrics import evaluate_predictions

CACHE_DIR = Path("/kaggle/working/casmi26_work/cache")
RESULTS_DIR = Path("/root/enveda-casmi-2026/results")
SPEC_DIM = 1500  # 1000 fragment bins (0..1000 Da @ 1 Da) + 500 NL bins (0..500 Da @ 1 Da)


def build_binned_spectra_batch(
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    precursor_mz: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Vectorized GPU 1-Da fragment + neutral-loss L2-normalized spectral vectors (FP16)."""
    mz = torch.from_numpy(peak_mz).to(device=device, dtype=torch.float32)
    inten = torch.from_numpy(peak_int.astype(np.float32)).to(device=device)
    pmz = torch.from_numpy(precursor_mz).to(device=device, dtype=torch.float32).unsqueeze(1)

    valid = (mz > 0.0) & (inten > 0.0)
    w = torch.sqrt(torch.clamp(inten, min=0.0)) * valid.float()

    B = mz.shape[0]
    out = torch.zeros((B, SPEC_DIM), device=device, dtype=torch.float32)

    # Fragment bins [0..999]
    f_bin = torch.clamp(mz.long(), min=0, max=999)
    out.scatter_add_(1, f_bin, w * (mz < 1000.0).float())

    # Neutral loss bins [1000..1499]
    nl = pmz - mz
    nl_valid = valid & (nl >= 0.5) & (nl < 500.0)
    nl_bin = 1000 + torch.clamp(nl.long(), min=0, max=499)
    out.scatter_add_(1, nl_bin, w * nl_valid.float())

    norm = torch.linalg.norm(out, dim=1, keepdim=True).clamp(min=1e-6)
    return (out / norm).half()


def compute_analog_neighbors(
    query_meta: pd.DataFrame,
    query_mz: np.ndarray,
    query_int: np.ndarray,
    ref_meta: pd.DataFrame,
    ref_mz: np.ndarray,
    ref_int: np.ndarray,
    split_name: str,
    top_k: int = 20,
    device_id: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find top_k unique reference molecule neighbors per query molecule_id via GPU cosine similarity."""
    t0 = time.time()
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")

    mol_ids = query_meta["molecule_id"].unique().tolist()
    n_q = len(mol_ids)
    q_id_to_row = {m: i for i, m in enumerate(mol_ids)}

    # Build query vectors in one shot
    q_vecs = build_binned_spectra_batch(
        query_mz, query_int, query_meta["precursor_mz"].to_numpy(dtype=np.float32), device
    )
    q_pol = torch.from_numpy(query_meta["polarity"].to_numpy(dtype=np.int8)).to(device)
    q_mol_row = np.array([q_id_to_row[m] for m in query_meta["molecule_id"]], dtype=np.int32)

    # Track top-K (spec-level top 40, then deduplicate by mol_idx per molecule_id)
    # Keep per-spectrum top_m = 40 from chunked scan over ref_meta
    top_m = 40
    n_qspec = len(query_meta)
    best_sims = torch.full((n_qspec, top_m), -1.0, device=device, dtype=torch.float16)
    best_mols = torch.full((n_qspec, top_m), -1, device=device, dtype=torch.int32)

    ref_spec_idx = ref_meta["spec_idx"].to_numpy(dtype=np.int64)
    ref_mol_idx = ref_meta["mol_idx"].to_numpy(dtype=np.int32)
    ref_pmz = ref_meta["precursor_mz"].to_numpy(dtype=np.float32)
    ref_pol = ref_meta["polarity"].to_numpy(dtype=np.int8)

    chunk_size = 50000
    q_batch = 4096
    n_ref = len(ref_spec_idx)
    print(f"[{split_name}] Searching {n_qspec:,} query spectra vs {n_ref:,} ref spectra on {device}...")

    for start in range(0, n_ref, chunk_size):
        end = min(start + chunk_size, n_ref)
        s_idx = ref_spec_idx[start:end]
        r_vecs = build_binned_spectra_batch(
            ref_mz[s_idx], ref_int[s_idx], ref_pmz[start:end], device
        )
        r_pol = torch.from_numpy(ref_pol[start:end]).to(device)
        r_mols = torch.from_numpy(ref_mol_idx[start:end]).to(device)

        for qs in range(0, n_qspec, q_batch):
            qe = min(qs + q_batch, n_qspec)
            sims = torch.matmul(q_vecs[qs:qe], r_vecs.T)  # (q_batch, chunk)
            pol_mask = q_pol[qs:qe].unsqueeze(1) == r_pol.unsqueeze(0)
            sims.masked_fill_(~pol_mask, -1.0)

            c_vals, c_idx = torch.topk(sims, k=min(top_m, end - start), dim=1)
            c_mols = r_mols[c_idx]

            merged_vals = torch.cat([best_sims[qs:qe], c_vals], dim=1)
            merged_mols = torch.cat([best_mols[qs:qe], c_mols], dim=1)
            top_vals, top_pos = torch.topk(merged_vals, k=top_m, dim=1)
            best_sims[qs:qe] = top_vals
            best_mols[qs:qe] = torch.gather(merged_mols, 1, top_pos)

    best_sims_np = best_sims.float().cpu().numpy()
    best_mols_np = best_mols.cpu().numpy()

    # Aggregate per molecule_id (take max similarity per unique ref mol_idx across query's spectra)
    out_mols = np.full((n_q, top_k), -1, dtype=np.int32)
    out_sims = np.zeros((n_q, top_k), dtype=np.float32)

    q_rows_by_mol: List[List[int]] = [[] for _ in range(n_q)]
    for s_i, qi in enumerate(q_mol_row):
        q_rows_by_mol[qi].append(s_i)

    for qi, s_list in enumerate(q_rows_by_mol):
        mol_best: Dict[int, float] = {}
        for s_i in s_list:
            for m_id, sim in zip(best_mols_np[s_i], best_sims_np[s_i]):
                if m_id < 0 or sim <= 0.0:
                    continue
                m_int = int(m_id)
                if sim > mol_best.get(m_int, -1.0):
                    mol_best[m_int] = float(sim)
        ranked = sorted(mol_best.items(), key=lambda x: -x[1])[:top_k]
        for j, (m_int, sim) in enumerate(ranked):
            out_mols[qi, j] = m_int
            out_sims[qi, j] = sim

    np.savez(CACHE_DIR / f"analog_neighbors_{split_name}.npz", nbr_mol_idx=out_mols, nbr_sim=out_sims)
    print(f"[{split_name}] Analog search finished in {time.time() - t0:.1f}s (mean top-1 sim={out_sims[:,0].mean():.4f})")
    return out_mols, out_sims


def evaluate_baselines() -> Dict[str, dict]:
    t0 = time.time()
    val_meta = pd.read_parquet(CACHE_DIR / "val_panel_meta.parquet")
    test_meta = pd.read_parquet(CACHE_DIR / "test_meta.parquet")
    train_meta = pd.read_parquet(CACHE_DIR / "train_meta.parquet")

    train_peak_mz = np.load(CACHE_DIR / "train_peak_mz.npy", mmap_mode="r")
    train_peak_int = np.load(CACHE_DIR / "train_peak_int.npy", mmap_mode="r")
    test_peak_mz = np.load(CACHE_DIR / "test_peak_mz.npy")
    test_peak_int = np.load(CACHE_DIR / "test_peak_int.npy")
    mol_fps_packed = np.load(CACHE_DIR / "mol_fps_packed.npy")

    # Val Panel query slices
    val_spec_idx = val_meta["spec_idx"].to_numpy(dtype=np.int64)
    val_mz = np.asarray(train_peak_mz[val_spec_idx])
    val_int = np.asarray(train_peak_int[val_spec_idx])

    # Strictly Folds 1..4 reference for Val Panel; Folds 0..4 for Test
    ref_val = train_meta[(train_meta["fold"] != 0) & (train_meta["n_peaks"] >= 3)]
    nbr_val_mols, nbr_val_sims = compute_analog_neighbors(
        val_meta, val_mz, val_int, ref_val, train_peak_mz, train_peak_int, split_name="val", top_k=20, device_id=0
    )

    ref_test = train_meta[train_meta["n_peaks"] >= 3]
    compute_analog_neighbors(
        test_meta, test_peak_mz, test_peak_int, ref_test, train_peak_mz, train_peak_int, split_name="test", top_k=20, device_id=0
    )

    # Load Val candidate pool
    queries_df = pd.read_parquet(CACHE_DIR / "cand_val_queries.parquet")
    cand_table = pd.read_parquet(CACHE_DIR / "cand_val_table.parquet")
    edges_df = pd.read_parquet(CACHE_DIR / "cand_val_edges.parquet")
    cand_fps_packed = np.load(CACHE_DIR / "cand_val_fps_packed.npy")
    cand_iks = cand_table["inchikey14"].to_numpy()

    true_map_all = dict(zip(queries_df["molecule_id"], queries_df["true_ik14"]))
    # Also breakdown by NP-lib vs synthetic
    mol_is_np = val_meta.groupby("molecule_id")["is_np_lib"].max().to_dict()
    true_map_np = {m: ik for m, ik in true_map_all.items() if mol_is_np.get(m, 0) == 1}
    true_map_synth = {m: ik for m, ik in true_map_all.items() if mol_is_np.get(m, 0) == 0}

    mol_ids = queries_df["molecule_id"].tolist()

    # Method 0: Exact-Mass + NP Table Prior
    pred_m0: Dict[str, List[str]] = {}
    edges_df["m0_score"] = edges_df["in_np_table"].astype(np.float32) * 100.0 - np.abs(edges_df["delta_ppm"])
    sorted_m0 = edges_df.sort_values(["q_idx", "m0_score"], ascending=[True, False])
    for qi, grp in sorted_m0.groupby("q_idx", sort=False):
        pred_m0[mol_ids[int(qi)]] = cand_iks[grp["cand_idx"].to_numpy()[:25]].tolist()

    # Method 1: Analog Consensus Fingerprint Soft Tanimoto
    # Precompute consensus fp for all val queries
    n_q = len(mol_ids)
    q_analog_fp = np.zeros((n_q, FP_TOTAL_BITS), dtype=np.float32)
    for qi in range(n_q):
        m_idxs = nbr_val_mols[qi]
        sims = nbr_val_sims[qi]
        valid = (m_idxs >= 0) & (sims > 0.0)
        if np.any(valid):
            w = (sims[valid] ** 2)[:, None]
            fps = unpack_fp_batch(mol_fps_packed[m_idxs[valid]]).astype(np.float32)
            q_analog_fp[qi] = (fps * w).sum(axis=0) / (w.sum() + 1e-6)

    # Keep cand_fps_packed on CPU and unpack/transfer 32k edges at a time (<500 MB VRAM)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    q_fp_t = torch.from_numpy(q_analog_fp).to(device=device, dtype=torch.float32)
    q_sum_t = q_fp_t.sum(dim=1)

    q_idx_arr = edges_df["q_idx"].to_numpy()
    c_idx_arr = edges_df["cand_idx"].to_numpy()
    m1_scores = np.zeros(len(edges_df), dtype=np.float32)
    batch_e = 32768
    for s in range(0, len(edges_df), batch_e):
        e = min(s + batch_e, len(edges_df))
        qt = torch.from_numpy(q_idx_arr[s:e]).to(device=device, dtype=torch.long)
        cb = torch.from_numpy(unpack_fp_batch(cand_fps_packed[c_idx_arr[s:e]])).to(device=device, dtype=torch.float32)
        inter = (q_fp_t[qt] * cb).sum(dim=1)
        denom = (q_sum_t[qt] + cb.sum(dim=1) - inter).clamp(min=1e-6)
        m1_scores[s:e] = (inter / denom).cpu().numpy()

    edges_df["m1_score"] = m1_scores
    sorted_m1 = edges_df.sort_values(["q_idx", "m1_score"], ascending=[True, False])
    pred_m1: Dict[str, List[str]] = {}
    for qi, grp in sorted_m1.groupby("q_idx", sort=False):
        pred_m1[mol_ids[int(qi)]] = cand_iks[grp["cand_idx"].to_numpy()[:25]].tolist()

    metrics_path = RESULTS_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
    else:
        metrics = {}

    for name, pred in [("method0_mass_np_prior", pred_m0), ("method1_spectral_analog_fp", pred_m1)]:
        metrics[name] = {
            "val_all": evaluate_predictions(pred, true_map_all),
            "val_np_lib": evaluate_predictions(pred, true_map_np),
            "val_synth": evaluate_predictions(pred, true_map_synth),
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Baselines complete in {time.time() - t0:.1f}s")
    print("Method 0 (Mass+NP):", metrics["method0_mass_np_prior"]["val_all"])
    print("Method 1 (Analog FP):", metrics["method1_spectral_analog_fp"]["val_all"])
    return metrics


if __name__ == "__main__":
    evaluate_baselines()
