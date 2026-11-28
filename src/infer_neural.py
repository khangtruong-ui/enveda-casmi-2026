"""Phase 3 Neural Inference, Multi-Spectrum Pooling, Bayesian LLR & Scoring Ablations."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

from src.chemistry import FP_TOTAL_BITS, N_DESC, unpack_fp_batch
from src.metrics import evaluate_predictions
from src.models import build_model

CACHE_DIR = Path("/kaggle/working/casmi26_work/cache")
MODELS_DIR = Path("/kaggle/working/casmi26_work/models")
OOF_DIR = Path("/kaggle/working/casmi26_work/oof")
RESULTS_DIR = Path("/root/enveda-casmi-2026/results")


def load_ema_model(arch: str, fold: int, device: torch.device) -> torch.nn.Module:
    ckpt_path = MODELS_DIR / f"{arch}_fold{fold}_ema.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(arch)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    print(f"Loaded {ckpt_path} (epoch={ckpt.get('epoch')}, val_soft_tani={ckpt.get('val_ema', {}).get('soft_tani')})")
    return model


@torch.no_grad()
def predict_spectra(
    model: torch.nn.Module,
    meta_df: pd.DataFrame,
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(meta_df)
    fp_logits = np.zeros((n, FP_TOTAL_BITS), dtype=np.float32)
    e_spec = np.zeros((n, 512), dtype=np.float32)
    desc_pred = np.zeros((n, N_DESC), dtype=np.float32)

    pmz = meta_df["precursor_mz"].to_numpy(dtype=np.float32)
    nmass = meta_df["neutral_mass"].to_numpy(dtype=np.float32)
    add_id = meta_df["adduct_id"].to_numpy(dtype=np.int64)
    pol = meta_df["polarity"].to_numpy(dtype=np.int64)
    ce = meta_df["collision_energy"].to_numpy(dtype=np.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        batch = {
            "peak_mz": torch.from_numpy(np.asarray(peak_mz[s:e], dtype=np.float32)).to(device),
            "peak_int": torch.from_numpy(np.asarray(peak_int[s:e], dtype=np.float32)).to(device),
            "precursor_mz": torch.from_numpy(pmz[s:e]).to(device),
            "neutral_mass": torch.from_numpy(nmass[s:e]).to(device),
            "adduct_id": torch.from_numpy(add_id[s:e]).to(device),
            "polarity": torch.from_numpy(pol[s:e]).to(device),
            "ce": torch.from_numpy(ce[s:e]).to(device),
        }
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg, es, dp = model.encode_spectrum(batch)
        fp_logits[s:e] = lg.float().cpu().numpy()
        e_spec[s:e] = es.float().cpu().numpy()
        desc_pred[s:e] = dp.float().cpu().numpy()

    return fp_logits, e_spec, desc_pred


@torch.no_grad()
def encode_candidates_tower(
    model: torch.nn.Module,
    cand_fps_packed: np.ndarray,
    cand_desc_norm: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    n = len(cand_fps_packed)
    e_mol = np.zeros((n, 512), dtype=np.float16)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        fp_b = torch.from_numpy(unpack_fp_batch(cand_fps_packed[s:e])).to(device=device, dtype=torch.float32)
        d_b = torch.from_numpy(cand_desc_norm[s:e]).to(device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            em = model.mol_tower(fp_b, d_b)
        e_mol[s:e] = em.half().cpu().numpy()
    return e_mol


def aggregate_per_molecule(
    meta_df: pd.DataFrame,
    mol_ids: List[str],
    fp_logits: np.ndarray,
    e_spec: np.ndarray,
    desc_pred: np.ndarray,
    mode: str = "sharp_weighted",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-spectrum predictions into per-molecule predictions."""
    n_q = len(mol_ids)
    id_to_qi = {m: i for i, m in enumerate(mol_ids)}
    q_idx = np.array([id_to_qi[m] for m in meta_df["molecule_id"]], dtype=np.int32)

    out_logits = np.zeros((n_q, FP_TOTAL_BITS), dtype=np.float32)
    out_probs = np.zeros((n_q, FP_TOTAL_BITS), dtype=np.float32)
    out_es = np.zeros((n_q, 512), dtype=np.float32)
    out_dp = np.zeros((n_q, N_DESC), dtype=np.float32)

    probs_all = 1.0 / (1.0 + np.exp(-np.clip(fp_logits, -20.0, 20.0)))
    # Sharpness weight = mean distance of probabilities from 0.5 * peak richness factor
    sharpness = np.mean(np.abs(probs_all - 0.5), axis=1) + 0.05
    n_peaks = np.clip(meta_df["n_peaks"].to_numpy(dtype=np.float32), 1.0, 50.0) / 50.0
    weights_all = sharpness * (0.5 + 0.5 * n_peaks)

    rows_by_q: List[List[int]] = [[] for _ in range(n_q)]
    for i, qi in enumerate(q_idx):
        rows_by_q[qi].append(i)

    for qi, idxs in enumerate(rows_by_q):
        if mode == "mean_prob":
            out_probs[qi] = probs_all[idxs].mean(axis=0)
            p_c = np.clip(out_probs[qi], 1e-5, 1.0 - 1e-5)
            out_logits[qi] = np.log(p_c / (1.0 - p_c))
            w = np.ones(len(idxs), dtype=np.float32) / len(idxs)
        elif mode == "mean_logit":
            out_logits[qi] = fp_logits[idxs].mean(axis=0)
            out_probs[qi] = 1.0 / (1.0 + np.exp(-np.clip(out_logits[qi], -20.0, 20.0)))
            w = np.ones(len(idxs), dtype=np.float32) / len(idxs)
        else:  # sharp_weighted
            w = weights_all[idxs]
            w = w / (w.sum() + 1e-8)
            out_logits[qi] = (fp_logits[idxs] * w[:, None]).sum(axis=0)
            out_probs[qi] = 1.0 / (1.0 + np.exp(-np.clip(out_logits[qi], -20.0, 20.0)))

        es = (e_spec[idxs] * w[:, None]).sum(axis=0)
        es_norm = np.linalg.norm(es)
        out_es[qi] = es / max(es_norm, 1e-8)
        out_dp[qi] = (desc_pred[idxs] * w[:, None]).sum(axis=0)

    return out_probs, out_es, out_dp


@torch.no_grad()
def compute_edge_scores_gpu(
    q_probs: np.ndarray,
    q_es: np.ndarray,
    cand_fps_packed: np.ndarray,
    cand_emol: np.ndarray,
    edges_q: np.ndarray,
    edges_c: np.ndarray,
    device: torch.device,
    llr_weights: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute Soft Tanimoto, Dual-Encoder Cosine, and optional Bayesian LLR in safe 32k chunks."""
    qp_t = torch.from_numpy(q_probs).to(device=device, dtype=torch.float32)
    qp_sum = qp_t.sum(dim=1)
    qes_t = torch.from_numpy(q_es).to(device=device, dtype=torch.float32)
    llr_t = torch.from_numpy(llr_weights).to(device=device, dtype=torch.float32) if llr_weights is not None else None

    n_e = len(edges_q)
    tani_out = np.zeros(n_e, dtype=np.float32)
    dual_out = np.zeros(n_e, dtype=np.float32)
    llr_out = np.zeros(n_e, dtype=np.float32) if llr_t is not None else None

    batch_e = 32768
    for s in range(0, n_e, batch_e):
        e = min(s + batch_e, n_e)
        qt = torch.from_numpy(edges_q[s:e]).to(device=device, dtype=torch.long)
        c_idx_chunk = edges_c[s:e]

        cb = torch.from_numpy(unpack_fp_batch(cand_fps_packed[c_idx_chunk])).to(device=device, dtype=torch.float32)
        cm = torch.from_numpy(cand_emol[c_idx_chunk]).to(device=device, dtype=torch.float32)
        qp = qp_t[qt]
        inter = (qp * cb).sum(dim=1)
        denom = (qp_sum[qt] + cb.sum(dim=1) - inter).clamp(min=1e-6)
        tani_out[s:e] = (inter / denom).cpu().numpy()

        dual_out[s:e] = (qes_t[qt] * cm).sum(dim=1).cpu().numpy()

        if llr_t is not None and llr_out is not None:
            llr_out[s:e] = (llr_t[qt] * cb).sum(dim=1).cpu().numpy()

    return tani_out, dual_out, llr_out


def compute_oof_bayesian_llr_weights(
    q_probs: np.ndarray,
    true_y_fp: np.ndarray,
    groups: np.ndarray,
    test_probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute leak-free 5-fold OOF Bayesian LLR bit weights for Val and averaged weights for Test."""
    p_val = np.clip(q_probs, 1e-4, 1.0 - 1e-4)
    logit_val = np.log(p_val / (1.0 - p_val))
    p_tst = np.clip(test_probs, 1e-4, 1.0 - 1e-4)
    logit_tst = np.log(p_tst / (1.0 - p_tst))

    gkf = GroupKFold(n_splits=5)
    val_llr = np.zeros_like(logit_val, dtype=np.float32)
    test_pi_acc = np.zeros(FP_TOTAL_BITS, dtype=np.float64)
    test_rel_acc = np.zeros(FP_TOTAL_BITS, dtype=np.float64)

    for tr_idx, va_idx in gkf.split(p_val, groups=groups):
        y_tr = true_y_fp[tr_idx].astype(np.float64)
        p_tr = p_val[tr_idx].astype(np.float64)
        pi = np.clip(y_tr.mean(axis=0), 1e-3, 1.0 - 1e-3)
        # Per-bit reliability = Pearson correlation between predicted prob and true bit, clipped to [0.05, 1.0]
        y_c = y_tr - pi[None, :]
        p_c = p_tr - p_tr.mean(axis=0, keepdims=True)
        num = (y_c * p_c).sum(axis=0)
        den = np.sqrt((y_c ** 2).sum(axis=0) * (p_c ** 2).sum(axis=0)) + 1e-8
        rel = np.clip(num / den, 0.05, 1.0)

        logit_pi = np.log(pi / (1.0 - pi))
        w = (logit_val[va_idx] - logit_pi[None, :]) * rel[None, :]
        # Normalize per-bit contribution scale mildly
        val_llr[va_idx] = np.clip(w, -8.0, 8.0).astype(np.float32)

        test_pi_acc += pi / 5.0
        test_rel_acc += rel / 5.0

    logit_pi_t = np.log(test_pi_acc / (1.0 - test_pi_acc))
    test_llr = np.clip((logit_tst - logit_pi_t[None, :]) * test_rel_acc[None, :], -8.0, 8.0).astype(np.float32)
    return val_llr, test_llr


def rank_eval(
    edges_q: np.ndarray,
    edges_c: np.ndarray,
    scores: np.ndarray,
    cand_iks: np.ndarray,
    mol_ids: List[str],
    true_map: Dict[str, str],
) -> Dict[str, float]:
    df = pd.DataFrame({"q_idx": edges_q, "cand_idx": edges_c, "score": scores})
    df = df.sort_values(["q_idx", "score"], ascending=[True, False])
    preds: Dict[str, List[str]] = {}
    for qi, grp in df.groupby("q_idx", sort=False):
        preds[mol_ids[int(qi)]] = cand_iks[grp["cand_idx"].to_numpy()[:25]].tolist()
    return evaluate_predictions(preds, true_map)


def main() -> None:
    t0 = time.time()
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    val_meta = pd.read_parquet(CACHE_DIR / "val_panel_meta.parquet")
    test_meta = pd.read_parquet(CACHE_DIR / "test_meta.parquet")
    train_peak_mz = np.load(CACHE_DIR / "train_peak_mz.npy", mmap_mode="r")
    train_peak_int = np.load(CACHE_DIR / "train_peak_int.npy", mmap_mode="r")
    val_spec_idx = val_meta["spec_idx"].to_numpy(dtype=np.int64)
    val_mz = np.asarray(train_peak_mz[val_spec_idx])
    val_int = np.asarray(train_peak_int[val_spec_idx])
    test_mz = np.load(CACHE_DIR / "test_peak_mz.npy")
    test_int = np.load(CACHE_DIR / "test_peak_int.npy")

    desc_stats = np.load(CACHE_DIR / "desc_stats.npz")
    d_mean, d_std = desc_stats["mean"], desc_stats["std"]

    # Load candidate pools
    val_queries = pd.read_parquet(CACHE_DIR / "cand_val_queries.parquet")
    val_cand_tbl = pd.read_parquet(CACHE_DIR / "cand_val_table.parquet")
    val_edges = pd.read_parquet(CACHE_DIR / "cand_val_edges.parquet")
    val_cand_fps = np.load(CACHE_DIR / "cand_val_fps_packed.npy")
    val_cand_desc = np.clip((np.load(CACHE_DIR / "cand_val_desc.npy") - d_mean) / d_std, -10.0, 10.0).astype(np.float32)

    test_queries = pd.read_parquet(CACHE_DIR / "cand_test_queries.parquet")
    test_edges = pd.read_parquet(CACHE_DIR / "cand_test_edges.parquet")
    test_cand_fps = np.load(CACHE_DIR / "cand_test_fps_packed.npy")
    test_cand_desc = np.clip((np.load(CACHE_DIR / "cand_test_desc.npy") - d_mean) / d_std, -10.0, 10.0).astype(np.float32)

    val_mol_ids = val_queries["molecule_id"].tolist()
    test_mol_ids = test_queries["molecule_id"].tolist()
    val_cand_iks = val_cand_tbl["inchikey14"].to_numpy()
    true_map_all = dict(zip(val_queries["molecule_id"], val_queries["true_ik14"]))
    mol_is_np = val_meta.groupby("molecule_id")["is_np_lib"].max().to_dict()
    true_map_np = {m: ik for m, ik in true_map_all.items() if mol_is_np.get(m, 0) == 1}
    true_map_synth = {m: ik for m, ik in true_map_all.items() if mol_is_np.get(m, 0) == 0}

    # True fingerprints for Val Panel molecules (for OOF LLR calibration)
    mol_df = pd.read_parquet(CACHE_DIR / "mol_table.parquet")
    mol_fps_packed = np.load(CACHE_DIR / "mol_fps_packed.npy")
    val_mol_idx_map = val_meta.groupby("molecule_id")["mol_idx"].first().to_dict()
    val_true_mol_idx = np.array([val_mol_idx_map[m] for m in val_mol_ids], dtype=np.int64)
    val_true_fp_bits = unpack_fp_batch(mol_fps_packed[val_true_mol_idx])
    val_groups = val_queries["true_ik14"].to_numpy()

    eq_v, ec_v = val_edges["q_idx"].to_numpy(), val_edges["cand_idx"].to_numpy()
    eq_t, ec_t = test_edges["q_idx"].to_numpy(), test_edges["cand_idx"].to_numpy()

    metrics_path = RESULTS_DIR / "metrics.json"
    metrics = json.load(open(metrics_path)) if metrics_path.exists() else {}

    per_arch_data: Dict[str, dict] = {}
    available_arches = [a for a in ("resnet", "transformer") if (MODELS_DIR / f"{a}_fold0_ema.pt").exists()]

    for arch in available_arches:
        model = load_ema_model(arch, 0, device)
        v_logits, v_es_spec, v_dp_spec = predict_spectra(model, val_meta, val_mz, val_int, device)
        t_logits, t_es_spec, t_dp_spec = predict_spectra(model, test_meta, test_mz, test_int, device)

        # Save raw per-spectrum logits/embeddings for Phase 4 MultiSpecSetNet if needed
        np.savez(
            OOF_DIR / f"{arch}_fold0_spec_preds.npz",
            val_logits=v_logits.astype(np.float16),
            val_es=v_es_spec.astype(np.float16),
            val_dp=v_dp_spec.astype(np.float32),
            test_logits=t_logits.astype(np.float16),
            test_es=t_es_spec.astype(np.float16),
            test_dp=t_dp_spec.astype(np.float32),
        )

        # Multi-spectrum pooling ablation on Val Panel (using Soft Tanimoto)
        v_emol = encode_candidates_tower(model, val_cand_fps, val_cand_desc, device)
        t_emol = encode_candidates_tower(model, test_cand_fps, test_cand_desc, device)

        best_mode = "sharp_weighted"
        best_mrr = -1.0
        pool_ablation = {}
        for mode in ("mean_prob", "mean_logit", "sharp_weighted"):
            vp, ve, vd = aggregate_per_molecule(val_meta, val_mol_ids, v_logits, v_es_spec, v_dp_spec, mode=mode)
            tani_s, _, _ = compute_edge_scores_gpu(vp, ve, val_cand_fps, v_emol, eq_v, ec_v, device)
            res = rank_eval(eq_v, ec_v, tani_s, val_cand_iks, val_mol_ids, true_map_all)
            pool_ablation[mode] = res
            if res["mrr@25"] > best_mrr:
                best_mrr = res["mrr@25"]
                best_mode = mode
        print(f"[{arch}] Pooling ablation: { {k: round(v['mrr@25'], 4) for k, v in pool_ablation.items()} } -> winner={best_mode}")
        metrics[f"{arch}_pooling_ablation"] = pool_ablation

        # Final pooled Val and Test representations using winning mode
        vp, ve, vd = aggregate_per_molecule(val_meta, val_mol_ids, v_logits, v_es_spec, v_dp_spec, mode=best_mode)
        tp, te, td = aggregate_per_molecule(test_meta, test_mol_ids, t_logits, t_es_spec, t_dp_spec, mode=best_mode)

        val_llr_w, test_llr_w = compute_oof_bayesian_llr_weights(vp, val_true_fp_bits, val_groups, tp)
        v_tani, v_dual, v_llr = compute_edge_scores_gpu(vp, ve, val_cand_fps, v_emol, eq_v, ec_v, device, val_llr_w)
        t_tani, t_dual, t_llr = compute_edge_scores_gpu(tp, te, test_cand_fps, t_emol, eq_t, ec_t, device, test_llr_w)

        for sname, sarr in [("soft_tani", v_tani), ("dual_encoder", v_dual), ("bayesian_llr", v_llr)]:
            metrics[f"{arch}_{sname}"] = {
                "val_all": rank_eval(eq_v, ec_v, sarr, val_cand_iks, val_mol_ids, true_map_all),
                "val_np_lib": rank_eval(eq_v, ec_v, sarr, val_cand_iks, val_mol_ids, true_map_np),
                "val_synth": rank_eval(eq_v, ec_v, sarr, val_cand_iks, val_mol_ids, true_map_synth),
            }
            print(f"[{arch}] {sname} val_all: {metrics[f'{arch}_{sname}']['val_all']}")

        per_arch_data[arch] = {
            "val_probs": vp, "val_es": ve, "val_dp": vd,
            "val_tani": v_tani, "val_dual": v_dual, "val_llr": v_llr,
            "test_probs": tp, "test_es": te, "test_dp": td,
            "test_tani": t_tani, "test_dual": t_dual, "test_llr": t_llr,
        }
        del model, v_emol, t_emol
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Ensemble if both models exist
    if len(available_arches) == 2:
        r, t = per_arch_data["resnet"], per_arch_data["transformer"]
        ens_vp = 0.5 * (r["val_probs"] + t["val_probs"])
        ens_tp = 0.5 * (r["test_probs"] + t["test_probs"])

        # Z-normalize within each query for clean score blending
        def q_znorm(q_idx: np.ndarray, s: np.ndarray) -> np.ndarray:
            df = pd.DataFrame({"q": q_idx, "s": s})
            mu = df.groupby("q")["s"].transform("mean").to_numpy(dtype=np.float32)
            sd = df.groupby("q")["s"].transform("std").fillna(1.0).to_numpy(dtype=np.float32)
            return (s - mu) / np.maximum(sd, 1e-4)

        ens_v_tani = 0.5 * (r["val_tani"] + t["val_tani"])
        ens_v_llr = 0.5 * (q_znorm(eq_v, r["val_llr"]) + q_znorm(eq_v, t["val_llr"]))
        ens_v_dual = 0.5 * (q_znorm(eq_v, r["val_dual"]) + q_znorm(eq_v, t["val_dual"]))
        ens_v_blend = 0.45 * q_znorm(eq_v, ens_v_tani) + 0.40 * ens_v_llr + 0.15 * ens_v_dual

        ens_t_tani = 0.5 * (r["test_tani"] + t["test_tani"])
        ens_t_llr = 0.5 * (q_znorm(eq_t, r["test_llr"]) + q_znorm(eq_t, t["test_llr"]))
        ens_t_dual = 0.5 * (q_znorm(eq_t, r["test_dual"]) + q_znorm(eq_t, t["test_dual"]))
        ens_t_blend = 0.45 * q_znorm(eq_t, ens_t_tani) + 0.40 * ens_t_llr + 0.15 * ens_t_dual

        for ename, earr in [("ensemble_soft_tani", ens_v_tani), ("ensemble_blend_tani_llr_dual", ens_v_blend)]:
            metrics[ename] = {
                "val_all": rank_eval(eq_v, ec_v, earr, val_cand_iks, val_mol_ids, true_map_all),
                "val_np_lib": rank_eval(eq_v, ec_v, earr, val_cand_iks, val_mol_ids, true_map_np),
                "val_synth": rank_eval(eq_v, ec_v, earr, val_cand_iks, val_mol_ids, true_map_synth),
            }
            print(f"[Ensemble] {ename} val_all: {metrics[ename]['val_all']}")

        np.savez(
            OOF_DIR / "neural_scores_val.npz",
            probs_resnet=r["val_probs"].astype(np.float16),
            probs_transformer=t["val_probs"].astype(np.float16),
            dp_resnet=r["val_dp"],
            dp_transformer=t["val_dp"],
            tani_resnet=r["val_tani"],
            tani_transformer=t["val_tani"],
            dual_resnet=r["val_dual"],
            dual_transformer=t["val_dual"],
            llr_resnet=r["val_llr"],
            llr_transformer=t["val_llr"],
            blend=ens_v_blend,
        )
        np.savez(
            OOF_DIR / "neural_scores_test.npz",
            probs_resnet=r["test_probs"].astype(np.float16),
            probs_transformer=t["test_probs"].astype(np.float16),
            dp_resnet=r["test_dp"],
            dp_transformer=t["test_dp"],
            tani_resnet=r["test_tani"],
            tani_transformer=t["test_tani"],
            dual_resnet=r["test_dual"],
            dual_transformer=t["test_dual"],
            llr_resnet=r["test_llr"],
            llr_transformer=t["test_llr"],
            blend=ens_t_blend,
        )

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Neural inference & ablations finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
