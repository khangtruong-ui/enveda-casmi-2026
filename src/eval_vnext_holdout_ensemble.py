"""Evaluate single and ensembled vNext scorers on the 1,000-mol holdout panels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.train_vnext_scorer import GPUCacheData, hard_pool_matrix, prepare_val_pack
from src.vnext_model import SpectrumCandidateModel


@torch.inference_mode()
def score_model_holdout(
    bundle_dir: Path,
    ckpt_name: str,
    data: GPUCacheData,
    val_pack: tuple,
) -> np.ndarray:
    cfg = json.loads((bundle_dir / "config.json").read_text())
    model = SpectrumCandidateModel(cfg).to(data.device)
    ck = torch.load(bundle_dir / ckpt_name, map_location=data.device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    sr_t, map_t, cnt_t, cand_mat = val_pack
    M, C = cand_mat.shape
    z_sum = torch.zeros((M, int(cfg["embedding"])), device=data.device, dtype=torch.float32)
    p_sum = torch.zeros((M, int(cfg["fp_bits"])), device=data.device, dtype=torch.float32)
    amp_dtype = torch.bfloat16 if cfg.get("amp_dtype", "bf16") == "bf16" else torch.float16
    for st in range(0, len(sr_t), 512):
        b = sr_t[st : st + 512]
        m = map_t[st : st + 512]
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            z, p = model.encode_spectra(*data.batch_from_rows(b, augment="none"))
        z_sum.index_add_(0, m, z.float())
        p_sum.index_add_(0, m, p.float())
    z_mean = z_sum / cnt_t
    p_mean = p_sum / cnt_t

    scores = np.empty((M, C), dtype=np.float32)
    for st in range(0, M, 64):
        en = min(M, st + 64)
        fp = data.unpack_fp(cand_mat[st:en].reshape(-1))
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            m_emb = model.encode_molecules(fp).float().view(en - st, C, -1)
        fp_view = fp.view(en - st, C, -1)
        s_cos = torch.einsum("bcd,bd->bc", m_emb, z_mean[st:en]) / float(cfg["temperature"])
        s_fp = float(cfg["fp_score_weight"]) * torch.einsum("bcd,bd->bc", fp_view, p_mean[st:en]) / float(cfg["fp_bits"])
        scores[st:en] = (s_cos + s_fp).cpu().numpy()
    return scores


def z_norm_rows(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    sd = np.maximum(x.std(axis=1, keepdims=True), 1e-6)
    return (x - mu) / sd


def metrics_from_scores(sc: np.ndarray) -> dict:
    ranks = 1 + (sc[:, 1:] >= sc[:, 0:1]).sum(axis=1)
    mrr = np.where(ranks <= 25, 1.0 / ranks, 0.0)
    return {
        "mrr25": round(float(mrr.mean()), 5),
        "top1": round(float((ranks == 1).mean()), 5),
        "r5": round(float((ranks <= 5).mean()), 5),
        "r25": round(float((ranks <= 25).mean()), 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/casmi_assets/vnext_cache"))
    ap.add_argument("--bundle-a", type=Path, required=True)
    ap.add_argument("--bundle-b", type=Path, required=True)
    ap.add_argument("--ckpt", type=str, default="best_validation_model.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = GPUCacheData(args.cache_dir, device)
    all_ids = np.arange(len(data.mol), dtype=np.int64)
    val_mat = hard_pool_matrix(data.mol, all_ids, 255)
    cand_all = {int(i): np.r_[i, val_mat[int(i)]] for i in data.val_ids[:1000]}
    cand_np = {int(i): np.r_[i, val_mat[int(i)]] for i in data.val_np_ids[:1000]}
    pack_all = prepare_val_pack(data, cand_all)
    pack_np = prepare_val_pack(data, cand_np)

    for label, pack in [("diag_all_1000", pack_all), ("np_holdout_1000", pack_np)]:
        sa = z_norm_rows(score_model_holdout(args.bundle_a, args.ckpt, data, pack))
        sb = z_norm_rows(score_model_holdout(args.bundle_b, args.ckpt, data, pack))
        print(f"\n=== {label} ===")
        print("  vNext-A alone      :", metrics_from_scores(sa))
        print("  vNext-B alone      :", metrics_from_scores(sb))
        print("  0.65*A + 0.35*B    :", metrics_from_scores(0.65 * sa + 0.35 * sb))
        print("  0.50*A + 0.50*B    :", metrics_from_scores(0.50 * sa + 0.50 * sb))


if __name__ == "__main__":
    main()
