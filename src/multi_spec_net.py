"""Phase 4 (Time-Budget Extension): Multi-Spectrum Cross-Attention Fusion (MultiSpecSetNet)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.chemistry import FP_TOTAL_BITS, KNOWN_ADDUCTS, N_DESC, unpack_fp_batch
from src.dataset import load_training_arrays
from src.gpu_monitor import GPUMonitor
from src.infer_neural import (
    compute_edge_scores_gpu,
    compute_oof_bayesian_llr_weights,
    load_ema_model,
    rank_eval,
)
from src.losses import MultiTaskSpectralLoss

CACHE_DIR = Path("/kaggle/working/casmi26_work/cache")
MODELS_DIR = Path("/kaggle/working/casmi26_work/models")
OOF_DIR = Path("/kaggle/working/casmi26_work/oof")
LOGS_DIR = Path("/kaggle/working/casmi26_work/logs")
RESULTS_DIR = Path("/root/enveda-casmi-2026/results")
MAX_SPEC_PER_MOL = 8


class MultiSpecSetNet(nn.Module):
    """Cross-spectrum Transformer aggregating up to S spectra of one molecule."""

    def __init__(self, d_model: int = 512, nhead: int = 8, num_layers: int = 2) -> None:
        super().__init__()
        self.adduct_emb = nn.Embedding(len(KNOWN_ADDUCTS) + 2, 32)
        self.pol_emb = nn.Embedding(2, 16)
        # Input per spectrum: e_spec(512) + add(32) + pol(16) + ce(2) + pmz_norm(1) + sharpness(1) + n_peaks(1) = 565
        self.in_proj = nn.Sequential(
            nn.Linear(565, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.attn_weight = nn.Linear(d_model, 1)
        self.fp_delta = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.SiLU(),
            nn.Linear(512, FP_TOTAL_BITS),
        )
        self.es_proj = nn.Linear(d_model, 512)
        self.desc_delta = nn.Linear(d_model, N_DESC)

    def forward(
        self,
        e_spec: torch.Tensor,      # (B, S, 512)
        fp_logits: torch.Tensor,   # (B, S, 3239)
        desc_pred: torch.Tensor,   # (B, S, 24)
        adduct_id: torch.Tensor,   # (B, S)
        polarity: torch.Tensor,    # (B, S)
        ce: torch.Tensor,          # (B, S)
        pmz: torch.Tensor,         # (B, S)
        n_peaks: torch.Tensor,     # (B, S)
        valid_mask: torch.Tensor,  # (B, S) bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs = torch.sigmoid(fp_logits.float())
        sharp = (probs - 0.5).abs().mean(dim=-1, keepdim=True)  # (B, S, 1)
        ce_miss = (ce < 0.0).float().unsqueeze(-1)
        ce_val = (torch.clamp(ce.float(), min=0.0, max=200.0) / 100.0).unsqueeze(-1)
        pmz_n = (pmz.float() / 500.0).unsqueeze(-1)
        npk_n = (torch.clamp(n_peaks.float(), min=0.0, max=96.0) / 96.0).unsqueeze(-1)

        tok_in = torch.cat(
            [
                e_spec.float(),
                self.adduct_emb(adduct_id.clamp(0, len(KNOWN_ADDUCTS) + 1)),
                self.pol_emb(polarity.clamp(0, 1)),
                ce_val,
                ce_miss,
                pmz_n,
                sharp,
                npk_n,
            ],
            dim=-1,
        )
        tok = self.in_proj(tok_in)
        h = self.encoder(tok, src_key_padding_mask=~valid_mask)

        w = self.attn_weight(h).squeeze(-1).masked_fill(~valid_mask, -1e4)
        attn = torch.softmax(w, dim=-1).unsqueeze(-1)  # (B, S, 1)

        pooled = (h * attn).sum(dim=1)
        base_logits = (fp_logits.float() * attn).sum(dim=1)
        base_desc = (desc_pred.float() * attn).sum(dim=1)
        base_es = (e_spec.float() * attn).sum(dim=1)

        out_logits = base_logits + 0.5 * self.fp_delta(pooled)
        out_es = F.normalize(base_es + 0.5 * self.es_proj(pooled), p=2, dim=-1)
        out_desc = base_desc + 0.5 * self.desc_delta(pooled)
        return out_logits, out_es, out_desc


def build_mol_spec_groups(meta: pd.DataFrame, fold_filter: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
    sub = meta[fold_filter & (meta["n_peaks"] >= 2)]
    grp_mols: List[int] = []
    grp_specs: List[np.ndarray] = []
    for midx, grp in sub.groupby("mol_idx", sort=False):
        grp_mols.append(int(midx))
        grp_specs.append(grp["spec_idx"].to_numpy(dtype=np.int64))
    return np.array(grp_mols, dtype=np.int64), grp_specs


@torch.no_grad()
def encode_batch_with_backbone(
    backbone: nn.Module,
    spec_indices_2d: np.ndarray,
    valid_2d: np.ndarray,
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    meta_cols: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    B, S = spec_indices_2d.shape
    flat_idx = spec_indices_2d.reshape(-1)
    batch_b = {
        "peak_mz": torch.from_numpy(np.asarray(peak_mz[flat_idx], dtype=np.float32)).to(device),
        "peak_int": torch.from_numpy(np.asarray(peak_int[flat_idx], dtype=np.float32)).to(device),
        "precursor_mz": torch.from_numpy(meta_cols["precursor_mz"][flat_idx]).to(device),
        "neutral_mass": torch.from_numpy(meta_cols["neutral_mass"][flat_idx]).to(device),
        "adduct_id": torch.from_numpy(meta_cols["adduct_id"][flat_idx]).to(device),
        "polarity": torch.from_numpy(meta_cols["polarity"][flat_idx]).to(device),
        "ce": torch.from_numpy(meta_cols["ce"][flat_idx]).to(device),
    }
    with torch.amp.autocast("cuda", dtype=torch.float16):
        lg, es, dp = backbone.encode_spectrum(batch_b)
    return {
        "fp_logits": lg.view(B, S, FP_TOTAL_BITS),
        "e_spec": es.view(B, S, 512),
        "desc_pred": dp.view(B, S, N_DESC),
        "adduct_id": batch_b["adduct_id"].view(B, S),
        "polarity": batch_b["polarity"].view(B, S),
        "ce": batch_b["ce"].view(B, S),
        "pmz": batch_b["precursor_mz"].view(B, S),
        "n_peaks": torch.from_numpy(meta_cols["n_peaks"][flat_idx]).to(device).view(B, S),
        "valid_mask": torch.from_numpy(valid_2d).to(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="transformer", choices=["resnet", "transformer"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-mols", type=int, default=64)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    backbone = load_ema_model(args.backbone, 0, device)
    for p in backbone.parameters():
        p.requires_grad_(False)

    peak_mz, peak_int, meta, mol_fps_packed, mol_desc_norm, _, _ = load_training_arrays(val_fold=0)
    meta_cols = {
        "precursor_mz": meta["precursor_mz"].to_numpy(dtype=np.float32),
        "neutral_mass": meta["neutral_mass"].to_numpy(dtype=np.float32),
        "adduct_id": meta["adduct_id"].to_numpy(dtype=np.int64),
        "polarity": meta["polarity"].to_numpy(dtype=np.int64),
        "ce": meta["collision_energy"].to_numpy(dtype=np.float32),
        "n_peaks": meta["n_peaks"].to_numpy(dtype=np.float32),
    }

    tr_mols, tr_specs = build_mol_spec_groups(meta, (meta["fold"] != 0).to_numpy())
    print(f"[MultiSpecSetNet] Training molecules (Folds 1..4): {len(tr_mols):,}")

    fusion = MultiSpecSetNet().to(device)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=3e-4, weight_decay=1e-2)
    criterion = MultiTaskSpectralLoss(w_bce=1.0, w_tani=0.5, w_nce=0.25, w_desc=0.10)
    scaler = torch.amp.GradScaler("cuda")

    rng = np.random.default_rng(42)
    n_tr = len(tr_mols)
    with GPUMonitor(LOGS_DIR / f"gpu_multispec_{args.backbone}.csv", interval_sec=10):
        for ep in range(1, args.epochs + 1):
            t_ep = time.time()
            fusion.train()
            perm = rng.permutation(n_tr)
            loss_acc = 0.0
            tani_acc = 0.0
            n_steps = 0
            for s in range(0, (n_tr // args.batch_mols) * args.batch_mols, args.batch_mols):
                sel = perm[s : s + args.batch_mols]
                B = len(sel)
                spec_2d = np.zeros((B, MAX_SPEC_PER_MOL), dtype=np.int64)
                valid_2d = np.zeros((B, MAX_SPEC_PER_MOL), dtype=bool)
                m_idx = tr_mols[sel]
                for i, gi in enumerate(sel):
                    sp = tr_specs[gi]
                    if len(sp) > MAX_SPEC_PER_MOL:
                        sp = rng.choice(sp, size=MAX_SPEC_PER_MOL, replace=False)
                    k = len(sp)
                    spec_2d[i, :k] = sp
                    valid_2d[i, :k] = True

                inp = encode_batch_with_backbone(backbone, spec_2d, valid_2d, peak_mz, peak_int, meta_cols, device)
                y_fp = torch.from_numpy(unpack_fp_batch(mol_fps_packed[m_idx])).to(device=device, dtype=torch.float32)
                y_desc = torch.from_numpy(mol_desc_norm[m_idx]).to(device=device, dtype=torch.float32)
                m_t = torch.from_numpy(m_idx).to(device=device, dtype=torch.long)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    e_mol = backbone.mol_tower(y_fp, y_desc)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out_lg, out_es, out_dp = fusion(**inp)
                    loss, stats = criterion(out_lg, out_es, e_mol, out_dp, y_fp, y_desc, m_t)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                loss_acc += stats["loss"]
                tani_acc += stats["soft_tani"]
                n_steps += 1
            print(f"[MultiSpecSetNet] Ep {ep}/{args.epochs} ({time.time() - t_ep:.1f}s) loss={loss_acc/n_steps:.4f} soft_tani={tani_acc/n_steps:.4f}")

    torch.save({"model_state": fusion.state_dict(), "backbone": args.backbone}, MODELS_DIR / f"multispec_{args.backbone}_fold0.pt")

    # Evaluate on Val Panel & Test using saved per-spectrum preds
    fusion.eval()
    sp = np.load(OOF_DIR / f"{args.backbone}_fold0_spec_preds.npz")
    val_meta = pd.read_parquet(CACHE_DIR / "val_panel_meta.parquet")
    test_meta = pd.read_parquet(CACHE_DIR / "test_meta.parquet")
    val_queries = pd.read_parquet(CACHE_DIR / "cand_val_queries.parquet")
    test_queries = pd.read_parquet(CACHE_DIR / "cand_test_queries.parquet")

    def eval_split_fusion(m_df: pd.DataFrame, mol_ids: List[str], logits_np: np.ndarray, es_np: np.ndarray, dp_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_q = len(mol_ids)
        id_to_qi = {m: i for i, m in enumerate(mol_ids)}
        rows_by_q: List[List[int]] = [[] for _ in range(n_q)]
        for i, mid in enumerate(m_df["molecule_id"]):
            rows_by_q[id_to_qi[mid]].append(i)

        out_p = np.zeros((n_q, FP_TOTAL_BITS), dtype=np.float32)
        out_e = np.zeros((n_q, 512), dtype=np.float32)
        out_d = np.zeros((n_q, N_DESC), dtype=np.float32)

        add_arr = m_df["adduct_id"].to_numpy(dtype=np.int64)
        pol_arr = m_df["polarity"].to_numpy(dtype=np.int64)
        ce_arr = m_df["collision_energy"].to_numpy(dtype=np.float32)
        pmz_arr = m_df["precursor_mz"].to_numpy(dtype=np.float32)
        npk_arr = m_df["n_peaks"].to_numpy(dtype=np.float32)

        with torch.no_grad():
            for s in range(0, n_q, 128):
                e = min(s + 128, n_q)
                B = e - s
                S = max(len(rows_by_q[qi]) for qi in range(s, e))
                lg_b = np.zeros((B, S, FP_TOTAL_BITS), dtype=np.float32)
                es_b = np.zeros((B, S, 512), dtype=np.float32)
                dp_b = np.zeros((B, S, N_DESC), dtype=np.float32)
                ad_b = np.zeros((B, S), dtype=np.int64)
                po_b = np.zeros((B, S), dtype=np.int64)
                ce_b = np.zeros((B, S), dtype=np.float32)
                pm_b = np.zeros((B, S), dtype=np.float32)
                np_b = np.zeros((B, S), dtype=np.float32)
                va_b = np.zeros((B, S), dtype=bool)
                for bi, qi in enumerate(range(s, e)):
                    idxs = rows_by_q[qi]
                    k = len(idxs)
                    lg_b[bi, :k] = logits_np[idxs].astype(np.float32)
                    es_b[bi, :k] = es_np[idxs].astype(np.float32)
                    dp_b[bi, :k] = dp_np[idxs].astype(np.float32)
                    ad_b[bi, :k] = add_arr[idxs]
                    po_b[bi, :k] = pol_arr[idxs]
                    ce_b[bi, :k] = ce_arr[idxs]
                    pm_b[bi, :k] = pmz_arr[idxs]
                    np_b[bi, :k] = npk_arr[idxs]
                    va_b[bi, :k] = True

                o_lg, o_es, o_dp = fusion(
                    torch.from_numpy(es_b).to(device),
                    torch.from_numpy(lg_b).to(device),
                    torch.from_numpy(dp_b).to(device),
                    torch.from_numpy(ad_b).to(device),
                    torch.from_numpy(po_b).to(device),
                    torch.from_numpy(ce_b).to(device),
                    torch.from_numpy(pm_b).to(device),
                    torch.from_numpy(np_b).to(device),
                    torch.from_numpy(va_b).to(device),
                )
                out_p[s:e] = torch.sigmoid(o_lg).cpu().numpy()
                out_e[s:e] = o_es.cpu().numpy()
                out_d[s:e] = o_dp.cpu().numpy()
        return out_p, out_e, out_d

    vp, ve, vd = eval_split_fusion(
        val_meta, val_queries["molecule_id"].tolist(), sp["val_logits"], sp["val_es"], sp["val_dp"]
    )
    val_cand_tbl = pd.read_parquet(CACHE_DIR / "cand_val_table.parquet")
    val_edges = pd.read_parquet(CACHE_DIR / "cand_val_edges.parquet")
    val_cand_fps = np.load(CACHE_DIR / "cand_val_fps_packed.npy")
    desc_stats = np.load(CACHE_DIR / "desc_stats.npz")
    val_cand_desc = np.clip((np.load(CACHE_DIR / "cand_val_desc.npy") - desc_stats["mean"]) / desc_stats["std"], -10.0, 10.0).astype(np.float32)

    from src.infer_neural import encode_candidates_tower
    v_emol = encode_candidates_tower(backbone, val_cand_fps, val_cand_desc, device)
    v_tani, v_dual, _ = compute_edge_scores_gpu(
        vp, ve, val_cand_fps, v_emol, val_edges["q_idx"].to_numpy(), val_edges["cand_idx"].to_numpy(), device
    )
    true_map_all = dict(zip(val_queries["molecule_id"], val_queries["true_ik14"]))
    res_tani = rank_eval(
        val_edges["q_idx"].to_numpy(),
        val_edges["cand_idx"].to_numpy(),
        v_tani,
        val_cand_tbl["inchikey14"].to_numpy(),
        val_queries["molecule_id"].tolist(),
        true_map_all,
    )
    metrics_path = RESULTS_DIR / "metrics.json"
    metrics = json.load(open(metrics_path)) if metrics_path.exists() else {}
    metrics[f"method3_multispec_{args.backbone}_soft_tani"] = {"val_all": res_tani}
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[MultiSpecSetNet] Val MRR@25 (Soft Tani): {res_tani} (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
