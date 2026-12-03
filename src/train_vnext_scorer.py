"""Zero-stall 100% On-GPU trainer for vNext & v80_baseline spectrum scorers.

All compact dataset tensors (x_fp16, meta, lengths, adduct, packed FPs, CSR
mol->spec index, and hard-negative pool matrix) live directly on GPU (~2.55 GB),
eliminating Python batch loops and host-to-device stalls (target GPU p50 >= 95%).
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.vnext_model import SpectrumCandidateModel


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj: dict, path: Path) -> None:
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def make_bits_lut(device: torch.device) -> torch.Tensor:
    lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).astype(np.float32)
    return torch.from_numpy(lut).to(device)


def hard_pool_matrix(mol: pd.DataFrame, allowed: np.ndarray, count: int) -> np.ndarray:
    """Build dense (len(mol), count) int32 hard-negative matrix for `allowed` identities (< 4s)."""
    allowed = np.asarray(allowed, dtype=np.int64)
    groups = collections.defaultdict(list)
    formulas = mol["formula"].values
    mass_values = mol["mass"].values
    for i in allowed:
        groups[formulas[i]].append(int(i))
    order = allowed[np.argsort(mass_values[allowed], kind="stable")]
    masses = mass_values[order]
    n_ord = len(order)
    pos_arr = np.searchsorted(masses, mass_values[allowed])

    mat = np.zeros((len(mol), count), dtype=np.int32)
    half = count // 2 + 4
    for idx_k, i in enumerate(allowed):
        i_int = int(i)
        same = groups[formulas[i_int]]
        pos = int(pos_arr[idx_k])
        lo = max(0, pos - half)
        hi = min(n_ord, lo + count + 16)
        lo = max(0, hi - (count + 16))
        nearby = order[lo:hi]
        out = [j for j in same if j != i_int]
        if len(out) < count:
            same_set = set(out)
            same_set.add(i_int)
            for j in nearby.tolist():
                if j not in same_set:
                    out.append(j)
                    if len(out) >= count:
                        break
        if len(out) < count:
            # Pad by cycling if tiny set
            out = (out * ((count // max(1, len(out))) + 1))[:count]
        mat[i_int] = np.asarray(out[:count], dtype=np.int32)
    return mat


class GPUCacheData:
    def __init__(self, cache_dir: Path, device: torch.device) -> None:
        t0 = time.time()
        self.device = device
        self.mol = pd.read_parquet(cache_dir / "molecules.parquet")
        self.spec = pd.read_parquet(cache_dir / "spectra.parquet")
        n = len(self.spec)
        n_mol = len(self.mol)

        x_np = np.array(np.memmap(cache_dir / "peaks.bin", mode="r", dtype="<f2", shape=(n, 96, 4)), copy=True)
        meta_np = np.array(np.memmap(cache_dir / "metadata.bin", mode="r", dtype="<f4", shape=(n, 4)), copy=True)
        fp_np = np.load(cache_dir / "fingerprints_packed.npy")

        # Build CSR mol_idx -> spectrum indices
        mol_idx_arr = self.spec["mol_idx"].to_numpy(dtype=np.int64)
        order = np.argsort(mol_idx_arr, kind="mergesort")
        counts = np.bincount(mol_idx_arr, minlength=n_mol)
        offsets = np.zeros(n_mol + 1, dtype=np.int32)
        offsets[1:] = np.cumsum(counts, dtype=np.int32)

        # Keep CPU copy of by_mol for validation set construction
        self.by_mol = {m: order[offsets[m] : offsets[m + 1]] for m in range(n_mol)}

        # Move compact tensors directly to GPU (~2.0 GB total)
        self.x_gpu = torch.from_numpy(x_np).to(device=device, dtype=torch.float16)
        self.meta_gpu = torch.from_numpy(meta_np).to(device=device, dtype=torch.float32)
        self.len_gpu = torch.from_numpy(self.spec["length"].to_numpy(dtype=np.int16)).to(device=device)
        self.add_gpu = torch.from_numpy(self.spec["adduct_id"].to_numpy(dtype=np.uint8)).to(device=device)
        self.fp_packed_gpu = torch.from_numpy(fp_np).to(device=device, dtype=torch.uint8)
        self.mol_off_gpu = torch.from_numpy(offsets).to(device=device, dtype=torch.long)
        self.mol_spec_gpu = torch.from_numpy(order.astype(np.int32)).to(device=device, dtype=torch.long)
        self.lut = make_bits_lut(device)

        self.train_ids = np.where(self.mol["split"].eq("train"))[0].astype(np.int64)
        self.val_ids = np.where(self.mol["split"].eq("validation"))[0].astype(np.int64)
        self.val_np_ids = np.where(self.mol["split"].eq("validation") & self.mol["is_np_lib"])[0].astype(np.int64)
        print(
            f"[data] Loaded 100% on GPU in {time.time()-t0:.1f}s: "
            f"specs={n:,}, mols={n_mol:,} (train={len(self.train_ids):,}, val={len(self.val_ids):,}, val_np={len(self.val_np_ids):,}) "
            f"| VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
            flush=True,
        )

    def unpack_fp(self, idx_gpu: torch.Tensor) -> torch.Tensor:
        return self.lut[self.fp_packed_gpu[idx_gpu].long()].reshape(idx_gpu.shape[0], -1)

    def batch_from_rows(
        self,
        rows_gpu: torch.Tensor,
        augment: str = "none",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.x_gpu[rows_gpu].float()
        lengths = self.len_gpu[rows_gpu].long()
        meta = self.meta_gpu[rows_gpu]
        adduct = self.add_gpu[rows_gpu].long()

        if augment == "v80":
            it = (x[:, :, 1].square() * torch.exp(0.08 * torch.randn_like(x[:, :, 1]))).clamp_min(0.0)
            it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            x[:, :, 1] = it.sqrt()
            x[:, :, 2] = torch.log1p(100.0 * it) / math.log(101.0)
        elif augment == "vnext":
            B, L, _ = x.shape
            valid = torch.arange(L, device=self.device)[None] < lengths[:, None]
            it = x[:, :, 1].square()
            is_base = it >= (it.max(dim=1, keepdim=True).values - 1e-6)
            drop = (torch.rand((B, L), device=self.device) < 0.10) & valid & (~is_base)
            pwr = torch.empty((B, 1), device=self.device).uniform_(0.45, 0.70)
            it = it.clamp_min(1e-8).pow(pwr) * torch.exp(0.15 * torch.randn_like(it))
            it = torch.where(drop | (~valid), torch.zeros_like(it), it)
            it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            x[:, :, 1] = torch.where(valid & (~drop), it.sqrt(), torch.zeros_like(it))
            x[:, :, 2] = torch.where(valid & (~drop), torch.log1p(100.0 * it) / math.log(101.0), torch.zeros_like(it))
            dm = 0.002 * torch.randn((B, L), device=self.device) / 1000.0
            x[:, :, 0] = torch.where(valid & (~drop), (x[:, :, 0] + dm).clamp_min(0.0), torch.zeros_like(dm))
            x[:, :, 3] = torch.where(valid & (~drop), x[:, :, 3] - dm, torch.zeros_like(dm))
        return x, lengths, meta, adduct


def soft_tanimoto_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=-1)
    union = p.sum(dim=-1) + target.sum(dim=-1) - inter
    return 1.0 - (inter / union.clamp_min(1.0)).mean()


@torch.inference_mode()
def prepare_val_pack(data: GPUCacheData, candidates: Dict[int, np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mids = list(candidates.keys())
    flat_sr = []
    mol_map = []
    counts = []
    for k_idx, m in enumerate(mids):
        sr = data.by_mol[m]
        flat_sr.append(sr)
        mol_map.append(np.full(len(sr), k_idx, dtype=np.int64))
        counts.append(len(sr))
    sr_t = torch.from_numpy(np.concatenate(flat_sr)).to(device=data.device, dtype=torch.long)
    map_t = torch.from_numpy(np.concatenate(mol_map)).to(device=data.device, dtype=torch.long)
    cnt_t = torch.tensor(counts, device=data.device, dtype=torch.float32).unsqueeze(1)
    cand_mat = torch.from_numpy(np.stack([candidates[m] for m in mids])).to(device=data.device, dtype=torch.long)
    return sr_t, map_t, cnt_t, cand_mat


@torch.inference_mode()
def validate_fast(
    model: SpectrumCandidateModel,
    data: GPUCacheData,
    val_pack: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cfg: dict,
) -> dict:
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

    ranks = torch.empty(M, device=data.device, dtype=torch.long)
    for st in range(0, M, 64):
        en = min(M, st + 64)
        c_sub = cand_mat[st:en]  # (B, C)
        fp = data.unpack_fp(c_sub.reshape(-1))
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            m_emb = model.encode_molecules(fp).float().view(en - st, C, -1)
        fp_view = fp.view(en - st, C, -1)
        s_cos = torch.einsum("bcd,bd->bc", m_emb, z_mean[st:en]) / float(cfg["temperature"])
        s_fp = float(cfg["fp_score_weight"]) * torch.einsum("bcd,bd->bc", fp_view, p_mean[st:en]) / float(cfg["fp_bits"])
        sc = s_cos + s_fp
        ranks[st:en] = 1 + (sc[:, 1:] >= sc[:, 0:1]).sum(dim=1)

    r_np = ranks.cpu().numpy()
    mrr = np.where(r_np <= 25, 1.0 / r_np, 0.0)
    return {
        "mrr25": round(float(mrr.mean()), 5),
        "top1": round(float((r_np == 1).mean()), 5),
        "r5": round(float((r_np <= 5).mean()), 5),
        "r25": round(float((r_np <= 25).mean()), 5),
    }


def train_stage(
    data: GPUCacheData,
    cfg: dict,
    out_dir: Path,
    refit: bool = False,
    epochs_override: Optional[int] = None,
) -> dict:
    device = data.device
    seed_all(int(cfg["seed"]) + (1 if refit else 0))
    ids = np.arange(len(data.mol), dtype=np.int64) if refit else data.train_ids
    ids_gpu = torch.from_numpy(ids).to(device=device, dtype=torch.long)

    np_w = float(cfg.get("np_sample_weight", 1.0))
    if np_w != 1.0:
        is_np = data.mol["is_np_lib"].values[ids].astype(np.float64)
        probs = np.where(is_np > 0, np_w, 1.0)
        probs_gpu = torch.from_numpy((probs / probs.sum()).astype(np.float32)).to(device)
    else:
        probs_gpu = None

    neg_pool_size = int(cfg["negative_pool"])
    pool_mat_np = hard_pool_matrix(data.mol, ids, neg_pool_size)
    pool_mat_gpu = torch.from_numpy(pool_mat_np).to(device=device, dtype=torch.long)
    del pool_mat_np

    model = SpectrumCandidateModel(cfg).to(device)
    ema_decay = float(cfg.get("ema_decay", 0.0))
    ema_model = copy.deepcopy(model).eval() if ema_decay > 0 else None

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    max_epochs = int(epochs_override or cfg["epochs"])
    steps_per_epoch = int(cfg["steps_per_epoch"])
    total_steps = max_epochs * steps_per_epoch
    warmup_steps = int(cfg.get("warmup_epochs", 0) * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if cfg.get("lr_schedule", "constant") == "constant":
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp_dtype = torch.bfloat16 if cfg.get("amp_dtype", "bf16") == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    # Pos weights for BCE from training molecules only
    counts = np.zeros(int(cfg["fp_bits"]), dtype=np.float64)
    for st in range(0, len(ids), 4096):
        counts += np.unpackbits(data.fp_packed_gpu[ids[st : st + 4096]].cpu().numpy(), axis=1).sum(0)
    pos_weight = torch.tensor(np.clip((len(ids) - counts) / (counts + 1.0), 1.0, 20.0), device=device, dtype=torch.float32)

    if not refit:
        all_ids = np.arange(len(data.mol), dtype=np.int64)
        val_mat = hard_pool_matrix(data.mol, all_ids, int(cfg["val_candidates"]) - 1)
        cand_all = {int(i): np.r_[i, val_mat[int(i)]] for i in data.val_ids[: int(cfg["max_validation_molecules"])]}
        cand_np = {int(i): np.r_[i, val_mat[int(i)]] for i in data.val_np_ids[: int(cfg["max_validation_molecules"])]}
        val_pack_all = prepare_val_pack(data, cand_all)
        val_pack_np = prepare_val_pack(data, cand_np)
        del val_mat
    else:
        val_pack_all = val_pack_np = None

    best = -1.0
    best_np = -1.0
    best_epoch = 0
    bad = 0
    history = []
    bs = int(cfg["batch_size"])
    h_neg = int(cfg["hard_negatives"])
    aug_mode = cfg.get("aug_mode", "vnext")
    tani_w = float(cfg.get("soft_tani_weight", 0.0))
    n_views = int(cfg.get("n_views", 1))
    n_ids = len(ids_gpu)
    global_step = 0
    col_arange = torch.arange(h_neg, device=device)[None]

    def _compute_loss(
        z32: torch.Tensor,
        pred32: torch.Tensor,
        m32: torch.Tensor,
        nm32: torch.Tensor,
        fp: torch.Tensor,
        dup: torch.Tensor,
    ) -> torch.Tensor:
        positive = (z32 @ m32.T) / float(cfg["temperature"])
        negative = torch.einsum("bd,bkd->bk", z32, nm32) / float(cfg["temperature"])
        negative = negative.masked_fill(dup, float("-inf"))
        retrieval = F.cross_entropy(torch.cat([positive, negative], dim=1), torch.arange(bs, device=device))
        auxiliary = F.binary_cross_entropy_with_logits(pred32, fp, pos_weight=pos_weight)
        out = retrieval + float(cfg["aux_weight"]) * auxiliary
        if tani_w > 0:
            out = out + tani_w * soft_tanimoto_loss(pred32, fp)
        return out

    for ep in range(1, max_epochs + 1):
        model.train()
        losses = []
        t_ep = time.time()
        for _ in range(steps_per_epoch):
            if probs_gpu is not None:
                sel = torch.multinomial(probs_gpu, bs, replacement=False)
                batch_ids = ids_gpu[sel]
            else:
                sel = torch.randint(0, n_ids, (bs,), device=device)
                batch_ids = ids_gpu[sel]

            # Vectorized 1-spectrum-per-molecule sampling on GPU
            starts = data.mol_off_gpu[batch_ids]
            cnts = data.mol_off_gpu[batch_ids + 1] - starts
            idx1 = (torch.rand(bs, device=device) * cnts.float()).long()
            sr = data.mol_spec_gpu[starts + idx1]

            # Vectorized distinct hard-negative sampling on GPU
            shifts = torch.randint(0, neg_pool_size, (bs, 1), device=device)
            cols = (col_arange + shifts) % neg_pool_size
            neg = pool_mat_gpu[batch_ids.unsqueeze(1), cols]  # (B, h_neg)

            fp = data.unpack_fp(batch_ids)
            negfp = data.unpack_fp(neg.reshape(-1))
            x, lengths, meta, adduct = data.batch_from_rows(sr, augment=aug_mode)

            if n_views == 2:
                idx2 = (torch.rand(bs, device=device) * cnts.float()).long()
                # Shift by >=1 when cnts > 1 and idx2 == idx1 so distinct spectra are paired
                same_multi = (idx2 == idx1) & (cnts > 1)
                shift_multi = 1 + (torch.rand(bs, device=device) * (cnts - 1).clamp_min(1).float()).long()
                idx2 = torch.where(same_multi, (idx1 + shift_multi) % cnts, idx2)
                sr2 = data.mol_spec_gpu[starts + idx2]
                x2, len2, meta2, add2 = data.batch_from_rows(sr2, augment=aug_mode)
                x_cat = torch.cat([x, x2], dim=0)
                len_cat = torch.cat([lengths, len2], dim=0)
                meta_cat = torch.cat([meta, meta2], dim=0)
                add_cat = torch.cat([adduct, add2], dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                if n_views == 2:
                    z_cat, pred_cat = model.encode_spectra(x_cat, len_cat, meta_cat, add_cat)
                    z1, z2 = z_cat[:bs], z_cat[bs:]
                    pred1, pred2 = pred_cat[:bs], pred_cat[bs:]
                else:
                    z, pred = model.encode_spectra(x, lengths, meta, adduct)
                m = model.encode_molecules(fp)
                nm = model.encode_molecules(negfp).reshape(bs, h_neg, -1)

            dup = (neg.unsqueeze(2) == batch_ids.view(1, 1, bs)).any(dim=-1)
            m32, nm32 = m.float(), nm.float()
            if n_views == 2:
                z1_32, z2_32 = z1.float(), z2.float()
                pred1_32, pred2_32 = pred1.float(), pred2.float()
                z_avg = F.normalize(0.5 * (z1_32 + z2_32), dim=-1)
                pred_avg = 0.5 * (pred1_32 + pred2_32)
                loss = 0.5 * _compute_loss(z1_32, pred1_32, m32, nm32, fp, dup) + 0.5 * _compute_loss(
                    z_avg, pred_avg, m32, nm32, fp, dup
                )
            else:
                loss = _compute_loss(z.float(), pred.float(), m32, nm32, fp, dup)

            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            global_step += 1

            if ema_model is not None:
                cur_decay = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(cur_decay).add_(p_cur, alpha=1.0 - cur_decay)

            losses.append(float(loss.detach()))

        eval_model = ema_model if ema_model is not None else model
        rec = {
            "epoch": ep,
            "loss": round(float(np.mean(losses)), 5),
            "lr": round(float(opt.param_groups[0]["lr"]), 7),
            "seconds": round(time.time() - t_ep, 2),
        }
        ckpt = {"state_dict": {k: v.detach().cpu() for k, v in eval_model.state_dict().items()}, "epoch": ep}
        if refit:
            atomic_save(ckpt, out_dir / "final_model.pt")
        else:
            v_all = validate_fast(eval_model, data, val_pack_all, cfg)
            v_np = validate_fast(eval_model, data, val_pack_np, cfg)
            rec.update(diag_mrr25=v_all["mrr25"], top1=v_all["top1"], np_mrr25=v_np["mrr25"], np_top1=v_np["top1"])
            atomic_save(ckpt, out_dir / "last_validation_model.pt")
            if v_all["mrr25"] > best:
                best = v_all["mrr25"]
                best_np = v_np["mrr25"]
                best_epoch = ep
                bad = 0
                atomic_save(ckpt, out_dir / "best_validation_model.pt")
            else:
                bad += 1
        history.append(rec)
        (out_dir / ("refit_history.json" if refit else "training_history.json")).write_text(json.dumps(history, indent=2))
        print("REFIT" if refit else "HOLDOUT", rec, flush=True)
        if not refit and bad >= int(cfg["patience"]):
            break

    del pool_mat_gpu
    torch.cuda.empty_cache()
    return {
        "best_epoch": best_epoch,
        "best_diagnostic_mrr25": best if not refit else None,
        "best_np_holdout_mrr25": best_np if not refit else None,
        "completed_epochs": len(history),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/casmi_assets/vnext_cache"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arch", type=str, default="vnext", choices=["vnext", "v80_baseline"])
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--embedding", type=int, default=384)
    ap.add_argument("--mol-hidden", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=192)
    ap.add_argument("--hard-negatives", type=int, default=64)
    ap.add_argument("--negative-pool", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--steps-per-epoch", type=int, default=500)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lr-schedule", type=str, default="cosine", choices=["constant", "cosine"])
    ap.add_argument("--warmup-epochs", type=float, default=2.0)
    ap.add_argument("--temperature", type=float, default=0.08)
    ap.add_argument("--soft-tani-weight", type=float, default=0.35)
    ap.add_argument("--np-sample-weight", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--aug-mode", type=str, default="vnext", choices=["none", "v80", "vnext"])
    ap.add_argument("--n-views", type=int, default=1, choices=[1, 2])
    ap.add_argument("--amp-dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--refit-full", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "seed": args.seed,
        "arch": args.arch,
        "fp_bits": 2048,
        "max_peaks": 96,
        "min_peaks": 3,
        "width": args.width,
        "heads": args.heads,
        "layers": args.layers,
        "embedding": args.embedding,
        "mol_hidden": args.mol_hidden,
        "dropout": 0.1,
        "temperature": args.temperature,
        "aux_weight": 0.5,
        "soft_tani_weight": args.soft_tani_weight,
        "fp_score_weight": 2.0,
        "batch_size": args.batch_size,
        "hard_negatives": args.hard_negatives,
        "negative_pool": args.negative_pool,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "patience": args.patience,
        "lr": args.lr,
        "lr_schedule": args.lr_schedule,
        "warmup_epochs": args.warmup_epochs,
        "weight_decay": 0.01,
        "val_candidates": 256,
        "max_validation_molecules": 1000,
        "np_sample_weight": args.np_sample_weight,
        "ema_decay": args.ema_decay,
        "aug_mode": args.aug_mode,
        "n_views": args.n_views,
        "amp_dtype": args.amp_dtype,
        "refit_full": bool(args.refit_full),
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (args.out_dir / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n")
    shutil.copy2(REPO_ROOT / "src" / "vnext_model.py", args.out_dir / "model.py")
    v1_feat = Path("/workspace/casmi_assets/casmi-spectrum-model-v1/casmi_spectrum_model_v1/features.py")
    if v1_feat.is_file():
        shutil.copy2(v1_feat, args.out_dir / "features.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = GPUCacheData(args.cache_dir, device)

    gpu_csv = args.out_dir / "gpu_telemetry.csv"
    t0 = time.time()
    with GPUMonitor(gpu_csv, interval_sec=5):
        res = train_stage(data, cfg, args.out_dir, refit=False)
        if args.refit_full:
            res["refit"] = train_stage(
                data, cfg, args.out_dir, refit=True, epochs_override=res["best_epoch"]
            )
        else:
            shutil.copy2(args.out_dir / "best_validation_model.pt", args.out_dir / "final_model.pt")
    res["wall_seconds"] = round(time.time() - t0, 2)
    res["gpu_telemetry"] = summarize_gpu_log(gpu_csv)
    (args.out_dir / "training_result.json").write_text(json.dumps(res, indent=2) + "\n")
    print("[DONE]", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
