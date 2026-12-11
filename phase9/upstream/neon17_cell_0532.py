# Bridge _C2_E160_STATE -> _E160_JN4_CACHE for Iter17 R2-25 KEEP1 stacking on 0.531
if globals().get('_E160_JN4_CACHE') is None and isinstance(globals().get('_C2_E160_STATE'), dict):
    _c2s = globals()['_C2_E160_STATE']
    globals()['_E160_JN4_CACHE'] = {
        'v10': _c2s.get('_v10_out') or {},
        'v9': _c2s.get('_v9_out') or {},
        'cp': _c2s.get('_cp_out') or {},
        'v11': _c2s.get('_v11_out') or {},
    }
# ===== Ours (Iter17): Guarded 12-Architecture Orthogonal Neural-Physical Fusion w/ FragDiff-Bridge v1 (Post-STRAT, w_log=0.31, strict KEEP1=True) =====
# Built on verified LB 0.526 jnliang e160 (STRAT + 6P H1N1 KEEP1) + yunlong TOP_NEIGHBOURS=12 (+0.001 LB on 3 bases).
# Combines ALL 8 strictly self-trained zero-leakage architectures (55%: EM-FPFormer 0.19 + SpecConvResNet 0.15 +
# CrossAttn-SpecMol v3 0.10 + IsoSet-CrossAttn v2 0.07 + MolGraph-2D v2 0.07 + AtomPeak-Bridge v1 0.11 +
# FragDiff-EMFormer v2 0.21 + NEW FragDiff-Bridge v1 0.10) + zero-cost cached e160 4P scores (45%: V10 0.48 + V9 0.22
# + CP 0.16 + V11 0.14) via 12-column Hybrid Z-RRF (0.75*z + 0.25*RRF_k4) on Ranks 2-25 (-log(1+i) + 0.31*sig)
# with direct library shield (lib < 0.80) and strict KEEP1=True. Session-guarded and fail-closed in hidden rerun.
NEON17_ON = True
NEON17_ALPHA_JN = 0.45
NEON17_W_LOG = 0.31
NEON17_RRF_ALPHA = 0.25
NEON17_LIB_SHIELD_TAU = 0.80
NEON17_END_HOURS = 8.75

"""Iter16 Production Module: Guarded 11-Architecture Orthogonal Neural-Physical Fusion w/
CrossAttn-SpecMol v3 (Stage-2 True Same-Formula Isomers + ~33% NEG + Multi-CE Merging + Listwise
Soft-Tanimoto KL, 50/50 Individual+Merged Spectrum Scoring, ZERO added latency!) + AtomPeak-Bridge v1
(e160 0.526 6P-H1N1-STRAT-KEEP1 + NB12 + Our 7 Strictly Self-Trained Architectures + Zero-Cost Cached 4P).

Combines 11 strictly diverse model paradigms on Ranks 2-25 (KEEP1=True, lib < 0.80 shield):
  Our 7 Strictly Self-Trained Zero-Leakage Architectures (55% linear weight):
    1. EM-FPFormer           (0.21): 42.0M Exact-Mass SwiGLU Transformer
    2. SpecConvResNet-FP     (0.16): 43.2M 1D Dilated ResNet MS2+NL Grid
    3. CrossAttn-SpecMol v3  (0.11):  8.2M Stage-2 True Same-Formula + Multi-CE + Listwise Soft-Tanimoto Candidate-to-Peak Cross-Attention (50/50 indiv+merged)
    4. IsoSet-CrossAttn v2   (0.08): 15.5M Stage-2 True Same-Formula + Pure-Isomer Listwise Soft-Tanimoto Set-CrossAttn
    5. MolGraph-2D v2        (0.07): 18.8M Stage-2 Polarity-Balanced + 16-Iso Pure 2D Molecular Graphormer (ZERO FPs!)
    6. AtomPeak-Bridge v1    (0.11):  5.9M Direct 2D-Atom <-> MS/MS-Peak Bidirectional Cross-Attention + Δm/z + K=25 Set-Attn (ZERO FPs! Reuses MolGraph-2D v2 backbone!)
    7. FragDiff-EMFormer v2  (0.26): 59.2M Stage-2 Polarity-Balanced + 24-Iso Pairwise Δm/z Frag-Graph Transformer
  Cached e160 Forward-Fragmentation / Cross-Phys Architectures (45% linear weight, ZERO extra GPU compute!):
    8. V10-FwdFrag-GPS       (0.48): 2-seed 14-ch Atom-Gated Forward Rearrangement
    9. V9-FwdFrag            (0.22): Coalesced Forward Fragmentation
   10. V7-CrossPhys          (0.16): Peak-Atom Cleavage Cross-Attention
   11. V11-IsomerCross       (0.14): 2-seed Multi-Spectrum Same-Formula Isomer Cross-Attention

Fused via 11-column Hybrid Z-RRF (0.75 * z(lin) + 0.25 * RRF_k4) and Ranks 2-25 log-rank fusion
(-log(1+i) + 0.33 * sig) with strict KEEP1=True (ZERO Rank-1 moves guaranteed!).

Zero-leakage validation vs e160 (0.526) & Iter15 (11-Arch w/ xa v2):
  - Standalone CrossAttn-SpecMol v3: +0.02797 full-pool val_ext, +0.02329 unseen ext_gnps (0.37146->0.39475),
    +0.04268 ext_massbank (0.55689->0.59957), +0.02072 Same-Formula Isomers, MORE orthogonal to mg2/em/cv/v11!
  - Pure Ranks 2-25 all11 leap: +0.00361 FULL CLEAN, +0.00500 FULL v214 (xa3) / +0.00132 & +0.00317 (xa3_sm)
  - Post-STRAT beats Iter15 across ALL 5/5 benchmarks (w_log=0.33, strict KEEP1=True, ZERO hyperparameter change):
    * 100% Unseen ext_gnps CLEAN (N=230): 0.58268 (+0.00150 vs e160)
    * 100% Unseen ext_gnps v214  (N=230): 0.66449 (+0.00265 NEW ALL-TIME HIGH!)
    * Full Track B CLEAN         (N=382): 0.67602 (+0.00161 vs e160)
    * Full Track B v214          (N=382): 0.73281 (+0.00233 NEW ALL-TIME HIGH! BAND GATE PASS >= 0.70)
    * Track A val_main           (N=1000): 0.86697 (+0.00590 NEW ALL-TIME HIGH KEEP1! BAND GATE PASS >= 0.86)
"""

import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_APB_ATOM_EXACT_MASS = [0.0, 12.0, 14.003074, 15.994915, 30.973762, 31.972071, 18.998403, 34.968853, 78.918337, 126.904473, 28.0, 40.0]


class _APBExactSinEmb(nn.Module):
    def __init__(self, dim: int, lo: float = -2.3, hi: float = 3.3):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, torch.linspace(lo, hi, n))
        self.register_buffer("inv", (2.0 * math.pi) / wav)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class _APBSwiGLUBlock(nn.Module):
    def __init__(self, d: int, heads: int, drop: float = 0.1):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        hdim = int(d * 8 / 3)
        hdim = ((hdim + 63) // 64) * 64
        self.w12 = nn.Linear(d, 2 * hdim)
        self.w3 = nn.Linear(hdim, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, N, D)))
        u, v_ff = self.w12(self.n2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(F.silu(u) * v_ff))
        return x


class _APBPairwiseDeltaBias(nn.Module):
    def __init__(self, heads: int, emb_dim: int = 32):
        super().__init__()
        self.sin = _APBExactSinEmb(emb_dim, lo=-2.0, hi=2.8)
        self.proj = nn.Sequential(
            nn.Linear(emb_dim + 1, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, heads),
        )

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        dmz = (mz.unsqueeze(2) - mz.unsqueeze(1)).abs().clamp(max=1500.0)
        feat = torch.cat([self.sin(dmz), torch.log1p(dmz).unsqueeze(-1) / 7.5], dim=-1)
        return self.proj(feat).permute(0, 3, 1, 2)


class _APBCandSetBlock(nn.Module):
    def __init__(self, d: int, heads: int, drop: float = 0.1):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        hdim = int(d * 8 / 3)
        hdim = ((hdim + 31) // 32) * 32
        self.w12 = nn.Linear(d, 2 * hdim)
        self.w3 = nn.Linear(hdim, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, cand_pad: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, K, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, K, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        mask = None
        if cand_pad is not None:
            mask = torch.zeros(B, 1, 1, K, device=x.device, dtype=x.dtype)
            mask = mask.masked_fill(cand_pad[:, None, None, :], -1e4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, K, D)))
        u, v_ff = self.w12(self.n2(x)).chunk(2, dim=-1)
        x = x + self.drop(self.w3(F.silu(u) * v_ff))
        return x


class AtomPeakBridgeInfer(nn.Module):
    """Self-contained inference class for Model Family 7 AtomPeak-Bridge (5.88M, ZERO FPs)."""

    def __init__(self, d_s_in: int = 384, d_a_in: int = 256, d: int = 256, heads: int = 8, set_layers: int = 2, drop: float = 0.12):
        super().__init__()
        self.d = d
        self.heads = heads
        self.dh = d // heads

        self.s_in = nn.Sequential(nn.Linear(d_s_in, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.dmz_bias = _APBPairwiseDeltaBias(heads, emb_dim=32)
        self.s_cls_bias = nn.Parameter(torch.zeros(1, heads, 1, 1))
        self.s_refine = _APBSwiGLUBlock(d, heads=heads, drop=drop)
        self.s_out_norm = nn.LayerNorm(d)

        self.mass_sin = _APBExactSinEmb(32, lo=-1.5, hi=2.3)
        self.a_in = nn.Sequential(nn.Linear(d_a_in + 32, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.spd_bias = nn.Embedding(12, heads)
        self.bond_bias = nn.Embedding(12, heads)
        self.a_cls_bias = nn.Parameter(torch.zeros(1, heads, 1, 1))
        self.a_refine = _APBSwiGLUBlock(d, heads=heads, drop=drop)
        self.a_out_norm = nn.LayerNorm(d)
        self.register_buffer("atom_mass_tbl", torch.tensor(_APB_ATOM_EXACT_MASS, dtype=torch.float32))

        self.s_qkv = nn.Linear(d, 3 * d)
        self.a_qkv = nn.Linear(d, 3 * d)
        self.p2a_out = nn.Linear(d, d)
        self.a2p_out = nn.Linear(d, d)

        self.p2a_mlp = nn.Sequential(nn.Linear(4 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.p2a_gate = nn.Linear(d, 1)
        self.a2p_mlp = nn.Sequential(nn.Linear(4 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        self.a2p_gate = nn.Linear(d, 1)

        self.ind_fuse = nn.Sequential(
            nn.Linear(6 * d + 4, 2 * d), nn.LayerNorm(2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d), nn.LayerNorm(d)
        )
        self.ind_head = nn.Linear(d, 1)

        self.set_in = nn.Sequential(nn.Linear(2 * d + 40, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))
        self.set_blocks = nn.ModuleList([_APBCandSetBlock(d, heads=heads, drop=drop) for _ in range(set_layers)])
        self.set_norm = nn.LayerNorm(d)
        self.set_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def refine_spectra(self, x_s: torch.Tensor, s_pad: torch.Tensor, mz: torch.Tensor) -> torch.Tensor:
        B, Lp1, _ = x_s.shape
        h = self.s_in(x_s)
        pb = self.dmz_bias(mz)
        bias = torch.zeros(B, self.heads, Lp1, Lp1, device=h.device, dtype=h.dtype)
        bias[:, :, 1:, 1:] = pb.to(h.dtype)
        bias[:, :, 0, 1:] = self.s_cls_bias.squeeze(-1).to(h.dtype)
        bias[:, :, 1:, 0] = self.s_cls_bias.squeeze(-2).to(h.dtype)
        bias = bias.masked_fill(s_pad[:, None, None, :], -1e4)
        return self.s_out_norm(self.s_refine(h, bias))

    def refine_atoms_chunked(
        self, x_a: torch.Tensor, a_pad: torch.Tensor, atoms_trim: torch.Tensor, pair_trim: torch.Tensor, chunk_size: int = 256
    ) -> torch.Tensor:
        U = x_a.shape[0]

        def _one(xa, ap, at, pr):
            B, Np1, _ = xa.shape
            N = Np1 - 1
            anum = at[:, :, 0].long().clamp(0, 11)
            hs = at[:, :, 2].long().clamp(0, 5)
            amass = self.atom_mass_tbl[anum] + hs.to(xa.dtype) * 1.007825
            ms = self.mass_sin(amass)
            ms_full = torch.cat([torch.zeros(B, 1, 32, device=xa.device, dtype=xa.dtype), ms], dim=1)
            h = self.a_in(torch.cat([xa, ms_full], dim=-1))

            spd = (pr & 0x0F).long().clamp(0, 11)
            bc = (pr >> 4).long().clamp(0, 11)
            pb = (self.spd_bias(spd) + self.bond_bias(bc)).permute(0, 3, 1, 2)
            bias = torch.zeros(B, self.heads, N + 1, N + 1, device=h.device, dtype=h.dtype)
            bias[:, :, 1:, 1:] = pb.to(h.dtype)
            bias[:, :, 0, 1:] = self.a_cls_bias.squeeze(-1).to(h.dtype)
            bias[:, :, 1:, 0] = self.a_cls_bias.squeeze(-2).to(h.dtype)
            bias = bias.masked_fill(ap[:, None, None, :], -1e4)
            return self.a_out_norm(self.a_refine(h, bias))

        if U <= chunk_size:
            return _one(x_a, a_pad, atoms_trim, pair_trim)
        return torch.cat(
            [_one(x_a[i : i + chunk_size], a_pad[i : i + chunk_size], atoms_trim[i : i + chunk_size], pair_trim[i : i + chunk_size])
             for i in range(0, U, chunk_size)],
            dim=0,
        )

    def score_candidates(
        self,
        s_tok: torch.Tensor,
        s_pad: torch.Tensor,
        s_it: torch.Tensor,
        u_a_tok: torch.Tensor,
        u_a_pad: torch.Tensor,
        u_gdesc: torch.Tensor,
        cand_idx: torch.Tensor,
        cand_pad: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K = cand_idx.shape
        Ls, Na = s_tok.shape[1], u_a_tok.shape[1]
        BK = B * K
        H, Dh = self.heads, self.dh

        qs, ks, vs = self.s_qkv(s_tok).view(B, Ls, 3, H, Dh).permute(2, 0, 3, 1, 4)
        qa_u, ka_u, va_u = self.a_qkv(u_a_tok).view(-1, Na, 3, H, Dh).permute(2, 0, 3, 1, 4)

        flat_idx = cand_idx.reshape(-1)
        qa, ka, va = qa_u[flat_idx], ka_u[flat_idx], va_u[flat_idx]
        a_tok = u_a_tok[flat_idx]
        a_pad = u_a_pad[flat_idx]
        gdesc = u_gdesc[flat_idx].view(B, K, -1)

        qs_bk = qs.unsqueeze(1).expand(B, K, H, Ls, Dh).reshape(BK, H, Ls, Dh)
        ks_bk = ks.unsqueeze(1).expand(B, K, H, Ls, Dh).reshape(BK, H, Ls, Dh)
        vs_bk = vs.unsqueeze(1).expand(B, K, H, Ls, Dh).reshape(BK, H, Ls, Dh)
        s_tok_bk = s_tok.unsqueeze(1).expand(B, K, Ls, self.d).reshape(BK, Ls, self.d)
        s_pad_bk = s_pad.unsqueeze(1).expand(B, K, Ls).reshape(BK, Ls)
        s_it_bk = s_it.unsqueeze(1).expand(B, K, Ls).reshape(BK, Ls)

        a_bias = torch.zeros(BK, 1, 1, Na, device=s_tok.device, dtype=s_tok.dtype).masked_fill(a_pad[:, None, None, :], -1e4)
        s_bias = torch.zeros(BK, 1, 1, Ls, device=s_tok.device, dtype=s_tok.dtype).masked_fill(s_pad_bk[:, None, None, :], -1e4)

        c_p = F.scaled_dot_product_attention(qs_bk, ka, va, attn_mask=a_bias)
        c_p = self.p2a_out(c_p.transpose(1, 2).reshape(BK, Ls, self.d))
        p_int = self.p2a_mlp(torch.cat([s_tok_bk, c_p, s_tok_bk * c_p, (s_tok_bk - c_p).abs()], dim=-1))
        e_p = self.p2a_gate(p_int).squeeze(-1)

        p_valid = (~s_pad_bk).to(s_tok.dtype)
        it_w = s_it_bk * p_valid
        it_w = it_w / it_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        p2a_it = (p_int * it_w.unsqueeze(-1)).sum(dim=1)
        p_att_w = torch.softmax(e_p.masked_fill(s_pad_bk, -1e4), dim=1)
        p2a_att = (p_int * p_att_w.unsqueeze(-1)).sum(dim=1)
        ep_it_mean = (e_p * it_w).sum(dim=1, keepdim=True)
        ep_max = e_p.masked_fill(s_pad_bk, -1e4).max(dim=1, keepdim=True).values.clamp(min=-20.0, max=20.0)

        c_a = F.scaled_dot_product_attention(qa, ks_bk, vs_bk, attn_mask=s_bias)
        c_a = self.a2p_out(c_a.transpose(1, 2).reshape(BK, Na, self.d))
        a_int = self.a2p_mlp(torch.cat([a_tok, c_a, a_tok * c_a, (a_tok - c_a).abs()], dim=-1))
        e_a = self.a2p_gate(a_int).squeeze(-1)

        a_valid = (~a_pad).to(s_tok.dtype)
        a_mean_w = a_valid / a_valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        a2p_mean = (a_int * a_mean_w.unsqueeze(-1)).sum(dim=1)
        a_att_w = torch.softmax(e_a.masked_fill(a_pad, -1e4), dim=1)
        a2p_att = (a_int * a_att_w.unsqueeze(-1)).sum(dim=1)
        ea_mean = (e_a * a_mean_w).sum(dim=1, keepdim=True)
        ea_max = e_a.masked_fill(a_pad, -1e4).max(dim=1, keepdim=True).values.clamp(min=-20.0, max=20.0)

        s_cls = s_tok_bk[:, 0]
        a_cls = a_tok[:, 0]

        ind_feat = torch.cat([
            p2a_it, p2a_att, a2p_mean, a2p_att,
            s_cls * a_cls, (s_cls - a_cls).abs(),
            ep_it_mean, ep_max, ea_mean, ea_max,
        ], dim=-1)
        h_ind = self.ind_fuse(ind_feat).view(B, K, self.d)
        sc_ind = self.ind_head(h_ind).squeeze(-1)

        if cand_pad is not None and bool(cand_pad.any()):
            cm = (~cand_pad).unsqueeze(-1).to(h_ind.dtype)
            denom = cm.sum(dim=1, keepdim=True).clamp(min=1.0)
            h_mean = (h_ind * cm).sum(dim=1, keepdim=True) / denom
            g_mean = (gdesc * cm).sum(dim=1, keepdim=True) / denom
            cp_arg = cand_pad
        else:
            h_mean = h_ind.mean(dim=1, keepdim=True)
            g_mean = gdesc.mean(dim=1, keepdim=True)
            cp_arg = None

        z = self.set_in(torch.cat([h_ind, h_ind - h_mean, gdesc, gdesc - g_mean], dim=-1))
        for blk in self.set_blocks:
            z = blk(z, cand_pad=cp_arg)
        sc_set = self.set_head(self.set_norm(z)).squeeze(-1)
        return sc_set, sc_ind


def _apb_collate_items(items: Sequence[dict], device: str, max_p: int = 96):
    B = len(items)
    max_l = max(min(len(it["mz"]), max_p) for it in items)
    max_l = max(max_l, 2)
    mz = np.zeros((B, max_l), np.float32)
    inten = np.zeros((B, max_l), np.float32)
    pad = np.ones((B, max_l), bool)
    prec = np.zeros(B, np.float32)
    ad = np.zeros(B, np.int64)
    ce = np.zeros(B, np.float32)
    cek = np.zeros(B, np.float32)
    mrg = np.zeros(B, np.float32)
    mode = np.zeros(B, np.float32)
    for i, it in enumerate(items):
        m = np.asarray(it["mz"], dtype=np.float32)
        v = np.asarray(it["it"], dtype=np.float32)
        if len(m) > max_p:
            top = np.argsort(-v)[:max_p]
            o = np.argsort(m[top])
            m, v = m[top][o], v[top][o]
        L = len(m)
        if L > 0:
            mz[i, :L] = m
            inten[i, :L] = v
            pad[i, :L] = False
        else:
            pad[i, 0] = False
        prec[i] = float(it["prec"])
        ad[i] = int(it["adduct_ix"])
        ce[i] = float(it["ce"])
        cek[i] = float(it["ce_known"])
        mrg[i] = min(float(it["n_merged"]) / 4.0, 1.0)
        mode[i] = float(it["mode"])
    return (
        torch.as_tensor(mz, device=device),
        torch.as_tensor(inten, device=device),
        torch.as_tensor(pad, device=device),
        torch.as_tensor(prec, device=device),
        torch.as_tensor(ad, device=device),
        torch.as_tensor(ce, device=device),
        torch.as_tensor(cek, device=device),
        torch.as_tensor(mrg, device=device),
        torch.as_tensor(mode, device=device),
    )


@torch.inference_mode()
def _extract_mg2_spec_tokens_infer(mg2, mz, it, pad, prec, ad, ce, ce_known, merged, mode):
    B, N = mz.shape
    nl = (prec[:, None] - mz).clamp(min=0.0)
    it_sq = it * it
    log_it = torch.log1p(100.0 * it_sq) / math.log(101.0)
    rel_mz = (mz / prec[:, None].clamp(min=1.0)).clamp(0.0, 1.5)
    mz_def = mz - torch.floor(mz)
    nl_def = nl - torch.floor(nl)
    n_real = (~pad).float().sum(dim=1, keepdim=True).clamp(min=1.0)
    pos_frac = torch.arange(N, device=mz.device, dtype=mz.dtype)[None, :] / n_real

    mz_prev = torch.cat([mz[:, :1], mz[:, :-1]], dim=1)
    mz_next = torch.cat([mz[:, 1:], mz[:, -1:]], dim=1)
    dmz_prev = (mz - mz_prev).clamp(0.0, 300.0)
    dmz_next = (mz_next - mz).clamp(0.0, 300.0)
    it_masked = it.masked_fill(pad, -1.0)
    top1_ix = it_masked.argmax(dim=1, keepdim=True)
    top1_mz = torch.gather(mz, 1, top1_ix)
    dmz_top1 = (mz - top1_mz).abs().clamp(0.0, 500.0)
    dmz_top1_signed = ((mz - top1_mz) / 200.0).clamp(-2.5, 2.5)
    is_base = (torch.arange(N, device=mz.device)[None, :] == top1_ix).float()

    phys = torch.stack(
        [
            it, it_sq, log_it, rel_mz, mz_def, nl_def,
            pos_frac.clamp(0.0, 1.0),
            torch.log1p(dmz_prev) / 5.7,
            torch.log1p(dmz_next) / 5.7,
            torch.log1p(dmz_top1) / 6.2,
            dmz_top1_signed,
            is_base,
        ],
        dim=-1,
    )
    p = mg2.peak_in(torch.cat([mg2.mz_emb(mz), mg2.nl_emb(nl), mg2.diff_emb(dmz_top1), mg2.phys_emb(phys)], dim=-1))
    g = (
        mg2.glob_in(
            torch.cat(
                [
                    mg2.prec_emb(prec),
                    mg2.ce_emb(ce / 10.0 + 1.0),
                    ce_known.unsqueeze(-1),
                    merged.unsqueeze(-1),
                    mode.unsqueeze(-1),
                    torch.log1p(prec).unsqueeze(-1) / 10.0,
                    torch.log1p(n_real) / 5.0,
                ],
                dim=-1,
            )
        )
        + mg2.ad_emb(ad)
    )
    x = torch.cat([g.unsqueeze(1), p], dim=1)
    full_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
    attn_mask = (~full_pad)[:, None, None, :]
    for blk in mg2.s_blocks:
        x = blk(x, attn_mask)
    x = mg2.s_norm(x)
    return x, full_pad


@torch.inference_mode()
def _extract_mg2_atom_tokens_infer(mg2, atoms, pair, gdesc, chunk_size: int = 64):
    U = atoms.shape[0]
    n_max = int((atoms[:, :, 0] > 0).sum(dim=1).max().item()) if U > 0 else 1
    n_max = max(1, min(n_max, atoms.shape[1]))
    atoms = atoms[:, :n_max, :]
    pair = pair[:, :n_max, :n_max]
    mg = mg2.mol_graph

    def _one(a_b, p_b, g_b):
        B, N, _ = a_b.shape
        a_long = a_b.long()
        atom_mask = a_long[:, :, 0] > 0
        flags = ((a_b[:, :, 5].unsqueeze(-1) >> mg.bit_shifts) & 1).to(g_b.dtype)
        spd = (p_b & 0x0F).long().clamp(0, 11)
        bond_code = (p_b >> 4).long().clamp(0, 11)
        b_oh = F.one_hot(bond_code, num_classes=12)[:, :, :, 1:].to(g_b.dtype).sum(dim=2)
        h = (
            mg.e_anum(a_long[:, :, 0].clamp(0, 11))
            + mg.e_deg(a_long[:, :, 1].clamp(0, 7))
            + mg.e_hs(a_long[:, :, 2].clamp(0, 5))
            + mg.e_chg(a_long[:, :, 3].clamp(0, 5))
            + mg.e_hyb(a_long[:, :, 4].clamp(0, 5))
            + mg.e_val(a_long[:, :, 6].clamp(0, 7))
            + mg.e_rb(a_long[:, :, 7].clamp(0, 5))
            + mg.flag_proj(flags)
            + mg.bhist_proj(b_oh)
        )
        h = mg.atom_norm(h) * atom_mask.unsqueeze(-1).to(h.dtype)
        for gblk in mg.gine_blocks:
            h = gblk(h, bond_code, atom_mask)
        cls_tok = mg.gdesc_in(g_b).unsqueeze(1)
        x = torch.cat([cls_tok, h], dim=1)
        full_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=a_b.device), atom_mask], dim=1)
        key_pad = ~full_mask
        pb = (mg.spd_bias(spd) + mg.bond_bias(bond_code)).permute(0, 3, 1, 2)
        bias = torch.zeros(B, mg.heads, N + 1, N + 1, device=x.device, dtype=x.dtype)
        bias[:, :, 1:, 1:] = pb.to(x.dtype)
        bias[:, :, 0, 1:] = mg.cls_bias.squeeze(-1).to(x.dtype)
        bias[:, :, 1:, 0] = mg.cls_bias.squeeze(-2).to(x.dtype)
        bias = bias.masked_fill(key_pad[:, None, None, :], -1e4)
        for tblk in mg.tf_blocks:
            x = tblk(x, bias)
        return mg.out_norm(x), key_pad

    if U <= chunk_size:
        xa, ap = _one(atoms, pair, gdesc)
        return xa, ap, n_max
    xs, ps = [], []
    for i in range(0, U, chunk_size):
        xa, ap = _one(atoms[i : i + chunk_size], pair[i : i + chunk_size], gdesc[i : i + chunk_size])
        xs.append(xa)
        ps.append(ap)
    return torch.cat(xs, dim=0), torch.cat(ps, dim=0), n_max


class FragDiffBridgeInfer(nn.Module):
    """Self-contained inference class for Model Family 8: FragDiff-Bridge v1
    (Pairwise-Δm/z Peak <-> Differential-Substructure+Topology Bidirectional Cross-Attention
    + K=25 Permutation-Equivariant Set-Attention, ZERO backbone duplication, ZERO fd2 cosine shortcut!)."""

    def __init__(
        self,
        d_s_in: int = 448,
        nbits: int = 10226,
        gdesc_dim: int = 20,
        d: int = 256,
        heads: int = 8,
        q_abs: int = 6,
        q_diff: int = 4,
        set_layers: int = 2,
        drop: float = 0.14,
    ):
        super().__init__()
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.q_abs = q_abs
        self.q_diff = q_diff
        self.q_tot = q_abs + q_diff

        self.s_in = nn.Sequential(
            nn.Linear(d_s_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.dmz_bias = _APBPairwiseDeltaBias(heads, emb_dim=32)
        self.s_cls_bias = nn.Parameter(torch.zeros(1, heads, 1, 1))
        self.s_refine = _APBSwiGLUBlock(d, heads=heads, drop=drop)
        self.s_out_norm = nn.LayerNorm(d)

        self.mol_abs_fp = nn.Linear(nbits, 256)
        self.mol_diff_fp = nn.Linear(nbits, 192, bias=False)

        self.abs_fuse = nn.Sequential(
            nn.Linear(256 + gdesc_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(384, q_abs * d),
        )
        self.diff_fuse = nn.Sequential(
            nn.Linear(192 + gdesc_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(256, q_diff * d),
        )
        self.slot_emb_abs = nn.Parameter(torch.randn(1, 1, q_abs, d) * 0.02)
        self.slot_emb_diff = nn.Parameter(torch.randn(1, 1, q_diff, d) * 0.02)
        self.c_norm = nn.LayerNorm(d)

        self.s_qkv = nn.Linear(d, 3 * d)
        self.c_qkv = nn.Linear(d, 3 * d)
        self.p2c_out = nn.Linear(d, d)
        self.c2p_out = nn.Linear(d, d)

        self.p2c_mlp = nn.Sequential(
            nn.Linear(4 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
        )
        self.p2c_gate = nn.Linear(d, 1)

        self.c2p_mlp = nn.Sequential(
            nn.Linear(4 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
        )
        self.c2p_gate = nn.Linear(d, 1)

        self.ind_fuse = nn.Sequential(
            nn.Linear(7 * d + 5, 2 * d),
            nn.LayerNorm(2 * d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
        )
        self.ind_head = nn.Linear(d, 1)

        self.set_in = nn.Sequential(
            nn.Linear(2 * d + 2 * gdesc_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.set_blocks = nn.ModuleList([_APBCandSetBlock(d, heads=heads, drop=drop) for _ in range(set_layers)])
        self.set_norm = nn.LayerNorm(d)
        self.set_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

    def refine_spectra(self, x_fd: torch.Tensor, s_pad: torch.Tensor, mz: torch.Tensor) -> torch.Tensor:
        B, Lp1, _ = x_fd.shape
        h = self.s_in(x_fd)
        pb = self.dmz_bias(mz)
        bias = torch.zeros(B, self.heads, Lp1, Lp1, device=h.device, dtype=h.dtype)
        bias[:, :, 1:, 1:] = pb.to(h.dtype)
        bias[:, :, 0, 1:] = self.s_cls_bias.squeeze(-1).to(h.dtype)
        bias[:, :, 1:, 0] = self.s_cls_bias.squeeze(-2).to(h.dtype)
        bias = bias.masked_fill(s_pad[:, None, None, :], -1e4)
        return self.s_out_norm(self.s_refine(h, bias))

    def preproject_unique_fp(self, u_fp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.mol_abs_fp(u_fp), self.mol_diff_fp(u_fp)

    def score_candidates(
        self,
        s_tok: torch.Tensor,
        s_pad: torch.Tensor,
        s_it: torch.Tensor,
        u_abs_fp: torch.Tensor,
        u_diff_fp: torch.Tensor,
        u_gdesc: torch.Tensor,
        cand_idx: torch.Tensor,
        cand_pad: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K = cand_idx.shape
        Ls = s_tok.shape[1]
        Q = self.q_tot
        BK = B * K
        H, Dh = self.heads, self.dh

        flat_idx = cand_idx.reshape(-1)
        abs_fp = u_abs_fp[flat_idx].view(B, K, -1)
        diff_fp = u_diff_fp[flat_idx].view(B, K, -1)
        gdesc = u_gdesc[flat_idx].view(B, K, -1)

        if cand_pad is not None:
            cm = (~cand_pad).unsqueeze(-1).to(abs_fp.dtype)
            denom = cm.sum(dim=1, keepdim=True).clamp(min=1.0)
            diff_mean = (diff_fp * cm).sum(dim=1, keepdim=True) / denom
            gd_mean = (gdesc * cm).sum(dim=1, keepdim=True) / denom
        else:
            diff_mean = diff_fp.mean(dim=1, keepdim=True)
            gd_mean = gdesc.mean(dim=1, keepdim=True)

        delta_fp = diff_fp - diff_mean
        delta_gd = gdesc - gd_mean

        abs_tok = self.abs_fuse(torch.cat([abs_fp, gdesc], dim=-1)).view(B, K, self.q_abs, self.d) + self.slot_emb_abs
        diff_tok = self.diff_fuse(torch.cat([delta_fp, delta_gd], dim=-1)).view(B, K, self.q_diff, self.d) + self.slot_emb_diff
        c_tok = self.c_norm(torch.cat([abs_tok, diff_tok], dim=2)).reshape(BK, Q, self.d)

        qs, ks, vs = self.s_qkv(s_tok).view(B, Ls, 3, H, Dh).permute(2, 0, 3, 1, 4)
        qc, kc, vc = self.c_qkv(c_tok).view(BK, Q, 3, H, Dh).permute(2, 0, 3, 1, 4)

        qs_bk = qs.unsqueeze(1).expand(B, K, H, Ls, Dh).reshape(BK, H, Ls, Dh)
        ks_bk = ks.unsqueeze(1).expand(B, K, H, Ls, Dh).reshape(BK, H, Ls, Dh)
        vs_bk = vs.unsqueeze(1).expand(B, K, H, Ls, Dh).reshape(BK, H, Ls, Dh)
        s_tok_bk = s_tok.unsqueeze(1).expand(B, K, Ls, self.d).reshape(BK, Ls, self.d)
        s_pad_bk = s_pad.unsqueeze(1).expand(B, K, Ls).reshape(BK, Ls)
        s_it_bk = s_it.unsqueeze(1).expand(B, K, Ls).reshape(BK, Ls)

        s_bias = torch.zeros(BK, 1, 1, Ls, device=s_tok.device, dtype=s_tok.dtype).masked_fill(s_pad_bk[:, None, None, :], -1e4)

        c_p = F.scaled_dot_product_attention(qs_bk, kc, vc)
        c_p = self.p2c_out(c_p.transpose(1, 2).reshape(BK, Ls, self.d))
        p_int = self.p2c_mlp(torch.cat([s_tok_bk, c_p, s_tok_bk * c_p, (s_tok_bk - c_p).abs()], dim=-1))
        e_p = self.p2c_gate(p_int).squeeze(-1)

        p_valid = (~s_pad_bk).to(s_tok.dtype)
        it_w = s_it_bk * p_valid
        it_w = it_w / it_w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        p2c_it = (p_int * it_w.unsqueeze(-1)).sum(dim=1)
        p_att_w = torch.softmax(e_p.masked_fill(s_pad_bk, -1e4), dim=1)
        p2c_att = (p_int * p_att_w.unsqueeze(-1)).sum(dim=1)
        ep_it_mean = (e_p * it_w).sum(dim=1, keepdim=True)
        ep_max = e_p.masked_fill(s_pad_bk, -1e4).max(dim=1, keepdim=True).values.clamp(min=-20.0, max=20.0)

        c_q = F.scaled_dot_product_attention(qc, ks_bk, vs_bk, attn_mask=s_bias)
        c_q = self.c2p_out(c_q.transpose(1, 2).reshape(BK, Q, self.d))
        q_int = self.c2p_mlp(torch.cat([c_tok, c_q, c_tok * c_q, (c_tok - c_q).abs()], dim=-1))
        e_q = self.c2p_gate(q_int).squeeze(-1)

        c2p_abs_mean = q_int[:, : self.q_abs].mean(dim=1)
        c2p_diff_mean = q_int[:, self.q_abs :].mean(dim=1)
        q_att_w = torch.softmax(e_q, dim=1)
        c2p_att = (q_int * q_att_w.unsqueeze(-1)).sum(dim=1)
        eq_abs_mean = e_q[:, : self.q_abs].mean(dim=1, keepdim=True)
        eq_diff_mean = e_q[:, self.q_abs :].mean(dim=1, keepdim=True)
        eq_max = e_q.max(dim=1, keepdim=True).values.clamp(min=-20.0, max=20.0)

        s_cls = s_tok_bk[:, 0]
        c_abs_pool = c_tok[:, : self.q_abs].mean(dim=1)

        ind_feat = torch.cat(
            [
                p2c_it, p2c_att, c2p_abs_mean, c2p_diff_mean, c2p_att,
                s_cls * c_abs_pool, (s_cls - c_abs_pool).abs(),
                ep_it_mean, ep_max, eq_abs_mean, eq_diff_mean, eq_max,
            ],
            dim=-1,
        )
        h_ind = self.ind_fuse(ind_feat).view(B, K, self.d)
        sc_ind = self.ind_head(h_ind).squeeze(-1)

        if cand_pad is not None:
            cm_h = (~cand_pad).unsqueeze(-1).to(h_ind.dtype)
            h_mean = (h_ind * cm_h).sum(dim=1, keepdim=True) / cm_h.sum(dim=1, keepdim=True).clamp(min=1.0)
        else:
            h_mean = h_ind.mean(dim=1, keepdim=True)

        z = self.set_in(torch.cat([h_ind, h_ind - h_mean, gdesc, delta_gd], dim=-1))
        for blk in self.set_blocks:
            z = blk(z, cand_pad=cand_pad)
        sc_set = self.set_head(self.set_norm(z)).squeeze(-1)
        return sc_set, sc_ind


@torch.no_grad()
def _extract_fd2_spec_tokens_infer(fd2, mz, it, pad, prec, ad, ce, ce_known, merged, mode):
    """Run FragDiffEMFormerInfer spectrum tower once -> (fp_logits, spec_emb, x_fd (B, L+1, 448), full_pad (B, L+1))."""
    B, N = mz.shape
    nl = (prec[:, None] - mz).clamp(min=0.0)
    it_sq = it * it
    log_it = torch.log1p(100.0 * it_sq) / math.log(101.0)
    rel_mz = (mz / prec[:, None].clamp(min=1.0)).clamp(0.0, 1.5)
    mz_def = mz - torch.floor(mz)
    nl_def = nl - torch.floor(nl)
    kmd = (mz * (14.0 / 14.01565)) - torch.floor(mz * (14.0 / 14.01565))
    n_real = (~pad).float().sum(dim=1, keepdim=True).clamp(min=1.0)
    pos_frac = torch.arange(N, device=mz.device, dtype=mz.dtype)[None, :] / n_real

    prev_mz = F.pad(mz[:, :-1], (1, 0), value=0.0)
    next_mz = F.pad(mz[:, 1:], (0, 1), value=0.0)
    prev_diff = (mz - prev_mz).clamp(min=0.0)
    next_diff = (next_mz - mz).clamp(min=0.0)
    prev_diff[:, 0] = 0.0
    next_diff = torch.where(pad, torch.zeros_like(next_diff), next_diff)
    next_pad = F.pad(pad[:, 1:], (0, 1), value=True)
    next_diff = torch.where(next_pad, torch.zeros_like(next_diff), next_diff)

    it_norm = it / it.max(dim=1, keepdim=True).values.clamp(min=1e-4)
    is_base = (it_norm >= 0.99).to(mz.dtype)

    phys = torch.stack(
        [
            it, it_sq, log_it, rel_mz, mz_def, nl_def, kmd,
            pos_frac.clamp(0.0, 1.0),
            torch.log1p(prev_diff) / 6.0,
            torch.log1p(next_diff) / 6.0,
            it_norm, is_base,
        ],
        dim=-1,
    )
    p = fd2.peak_in(
        torch.cat(
            [fd2.mz_emb(mz), fd2.nl_emb(nl), fd2.diff_emb(prev_diff.clamp(max=600.0)), fd2.phys_emb(phys)],
            dim=-1,
        )
    )
    g = (
        fd2.glob_in(
            torch.cat(
                [
                    fd2.prec_emb(prec),
                    fd2.ce_emb(ce / 10.0 + 1.0),
                    ce_known.unsqueeze(-1),
                    merged.unsqueeze(-1),
                    mode.unsqueeze(-1),
                    torch.log1p(prec).unsqueeze(-1) / 10.0,
                    torch.log1p(n_real) / 5.0,
                ],
                dim=-1,
            )
        )
        + fd2.ad_emb(ad)
    )

    x = torch.cat([g.unsqueeze(1), p], dim=1)
    attn_bias = fd2.pair_bias(mz, pad)
    for blk in fd2.blocks:
        x = blk(x, attn_bias)
    x = fd2.norm(x)

    cls = x[:, 0]
    w = ((~pad).float() * (it + 0.05)).unsqueeze(-1)
    wmean = (x[:, 1:] * w).sum(dim=1) / w.sum(dim=1).clamp(min=1e-4)

    full_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
    q = fd2.pool_q.expand(B, -1, -1)
    qp, _ = fd2.pool_attn(q, x, x, key_padding_mask=full_pad, need_weights=False)
    qp = fd2.pool_norm(qp).reshape(B, -1)

    fused = torch.cat([cls, wmean, qp], dim=-1)
    return fd2.fp_head(fused), F.normalize(fd2.spec_proj(fused), dim=-1), x, full_pad


def _load_mod_from_root(root: Path, filename: str, mod_name: str):
    p = root / filename
    if not p.is_file():
        hits = list(root.rglob(filename))
        if not hits:
            raise FileNotFoundError(f"Could not find {filename} under {root}")
        p = hits[0]
    spec = importlib.util.spec_from_file_location(mod_name, str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _zscore_dict_for_cands(cands: List[str], score_dict: Optional[dict]) -> Optional[np.ndarray]:
    if not score_dict:
        return None
    vals = np.full(len(cands), np.nan, dtype=np.float64)
    for i, s in enumerate(cands):
        v = score_dict.get(s)
        if v is not None:
            try:
                fv = float(v)
                if math.isfinite(fv):
                    vals[i] = fv
            except (TypeError, ValueError):
                pass
    ok = np.isfinite(vals)
    if int(ok.sum()) < 2:
        return None
    sd = float(np.std(vals[ok]))
    if sd < 1e-9:
        return None
    return np.where(ok, (vals - float(np.mean(vals[ok]))) / sd, 0.0)


def run_neon17_e160_12arch_fdb_fusion(
    work_dir: Path,
    sub_path: Path,
    jn4_cache: Optional[dict] = None,
    test_parquet: Optional[Path] = None,
    assets_root: Path = Path("/kaggle/input"),
    alpha_jn: float = 0.45,
    w_log: float = 0.31,
    rrf_alpha: float = 0.25,
    lib_shield_tau: float = 0.80,
    device: Optional[str] = None,
    lib_shield_override: Optional[Dict[str, float]] = None,
    models_dir_override: Optional[Path] = None,
    fp_bits_override: Optional[Path] = None,
    v2_pool_override: Optional[Path] = None,
    casmi_code_override: Optional[Path] = None,
) -> dict:
    """Guarded 12-Architecture Hybrid Z-RRF Ranks 2-25 Fusion w/ NEW FragDiff-Bridge v1 + CrossAttn-v3 + AtomPeak-Bridge (strict KEEP1=True)."""
    t0 = time.time()
    work_dir = Path(work_dir)
    sub_path = Path(sub_path)
    assets_root = Path(assets_root)
    audit: dict = dict(
        status="init",
        alpha_jn=alpha_jn,
        w_log=w_log,
        rrf_alpha=rrf_alpha,
        lib_shield_tau=lib_shield_tau,
        keep1=True,
    )

    if not sub_path.is_file():
        audit["status"] = "missing submission.csv"
        return audit

    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    audit["device"] = device

    search_base = Path(models_dir_override) if models_dir_override is not None else assets_root
    n5 = _load_mod_from_root(search_base, "neon_5neural_fusion.py", "neon_5neural_fusion")
    n4 = _load_mod_from_root(search_base, "neon4_isoset_fusion.py", "neon4_isoset_fusion")
    n7 = _load_mod_from_root(search_base, "neon5_molgraph_fusion.py", "neon5_molgraph_fusion")
    n8 = _load_mod_from_root(search_base, "neon6_fragdiff_fusion.py", "neon6_fragdiff_fusion")

    if models_dir_override is not None:
        models_dir = Path(models_dir_override)
    else:
        em_hit = n5._find_one(assets_root, "em_fpformer_v1.pt")
        if em_hit is None:
            audit["status"] = "missing models"
            return audit
        models_dir = em_hit.parent

    if test_parquet is None or not Path(test_parquet).is_file():
        test_parquet = n5._find_one(assets_root, "test.parquet")
    if test_parquet is None or not Path(test_parquet).is_file():
        audit["status"] = "missing test.parquet"
        return audit

    if casmi_code_override is not None:
        casmi_code_dir = str(Path(casmi_code_override))
    else:
        fpnet6_file = n5._find_one(assets_root, "fpnet6.py")
        if fpnet6_file is None:
            audit["status"] = "missing casmi/fpnet6.py"
            return audit
        casmi_code_dir = str(fpnet6_file.parent.parent)
    for _mk in [k for k in list(sys.modules.keys()) if k == "casmi" or k.startswith("casmi.")]:
        sys.modules.pop(_mk, None)
    if casmi_code_dir in sys.path:
        sys.path.remove(casmi_code_dir)
    sys.path.insert(0, casmi_code_dir)
    from casmi import chem as chem_mod, fpnet6 as fpnet6_mod  # type: ignore
    from rdkit import RDLogger  # type: ignore

    RDLogger.DisableLog("rdApp.*")

    fp_bits_p = Path(fp_bits_override) if fp_bits_override is not None else (
        n5._find_one(assets_root, "fp_bits.npy", must_contain="v2") or n5._find_one(assets_root, "fp_bits.npy")
    )
    if fp_bits_p is None or not fp_bits_p.is_file():
        audit["status"] = "missing fp_bits.npy"
        return audit
    v2_dir = Path(v2_pool_override) if v2_pool_override is not None else fp_bits_p.parent
    pool_meta_path = v2_dir / "pool_meta.parquet"
    pool_fp_path = v2_dir / "pool_fp.npy"
    fp_bits = np.load(fp_bits_p)
    nbits = len(fp_bits)

    sub_orig = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub_orig.columns else "predicted_smiles"
    sub_df = sub_orig.copy()
    test_df = pd.read_parquet(test_parquet)
    test_mids = set(test_df["molecule_id"].astype(str).unique())

    lib_max_map = dict(lib_shield_override) if lib_shield_override is not None else n5._load_lib_shield(work_dir)
    audit["lib_shield_entries"] = len(lib_max_map)

    all_cands_by_mid: Dict[str, List[str]] = {}
    seps_by_mid: Dict[str, str] = {}
    active_mids: List[str] = []
    n_shielded = 0
    for row in sub_df.itertuples(index=False):
        mid = str(row.molecule_id)
        raw = str(getattr(row, col))
        sep = ";" if ";" in raw else " "
        cands = [s.strip() for s in raw.split(sep) if s.strip()]
        all_cands_by_mid[mid] = cands
        seps_by_mid[mid] = sep
        if len(cands) < 3 or mid not in test_mids:
            continue
        if lib_max_map.get(mid, 0.0) >= lib_shield_tau:
            n_shielded += 1
            continue
        active_mids.append(mid)

    audit["n_sub_mols"] = len(sub_df)
    audit["n_lib_shielded"] = n_shielded
    audit["n_active"] = len(active_mids)
    if not active_mids:
        audit["status"] = "no active molecules (all shielded or <3 cands): submission unchanged"
        audit["seconds"] = round(time.time() - t0, 2)
        (work_dir / "neon15_e160_11arch_atompeak_audit.json").write_text(json.dumps(audit, indent=2, default=str))
        return audit

    # 1. Shared candidate FP + 2D Graph + 20d Topology Descriptors (computed ONCE for all 7 self-trained models!)
    t_fp = time.time()
    uniq_smis = sorted({s for m in active_mids for s in all_cands_by_mid[m][:25]})
    smi_to_u = {s: i for i, s in enumerate(uniq_smis)}
    fp_map, fp_stats = n5._extract_shortlist_fps(uniq_smis, fp_bits, pool_meta_path, pool_fp_path, chem_mod)
    fm_map, el_map = n4._extract_formulas_and_elems(uniq_smis, chem_mod)
    t_g = time.time()
    u_atoms, u_pair, u_gdesc, u_gvalid = n7._featurize_2d_graphs(uniq_smis)
    audit["fp_stats"] = fp_stats
    audit["fp_seconds"] = round(t_g - t_fp, 2)
    audit["graph_feat_seconds"] = round(time.time() - t_g, 2)
    audit["graph_valid"] = int(u_gvalid.sum())
    audit["graph_fail"] = int((~u_gvalid).sum())

    u_fp = np.zeros((len(uniq_smis), nbits), dtype=np.float32)
    for u_idx, s in enumerate(uniq_smis):
        v = fp_map.get(s)
        if v is not None:
            u_fp[u_idx] = v

    fp_by_mol: Dict[str, tuple] = {}
    el_by_mol: Dict[str, np.ndarray] = {}
    uidx_by_mol: Dict[str, np.ndarray] = {}
    for mid in active_mids:
        top25 = all_cands_by_mid[mid][:25]
        K = len(top25)
        mat = np.zeros((K, nbits), dtype=np.float32)
        valid = np.zeros(K, dtype=bool)
        el_cnt = np.zeros((K, len(n4.ELEMS)), dtype=np.float32)
        uidx = np.zeros(K, dtype=np.int32)
        for j, s in enumerate(top25):
            v = fp_map.get(s)
            if v is not None:
                mat[j] = v
                valid[j] = True
            el_cnt[j] = el_map[s]
            uidx[j] = smi_to_u[s]
        fp_by_mol[mid] = (mat, valid)
        el_by_mol[mid] = n4._elem_counts_to_feats(el_cnt, mat.sum(axis=1))
        uidx_by_mol[mid] = uidx

    # 2. Build spectra items once for all 7 self-trained models
    active_spec_df = test_df[test_df["molecule_id"].astype(str).isin(set(active_mids))]
    s_items, s_spans, m_items, m_spans = n5.build_items_for_molecules(active_mids, active_spec_df, chem_mod, fpnet6_mod)
    audit["n_single_specs"] = len(s_items)
    audit["n_merged_specs"] = len(m_items)
    n_adduct = len(chem_mod.ADDUCT_LIST)

    @torch.inference_mode()
    def _score_em_clean(ckpt_path: Path, bs: int = 128) -> Dict[str, np.ndarray]:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
        model = n5.EMFPFormer(**cfg).to(device)
        model.load_state_dict(ck["state_dict"]); model.eval()
        def _run_spec(items):
            if not items:
                return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32)
            zs, embs = [], []
            for i in range(0, len(items), bs):
                z, emb, _ = model.encode_spectra(*n5._collate_items(items[i : i + bs], device))
                zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
            return np.concatenate(zs, 0), np.concatenate(embs, 0)
        sz, se = _run_spec(s_items); mz, me = _run_spec(m_items)
        out = {}
        for i, mid in enumerate(active_mids):
            cfp, valid = fp_by_mol[mid]
            a, b = s_spans[i]; ma, mb = m_spans[i]
            pz, pe = [], []
            if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
            if mb > ma: pz.append(mz[ma:mb].mean(0)); pe.append(me[ma:mb].mean(0))
            if not pz or len(cfp) == 0:
                out[mid] = np.zeros(len(cfp), np.float64); continue
            mol_z = np.mean(pz, axis=0)
            em_v = np.mean(pe, axis=0)
            mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
            fz = cfp @ mol_z
            memb = model.encode_molecules(torch.as_tensor(cfp, device=device, dtype=torch.float32)).float().cpu().numpy()
            esim = memb @ mol_emb
            out[mid] = n5._zscore(0.45 * n5._zscore(fz, valid) + 0.55 * n5._zscore(esim, valid), valid)
        del model, ck; n5._clear_cache(device)
        return out

    @torch.inference_mode()
    def _score_cv_clean(ckpt_path: Path, bs: int = 128) -> Dict[str, np.ndarray]:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
        model = n5.SpecConvResNetFP(**cfg).to(device)
        model.load_state_dict(ck["state_dict"]); model.eval()
        def _run_spec(items):
            if not items:
                return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32)
            zs, embs = [], []
            for i in range(0, len(items), bs):
                chunk = items[i : i + bs]
                N = max(1, min(128, max((len(x["mz"]) for x in chunk), default=1)))
                mz = np.zeros((len(chunk), N), np.float32)
                it = np.zeros((len(chunk), N), np.float32)
                pad = np.ones((len(chunk), N), bool)
                for j, x in enumerate(chunk):
                    n = min(len(x["mz"]), N); mz[j, :n] = x["mz"][:n]; it[j, :n] = x["it"][:n]; pad[j, :n] = False
                prec = np.array([x["prec"] for x in chunk], np.float32)
                grid = n5.spectra_to_binned_grid(mz, it, pad, prec)
                z, emb, _ = model.encode_spectra(
                    torch.as_tensor(grid, device=device), torch.as_tensor(prec, device=device),
                    torch.as_tensor([x["adduct_ix"] for x in chunk], device=device, dtype=torch.long),
                    torch.as_tensor([x["ce"] for x in chunk], device=device, dtype=torch.float32),
                    torch.as_tensor([x["ce_known"] for x in chunk], device=device, dtype=torch.float32),
                    torch.as_tensor([min(x["n_merged"] / 4.0, 1.0) for x in chunk], device=device, dtype=torch.float32),
                    torch.as_tensor([x["mode"] for x in chunk], device=device, dtype=torch.float32),
                )
                zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
            return np.concatenate(zs, 0), np.concatenate(embs, 0)
        sz, se = _run_spec(s_items); mz, me = _run_spec(m_items)
        out = {}
        for i, mid in enumerate(active_mids):
            cfp, valid = fp_by_mol[mid]
            a, b = s_spans[i]; ma, mb = m_spans[i]
            pz, pe = [], []
            if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
            if mb > ma: pz.append(mz[ma:mb].mean(0)); pe.append(me[ma:mb].mean(0))
            if not pz or len(cfp) == 0:
                out[mid] = np.zeros(len(cfp), np.float64); continue
            mol_z = np.mean(pz, axis=0)
            em_v = np.mean(pe, axis=0)
            mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
            fz = cfp @ mol_z
            memb = model.encode_molecules(torch.as_tensor(cfp, device=device, dtype=torch.float32)).float().cpu().numpy()
            esim = memb @ mol_emb
            out[mid] = n5._zscore(0.40 * n5._zscore(fz, valid) + 0.60 * n5._zscore(esim, valid), valid)
        del model, ck; n5._clear_cache(device)
        return out

    @torch.inference_mode()
    def _score_isoset(ckpt_path: Path, bs: int = 64) -> Dict[str, np.ndarray]:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
        model = n4.IsoSetCrossAttn(**cfg).to(device)
        model.load_state_dict(ck["state_dict"]); model.eval()
        spec_toks, spec_pads = [], []
        for i in range(0, len(s_items), bs):
            st, sp, _ = model.encode_spectrum_tokens(*n5._collate_items(s_items[i : i + bs], device))
            spec_toks.append(st.cpu()); spec_pads.append(sp.cpu())
        per_spec = [(st[j], sp[j]) for st, sp in zip(spec_toks, spec_pads) for j in range(st.shape[0])]
        out = {}
        for i, mid in enumerate(active_mids):
            cfp, valid = fp_by_mol[mid]
            el_f = el_by_mol[mid]
            K = len(cfp)
            a, b = s_spans[i]
            if b <= a or K == 0:
                out[mid] = np.zeros(K, dtype=np.float64); continue
            sp_idx = list(range(a, min(b, a + 6)))
            S = len(sp_idx)
            max_L = max(per_spec[k][0].shape[0] for k in sp_idx)
            st_b = torch.zeros((S, max_L, model.d), device=device)
            sp_b = torch.ones((S, max_L), dtype=torch.bool, device=device)
            for j, k in enumerate(sp_idx):
                L = per_spec[k][0].shape[0]
                st_b[j, :L] = per_spec[k][0].to(device)
                sp_b[j, :L] = per_spec[k][1].to(device)
            fp_t = torch.as_tensor(cfp, device=device, dtype=torch.float32)
            el_t = torch.as_tensor(el_f, device=device, dtype=torch.float32).unsqueeze(0)
            cand_pad = torch.as_tensor(~valid, device=device, dtype=torch.bool).unsqueeze(0)
            h_abs, h_rel = model.project_unique_fps(fp_t)
            cq, eh = model.build_candidate_queries(h_abs.unsqueeze(0), h_rel.unsqueeze(0), el_t, cand_pad)
            sc_set, sc_ind = model.score_list(st_b, sp_b, cq.expand(S, -1, -1, -1), eh.expand(S, -1, -1), cand_pad.expand(S, -1))
            sc = (0.75 * sc_set + 0.25 * sc_ind).mean(dim=0).cpu().numpy()
            out[mid] = n5._zscore(sc, valid)
        del model, ck; n5._clear_cache(device)
        return out

    @torch.inference_mode()
    def _score_molgraph_and_atompeak(
        mg_ckpt: Path, apb_ckpt: Optional[Path], bs: int = 128, bs_g: int = 384
    ) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]], float, float]:
        """Score BOTH MolGraph-2D v2 AND AtomPeak-Bridge sharing the exact loaded MolGraph2DInfer backbone!"""
        t_mg = time.time()
        ck = torch.load(mg_ckpt, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
        model = n7.MolGraph2DInfer(**cfg).to(device)
        sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith(("fp_head.", "gdesc_head.", "log_fp_scale"))}
        model.load_state_dict(sd, strict=True); model.eval()

        def _run_spec_mg(items):
            if not items:
                return np.zeros((0, model.emb_dim), np.float32)
            embs = []
            for i in range(0, len(items), bs):
                ge = model.encode_spectra(*n5._collate_items(items[i : i + bs], device))
                embs.append(ge.float().cpu().numpy())
            return np.concatenate(embs, 0)

        se = _run_spec_mg(s_items); me = _run_spec_mg(m_items)
        U = len(uniq_smis)
        all_gemb = np.zeros((U, model.emb_dim), np.float32)
        for i in range(0, U, bs_g):
            all_gemb[i : i + bs_g] = model.encode_graphs(
                torch.as_tensor(u_atoms[i : i + bs_g], device=device),
                torch.as_tensor(u_pair[i : i + bs_g], device=device),
                torch.as_tensor(u_gdesc[i : i + bs_g], device=device),
                chunk_size=bs_g,
            ).float().cpu().numpy()

        out_mg: Dict[str, np.ndarray] = {}
        for i, mid in enumerate(active_mids):
            uidx = uidx_by_mol[mid]
            _, valid = fp_by_mol[mid]
            gvalid = valid & u_gvalid[uidx]
            a, b = s_spans[i]; ma, mb = m_spans[i]
            pe = []
            if b > a: pe.append(se[a:b].mean(0))
            if mb > ma: pe.append(me[ma:mb].mean(0))
            if not pe or len(uidx) == 0:
                out_mg[mid] = np.zeros(len(uidx), np.float64); continue
            em_v = np.mean(pe, axis=0)
            mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
            out_mg[mid] = n5._zscore(all_gemb[uidx] @ mol_emb, gvalid)
        dt_mg = round(time.time() - t_mg, 2)

        # Immediately score Model Family 7 AtomPeak-Bridge on the SAME loaded mg2 model!
        out_apb: Optional[Dict[str, np.ndarray]] = None
        dt_apb = 0.0
        if apb_ckpt is not None and Path(apb_ckpt).is_file():
            t_ap = time.time()
            try:
                ck_br = torch.load(apb_ckpt, map_location="cpu", weights_only=False)
                bridge = AtomPeakBridgeInfer(**ck_br["cfg"]).to(device)
                bridge.load_state_dict(ck_br["state_dict"], strict=True)
                bridge.eval()

                def _enc_br_specs(items):
                    res = []
                    for start in range(0, len(items), 64):
                        args = _apb_collate_items(items[start : start + 64], device, max_p=96)
                        mz_t, it_t, pad_t = args[0], args[1], args[2]
                        xs, sp = _extract_mg2_spec_tokens_infer(model, *args)
                        st = bridge.refine_spectra(xs, sp, mz_t)
                        sit = torch.cat([torch.ones(mz_t.shape[0], 1, device=device, dtype=mz_t.dtype) * 0.25, it_t.masked_fill(pad_t, 0.0)], dim=1)
                        for j in range(st.shape[0]):
                            res.append((st[j].cpu(), sp[j].cpu(), sit[j].cpu()))
                    return res

                per_s = _enc_br_specs(s_items)
                per_m = _enc_br_specs(m_items) if m_items else []

                def _eval_br(sp_list, at, ap, g_t, cpad_1):
                    S = len(sp_list)
                    max_l = max(t[0].shape[0] for t in sp_list)
                    st_b = torch.zeros((S, max_l, bridge.d), device=device)
                    sp_b = torch.ones((S, max_l), dtype=torch.bool, device=device)
                    sit_b = torch.zeros((S, max_l), device=device)
                    for j, (st_i, sp_i, sit_i) in enumerate(sp_list):
                        L = st_i.shape[0]
                        st_b[j, :L] = st_i.to(device)
                        sp_b[j, :L] = sp_i.to(device)
                        sit_b[j, :L] = sit_i.to(device)
                    K = at.shape[0]
                    c_idx = torch.arange(K, device=device, dtype=torch.long).unsqueeze(0).expand(S, -1)
                    sc_set, sc_ind = bridge.score_candidates(
                        st_b, sp_b, sit_b, at, ap, g_t, c_idx, cand_pad=cpad_1.expand(S, -1)
                    )
                    return (0.75 * sc_set + 0.25 * sc_ind).mean(dim=0).float().cpu().numpy()

                out_apb = {}
                for i, mid in enumerate(active_mids):
                    uidx = uidx_by_mol[mid]
                    _, valid = fp_by_mol[mid]
                    gvalid = valid & u_gvalid[uidx]
                    K = len(uidx)
                    a, b = s_spans[i]; ma, mb = m_spans[i]
                    if (b <= a and mb <= ma) or K == 0:
                        out_apb[mid] = np.zeros(K, dtype=np.float64); continue
                    a_t = torch.as_tensor(u_atoms[uidx], device=device)
                    p_t = torch.as_tensor(u_pair[uidx], device=device)
                    g_t = torch.as_tensor(u_gdesc[uidx], device=device)
                    xa, ap, n_max = _extract_mg2_atom_tokens_infer(model, a_t, p_t, g_t, chunk_size=64)
                    at = bridge.refine_atoms_chunked(xa, ap, a_t[:, :n_max, :], p_t[:, :n_max, :n_max], chunk_size=64)
                    cpad_1 = torch.as_tensor(~gvalid, device=device, dtype=torch.bool).unsqueeze(0)

                    if b > a:
                        s_comb = _eval_br([per_s[k] for k in range(a, min(b, a + 6))], at, ap, g_t, cpad_1)
                    else:
                        s_comb = np.zeros(K, dtype=np.float32)
                    if mb > ma:
                        m_comb = _eval_br([per_m[k] for k in range(ma, mb)], at, ap, g_t, cpad_1)
                        sm_comb = 0.5 * (s_comb + m_comb) if b > a else m_comb
                    else:
                        sm_comb = s_comb
                    out_apb[mid] = n5._zscore(sm_comb, gvalid)

                del bridge, ck_br
                dt_apb = round(time.time() - t_ap, 2)
            except Exception as e:
                print(f"[neon15_11arch] WARN: atompeak_bridge failed ({type(e).__name__}: {e}), continuing with 10-arch", flush=True)
                out_apb = None

        del model, ck; n5._clear_cache(device)
        return out_mg, out_apb, dt_mg, dt_apb

    @torch.inference_mode()
    def _score_fragdiff_and_bridge(
        ckpt_path: Path, fdb_ckpt_path: Optional[Path], bs: int = 128, bs_m: int = 512
    ) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]], float, float]:
        """Run FragDiff-EMFormer v2 and (optionally) FragDiff-Bridge v1 on the SAME loaded backbone (ZERO duplication!)."""
        t_fd = time.time()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"]); cfg["n_adduct"] = n_adduct
        model = n8.FragDiffEMFormerInfer(**cfg).to(device)
        sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith(("gdesc_head.", "log_fp_scale", "log_tan_scale", "log_emb_scale"))}
        model.load_state_dict(sd, strict=True); model.eval()

        def _run_spec(items, keep_tokens: bool = False):
            if not items:
                return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32), []
            zs, embs, toks = [], [], []
            for i in range(0, len(items), bs):
                args = n8._collate_items_fd(items[i : i + bs], device)
                if keep_tokens:
                    z, emb, xf, sp = _extract_fd2_spec_tokens_infer(model, *args)
                    mz_b, it_b, pad_b = args[0], args[1], args[2]
                    sit_b = torch.cat([torch.ones(mz_b.shape[0], 1, device=device, dtype=mz_b.dtype) * 0.25, it_b.masked_fill(pad_b, 0.0)], dim=1)
                    xf_c, sp_c, mz_c, sit_c = xf.cpu(), sp.cpu(), mz_b.cpu(), sit_b.cpu()
                    for j in range(xf_c.shape[0]):
                        toks.append((xf_c[j], sp_c[j], mz_c[j], sit_c[j]))
                else:
                    z, emb = model.encode_spectra(*args)
                zs.append(z.float().cpu().numpy()); embs.append(emb.float().cpu().numpy())
            return np.concatenate(zs, 0), np.concatenate(embs, 0), toks

        want_fdb = fdb_ckpt_path is not None and Path(fdb_ckpt_path).is_file()
        sz, se, s_toks = _run_spec(s_items, keep_tokens=want_fdb)
        mz_f, me_f, _ = _run_spec(m_items, keep_tokens=False)

        U = len(uniq_smis)
        all_memb = np.zeros((U, model.emb_dim), np.float32)
        for i in range(0, U, bs_m):
            all_memb[i : i + bs_m] = model.encode_molecules(
                torch.as_tensor(u_fp[i : i + bs_m], device=device, dtype=torch.float32),
                torch.as_tensor(u_gdesc[i : i + bs_m], device=device, dtype=torch.float32),
            ).float().cpu().numpy()

        out_fd: Dict[str, np.ndarray] = {}
        for i, mid in enumerate(active_mids):
            uidx = uidx_by_mol[mid]
            cfp, valid = fp_by_mol[mid]
            a, b = s_spans[i]; ma, mb = m_spans[i]
            pz, pe = [], []
            if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
            if mb > ma: pz.append(mz_f[ma:mb].mean(0)); pe.append(me_f[ma:mb].mean(0))
            if not pz or len(cfp) == 0:
                out_fd[mid] = np.zeros(len(cfp), np.float64); continue
            mol_z = np.mean(pz, axis=0)
            em_v = np.mean(pe, axis=0)
            mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
            fz = cfp @ mol_z
            p_prob = 1.0 / (1.0 + np.exp(-np.clip(mol_z, -20.0, 20.0)))
            inter = cfp @ p_prob
            tan = inter / (cfp.sum(axis=1) + float(p_prob.sum()) - inter + 1e-4)
            esim = all_memb[uidx] @ mol_emb
            out_fd[mid] = n5._zscore(
                0.30 * n5._zscore(fz, valid) + 0.20 * n5._zscore(tan, valid) + 0.50 * n5._zscore(esim, valid),
                valid,
            )
        dt_fd = round(time.time() - t_fd, 2)

        out_fdb: Optional[Dict[str, np.ndarray]] = None
        dt_fdb = 0.0
        if want_fdb:
            t_br = time.time()
            try:
                ck_br = torch.load(fdb_ckpt_path, map_location="cpu", weights_only=False)
                bridge = FragDiffBridgeInfer(**ck_br["cfg"]).to(device)
                bridge.load_state_dict(ck_br["state_dict"], strict=True)
                bridge.eval()

                # Refine individual spectrum tokens in chunks
                ref_spec = []
                for start in range(0, len(s_toks), 64):
                    chunk = s_toks[start : start + 64]
                    max_l = max(t[0].shape[0] for t in chunk)
                    B_c = len(chunk)
                    xf_b = torch.zeros((B_c, max_l, ck["cfg"]["d"]), device=device)
                    sp_b = torch.ones((B_c, max_l), dtype=torch.bool, device=device)
                    mz_b = torch.zeros((B_c, max_l - 1), device=device)
                    for j, (xf_i, sp_i, mz_i, _) in enumerate(chunk):
                        L = xf_i.shape[0]
                        xf_b[j, :L] = xf_i.to(device)
                        sp_b[j, :L] = sp_i.to(device)
                        mz_b[j, : L - 1] = mz_i.to(device)
                    st_b = bridge.refine_spectra(xf_b, sp_b, mz_b).cpu()
                    for j, (_, sp_i, _, sit_i) in enumerate(chunk):
                        L = sp_i.shape[0]
                        ref_spec.append((st_b[j, :L], sp_i, sit_i))

                # Linearity trick: preproject ALL unique FPs once!
                all_abs = np.zeros((U, 256), dtype=np.float32)
                all_diff = np.zeros((U, 192), dtype=np.float32)
                for i in range(0, U, bs_m):
                    ua, ud = bridge.preproject_unique_fp(torch.as_tensor(u_fp[i : i + bs_m], device=device, dtype=torch.float32))
                    all_abs[i : i + bs_m] = ua.float().cpu().numpy()
                    all_diff[i : i + bs_m] = ud.float().cpu().numpy()

                out_fdb = {}
                for i, mid in enumerate(active_mids):
                    uidx = uidx_by_mol[mid]
                    cfp, valid = fp_by_mol[mid]
                    K = len(cfp)
                    a, b = s_spans[i]
                    if b <= a or K == 0:
                        out_fdb[mid] = np.zeros(K, dtype=np.float64)
                        continue
                    sp_list = [ref_spec[k] for k in range(a, min(b, a + 6))]
                    S = len(sp_list)
                    max_l = max(t[0].shape[0] for t in sp_list)
                    st_b = torch.zeros((S, max_l, bridge.d), device=device)
                    sp_b = torch.ones((S, max_l), dtype=torch.bool, device=device)
                    sit_b = torch.zeros((S, max_l), device=device)
                    for j, (st_i, sp_i, sit_i) in enumerate(sp_list):
                        L = st_i.shape[0]
                        st_b[j, :L] = st_i.to(device)
                        sp_b[j, :L] = sp_i.to(device)
                        sit_b[j, :L] = sit_i.to(device)
                    ua_t = torch.as_tensor(all_abs[uidx], device=device, dtype=torch.float32)
                    ud_t = torch.as_tensor(all_diff[uidx], device=device, dtype=torch.float32)
                    gd_t = torch.as_tensor(u_gdesc[uidx], device=device, dtype=torch.float32)
                    c_idx = torch.arange(K, device=device, dtype=torch.long).unsqueeze(0).expand(S, -1)
                    sc_set, sc_ind = bridge.score_candidates(st_b, sp_b, sit_b, ua_t, ud_t, gd_t, c_idx)
                    s_sc = (0.75 * sc_set + 0.25 * sc_ind).mean(dim=0).float().cpu().numpy()
                    out_fdb[mid] = n5._zscore(s_sc, valid)

                del bridge, ck_br
                dt_fdb = round(time.time() - t_br, 2)
            except Exception as e:
                print(f"[neon17_12arch] WARN: fragdiff_bridge failed ({type(e).__name__}: {e}), continuing with 11-arch", flush=True)
                out_fdb = None

        del model, ck; n5._clear_cache(device)
        return out_fd, out_fdb, dt_fd, dt_fdb

    @torch.inference_mode()
    def _score_cross_attn_sm(ckpt_path: Path, bs: int = 64) -> Dict[str, np.ndarray]:
        """Score CrossAttn-SpecMol v3 (50/50 individual + merged spectra, matching validation xa3_sm)."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
        cfg["n_adduct"] = n_adduct
        model = n5.CrossAttnSpecMol(**cfg).to(device)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()

        def _enc_all(items):
            res = []
            for start in range(0, len(items), bs):
                st, sp = model.encode_spectrum_tokens(*n5._collate_items(items[start : start + bs], device, max_p=128))
                st_c, sp_c = st.cpu(), sp.cpu()
                for j in range(st_c.shape[0]):
                    res.append((st_c[j], sp_c[j]))
            return res

        per_spec = _enc_all(s_items)
        per_merged = _enc_all(m_items) if m_items else []

        def _eval_specs(sp_list, cq):
            S = len(sp_list)
            max_L = max(t[0].shape[0] for t in sp_list)
            st_b = torch.zeros((S, max_L, model.d), device=device)
            sp_b = torch.ones((S, max_L), dtype=torch.bool, device=device)
            for j, (st_i, sp_i) in enumerate(sp_list):
                L = st_i.shape[0]
                st_b[j, :L] = st_i.to(device)
                sp_b[j, :L] = sp_i.to(device)
            cq_b = cq.unsqueeze(0).expand(S, -1, -1, -1)
            return model.cross_score(st_b, sp_b, cq_b).mean(dim=0).float().cpu().numpy()

        out: Dict[str, np.ndarray] = {}
        for i, mid in enumerate(active_mids):
            cfp, valid = fp_by_mol[mid]
            K = len(cfp)
            a, b = s_spans[i]
            ma, mb = m_spans[i]
            if (b <= a and mb <= ma) or K == 0:
                out[mid] = np.zeros(K, dtype=np.float64)
                continue
            fp_t = torch.as_tensor(cfp, device=device, dtype=torch.float32)
            cq = model.encode_candidates_tokens(fp_t)
            if b > a:
                sp_list = [per_spec[k] for k in range(a, min(b, a + 6))]
                s_sc = _eval_specs(sp_list, cq)
            else:
                s_sc = np.zeros(K, dtype=np.float32)
            if mb > ma:
                mp_list = [per_merged[k] for k in range(ma, mb)]
                m_sc = _eval_specs(mp_list, cq)
                sm_sc = 0.5 * (s_sc + m_sc) if b > a else m_sc
            else:
                sm_sc = s_sc
            out[mid] = n5._zscore(sm_sc, valid)
        del model, ck
        n5._clear_cache(device)
        return out

    def _resolve(fname: str) -> Path:
        p = models_dir / fname
        if p.is_file():
            return p
        return n5._find_one(assets_root, fname) or p

    xa_path = _resolve("cross_attn_v3.pt")
    if not Path(xa_path).is_file():
        xa_path = _resolve("cross_attn_v2.pt")
    audit["crossattn_ckpt"] = Path(xa_path).name if Path(xa_path).is_file() else "missing"

    fd_path = _resolve("fragdiff_v2.pt")
    if not Path(fd_path).is_file():
        fd_path = _resolve("fragdiff_v1.pt")
    audit["fragdiff_ckpt"] = Path(fd_path).name if Path(fd_path).is_file() else "missing"

    mg_path = _resolve("molgraph_2d_v2.pt")
    if not Path(mg_path).is_file():
        mg_path = _resolve("molgraph_2d_v1.pt")
    audit["molgraph_ckpt"] = Path(mg_path).name if Path(mg_path).is_file() else "missing"

    iso_path = _resolve("isoset_crossattn_v2.pt")
    if not Path(iso_path).is_file():
        iso_path = _resolve("isoset_crossattn_v1.pt")
    audit["isoset_ckpt"] = Path(iso_path).name if Path(iso_path).is_file() else "missing"

    apb_path = _resolve("atompeak_bridge_v1.pt")
    audit["atompeak_ckpt"] = Path(apb_path).name if Path(apb_path).is_file() else "missing"

    fdb_path = _resolve("fragdiff_bridge_v1.pt")
    audit["fragdiff_bridge_ckpt"] = Path(fdb_path).name if Path(fdb_path).is_file() else "missing"

    # Weights match Iter17 Arm It17_b10 (12-Arch CLEAN ALL-TIME HIGH 0.58335 / 0.67642, w_log=0.31, strict KEEP1=True!)
    model_scores: Dict[str, Dict[str, np.ndarray]] = {}
    used_weights: Dict[str, float] = {}
    timings: Dict[str, float] = {}

    # Run independent models
    for name, w, path in [
        ("em_fpformer", 0.19, _resolve("em_fpformer_v1.pt")),
        ("specconv", 0.15, _resolve("specconv_fp_v1.pt")),
        ("cross_attn", 0.10, xa_path),
        ("isoset_crossattn", 0.07, iso_path),
    ]:
        if path is None or not Path(path).is_file():
            print(f"[neon17_12arch] WARN: model {name} missing ({path}), skipping", flush=True)
            continue
        tm = time.time()
        try:
            if name == "em_fpformer":
                sc = _score_em_clean(Path(path))
            elif name == "specconv":
                sc = _score_cv_clean(Path(path))
            elif name == "cross_attn":
                sc = _score_cross_attn_sm(Path(path)) if Path(path).name == "cross_attn_v3.pt" else n5._score_cross_attn(
                    Path(path), n_adduct, active_mids, s_items, s_spans, fp_by_mol, device
                )
            else:
                sc = _score_isoset(Path(path))
            model_scores[name] = sc
            used_weights[name] = w
            timings[name] = round(time.time() - tm, 2)
            print(f"[neon17_12arch] Scored {name} (w={w:.2f}) on {len(active_mids)} mols in {timings[name]:.2f}s", flush=True)
        except Exception as e:
            print(f"[neon17_12arch] WARN: model {name} failed ({type(e).__name__}: {e}), skipping", flush=True)

    # Run MolGraph-2D v2 + AtomPeak-Bridge jointly on the SAME loaded 2D Graphormer backbone!
    if mg_path is not None and Path(mg_path).is_file():
        try:
            sc_mg, sc_apb, dt_mg, dt_apb = _score_molgraph_and_atompeak(
                Path(mg_path), Path(apb_path) if Path(apb_path).is_file() else None
            )
            model_scores["molgraph_2d"] = sc_mg
            used_weights["molgraph_2d"] = 0.07 if sc_apb is not None else 0.13
            timings["molgraph_2d"] = dt_mg
            print(f"[neon17_12arch] Scored molgraph_2d (w={used_weights['molgraph_2d']:.2f}) in {dt_mg:.2f}s", flush=True)
            if sc_apb is not None:
                model_scores["atompeak_bridge"] = sc_apb
                used_weights["atompeak_bridge"] = 0.11
                timings["atompeak_bridge"] = dt_apb
                print(f"[neon17_12arch] Scored atompeak_bridge (w=0.11) in {dt_apb:.2f}s", flush=True)
        except Exception as e:
            print(f"[neon17_12arch] WARN: molgraph+atompeak failed ({type(e).__name__}: {e}), skipping", flush=True)

    # Run FragDiff-EMFormer v2 + FragDiff-Bridge v1 jointly on the SAME loaded Pairwise-Δm/z backbone!
    if fd_path is not None and Path(fd_path).is_file():
        try:
            sc_fd, sc_fdb, dt_fd, dt_fdb = _score_fragdiff_and_bridge(
                Path(fd_path), Path(fdb_path) if Path(fdb_path).is_file() else None
            )
            model_scores["fragdiff_emformer"] = sc_fd
            used_weights["fragdiff_emformer"] = 0.21 if sc_fdb is not None else 0.26
            timings["fragdiff_emformer"] = dt_fd
            print(f"[neon17_12arch] Scored fragdiff_emformer (w={used_weights['fragdiff_emformer']:.2f}) in {dt_fd:.2f}s", flush=True)
            if sc_fdb is not None:
                model_scores["fragdiff_bridge"] = sc_fdb
                used_weights["fragdiff_bridge"] = 0.10
                timings["fragdiff_bridge"] = dt_fdb
                print(f"[neon17_12arch] Scored fragdiff_bridge (w=0.10) in {dt_fdb:.2f}s", flush=True)
        except Exception as e:
            print(f"[neon17_12arch] WARN: fragdiff+bridge failed ({type(e).__name__}: {e}), skipping", flush=True)

    audit["models_used"] = used_weights
    audit["model_seconds"] = timings
    audit["all_eight_self_ok"] = (len(used_weights) == 8)
    if not used_weights:
        audit["status"] = "no models succeeded: submission unchanged"
        audit["seconds"] = round(time.time() - t0, 2)
        return audit

    w_sum = sum(used_weights.values())
    norm_w = {k: v / w_sum for k, v in used_weights.items()}
    model_names = list(norm_w.keys())
    active_set = set(active_mids)

    jn4_weights = [("v10", 0.48), ("v9", 0.22), ("cp", 0.16), ("v11", 0.14)]
    jn4_src = jn4_cache if isinstance(jn4_cache, dict) else {}
    audit["jn4_cache_keys"] = {k: len(jn4_src.get(k) or {}) for k, _ in jn4_weights}

    new_preds: List[str] = []
    n_reranked = 0
    n_r1_moved = 0
    n_top5_changed = 0
    n_jn4_used = 0
    n_jn4_full4 = 0

    for row in sub_df.itertuples(index=False):
        mid = str(row.molecule_id)
        cands = all_cands_by_mid[mid]
        sep = seps_by_mid[mid]
        if mid not in active_set:
            new_preds.append(sep.join(cands))
            continue
        top25 = cands[:25]
        K = len(top25)
        _, valid = fp_by_mol[mid]
        cols_self = [model_scores[nm][mid] for nm in model_names]
        comb_self = np.zeros(K, dtype=np.float64)
        for j_m, nm in enumerate(model_names):
            comb_self += norm_w[nm] * cols_self[j_m]
        sig_self = n5._zscore(comb_self, valid)

        jn_cols = []
        jn_lin = np.zeros(K, dtype=np.float64)
        jn_wsum = 0.0
        for jn_k, jn_w in jn4_weights:
            mdict = (jn4_src.get(jn_k) or {}).get(mid)
            z_j = _zscore_dict_for_cands(top25, mdict)
            if z_j is not None:
                jn_cols.append(z_j)
                jn_lin += jn_w * z_j
                jn_wsum += jn_w

        if jn_wsum > 0.0 and alpha_jn > 0.0:
            n_jn4_used += 1
            if len(jn_cols) == 4:
                n_jn4_full4 += 1
            jn4_z = n5._zscore(jn_lin / jn_wsum, valid)
            lin = (1.0 - alpha_jn) * sig_self + alpha_jn * jn4_z
            mat = np.stack(cols_self + jn_cols, axis=1)
        else:
            lin = sig_self
            mat = np.stack(cols_self, axis=1)

        z_lin = n5._zscore(lin, valid)
        if rrf_alpha > 0.0:
            z_rrf = n7._rrf_of_cols(mat, valid, k_rrf=4.0)
            sig = n5._zscore((1.0 - rrf_alpha) * z_lin + rrf_alpha * z_rrf, valid)
        else:
            sig = z_lin

        ix = np.arange(K, dtype=np.float64)
        sc = -np.log1p(ix) + w_log * sig
        # STRICT KEEP1 = True (NEVER moves Rank 1!)
        order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])
        assert int(order[0]) == 0, "KEEP1 violation!"

        reordered = [top25[i] for i in order]
        assert reordered[0] == top25[0], "KEEP1 SMILES violation!"
        if reordered != top25:
            n_reranked += 1
            if reordered[0] != top25[0]:
                n_r1_moved += 1
            if reordered[:5] != top25[:5]:
                n_top5_changed += 1
        new_preds.append(sep.join(reordered + cands[25:]))

    new_df = sub_orig.copy()
    new_df[col] = new_preds

    assert new_df["molecule_id"].tolist() == sub_orig["molecule_id"].tolist(), "molecule order changed"
    for a, b in zip(sub_orig[col], new_df[col]):
        sa = sorted(s for s in re.split(r"[; ]", a) if s)
        sb = sorted(s for s in re.split(r"[; ]", b) if s)
        assert sa == sb, "candidate set changed"
        assert a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1!"

    tmp_path = sub_path.with_name("submission.neon17.tmp.csv")
    new_df.to_csv(tmp_path, index=False)
    assert pd.read_csv(tmp_path, dtype=str, keep_default_na=False).equals(new_df), "CSV round-trip mismatch"
    shutil.copyfile(sub_path, work_dir / "submission_pre_neon17.csv")
    os.replace(tmp_path, sub_path)

    audit.update(
        status="written",
        n_jn4_used=n_jn4_used,
        n_jn4_full4=n_jn4_full4,
        reranked=n_reranked,
        top5_changed=n_top5_changed,
        r1_moved=n_r1_moved,
        seconds=round(time.time() - t0, 2),
    )
    (work_dir / "neon17_e160_12arch_fdb_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    print(f"[neon17_12arch_fdb] COMPLETE: {json.dumps(audit, default=str)}", flush=True)
    return audit


def _run_neon17_cell39():
    import json as _j, tempfile as _tf, time as _tm
    from pathlib import Path as _P
    _nb_t0 = globals().get("NB_T0")
    if isinstance(_nb_t0, (int, float)):
        _left = NEON17_END_HOURS * 3600.0 - (_tm.time() - float(_nb_t0))
        if _left < 300.0:
            print(f"[neon17_cell39] skipped: only {_left:.1f}s budget left", flush=True)
            return
    _comp = globals().get("COMP")
    _test_p = _P(str(_comp)) / "test.parquet" if _comp is not None and (_P(str(_comp)) / "test.parquet").is_file() else None
    _jn4 = globals().get("_E160_JN4_CACHE")
    _aud = run_neon17_e160_12arch_fdb_fusion(
        work_dir=_P("/kaggle/working"),
        sub_path=_P("/kaggle/working/submission.csv"),
        jn4_cache=_jn4,
        test_parquet=_test_p,
        assets_root=_P("/kaggle/input"),
        alpha_jn=NEON17_ALPHA_JN,
        w_log=NEON17_W_LOG,
        rrf_alpha=NEON17_RRF_ALPHA,
        lib_shield_tau=NEON17_LIB_SHIELD_TAU,
    )
    # In commit smoke run (visible test mols all have lib_max >= 0.80), run isolated 4-mol CUDA self-test across ALL 12 architectures!
    if not globals().get("IS_RERUN"):
        _sub_df = pd.read_csv("/kaggle/working/submission.csv", dtype=str, keep_default_na=False)
        _col = "smiles" if "smiles" in _sub_df.columns else "predicted_smiles"
        _v10_keys = set((_jn4 or {}).get("v10", {}).keys())
        _cand_rows = _sub_df[_sub_df[_col].map(lambda s: len([x for x in str(s).split(";") if x]) >= 3)].copy()
        _in_jn4 = _cand_rows[_cand_rows["molecule_id"].astype(str).isin(_v10_keys)]
        _full25 = (_in_jn4.head(4) if len(_in_jn4) >= 1 else _cand_rows.head(4)).copy()
        if len(_full25) > 0:
            with _tf.TemporaryDirectory(prefix="neon17_st_") as _td:
                _tdp = _P(_td)
                _st_sub = _tdp / "submission.csv"
                _full25.to_csv(_st_sub, index=False)
                _st_aud = run_neon17_e160_12arch_fdb_fusion(
                    work_dir=_tdp,
                    sub_path=_st_sub,
                    jn4_cache=_jn4,
                    test_parquet=_test_p,
                    assets_root=_P("/kaggle/input"),
                    alpha_jn=NEON17_ALPHA_JN,
                    w_log=NEON17_W_LOG,
                    rrf_alpha=NEON17_RRF_ALPHA,
                    lib_shield_tau=NEON17_LIB_SHIELD_TAU,
                    lib_shield_override={},
                )
                assert _st_aud.get("status") == "written", f"selftest failed: {_st_aud}"
                assert _st_aud.get("all_eight_self_ok") is True, f"expected all 8 self models, got: {_st_aud.get('models_used')}"
                assert _st_aud.get("crossattn_ckpt") == "cross_attn_v3.pt", f"expected cross_attn_v3.pt, got: {_st_aud.get('crossattn_ckpt')}"
                assert _st_aud.get("fragdiff_ckpt") == "fragdiff_v2.pt", f"expected fragdiff_v2.pt, got: {_st_aud.get('fragdiff_ckpt')}"
                assert _st_aud.get("fragdiff_bridge_ckpt") == "fragdiff_bridge_v1.pt", f"expected fragdiff_bridge_v1.pt, got: {_st_aud.get('fragdiff_bridge_ckpt')}"
                assert _st_aud.get("molgraph_ckpt") == "molgraph_2d_v2.pt", f"expected molgraph_2d_v2.pt, got: {_st_aud.get('molgraph_ckpt')}"
                assert _st_aud.get("isoset_ckpt") == "isoset_crossattn_v2.pt", f"expected isoset_crossattn_v2.pt, got: {_st_aud.get('isoset_ckpt')}"
                assert _st_aud.get("atompeak_ckpt") == "atompeak_bridge_v1.pt", f"expected atompeak_bridge_v1.pt, got: {_st_aud.get('atompeak_ckpt')}"
                assert _st_aud.get("n_jn4_full4", 0) >= 1, f"expected cached e160 4P scores, got: {_st_aud}"
                assert _st_aud.get("fp_stats", {}).get("rdkit_fail", -1) == 0, f"rdkit_fail != 0: {_st_aud}"
                assert _st_aud.get("graph_fail", -1) == 0, f"graph_fail != 0: {_st_aud}"
                assert _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"
                _aud["commit_selftest"] = {
                    k: _st_aud.get(k) for k in (
                        "status", "device", "models_used", "crossattn_ckpt", "fragdiff_ckpt", "fragdiff_bridge_ckpt",
                        "molgraph_ckpt", "isoset_ckpt", "atompeak_ckpt", "model_seconds", "fp_stats",
                        "graph_feat_seconds", "graph_valid", "graph_fail", "all_eight_self_ok",
                        "jn4_cache_keys", "n_jn4_used", "n_jn4_full4", "reranked", "top5_changed", "r1_moved", "seconds"
                    )
                }
        print("[neon17_cell39] commit dry run:", _j.dumps(_aud, default=str), flush=True)
    else:
        print("[neon17_cell39] live rerun:", _j.dumps(_aud, default=str), flush=True)

if NEON17_ON:
    try:
        _run_neon17_cell39()
    except Exception:
        import traceback
        traceback.print_exc()
        if not globals().get("IS_RERUN"):
            raise
        print("[neon17_cell39] failed in scoring rerun: e160 submission.csv kept", flush=True)
