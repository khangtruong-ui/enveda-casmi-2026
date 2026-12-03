"""Drop-in upgraded SpectrumCandidateModel architectures for CASMI26.

Both `vnext` and `v80_baseline` expose the exact same public API as
`sanpier/casmi-spectrum-model-v1/model.py`:
  - `encode_spectra(x, lengths, meta, adduct) -> (spec_emb, fp_logits)`
  - `encode_molecules(fp) -> mol_emb`
so any trained checkpoint can plug directly into `neural_scores.py`, `vt_runner.py`,
and `submission.ipynb`.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F

# Exact chemical neutral-loss / sub-fragment mass differences (Da) for pairwise RBF bias
NEUTRAL_LOSS_MASSES = (
    14.01565,   # CH2
    15.02348,   # CH3
    17.02655,   # NH3
    18.01056,   # H2O
    27.99491,   # CO
    32.02621,   # CH4O (MeOH)
    42.01056,   # C2H2O (ketene)
    43.98983,   # CO2
    46.00548,   # HCOOH
    79.95681,   # SO3
    79.96633,   # HPO3
    132.04226,  # Pentose (C5H8O4)
    146.05791,  # Deoxyhexose (C6H10O4)
    162.05282,  # Hexose (C6H10O5)
    176.03209,  # Glucuronide (C6H8O6)
)


class _PairwiseTransformerBlock(nn.Module):
    """Pre-Norm Transformer block supporting additive pairwise attention bias via SDPA."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.dropout_p = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        B, T, D = h.shape
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class _ResMolBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SpectrumCandidateModel(nn.Module):
    """Drop-in upgraded SpectrumCandidateModel supporting `vnext` and `v80_baseline`."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        self.arch = cfg.get("arch", "vnext")
        d = int(cfg["width"])
        self.d_model = d

        if self.arch == "v80_baseline":
            self.register_buffer("freq", 2.0 ** torch.arange(10).float())
            self.peak = nn.Linear(44, d)
            self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
            self.adduct = nn.Embedding(11, d)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(
                d, cfg["heads"], d * 4, cfg["dropout"], batch_first=True, norm_first=True
            )
            self.transformer = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.spec_projection = nn.Linear(d, cfg["embedding"])
            self.fp_head = nn.Linear(d, cfg["fp_bits"])
            self.molecule = nn.Sequential(
                nn.Linear(cfg["fp_bits"], 512),
                nn.GELU(),
                nn.Dropout(cfg["dropout"]),
                nn.Linear(512, cfg["embedding"]),
            )
            return

        # vNext physics-aware continuous peak + pairwise dmz attention architecture
        # 16 log-spaced frequencies from 0.005 to 500.0 Da
        freqs = torch.exp(torch.linspace(math.log(0.005), math.log(500.0), 16))
        self.register_buffer("log_freqs", freqs)
        self.register_buffer("nl_centers", torch.tensor(NEUTRAL_LOSS_MASSES, dtype=torch.float32))

        # Peak features: 4 raw + 2 mass defects + 4 sin/cos defects + 2 prec ratios/rel_int
        #              + 16*2*2 (mz & nl sin/cos) = 12 + 64 = 76
        self.peak = nn.Sequential(
            nn.Linear(76, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(11, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))

        # Pairwise |m/z_i - m/z_j| bias: [log1p(dmz), dmz_def, sin(def), cos(def), 15 NL RBFs] = 19 -> n_heads
        n_pair_feat = 4 + len(NEUTRAL_LOSS_MASSES)
        self.pair_mlp = nn.Sequential(
            nn.Linear(n_pair_feat, 32),
            nn.GELU(),
            nn.Linear(32, cfg["heads"]),
        )
        self.blocks = nn.ModuleList(
            [_PairwiseTransformerBlock(d, cfg["heads"], cfg["dropout"]) for _ in range(cfg["layers"])]
        )
        self.norm = nn.LayerNorm(d)
        self.attn_pool = nn.Linear(d, 1)
        self.pool_norm = nn.LayerNorm(d)
        self.spec_projection = nn.Linear(d, cfg["embedding"])
        self.fp_head = nn.Linear(d, cfg["fp_bits"])

        mol_hidden = int(cfg.get("mol_hidden", 1024))
        self.molecule = nn.Sequential(
            nn.Linear(cfg["fp_bits"], mol_hidden),
            nn.LayerNorm(mol_hidden),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            _ResMolBlock(mol_hidden, cfg["dropout"]),
            nn.LayerNorm(mol_hidden),
            nn.GELU(),
            nn.Linear(mol_hidden, cfg["embedding"]),
        )

    def encode_spectra(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        meta: torch.Tensor,
        adduct: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.arch == "v80_baseline":
            a = x[:, :, [0, 3]].unsqueeze(-1) * self.freq * torch.pi
            p = torch.cat([x, a.sin().flatten(2), a.cos().flatten(2)], -1)
            tokens = self.peak(p)
            cls = self.cls.expand(len(x), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
            tokens = torch.cat([cls, tokens], 1)
            mask = torch.arange(x.shape[1] + 1, device=x.device)[None] > lengths[:, None]
            h = self.norm(self.transformer(tokens, src_key_padding_mask=mask)[:, 0])
            return F.normalize(self.spec_projection(h), dim=-1), self.fp_head(h)

        B, L, _ = x.shape
        mz = x[:, :, 0] * 1000.0
        nl = x[:, :, 3] * 1000.0
        prec = (meta[:, 0:1] * 1000.0).clamp_min(1.0)

        mz_def = mz - torch.round(mz)
        nl_def = nl - torch.round(nl)
        rel_mz = mz / prec
        int_sq = x[:, :, 1].square()
        rel_int = int_sq / int_sq.sum(dim=1, keepdim=True).clamp_min(1e-6)

        ang_mz = mz.unsqueeze(-1) * self.log_freqs * (2.0 * torch.pi)
        ang_nl = nl.unsqueeze(-1) * self.log_freqs * (2.0 * torch.pi)

        p = torch.cat(
            [
                x,
                mz_def.unsqueeze(-1),
                nl_def.unsqueeze(-1),
                torch.sin(2.0 * torch.pi * mz_def).unsqueeze(-1),
                torch.cos(2.0 * torch.pi * mz_def).unsqueeze(-1),
                torch.sin(2.0 * torch.pi * nl_def).unsqueeze(-1),
                torch.cos(2.0 * torch.pi * nl_def).unsqueeze(-1),
                rel_mz.unsqueeze(-1),
                rel_int.unsqueeze(-1),
                ang_mz.sin(),
                ang_mz.cos(),
                ang_nl.sin(),
                ang_nl.cos(),
            ],
            dim=-1,
        )
        tokens = self.peak(p)
        cls = self.cls.expand(B, -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tokens = torch.cat([cls, tokens], dim=1)  # (B, L+1, D)

        # Pairwise |m/z_i - m/z_j| bias -> (B, H, L+1, L+1)
        dmz = torch.abs(mz.unsqueeze(2) - mz.unsqueeze(1))
        dmz_def = dmz - torch.round(dmz)
        nl_rbf = torch.exp(-0.5 * ((dmz.unsqueeze(-1) - self.nl_centers) / 0.025).square())
        pair_feat = torch.cat(
            [
                torch.log1p(dmz).unsqueeze(-1),
                dmz_def.unsqueeze(-1),
                torch.sin(2.0 * torch.pi * dmz_def).unsqueeze(-1),
                torch.cos(2.0 * torch.pi * dmz_def).unsqueeze(-1),
                nl_rbf,
            ],
            dim=-1,
        )
        pair_bias = self.pair_mlp(pair_feat).permute(0, 3, 1, 2)  # (B, H, L, L)

        # Build combined float attn_mask (B, H, L+1, L+1)
        n_heads = pair_bias.shape[1]
        attn_bias = torch.zeros((B, n_heads, L + 1, L + 1), device=x.device, dtype=tokens.dtype)
        attn_bias[:, :, 1:, 1:] = pair_bias.to(dtype=tokens.dtype)

        pad_mask = torch.arange(L + 1, device=x.device)[None] > lengths[:, None]  # (B, L+1)
        attn_bias = attn_bias.masked_fill(pad_mask[:, None, None, :], float("-inf"))

        h = tokens
        for blk in self.blocks:
            h = blk(h, attn_bias)
        h = self.norm(h)

        cls_h = h[:, 0]
        peak_h = h[:, 1:]
        peak_pad = pad_mask[:, 1:]
        w_logits = self.attn_pool(peak_h).squeeze(-1).masked_fill(peak_pad, float("-inf"))
        w = torch.softmax(w_logits, dim=-1).unsqueeze(-1)
        pooled = torch.sum(w * peak_h, dim=1)
        rep = self.pool_norm(cls_h + pooled)
        return F.normalize(self.spec_projection(rep), dim=-1), self.fp_head(rep)

    def encode_molecules(self, fp: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.molecule(fp), dim=-1)
