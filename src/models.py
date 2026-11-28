"""Dual-architecture neural spectrum-to-structure models + Molecule Tower."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.chemistry import FP_TOTAL_BITS, KNOWN_ADDUCTS, N_DESC


def gpu_augment_spectra(
    peak_mz: torch.Tensor, peak_int: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU-side spectral augmentation (zero CPU overhead)."""
    B, K = peak_mz.shape
    device = peak_mz.device
    valid = (peak_mz > 0.0) & (peak_int > 0.0)

    # 1. Peak dropout p=0.10 (preserve base peak idx 0)
    keep = (torch.rand((B, K), device=device) > 0.10)
    keep[:, 0] = True
    valid = valid & keep

    # 2. Multiplicative intensity jitter + power scaling
    jitter = torch.exp(torch.randn((B, K), device=device) * 0.25)
    power = torch.empty((B, 1), device=device).uniform_(0.4, 0.7)
    aug_int = torch.clamp(peak_int.float(), min=0.0) * jitter
    aug_int = torch.pow(aug_int + 1e-8, power) * valid.float()
    max_int = aug_int.amax(dim=1, keepdim=True).clamp(min=1e-6)
    aug_int = aug_int / max_int

    # 3. Small m/z jitter ~ N(0, 0.003) Da
    aug_mz = torch.clamp(peak_mz + torch.randn((B, K), device=device) * 0.003, min=0.0) * valid.float()
    return aug_mz, aug_int


class FourierMassEncoder(nn.Module):
    """Log-spaced sinusoidal Fourier encoding for masses and neutral losses."""

    def __init__(self, n_freqs: int = 32, min_scale: float = 0.002, max_scale: float = 500.0) -> None:
        super().__init__()
        freqs = 2.0 * math.pi / torch.logspace(
            math.log10(min_scale), math.log10(max_scale), steps=n_freqs
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (...) -> (..., 2 * n_freqs)
        ang = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class MetadataEncoder(nn.Module):
    """Encodes precursor m/z, neutral mass, adduct, polarity, and collision energy."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.mass_fourier = FourierMassEncoder(n_freqs=32, min_scale=0.005, max_scale=1000.0)
        self.adduct_emb = nn.Embedding(len(KNOWN_ADDUCTS) + 2, 32)
        self.pol_emb = nn.Embedding(2, 16)
        # 64 (pmz) + 64 (nmass) + 32 (adduct) + 16 (pol) + 3 (ce, ce_missing, pmz/500) = 179
        self.mlp = nn.Sequential(
            nn.Linear(179, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        precursor_mz: torch.Tensor,
        neutral_mass: torch.Tensor,
        adduct_id: torch.Tensor,
        polarity: torch.Tensor,
        ce: torch.Tensor,
    ) -> torch.Tensor:
        f_pmz = self.mass_fourier(precursor_mz.float())
        f_nm = self.mass_fourier(neutral_mass.float())
        a_e = self.adduct_emb(adduct_id.clamp(0, len(KNOWN_ADDUCTS) + 1))
        p_e = self.pol_emb(polarity.clamp(0, 1))
        ce_missing = (ce < 0.0).float().unsqueeze(1)
        ce_norm = torch.clamp(ce.float(), min=0.0, max=200.0).unsqueeze(1) / 100.0
        mass_scaled = (neutral_mass.float().unsqueeze(1)) / 500.0
        x = torch.cat([f_pmz, f_nm, a_e, p_e, ce_norm, ce_missing, mass_scaled], dim=-1)
        return self.mlp(x)


class MoleculeTower(nn.Module):
    """Encodes candidate (fingerprint[3239] + standardized descriptors[24]) -> L2-normalized 512-d."""

    def __init__(self, in_dim: int = FP_TOTAL_BITS + N_DESC, hidden_dim: int = 1024, emb_dim: int = 512) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
        )
        self.res = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, fp_bits: torch.Tensor, desc_norm: torch.Tensor) -> torch.Tensor:
        x = torch.cat([fp_bits.float(), desc_norm.float()], dim=-1)
        h = self.in_proj(x)
        h = h + self.res(h)
        e = self.out_proj(F.silu(h))
        return F.normalize(e, p=2, dim=-1)


class SEBlock1D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(ch, max(8, ch // reduction)),
            nn.SiLU(),
            nn.Linear(max(8, ch // reduction), ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        w = self.fc(s).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.skip = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))


class MultiScaleConvEncoder(nn.Module):
    """Multi-scale stem (k=3, 7, 15) + 4 residual SE stages -> 512-d pooled vector."""

    def __init__(self, in_ch: int = 3) -> None:
        super().__init__()
        self.stem3 = nn.Conv1d(in_ch, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem7 = nn.Conv1d(in_ch, 32, kernel_size=7, stride=2, padding=3, bias=False)
        self.stem15 = nn.Conv1d(in_ch, 32, kernel_size=15, stride=2, padding=7, bias=False)
        self.stem_bn = nn.BatchNorm1d(96)

        self.stage1 = ResBlock1D(96, 128, stride=2)
        self.stage2 = ResBlock1D(128, 192, stride=2)
        self.stage3 = ResBlock1D(192, 256, stride=2)
        self.stage4 = ResBlock1D(256, 256, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem_bn(torch.cat([self.stem3(x), self.stem7(x), self.stem15(x)], dim=1)))
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        p_avg = h.mean(dim=-1)
        p_max = h.amax(dim=-1)
        return torch.cat([p_avg, p_max], dim=-1)  # 512


class SpecBinResNet(nn.Module):
    """Model 2A: GPU-binned fragment + neutral-loss multi-scale ResNet-1D with SE & dual-encoder."""

    def __init__(self, emb_dim: int = 512) -> None:
        super().__init__()
        self.frag_bins = 4000  # 0..1000 Da @ 0.25 Da
        self.nl_bins = 2000    # 0..500 Da @ 0.25 Da
        self.frag_enc = MultiScaleConvEncoder(in_ch=3)
        self.nl_enc = MultiScaleConvEncoder(in_ch=3)
        self.meta_enc = MetadataEncoder(out_dim=256)

        # 512 + 512 + 256 = 1280 -> 1024 trunk
        self.trunk = nn.Sequential(
            nn.Linear(1280, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
        )
        self.fp_head = nn.Linear(1024, FP_TOTAL_BITS)
        self.spec_proj = nn.Linear(1024, emb_dim)
        self.desc_head = nn.Linear(1024, N_DESC)
        self.mol_tower = MoleculeTower(emb_dim=emb_dim)

    def _bin_on_gpu(
        self, peak_mz: torch.Tensor, peak_int: torch.Tensor, precursor_mz: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = peak_mz.shape[0]
        device = peak_mz.device
        valid = (peak_mz > 0.0) & (peak_int > 0.0)
        inten = torch.clamp(peak_int.float(), min=0.0) * valid.float()
        c0 = torch.sqrt(inten)
        c1 = torch.log1p(100.0 * inten)
        c2 = valid.float()

        frag = torch.zeros((B, 3, self.frag_bins), device=device, dtype=torch.float32)
        f_idx = torch.clamp((peak_mz * 4.0).long(), min=0, max=self.frag_bins - 1)
        f_mask = (valid & (peak_mz < 1000.0)).float()
        for ci, cval in enumerate((c0, c1, c2)):
            frag[:, ci, :].scatter_add_(1, f_idx, cval * f_mask)

        nl = precursor_mz.float().unsqueeze(1) - peak_mz
        nl_spec = torch.zeros((B, 3, self.nl_bins), device=device, dtype=torch.float32)
        nl_idx = torch.clamp((nl * 4.0).long(), min=0, max=self.nl_bins - 1)
        nl_mask = (valid & (nl >= 0.1) & (nl < 500.0)).float()
        for ci, cval in enumerate((c0, c1, c2)):
            nl_spec[:, ci, :].scatter_add_(1, nl_idx, cval * nl_mask)

        return frag, nl_spec

    def encode_spectrum(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mz = batch["peak_mz"]
        inten = batch["peak_int"]
        if self.training:
            mz, inten = gpu_augment_spectra(mz, inten)
        frag, nl_spec = self._bin_on_gpu(mz, inten, batch["precursor_mz"])
        hf = self.frag_enc(frag)
        hn = self.nl_enc(nl_spec)
        hm = self.meta_enc(
            batch["precursor_mz"],
            batch["neutral_mass"],
            batch["adduct_id"],
            batch["polarity"],
            batch["ce"],
        )
        h = self.trunk(torch.cat([hf, hn, hm], dim=-1))
        fp_logits = self.fp_head(h)
        e_spec = F.normalize(self.spec_proj(h), p=2, dim=-1)
        desc_pred = self.desc_head(h)
        return fp_logits, e_spec, desc_pred

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fp_logits, e_spec, desc_pred = self.encode_spectrum(batch)
        e_mol = self.mol_tower(batch["y_fp"], batch["y_desc"])
        return fp_logits, e_spec, e_mol, desc_pred


class PeakSetTransformer(nn.Module):
    """Model 2B: Continuous Fourier mass-defect Peak Set Transformer (no binning loss)."""

    def __init__(self, d_model: int = 384, nhead: int = 8, num_layers: int = 6, emb_dim: int = 512) -> None:
        super().__init__()
        self.mz_fourier = FourierMassEncoder(n_freqs=32, min_scale=0.002, max_scale=500.0)
        self.nl_fourier = FourierMassEncoder(n_freqs=32, min_scale=0.002, max_scale=500.0)
        # 64 (mz) + 64 (nl) + 3 (defect, sin, cos) + 2 (ratios) + 4 (int features) = 137
        self.peak_proj = nn.Sequential(
            nn.Linear(137, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.meta_enc = MetadataEncoder(out_dim=d_model)
        self.cls_base = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.attn_pool = nn.Linear(d_model, 1)

        self.trunk = nn.Sequential(
            nn.Linear(d_model * 2, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(1024, 1024),
            nn.LayerNorm(1024),
            nn.SiLU(),
        )
        self.fp_head = nn.Linear(1024, FP_TOTAL_BITS)
        self.spec_proj = nn.Linear(1024, emb_dim)
        self.desc_head = nn.Linear(1024, N_DESC)
        self.mol_tower = MoleculeTower(emb_dim=emb_dim)

    def encode_spectrum(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mz = batch["peak_mz"]
        inten = batch["peak_int"]
        if self.training:
            mz, inten = gpu_augment_spectra(mz, inten)

        B, K = mz.shape
        valid = (mz > 0.0) & (inten > 0.0)
        # Guarantee at least 1 valid peak per row for attention stability
        valid_safe = valid.clone()
        valid_safe[:, 0] = True

        pmz = batch["precursor_mz"].float().unsqueeze(1).clamp(min=50.0)
        nl = torch.clamp(pmz - mz, min=0.0)

        f_mz = self.mz_fourier(mz)
        f_nl = self.nl_fourier(nl)

        defect = mz - torch.round(mz)
        ang_def = 2.0 * math.pi * defect
        def_feats = torch.stack([defect, torch.sin(ang_def), torch.cos(ang_def)], dim=-1)

        ratios = torch.stack([mz / pmz, nl / pmz], dim=-1)

        inten_f = torch.clamp(inten.float(), min=0.0)
        rank_feat = torch.linspace(1.0, 0.0, steps=K, device=mz.device).unsqueeze(0).expand(B, K)
        int_feats = torch.stack(
            [torch.sqrt(inten_f), torch.log1p(100.0 * inten_f) / 5.0, inten_f, rank_feat], dim=-1
        )

        peak_in = torch.cat([f_mz, f_nl, def_feats, ratios, int_feats], dim=-1)
        peak_tok = self.peak_proj(peak_in)

        meta_tok = self.meta_enc(
            batch["precursor_mz"],
            batch["neutral_mass"],
            batch["adduct_id"],
            batch["polarity"],
            batch["ce"],
        ).unsqueeze(1)
        cls_tok = self.cls_base.expand(B, 1, -1) + meta_tok

        tokens = torch.cat([cls_tok, peak_tok], dim=1)  # (B, K+1, d_model)
        cls_mask = torch.zeros((B, 1), device=mz.device, dtype=torch.bool)
        pad_mask = torch.cat([cls_mask, ~valid_safe], dim=1)  # True = ignored

        out = self.encoder(tokens, src_key_padding_mask=pad_mask)
        h_cls = out[:, 0, :]
        h_peaks = out[:, 1:, :]
        w = self.attn_pool(h_peaks).squeeze(-1)
        w = w.masked_fill(~valid_safe, -1e4)
        attn = torch.softmax(w, dim=-1).unsqueeze(-1)
        h_pool = (h_peaks * attn).sum(dim=1)

        h = self.trunk(torch.cat([h_cls, h_pool], dim=-1))
        fp_logits = self.fp_head(h)
        e_spec = F.normalize(self.spec_proj(h), p=2, dim=-1)
        desc_pred = self.desc_head(h)
        return fp_logits, e_spec, desc_pred

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        fp_logits, e_spec, desc_pred = self.encode_spectrum(batch)
        e_mol = self.mol_tower(batch["y_fp"], batch["y_desc"])
        return fp_logits, e_spec, e_mol, desc_pred


def build_model(arch: str) -> nn.Module:
    if arch == "resnet":
        return SpecBinResNet()
    if arch == "transformer":
        return PeakSetTransformer()
    raise ValueError(f"Unknown arch: {arch}")
