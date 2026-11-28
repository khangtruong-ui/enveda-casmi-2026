"""Multi-task training loss: BCE + Soft-Tanimoto + Symmetric InfoNCE + Descriptor Huber."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskSpectralLoss(nn.Module):
    def __init__(
        self,
        w_bce: float = 1.0,
        w_tani: float = 0.5,
        w_nce: float = 0.25,
        w_desc: float = 0.10,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.w_bce = w_bce
        self.w_tani = w_tani
        self.w_nce = w_nce
        self.w_desc = w_desc
        self.temperature = temperature

    def forward(
        self,
        fp_logits: torch.Tensor,
        e_spec: torch.Tensor,
        e_mol: torch.Tensor,
        desc_pred: torch.Tensor,
        y_fp: torch.Tensor,
        y_desc: torch.Tensor,
        mol_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Compute all losses in FP32 for stability
        logits_f = fp_logits.float()
        y_fp_f = y_fp.float()

        # 1. Bit-wise BCE
        l_bce = F.binary_cross_entropy_with_logits(logits_f, y_fp_f)

        # 2. Differentiable Soft-Tanimoto loss
        p = torch.sigmoid(logits_f)
        inter = (p * y_fp_f).sum(dim=-1)
        union = (p.sum(dim=-1) + y_fp_f.sum(dim=-1) - inter).clamp(min=1e-5)
        tani = inter / union
        l_tani = 1.0 - tani.mean()

        # 3. Symmetric InfoNCE with duplicate-molecule off-diagonal masking
        es = e_spec.float()
        em = e_mol.float()
        sim = torch.matmul(es, em.T) / self.temperature  # (B, B)
        B = sim.shape[0]
        eye = torch.eye(B, device=sim.device, dtype=torch.bool)
        same_mol = mol_idx.unsqueeze(1) == mol_idx.unsqueeze(0)
        false_neg_mask = same_mol & (~eye)
        sim_masked = sim.masked_fill(false_neg_mask, -1e4)
        labels = torch.arange(B, device=sim.device, dtype=torch.long)
        l_nce = 0.5 * (F.cross_entropy(sim_masked, labels) + F.cross_entropy(sim_masked.T, labels))

        # 4. Auxiliary descriptor SmoothL1
        l_desc = F.smooth_l1_loss(desc_pred.float(), y_desc.float())

        total = self.w_bce * l_bce + self.w_tani * l_tani + self.w_nce * l_nce + self.w_desc * l_desc
        stats = {
            "loss": float(total.detach().item()),
            "bce": float(l_bce.detach().item()),
            "tani_loss": float(l_tani.detach().item()),
            "soft_tani": float(tani.mean().detach().item()),
            "nce": float(l_nce.detach().item()),
            "desc": float(l_desc.detach().item()),
        }
        return total, stats
