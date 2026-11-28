"""Parallel dual-GPU neural training script for SpecBinResNet and PeakSetTransformer."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import FastBatchSampler, SpectrumDataset, identity_collate, load_training_arrays
from src.gpu_monitor import GPUMonitor
from src.losses import MultiTaskSpectralLoss
from src.models import build_model

MODELS_DIR = Path("/kaggle/working/casmi26_work/models")
LOGS_DIR = Path("/kaggle/working/casmi26_work/logs")
RESULTS_DIR = Path("/root/enveda-casmi-2026/results")


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: MultiTaskSpectralLoss,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    sums = {"loss": 0.0, "bce": 0.0, "tani_loss": 0.0, "soft_tani": 0.0, "nce": 0.0, "desc": 0.0}
    n_batches = 0
    for batch in val_loader:
        batch = move_batch(batch, device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            fp_logits, e_spec, e_mol, desc_pred = model(batch)
        _, stats = criterion(
            fp_logits, e_spec, e_mol, desc_pred, batch["y_fp"], batch["y_desc"], batch["mol_idx"]
        )
        for k in sums:
            sums[k] += stats[k]
        n_batches += 1
    return {k: round(v / max(1, n_batches), 5) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, required=True, choices=["resnet", "transformer"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--steps-per-epoch", type=int, default=0, help="If >0, cap steps per epoch")
    parser.add_argument("--val-max-batches", type=int, default=80, help="If >0, cap val batches per epoch")
    parser.add_argument("--max-steps", type=int, default=0, help="If >0, run quick benchmark steps only")
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    torch.manual_seed(42 + args.fold)
    np.random.seed(42 + args.fold)

    dev_idx = args.gpu if args.gpu < torch.cuda.device_count() else 0
    device = torch.device(f"cuda:{dev_idx}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True

    t0 = time.time()
    print(f"[{args.arch}] Loading training arrays on {device}...")
    peak_mz, peak_int, meta, mol_fps_packed, mol_desc_norm, train_idx, val_idx = load_training_arrays(
        val_fold=args.fold
    )
    if args.val_max_batches > 0:
        val_idx = np.random.default_rng(42).permutation(val_idx)
    print(f"[{args.arch}] Train spectra: {len(train_idx):,}, Val spectra: {len(val_idx):,} (loaded in {time.time() - t0:.1f}s)")

    train_ds = SpectrumDataset(train_idx, peak_mz, peak_int, meta, mol_fps_packed, mol_desc_norm)
    val_ds = SpectrumDataset(val_idx, peak_mz, peak_int, meta, mol_fps_packed, mol_desc_norm)

    train_sampler = FastBatchSampler(
        len(train_ds), args.batch_size, shuffle=True, drop_last=True, seed=42 + args.fold, max_batches=args.steps_per_epoch
    )
    val_sampler = FastBatchSampler(
        len(val_ds), args.batch_size * 2, shuffle=False, drop_last=False, seed=42 + args.fold, max_batches=args.val_max_batches
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=identity_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=identity_collate,
    )

    model = build_model(args.arch).to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.arch}] Parameters: {n_params:,}")

    criterion = MultiTaskSpectralLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda")

    steps_per_epoch = len(train_loader)
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * steps_per_epoch
    warmup_steps = max(100, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_tag = args.tag or f"{args.arch}_fold{args.fold}"
    log_file = LOGS_DIR / f"gpu_{run_tag}.csv"

    def run_training() -> None:
        history: List[Dict] = []
        best_tani = -1.0
        global_step = 0

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            train_sampler.set_epoch(epoch)
            model.train()
            tr_sums = {"loss": 0.0, "bce": 0.0, "soft_tani": 0.0, "nce": 0.0, "desc": 0.0}
            n_tr = 0

            for batch in train_loader:
                batch = move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fp_logits, e_spec, e_mol, desc_pred = model(batch)
                    loss, stats = criterion(
                        fp_logits, e_spec, e_mol, desc_pred, batch["y_fp"], batch["y_desc"], batch["mol_idx"]
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                update_ema(ema_model, model, args.ema_decay)

                for k in tr_sums:
                    tr_sums[k] += stats[k]
                n_tr += 1
                global_step += 1

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

            tr_avg = {k: round(v / max(1, n_tr), 5) for k, v in tr_sums.items()}
            t_train_only = time.time() - t_ep

            if args.max_steps > 0:
                print(
                    f"[{args.arch}] Benchmark {global_step} steps in {t_train_only:.2f}s "
                    f"({global_step / max(0.01, t_train_only):.1f} steps/s, "
                    f"est_epoch={steps_per_epoch / (global_step / max(0.01, t_train_only)) / 60:.2f} min): {tr_avg}"
                )
                return

            val_avg = evaluate_val(ema_model, val_loader, criterion, device)
            ep_sec = time.time() - t_ep
            row = {
                "epoch": epoch,
                "lr": round(scheduler.get_last_lr()[0], 7),
                "epoch_sec": round(ep_sec, 1),
                "train": tr_avg,
                "val_ema": val_avg,
            }
            history.append(row)
            print(
                f"[{args.arch}] Ep {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | "
                f"tr_loss={tr_avg['loss']:.4f} tr_tani={tr_avg['soft_tani']:.4f} | "
                f"val_loss={val_avg['loss']:.4f} val_tani={val_avg['soft_tani']:.4f} val_bce={val_avg['bce']:.4f}"
            )

            if val_avg["soft_tani"] > best_tani:
                best_tani = val_avg["soft_tani"]
                torch.save(
                    {
                        "arch": args.arch,
                        "fold": args.fold,
                        "epoch": epoch,
                        "val_ema": val_avg,
                        "model_state": ema_model.state_dict(),
                    },
                    MODELS_DIR / f"{args.arch}_fold{args.fold}_ema.pt",
                )
            with open(RESULTS_DIR / f"train_history_{run_tag}.json", "w") as f:
                json.dump(
                    {
                        "arch": args.arch,
                        "fold": args.fold,
                        "n_params": n_params,
                        "best_val_soft_tani": best_tani,
                        "epochs": history,
                    },
                    f,
                    indent=2,
                )

    if args.monitor:
        with GPUMonitor(log_file, interval_sec=10):
            run_training()
    else:
        run_training()


if __name__ == "__main__":
    main()
