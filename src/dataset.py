"""Vectorized in-memory dataset for zero-stall GPU training on CASMI 2026."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from src.chemistry import FP_TOTAL_BITS, unpack_fp_batch

CACHE_DIR = Path("/kaggle/working/casmi26_work/cache")


class SpectrumDataset(Dataset):
    """Stores compact spectrum and molecule arrays in RAM with vectorized __getitems__."""

    def __init__(
        self,
        spec_indices: np.ndarray,
        peak_mz: np.ndarray,
        peak_int: np.ndarray,
        meta_df: pd.DataFrame,
        mol_fps_packed: np.ndarray,
        mol_desc_norm: np.ndarray,
    ) -> None:
        self.spec_indices = spec_indices.astype(np.int64)
        self.peak_mz = peak_mz
        self.peak_int = peak_int
        self.mol_idx = meta_df["mol_idx"].to_numpy(dtype=np.int64)[self.spec_indices]
        self.precursor_mz = meta_df["precursor_mz"].to_numpy(dtype=np.float32)[self.spec_indices]
        self.neutral_mass = meta_df["neutral_mass"].to_numpy(dtype=np.float32)[self.spec_indices]
        self.adduct_id = meta_df["adduct_id"].to_numpy(dtype=np.int64)[self.spec_indices]
        self.polarity = meta_df["polarity"].to_numpy(dtype=np.int64)[self.spec_indices]
        self.ce = meta_df["collision_energy"].to_numpy(dtype=np.float32)[self.spec_indices]
        self.mol_fps_packed = mol_fps_packed
        self.mol_desc_norm = mol_desc_norm

    def __len__(self) -> int:
        return len(self.spec_indices)

    def __getitems__(self, batch_pos: List[int]) -> Dict[str, torch.Tensor]:
        pos = np.asarray(batch_pos, dtype=np.int64)
        s_idx = self.spec_indices[pos]
        m_idx = self.mol_idx[pos]

        mz = np.asarray(self.peak_mz[s_idx], dtype=np.float32)
        inten = np.asarray(self.peak_int[s_idx], dtype=np.float32)
        fp_bits = unpack_fp_batch(self.mol_fps_packed[m_idx]).astype(np.float32)
        desc = self.mol_desc_norm[m_idx]

        return {
            "peak_mz": torch.from_numpy(mz),
            "peak_int": torch.from_numpy(inten),
            "precursor_mz": torch.from_numpy(self.precursor_mz[pos]),
            "neutral_mass": torch.from_numpy(self.neutral_mass[pos]),
            "adduct_id": torch.from_numpy(self.adduct_id[pos]),
            "polarity": torch.from_numpy(self.polarity[pos]),
            "ce": torch.from_numpy(self.ce[pos]),
            "y_fp": torch.from_numpy(fp_bits),
            "y_desc": torch.from_numpy(desc),
            "mol_idx": torch.from_numpy(m_idx),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.__getitems__([idx])


class FastBatchSampler(Sampler[List[int]]):
    """Yields shuffled batches of indices directly for __getitems__."""

    def __init__(
        self,
        n_items: int,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 42,
        max_batches: int = 0,
    ) -> None:
        self.n_items = n_items
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.max_batches = max_batches
        self.epoch = 0
        self._base_order = np.random.default_rng(seed).permutation(n_items) if shuffle else np.arange(n_items)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        if self.shuffle and self.max_batches > 0:
            # Rotating window across full dataset + local epoch shuffle so every spectrum is seen uniformly
            chunk_items = self.max_batches * self.batch_size
            start = ((self.epoch - 1) * chunk_items) % self.n_items
            idx = (np.arange(chunk_items) + start) % self.n_items
            order = self._base_order[idx]
            order = np.random.default_rng(self.seed + self.epoch).permutation(order)
        elif self.shuffle:
            order = np.random.default_rng(self.seed + self.epoch).permutation(self.n_items)
        else:
            order = self._base_order
        limit = (len(order) // self.batch_size) * self.batch_size if self.drop_last else len(order)
        if self.max_batches > 0:
            limit = min(limit, self.max_batches * self.batch_size)
        for i in range(0, limit, self.batch_size):
            yield order[i : i + self.batch_size].tolist()

    def __len__(self) -> int:
        n_batches = self.n_items // self.batch_size if self.drop_last else (self.n_items + self.batch_size - 1) // self.batch_size
        if self.max_batches > 0:
            return min(n_batches, self.max_batches)
        return n_batches


def identity_collate(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return batch


def load_training_arrays(val_fold: int = 0) -> Tuple[
    np.ndarray, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Load cached arrays into RAM for fast training and validation."""
    meta = pd.read_parquet(CACHE_DIR / "train_meta.parquet")
    peak_mz = np.load(CACHE_DIR / "train_peak_mz.npy")
    peak_int = np.load(CACHE_DIR / "train_peak_int.npy")
    mol_fps_packed = np.load(CACHE_DIR / "mol_fps_packed.npy")
    mol_desc = np.load(CACHE_DIR / "mol_desc.npy")
    desc_stats = np.load(CACHE_DIR / "desc_stats.npz")
    mol_desc_norm = ((mol_desc - desc_stats["mean"]) / desc_stats["std"]).astype(np.float32)
    mol_desc_norm = np.clip(mol_desc_norm, -10.0, 10.0)

    valid_spec = meta["n_peaks"].to_numpy() >= 2
    train_mask = (meta["fold"].to_numpy() != val_fold) & valid_spec
    val_mask = (meta["fold"].to_numpy() == val_fold) & valid_spec

    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    return peak_mz, peak_int, meta, mol_fps_packed, mol_desc_norm, train_idx, val_idx
