"""Build fast, compact Phase-2 scorer training cache at /workspace/casmi_assets/vnext_cache.

Matches sanpier/casmi-spectrum-model-v1/prepare.py preprocessing & holdout split
(seed=20261023, val_fraction=0.10) while parallelizing RDKit structure featurization
across 16 workers and bit-packing 2048-bit fingerprints (70 MB vs 560 MB).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ADDUCTS = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M+FA-H]-",
    "[M+H-H2O]+",
    "[M+2H]2+",
    "[M-2H]2-",
]
ADDUCT_MAP = {a: i + 1 for i, a in enumerate(ADDUCTS)}


def _struct_worker(smiles: str) -> Tuple[str, Optional[Tuple[str, str, str, float, bytes]]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return smiles, None
        Chem.RemoveStereochemistry(mol)
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        key = Chem.MolToInchiKey(mol)[:14]
        if not key or len(key) != 14:
            return smiles, None
        fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol)
        packed = np.packbits(fp.astype(np.uint8)).tobytes()
        return smiles, (key, Chem.MolToSmiles(mol), rdMolDescriptors.CalcMolFormula(mol), float(rdMolDescriptors.CalcExactMolWt(mol)), packed)
    except Exception:
        return smiles, None


def _parse_peaks(mz_raw, it_raw, prec: float, max_peaks: int = 96, min_peaks: int = 3):
    mz = np.asarray(mz_raw, dtype=np.float32).reshape(-1)
    it = np.asarray(it_raw, dtype=np.float32).reshape(-1)
    if len(mz) != len(it):
        return None, 0
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) < min_peaks:
        return None, 0
    if len(mz) > max_peaks:
        ix = np.argsort(-it, kind="stable")[:max_peaks]
        ix = ix[np.argsort(mz[ix], kind="stable")]
        mz, it = mz[ix], it[ix]
    else:
        ix = np.argsort(mz, kind="stable")
        mz, it = mz[ix], it[ix]
    mx = float(it.max())
    if mx <= 0:
        return None, 0
    it = it / mx
    out = np.zeros((max_peaks, 4), dtype=np.float16)
    out[: len(mz), 0] = (mz / 1000.0).astype(np.float16)
    out[: len(mz), 1] = np.sqrt(it).astype(np.float16)
    out[: len(mz), 2] = (np.log1p(100.0 * it) / np.log(101.0)).astype(np.float16)
    out[: len(mz), 3] = ((float(prec) - mz) / 1000.0).astype(np.float16)
    return out, len(mz)


def _parse_meta(prec: float, adduct: str, mode: str, ce_raw) -> Tuple[np.ndarray, int]:
    ev, known = 0.0, 0.0
    try:
        if ce_raw is not None:
            a = np.asarray(ce_raw, dtype=np.float32).reshape(-1)
            a = a[np.isfinite(a)]
            if len(a) > 0:
                ev = float(a.mean())
                known = 1.0
    except Exception:
        pass
    m_str = str(mode).lower()
    ad_str = str(adduct)
    if m_str in ("positive", "pos", "1", "+"):
        pol = 1.0
    elif m_str in ("negative", "neg", "-1", "-"):
        pol = -1.0
    elif ad_str.endswith("+"):
        pol = 1.0
    elif ad_str.endswith("-"):
        pol = -1.0
    else:
        pol = 0.0
    mt = np.array([float(prec) / 1000.0, float(np.clip(ev, 0.0, 500.0)) / 100.0, known, pol], dtype=np.float32)
    return mt, ADDUCT_MAP.get(ad_str, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-path", type=Path, default=Path("/dev/shm/casmi_data/competition/train.parquet"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/casmi_assets/vnext_cache"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--val-fraction", type=float, default=0.10)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if (args.out_dir / ".cache_complete").is_file():
        print(f"[prepare_vnext_cache] Cache already complete at {args.out_dir}", flush=True)
        return

    # 1. Parallel structure featurization over unique normalized_smiles
    print("[1/3] Scanning unique SMILES in train.parquet...", flush=True)
    smis = pq.read_table(args.train_path, columns=["normalized_smiles"]).to_pandas()["normalized_smiles"].dropna().astype(str).unique().tolist()
    print(f"  unique SMILES: {len(smis):,} | featurizing with {args.workers} workers...", flush=True)
    struct_map: Dict[str, Optional[Tuple[str, str, str, float, bytes]]] = {}
    with mp.Pool(processes=args.workers) as pool:
        for i, (s, res) in enumerate(pool.imap_unordered(_struct_worker, smis, chunksize=512)):
            struct_map[s] = res
            if (i + 1) % 50000 == 0:
                print(f"    featurized {i+1:,}/{len(smis):,} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Stream train.parquet row groups and write peaks.bin & metadata.bin
    print("[2/3] Streaming spectra into peaks.bin + metadata.bin...", flush=True)
    px = open(args.out_dir / "peaks.bin", "wb")
    mx = open(args.out_dir / "metadata.bin", "wb")
    molecules: Dict[str, Tuple[str, str, float, bytes, bool]] = {}
    rows: List[Tuple[str, int, int, int, int, int]] = []
    seen = set()
    rej_struct = rej_prec = rej_peaks = rej_dup = 0

    pf = pq.ParquetFile(args.train_path)
    cols = ["normalized_smiles", "ingest_lib", "instrument_type", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    try:
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            for r in df.itertuples(index=False):
                st = struct_map.get(str(r.normalized_smiles))
                if st is None:
                    rej_struct += 1
                    continue
                key, canonical, formula, mass, packed = st
                prec = float(r.precursor_mz)
                if not np.isfinite(prec) or prec <= 0:
                    rej_prec += 1
                    continue
                pk, length = _parse_peaks(r.ms2_mzs, r.ms2_normalized_intensities, prec)
                if pk is None:
                    rej_peaks += 1
                    continue
                mt, ai = _parse_meta(prec, r.adduct, r.ionization_mode, r.collision_energy_ev)
                digest = hashlib.sha256(key.encode() + pk.tobytes() + mt.tobytes() + bytes([ai])).digest()
                if digest in seen:
                    rej_dup += 1
                    continue
                seen.add(digest)
                is_np_lib = int(str(r.ingest_lib) != "enveda-180")
                is_tims = int("tims" in str(r.instrument_type).lower())
                if key not in molecules:
                    molecules[key] = (canonical, formula, mass, packed, bool(is_np_lib))
                elif is_np_lib and not molecules[key][4]:
                    molecules[key] = (canonical, formula, mass, packed, True)
                pk.tofile(px)
                mt.tofile(mx)
                rows.append((key, length, ai, 0, is_tims, is_np_lib))
            if (rg + 1) % 5 == 0 or rg == pf.num_row_groups - 1:
                print(f"  row_group {rg+1}/{pf.num_row_groups} | accepted={len(rows):,} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        px.close()
        mx.close()

    # 3. Save molecules.parquet, fingerprints_packed.npy, spectra.parquet
    print("[3/3] Building molecules.parquet, fingerprints_packed.npy, spectra.parquet...", flush=True)
    keys = sorted(molecules)
    lookup = {k: i for i, k in enumerate(keys)}
    order = sorted(keys, key=lambda k: hashlib.sha256((str(args.seed) + k).encode()).hexdigest())
    nv = max(2, int(len(keys) * args.val_fraction))
    holdout = set(order[:nv])

    mol_df = pd.DataFrame(
        [(k, molecules[k][0], molecules[k][1], molecules[k][2], "validation" if k in holdout else "train", molecules[k][4]) for k in keys],
        columns=["key", "smiles", "formula", "mass", "split", "is_np_lib"],
    )
    fps_packed = np.stack([np.frombuffer(molecules[k][3], dtype=np.uint8) for k in keys])
    np.save(args.out_dir / "fingerprints_packed.npy", fps_packed)

    spec_df = pd.DataFrame(rows, columns=["key", "length", "adduct_id", "source", "is_timstof", "is_np_lib"])
    spec_df["mol_idx"] = spec_df["key"].map(lookup).astype(np.int32)
    spec_df["split"] = spec_df["key"].map(dict(zip(mol_df["key"], mol_df["split"])))

    mol_df.to_parquet(args.out_dir / "molecules.parquet", index=False)
    spec_df.to_parquet(args.out_dir / "spectra.parquet", index=False)

    total_bytes = sum(p.stat().st_size for p in args.out_dir.iterdir() if p.is_file())
    audit = {
        "spectra": int(len(spec_df)),
        "molecules": int(len(mol_df)),
        "validation_molecules": int(len(holdout)),
        "np_lib_molecules": int(mol_df["is_np_lib"].sum()),
        "rejected": {"struct": rej_struct, "precursor": rej_prec, "peaks": rej_peaks, "dup": rej_dup},
        "cache_gb": round(total_bytes / 1e9, 3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (args.out_dir / ".cache_complete").write_text("ok\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
