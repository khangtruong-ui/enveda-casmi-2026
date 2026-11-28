"""Tiered exact-mass candidate retrieval (Train + COCONUT/NP + PubChem 106M) & caching."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl

from src.chemistry import (
    FP_PACKED_BYTES,
    N_DESC,
    compute_descriptors,
    compute_multi_fp_packed,
    compute_nl_smarts_flags,
    infer_candidate_neutral_masses,
    smiles_to_mol,
)
from rdkit import Chem

COCO_DIR = Path("/kaggle/working/casmi26_data/coconut")
NP_DIR = Path("/kaggle/working/casmi26_data/np_table")
PUBCHEM_DIR = Path("/kaggle/working/casmi26_data/pubchem")
CACHE_DIR = Path("/kaggle/working/casmi26_work/cache")
RESULTS_DIR = Path("/root/enveda-casmi-2026/results")


def _worker_ik14_chunk(smiles_list: List[str]) -> List[str]:
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append("")
        else:
            try:
                out.append(Chem.MolToInchiKey(m)[:14])
            except Exception:
                out.append("")
    return out


def _worker_featurize_chunk(
    smiles_list: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(smiles_list)
    fps = np.zeros((n, FP_PACKED_BYTES), dtype=np.uint8)
    descs = np.zeros((n, N_DESC), dtype=np.float32)
    nls = np.zeros((n, 12), dtype=np.uint8)
    valid = np.zeros(n, dtype=bool)
    for i, s in enumerate(smiles_list):
        mol = smiles_to_mol(s)
        if mol is None:
            continue
        valid[i] = True
        fps[i] = compute_multi_fp_packed(mol)
        descs[i] = compute_descriptors(mol)
        nls[i] = compute_nl_smarts_flags(mol)
    return valid, fps, descs, nls


class CandidateEngine:
    def __init__(self, include_fold0_in_train: bool = False) -> None:
        t0 = time.time()
        print("Loading candidate databases (Train + COCONUT + NP Table + PubChem 106M mmap)...")

        # Tier 1: Train reference molecules
        mol_df = pd.read_parquet(CACHE_DIR / "mol_table.parquet")
        if not include_fold0_in_train:
            mol_df = mol_df[mol_df["fold"] != 0].copy()
        mol_df = mol_df[mol_df["valid_mol"]].sort_values("exact_mass").reset_index(drop=True)
        self.tr_mass = mol_df["exact_mass"].to_numpy(dtype=np.float64)
        self.tr_ik14 = mol_df["inchikey14"].to_numpy()
        self.tr_smiles = mol_df["smiles"].to_numpy()
        self.tr_mol_idx = mol_df["mol_idx"].to_numpy(dtype=np.int32)

        # Tier 2A: COCONUT 2.0
        coco = pd.read_parquet(COCO_DIR / "coco_candidates.parquet").sort_values("monoisotopic_mass").reset_index(drop=True)
        self.coco_mass = coco["monoisotopic_mass"].to_numpy(dtype=np.float64)
        self.coco_ik14 = coco["inchikey14"].to_numpy()
        self.coco_smiles = coco["smiles"].to_numpy()

        # Tier 2B: Natural Products Knowledge Table
        np_df = pd.read_parquet(NP_DIR / "natural_products.parquet").sort_values("mono_mass").reset_index(drop=True)
        self.np_mass = np_df["mono_mass"].to_numpy(dtype=np.float64)
        self.np_ik14 = np_df["ik14"].to_numpy()
        self.np_smiles = np_df["smiles"].to_numpy()
        self.np_meta: Dict[str, Tuple[int, int, int, int, int, int]] = {}
        for ik, lot, npa, n_org, n_ref, pub, sub in zip(
            np_df["ik14"],
            np_df["in_lotus"].fillna(False),
            np_df["in_npatlas"].fillna(False),
            np_df["n_organisms"].fillna(0),
            np_df["n_references"].fillna(0),
            np_df["pubmed_articles"].fillna(0),
            np_df["pubchem_substances"].fillna(0),
        ):
            self.np_meta[str(ik)] = (int(lot), int(npa), int(n_org), int(n_ref), int(pub), int(sub))

        # Tier 3: PubChem 106M (memmapped)
        self.pc_mass = np.load(PUBCHEM_DIR / "pc_mass.npy", mmap_mode="r")
        self.pc_off = np.load(PUBCHEM_DIR / "pc_off.npy", mmap_mode="r")
        self.pc_smiles = np.load(PUBCHEM_DIR / "pc_smiles.npy", mmap_mode="r")
        print(
            f"Databases loaded in {time.time() - t0:.1f}s: "
            f"Train={len(self.tr_mass):,}, COCONUT={len(self.coco_mass):,}, "
            f"NP={len(self.np_mass):,}, PubChem={len(self.pc_mass):,}"
        )

    def _query_pubchem_raw(
        self, mw: float, ppm: float, max_pc: int
    ) -> Tuple[List[str], np.ndarray]:
        tol = max(mw * ppm * 1e-6, 0.0025)
        lo = int(np.searchsorted(self.pc_mass, mw - tol, side="left"))
        hi = int(np.searchsorted(self.pc_mass, mw + tol, side="right"))
        if hi <= lo:
            return [], np.zeros(0, dtype=np.float64)
        masses = np.asarray(self.pc_mass[lo:hi], dtype=np.float64)
        diffs = np.abs(masses - mw)
        if len(diffs) > max_pc:
            sel = np.argpartition(diffs, max_pc)[:max_pc]
            sel = sel[np.argsort(diffs[sel])]
        else:
            sel = np.argsort(diffs)
        smis: List[str] = []
        sel_masses = np.zeros(len(sel), dtype=np.float64)
        for j, idx_rel in enumerate(sel):
            idx = lo + int(idx_rel)
            s = bytes(self.pc_smiles[self.pc_off[idx] : self.pc_off[idx + 1]]).decode("utf-8", errors="ignore")
            smis.append(s)
            sel_masses[j] = float(masses[idx_rel])
        return smis, sel_masses

    def retrieve_for_molecules(
        self,
        mol_meta: pd.DataFrame,
        ppm_tier12: float = 15.0,
        ppm_tier3: float = 10.0,
        max_pc_per_query: int = 600,
        split_name: str = "val",
        evaluate_true: bool = False,
    ) -> Dict[str, float]:
        t0 = time.time()
        # Group spectra per molecule_id -> median neutral mass + fallback masses if needed
        grouped = mol_meta.groupby("molecule_id", sort=False)
        mol_ids: List[str] = []
        query_masses: List[float] = []
        true_iks: Dict[str, str] = {}

        for mid, grp in grouped:
            mol_ids.append(str(mid))
            query_masses.append(float(np.median(grp["neutral_mass"].to_numpy())))
            if evaluate_true and "true_ik14" in grp.columns:
                true_iks[str(mid)] = str(grp["true_ik14"].iloc[0])

        n_q = len(mol_ids)
        print(f"[{split_name}] Retrieving candidates for {n_q:,} molecules (Tier12=±{ppm_tier12}ppm, Tier3=±{ppm_tier3}ppm, max_pc={max_pc_per_query})...")

        # Collect Tier 1 + Tier 2 immediately (already have IK14!), and gather raw PubChem SMILES for parallel IK14
        per_q_t12: List[Dict[str, Tuple[str, float, int, int, int]]] = []
        raw_pc_smis: List[str] = []
        raw_pc_qidx: List[int] = []
        raw_pc_mass: List[float] = []

        for qi, mw in enumerate(query_masses):
            cand_map: Dict[str, Tuple[str, float, int, int, int]] = {}
            # Value: (smiles, cand_mass, in_train_ref, in_coconut, in_np_table)
            tol12 = max(mw * ppm_tier12 * 1e-6, 0.003)

            # Tier 1: Train
            lo = int(np.searchsorted(self.tr_mass, mw - tol12, side="left"))
            hi = int(np.searchsorted(self.tr_mass, mw + tol12, side="right"))
            for idx in range(lo, hi):
                ik = str(self.tr_ik14[idx])
                cand_map[ik] = (str(self.tr_smiles[idx]), float(self.tr_mass[idx]), 1, 0, int(ik in self.np_meta))

            # Tier 2A: COCONUT
            lo = int(np.searchsorted(self.coco_mass, mw - tol12, side="left"))
            hi = int(np.searchsorted(self.coco_mass, mw + tol12, side="right"))
            for idx in range(lo, hi):
                ik = str(self.coco_ik14[idx])
                if ik in cand_map:
                    s, m, t1, _, npt = cand_map[ik]
                    cand_map[ik] = (s, m, t1, 1, npt)
                else:
                    cand_map[ik] = (str(self.coco_smiles[idx]), float(self.coco_mass[idx]), 0, 1, int(ik in self.np_meta))

            # Tier 2B: NP Table
            lo = int(np.searchsorted(self.np_mass, mw - tol12, side="left"))
            hi = int(np.searchsorted(self.np_mass, mw + tol12, side="right"))
            for idx in range(lo, hi):
                ik = str(self.np_ik14[idx])
                if ik in cand_map:
                    s, m, t1, ic, _ = cand_map[ik]
                    cand_map[ik] = (s, m, t1, ic, 1)
                else:
                    cand_map[ik] = (str(self.np_smiles[idx]), float(self.np_mass[idx]), 0, 0, 1)

            per_q_t12.append(cand_map)

            # Tier 3: PubChem raw
            pc_smis, pc_ms = self._query_pubchem_raw(mw, ppm_tier3, max_pc_per_query)
            if len(pc_smis) < 25 and len(cand_map) < 25:
                pc_smis, pc_ms = self._query_pubchem_raw(mw, 25.0, max_pc_per_query)
            raw_pc_smis.extend(pc_smis)
            raw_pc_qidx.extend([qi] * len(pc_smis))
            raw_pc_mass.extend(pc_ms.tolist())

        # Parallel IK14 computation for raw PubChem SMILES
        print(f"[{split_name}] Computing IK14 for {len(raw_pc_smis):,} raw PubChem hits across 4 workers...")
        chunk_sz = max(1, (len(raw_pc_smis) + 31) // 32)
        chunks = [raw_pc_smis[i : i + chunk_sz] for i in range(0, len(raw_pc_smis), chunk_sz)]
        pc_iks: List[str] = []
        with mp.Pool(processes=4) as pool:
            for res in pool.map(_worker_ik14_chunk, chunks):
                pc_iks.extend(res)

        # Merge PubChem hits into per_q dicts (deduplicating strictly by IK14 per query)
        per_q_rows: List[Tuple[int, str, str, float, int, int, int, int]] = []
        unique_cand_smiles: Dict[str, str] = {}  # ik14 -> canonical/representative smiles

        # First insert PubChem into per_q maps
        per_q_pc_flags: List[set] = [set() for _ in range(n_q)]
        for qi, smi, ik, pm in zip(raw_pc_qidx, raw_pc_smis, pc_iks, raw_pc_mass):
            if not ik:
                continue
            per_q_pc_flags[qi].add(ik)
            cmap = per_q_t12[qi]
            if ik not in cmap:
                cmap[ik] = (smi, pm, 0, 0, int(ik in self.np_meta))

        # Flatten edges & collect unique IK14s for featurization
        for qi, cmap in enumerate(per_q_t12):
            mw = query_masses[qi]
            pc_set = per_q_pc_flags[qi]
            for ik, (smi, cmass, in_tr, in_coco, in_np) in cmap.items():
                in_pc = int(ik in pc_set)
                delta_ppm = 1e6 * (cmass - mw) / max(mw, 1e-6)
                per_q_rows.append((qi, ik, smi, delta_ppm, in_tr, in_coco, in_np, in_pc))
                if ik not in unique_cand_smiles:
                    unique_cand_smiles[ik] = smi

        u_iks = list(unique_cand_smiles.keys())
        u_smis = [unique_cand_smiles[k] for k in u_iks]
        print(f"[{split_name}] Featurizing {len(u_iks):,} unique candidate IK14s across 4 workers...")

        f_chunk = max(1, (len(u_smis) + 31) // 32)
        f_chunks = [u_smis[i : i + f_chunk] for i in range(0, len(u_smis), f_chunk)]
        fps_list, descs_list, nls_list, valid_list = [], [], [], []
        with mp.Pool(processes=4) as pool:
            for v, fp, d, nl in pool.map(_worker_featurize_chunk, f_chunks):
                valid_list.append(v)
                fps_list.append(fp)
                descs_list.append(d)
                nls_list.append(nl)

        u_valid = np.concatenate(valid_list)
        u_fps = np.concatenate(fps_list, axis=0)
        u_descs = np.concatenate(descs_list, axis=0)
        u_nls = np.concatenate(nls_list, axis=0)

        ik_to_cidx = {ik: i for i, ik in enumerate(u_iks) if u_valid[i]}

        # Build compact candidate edges dataframe
        valid_edges = [r for r in per_q_rows if r[1] in ik_to_cidx]
        edges_df = pd.DataFrame(
            {
                "q_idx": np.array([r[0] for r in valid_edges], dtype=np.int32),
                "cand_idx": np.array([ik_to_cidx[r[1]] for r in valid_edges], dtype=np.int32),
                "delta_ppm": np.array([r[3] for r in valid_edges], dtype=np.float32),
                "in_train_ref": np.array([r[4] for r in valid_edges], dtype=np.int8),
                "in_coconut": np.array([r[5] for r in valid_edges], dtype=np.int8),
                "in_np_table": np.array([r[6] for r in valid_edges], dtype=np.int8),
                "in_pubchem": np.array([r[7] for r in valid_edges], dtype=np.int8),
            }
        )

        # Save NP knowledge table metadata arrays aligned to u_iks
        n_u = len(u_iks)
        np_feat = np.zeros((n_u, 6), dtype=np.float32)
        for i, ik in enumerate(u_iks):
            if ik in self.np_meta:
                np_feat[i] = self.np_meta[ik]

        cand_table = pd.DataFrame(
            {
                "cand_idx": np.arange(n_u, dtype=np.int32),
                "inchikey14": u_iks,
                "smiles": u_smis,
                "valid": u_valid,
            }
        )
        queries_df = pd.DataFrame(
            {
                "q_idx": np.arange(n_q, dtype=np.int32),
                "molecule_id": mol_ids,
                "query_neutral_mass": query_masses,
            }
        )
        if evaluate_true:
            queries_df["true_ik14"] = [true_iks[m] for m in mol_ids]

        prefix = CACHE_DIR / f"cand_{split_name}"
        queries_df.to_parquet(f"{prefix}_queries.parquet", index=False)
        cand_table.to_parquet(f"{prefix}_table.parquet", index=False)
        edges_df.to_parquet(f"{prefix}_edges.parquet", index=False)
        np.save(f"{prefix}_fps_packed.npy", u_fps)
        np.save(f"{prefix}_desc.npy", u_descs)
        np.save(f"{prefix}_nl.npy", u_nls)
        np.save(f"{prefix}_np_meta.npy", np_feat)

        stats: Dict[str, float] = {
            "n_queries": n_q,
            "n_unique_candidates": int(u_valid.sum()),
            "n_edges": len(edges_df),
            "mean_candidates_per_query": round(len(edges_df) / max(1, n_q), 1),
            "elapsed_sec": round(time.time() - t0, 1),
        }

        if evaluate_true:
            q_true_hits = {
                "train_only": 0,
                "coco_or_np": 0,
                "pubchem": 0,
                "full_pool_all": 0,
                "full_pool_5ppm": 0,
                "full_pool_10ppm": 0,
            }
            edge_by_q = edges_df.groupby("q_idx")
            for qi in range(n_q):
                t_ik = true_iks[mol_ids[qi]]
                if qi not in edge_by_q.groups:
                    continue
                sub = edge_by_q.get_group(qi)
                c_iks = [u_iks[c] for c in sub["cand_idx"].to_numpy()]
                hits = [j for j, ik in enumerate(c_iks) if ik == t_ik]
                if not hits:
                    continue
                row = sub.iloc[hits[0]]
                q_true_hits["full_pool_all"] += 1
                if abs(float(row["delta_ppm"])) <= 5.0:
                    q_true_hits["full_pool_5ppm"] += 1
                if abs(float(row["delta_ppm"])) <= 10.0:
                    q_true_hits["full_pool_10ppm"] += 1
                if row["in_train_ref"]:
                    q_true_hits["train_only"] += 1
                if row["in_coconut"] or row["in_np_table"]:
                    q_true_hits["coco_or_np"] += 1
                if row["in_pubchem"]:
                    q_true_hits["pubchem"] += 1

            for k, v in q_true_hits.items():
                stats[f"recall_{k}"] = round(v / max(1, n_q), 4)

        print(f"[{split_name}] Candidate stats:", json.dumps(stats))
        return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pc-val", type=int, default=600)
    parser.add_argument("--max-pc-test", type=int, default=1500)
    args = parser.parse_args()

    val_meta = pd.read_parquet(CACHE_DIR / "val_panel_meta.parquet")
    test_meta = pd.read_parquet(CACHE_DIR / "test_meta.parquet")

    # Val Panel: strictly exclude Fold 0 from Train reference tier!
    eng_val = CandidateEngine(include_fold0_in_train=False)
    val_stats = eng_val.retrieve_for_molecules(
        val_meta,
        ppm_tier12=15.0,
        ppm_tier3=10.0,
        max_pc_per_query=args.max_pc_val,
        split_name="val",
        evaluate_true=True,
    )

    # Test Set: include ALL Folds 0..4 in Train reference tier!
    eng_test = CandidateEngine(include_fold0_in_train=True)
    test_stats = eng_test.retrieve_for_molecules(
        test_meta,
        ppm_tier12=15.0,
        ppm_tier3=10.0,
        max_pc_per_query=args.max_pc_test,
        split_name="test",
        evaluate_true=False,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"val_panel": val_stats, "test_set": test_stats}
    with open(RESULTS_DIR / "candidate_recall.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved candidate recall stats -> {RESULTS_DIR / 'candidate_recall.json'}")


if __name__ == "__main__":
    main()
