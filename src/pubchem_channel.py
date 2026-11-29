"""PubChem 106M + delta/growth supplement candidate retrieval, popularity priors, and gated merge."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

_SK_CACHE: Dict[str, str] = {}


@dataclass
class PriorConfig:
    lam_pop: float = 0.25
    w_lsid: float = 1.0
    w_lpmid: float = 1.0
    w_np: float = 1.0
    w_lotus: float = 0.5
    w_lsyn: float = 0.0
    w_bio_src: float = 0.0  # bits: 1=spec, 2=metab, 4=np, 8=chebi, 16=lmsd


@dataclass
class MergeConfig:
    lib_tau: float = 0.90
    rel_th: float = 600.0
    s_promo: float = 5.5
    pop_promo: float = 4.0
    s_early: float = 4.5
    agg_slots: Tuple[int, ...] = (2, 4, 6, 8, 10)
    gentle_slots: Tuple[int, ...] = (4, 8, 12, 16, 20)
    max_k: int = 25


def compute_prior_vector(
    lsid: np.ndarray,
    lpmid: np.ndarray,
    np_flag: np.ndarray,
    lotus_refs: np.ndarray,
    lsynonyms: np.ndarray,
    src_mask: np.ndarray,
    cfg: PriorConfig,
) -> np.ndarray:
    pop = cfg.w_lsid * np.asarray(lsid, np.float32) + cfg.w_lpmid * np.asarray(lpmid, np.float32)
    if cfg.w_np != 0.0:
        pop = pop + cfg.w_np * (np.asarray(np_flag) > 0).astype(np.float32)
    if cfg.w_lotus != 0.0:
        pop = pop + cfg.w_lotus * np.log1p(np.asarray(lotus_refs, np.float64)).astype(np.float32)
    if cfg.w_lsyn != 0.0:
        pop = pop + cfg.w_lsyn * np.asarray(lsynonyms, np.float32)
    if cfg.w_bio_src != 0.0:
        bio = ((np.asarray(src_mask, np.int64) & 31) > 0).astype(np.float32)
        pop = pop + cfg.w_bio_src * bio
    return pop


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _decode_ik14_array(arr) -> np.ndarray:
    raw = np.asarray(arr)
    out = np.empty(len(raw), dtype=object)
    for i, x in enumerate(raw):
        if isinstance(x, (bytes, np.bytes_)):
            out[i] = x.decode("ascii", errors="ignore").strip("\x00")
        else:
            out[i] = str(x)
    return out


class PubChemChannel:
    """Mass-window PubChem retrieval with FingerprintIndex GPU scoring or ECFP4+Pop fallback."""

    def __init__(
        self,
        pop_dir: str | Path,
        bits: np.ndarray,
        pool_keys: Set[str],
        device: str = "cuda",
        fp_index_dir: Optional[str | Path] = None,
    ) -> None:
        self.pop_dir = Path(pop_dir)
        self.bits = np.asarray(bits, dtype=np.int64)
        self.nbits = len(self.bits)
        self.pool_keys = set(pool_keys)
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        fi_mod = _load_module_from_path("pc_fingerprint_index", self.pop_dir / "fingerprint_index.py")
        self.view = fi_mod.CandidateView(self.pop_dir)
        fp_probe = (Path(fp_index_dir) / "fingerprints-000.bin") if fp_index_dir else (self.pop_dir / "fingerprints-000.bin")
        self.has_fp_shards = fp_probe.is_file()
        if self.has_fp_shards:
            # Resolve real directory so FingerprintIndex._path never rejects external symlinked shards
            fp_root = fp_probe.resolve().parent
            self.fp_index = fi_mod.FingerprintIndex(fp_root, collection="pubchem")
        else:
            self.fp_index = None

        # Precompute ECFP4 bit positions within the 10,226-bit space
        self.sel_ecfp4 = np.where(self.bits < 4096)[0]
        self.raw_ecfp4 = self.bits[self.sel_ecfp4]

    def _unpack_gpu_score(self, fp_packed: np.ndarray, z: np.ndarray, chunk: int = 8192) -> np.ndarray:
        """Compute fp @ z accurately on GPU (or CPU) from little-endian or big-endian packed uint8."""
        n = len(fp_packed)
        if n == 0:
            return np.zeros(0, np.float32)
        # FingerprintIndex view='public' uses bitorder='big' (matching np.packbits default)
        if self.device == "cuda":
            z_t = torch.as_tensor(z, dtype=torch.float32, device="cuda")
            shifts = torch.arange(7, -1, -1, device="cuda", dtype=torch.uint8)
            out = np.empty(n, dtype=np.float32)
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                pk = torch.as_tensor(np.ascontiguousarray(fp_packed[s:e]), device="cuda", dtype=torch.uint8)
                bits = ((pk.unsqueeze(-1) >> shifts) & 1).reshape(e - s, -1)[:, : self.nbits].float()
                out[s:e] = (bits @ z_t).cpu().numpy()
            return out
        bits = np.unpackbits(fp_packed, axis=1)[:, : self.nbits].astype(np.float32)
        return (bits @ z.astype(np.float32)).astype(np.float32)

    def _ecfp4_partial_scores(
        self,
        smiles_list: Sequence[str],
        z_ecfp4: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        from casmi import chem

        r = chem._rdkit()
        Chem = r["Chem"]
        gen = chem._fp_gens()["ecfp4"]
        n = len(smiles_list)
        E = np.zeros((n, len(self.raw_ecfp4)), dtype=np.float32)
        ok = np.zeros(n, dtype=bool)
        for i, s in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(str(s))
            if mol is None:
                continue
            arr = gen.GetFingerprintAsNumPy(mol)
            E[i] = arr[self.raw_ecfp4]
            ok[i] = True
        sc = E @ z_ecfp4.astype(np.float32)
        sc[~ok] = -1e9
        return sc, ok

    def fetch_window_metadata(self, target_mass: float, ppm: float = 10.0, fallback_ppm: float = 25.0) -> dict:
        fields = ("lsid", "lpmid", "np", "lotus_refs", "lsynonyms", "src_mask", "ik14")
        hits = self.view.window(target_mass, ppm=ppm, fields=fields, smiles=True)
        if len(hits["mass"]) == 0 and fallback_ppm > ppm:
            hits = self.view.window(target_mass, ppm=fallback_ppm, fields=fields, smiles=True)
        # Convert masked arrays safely to zero-filled numeric arrays
        out = {
            "mass": hits["mass"].astype(np.float64),
            "origin": hits["origin"].astype(np.uint8),
            "source_row": hits["source_row"].astype(np.int64),
            "smiles": hits["smiles"],
            "ik14": _decode_ik14_array(hits["ik14"].filled(b"")),
            "lsid": np.asarray(hits["lsid"].filled(0.0), dtype=np.float32),
            "lpmid": np.asarray(hits["lpmid"].filled(0.0), dtype=np.float32),
            "np": np.asarray(hits["np"].filled(0), dtype=np.uint8),
            "lotus_refs": np.asarray(hits["lotus_refs"].filled(0), dtype=np.int32),
            "lsynonyms": np.asarray(hits["lsynonyms"].filled(0.0), dtype=np.float32),
            "src_mask": np.asarray(hits["src_mask"].filled(0), dtype=np.int64),
        }
        return out

    def shortlist_and_score(
        self,
        target_mass: float,
        z_vec: np.ndarray,
        ppm: float = 10.0,
        fallback_ppm: float = 25.0,
        n1_full: int = 5000,
        n1_ecfp: int = 400,
        union_pop: int = 200,
        max_ecfp_scan: int = 3000,
        prior_cfg: Optional[PriorConfig] = None,
        return_cache_payload: bool = False,
    ) -> Tuple[dict, Optional[dict]]:
        """Score the mass window and return a compact scored candidate table (plus optional cache payload)."""
        from casmi import chem

        prior_cfg = prior_cfg or PriorConfig()
        hits = self.fetch_window_metadata(target_mass, ppm=ppm, fallback_ppm=fallback_ppm)
        n_win = len(hits["mass"])
        if n_win == 0:
            empty = dict(
                n_win=0,
                smiles=np.empty(0, dtype=object),
                ik14=np.empty(0, dtype=object),
                sk=np.empty(0, dtype=object),
                formula=np.empty(0, dtype=object),
                mass=np.empty(0, dtype=np.float64),
                fz=np.empty(0, dtype=np.float32),
                lsid=np.empty(0, dtype=np.float32),
                lpmid=np.empty(0, dtype=np.float32),
                np=np.empty(0, dtype=np.uint8),
                lotus_refs=np.empty(0, dtype=np.int32),
                lsynonyms=np.empty(0, dtype=np.float32),
                src_mask=np.empty(0, dtype=np.int64),
            )
            return empty, (empty if return_cache_payload else None)

        pop_raw = compute_prior_vector(
            hits["lsid"], hits["lpmid"], hits["np"], hits["lotus_refs"], hits["lsynonyms"], hits["src_mask"], prior_cfg
        )

        if self.has_fp_shards:
            # Full-window exact FingerprintIndex path (used on Kaggle when 69 GB .bin shards are mounted)
            tier_mask = hits["origin"] == 0
            fz = np.full(n_win, -np.inf, dtype=np.float32)
            formulas = np.empty(n_win, dtype=object)
            formulas[:] = ""
            if tier_mask.any():
                tier_rows = hits["source_row"][tier_mask]
                n_tier = len(tier_rows)
                tier_fz = np.empty(n_tier, dtype=np.float32)
                tier_fm: List[str] = []
                # Chunk FingerprintIndex reads so huge mass windows stay well under RAM budget
                for s in range(0, n_tier, 16384):
                    e = min(s + 16384, n_tier)
                    packed, fm_bytes, status = self.fp_index.get(tier_rows[s:e], view="public")
                    cfz = self._unpack_gpu_score(packed, z_vec)
                    cfz[status != 0] = -np.inf
                    tier_fz[s:e] = cfz
                    tier_fm.extend(b.decode("ascii", errors="ignore").strip("\x00") for b in fm_bytes)
                fz[tier_mask] = tier_fz
                formulas[tier_mask] = tier_fm
            supp_idx = np.flatnonzero(~tier_mask)
            for idx in supp_idx:
                s = str(hits["smiles"][idx])
                rfp = chem.raw_fingerprint(s)
                p = chem.mol_props(s)
                if rfp is not None and p is not None:
                    f = rfp[self.bits].astype(np.float32)
                    fz[idx] = float(f @ z_vec)
                    formulas[idx] = p[0]

            ok_idx = np.flatnonzero(np.isfinite(fz))
            if len(ok_idx) > n1_full:
                # Take top n1_full by fz union top union_pop by popularity prior
                top_fz = ok_idx[np.argpartition(-fz[ok_idx], n1_full - 1)[:n1_full]]
                k_pop = min(union_pop, len(ok_idx))
                top_pop = ok_idx[np.argpartition(-pop_raw[ok_idx], k_pop - 1)[:k_pop]]
                short = np.union1d(top_fz, top_pop)
            else:
                short = ok_idx
            fp_packed_short = None
        else:
            # Local fallback without 69 GB .bin shards: union of top-pop + ECFP4 pass-1 shortlist
            # Cap ECFP4 scan to top max_ecfp_scan by (pop_raw + random tiebreak) if window is huge
            if n_win > max_ecfp_scan:
                # Always keep top 1000 by pop_raw + random sample of remainder up to max_ecfp_scan
                k_keep_pop = min(1000, n_win)
                pop_idx = np.argpartition(-pop_raw, k_keep_pop - 1)[:k_keep_pop]
                rem_mask = np.ones(n_win, dtype=bool)
                rem_mask[pop_idx] = False
                rem_idx = np.flatnonzero(rem_mask)
                rng = np.random.default_rng(42)
                take = min(max_ecfp_scan - len(pop_idx), len(rem_idx))
                samp = rng.choice(rem_idx, size=take, replace=False) if take > 0 else np.empty(0, dtype=np.int64)
                scan_idx = np.concatenate([pop_idx, samp])
            else:
                scan_idx = np.arange(n_win, dtype=np.int64)

            scan_smiles = [hits["smiles"][i] for i in scan_idx]
            sc_ecfp4, ok_scan = self._ecfp4_partial_scores(scan_smiles, z_vec[self.sel_ecfp4])
            valid_pos = np.flatnonzero(ok_scan)
            if len(valid_pos) == 0:
                short = np.empty(0, dtype=np.int64)
            else:
                k1 = min(n1_ecfp, len(valid_pos))
                top_e = valid_pos[np.argpartition(-sc_ecfp4[valid_pos], k1 - 1)[:k1]]
                k_p = min(union_pop, len(valid_pos))
                top_p = valid_pos[np.argpartition(-pop_raw[scan_idx[valid_pos]], k_p - 1)[:k_p]]
                short = scan_idx[np.union1d(top_e, top_p)]

            # Full 10,226-bit fingerprints on the shortlist
            valid_short = []
            fps_list = []
            formulas_list = []
            for idx in short:
                s = str(hits["smiles"][idx])
                rfp = chem.raw_fingerprint(s)
                p = chem.mol_props(s)
                if rfp is None or p is None:
                    continue
                valid_short.append(idx)
                fps_list.append(rfp[self.bits].astype(np.uint8))
                formulas_list.append(p[0])
            short = np.asarray(valid_short, dtype=np.int64)
            if len(short):
                fp_mat = np.stack(fps_list, axis=0)
                fp_packed_short = np.packbits(fp_mat, axis=1)
                fz_short = self._unpack_gpu_score(fp_packed_short, z_vec)
                formulas_short = np.asarray(formulas_list, dtype=object)
            else:
                fp_packed_short = np.zeros((0, (self.nbits + 7) // 8), dtype=np.uint8)
                fz_short = np.empty(0, dtype=np.float32)
                formulas_short = np.empty(0, dtype=object)

        if self.has_fp_shards:
            fz_short = fz[short]
            formulas_short = formulas[short]

        table = dict(
            n_win=int(n_win),
            smiles=np.asarray([hits["smiles"][i] for i in short], dtype=object),
            ik14=hits["ik14"][short],
            formula=formulas_short,
            mass=hits["mass"][short],
            fz=fz_short.astype(np.float32),
            lsid=hits["lsid"][short],
            lpmid=hits["lpmid"][short],
            np=hits["np"][short],
            lotus_refs=hits["lotus_refs"][short],
            lsynonyms=hits["lsynonyms"][short],
            src_mask=hits["src_mask"][short],
        )
        if return_cache_payload:
            payload = dict(table)
            if fp_packed_short is not None:
                payload["fp_packed"] = fp_packed_short
            return table, payload
        return table, None

    def rank_shortlist(
        self,
        table: dict,
        z_vec: Optional[np.ndarray] = None,
        prior_cfg: Optional[PriorConfig] = None,
        exclude_keys: Optional[Set[str]] = None,
        truth_key: Optional[str] = None,
        top_k: int = 25,
        compute_sk: bool = True,
    ) -> dict:
        """Rank a PubChem shortlist (fresh or cached) with standardized f.z + popularity prior."""
        from casmi import chem

        prior_cfg = prior_cfg or PriorConfig()
        excl = self.pool_keys if exclude_keys is None else exclude_keys
        n = len(table["smiles"])
        if n == 0:
            return dict(smiles=[], keys=[], formulas=[], scores=[], fz_top=None, top_sc=None, top_pop=0.0, n_win=table.get("n_win", 0))

        if z_vec is not None and "fp_packed" in table:
            fz = self._unpack_gpu_score(table["fp_packed"], z_vec)
        else:
            fz = table["fz"]

        ok = np.isfinite(fz)
        if not ok.any():
            return dict(smiles=[], keys=[], formulas=[], scores=[], fz_top=None, top_sc=None, top_pop=0.0, n_win=table.get("n_win", 0))

        f = fz[ok].astype(np.float64)
        mu, sd = f.mean(), f.std()
        z_score = (f - mu) / (sd + 1e-9)
        pop = compute_prior_vector(
            table["lsid"][ok],
            table["lpmid"][ok],
            table["np"][ok],
            table["lotus_refs"][ok],
            table["lsynonyms"][ok],
            table["src_mask"][ok],
            prior_cfg,
        )
        sc = z_score + prior_cfg.lam_pop * pop.astype(np.float64)

        order = np.argsort(-sc, kind="stable")
        ik14_ok = table["ik14"][ok]
        smi_ok = table["smiles"][ok]
        form_ok = table["formula"][ok]

        # Fast-path: check plain ik14 first, then compute canonical tautomer score_key only for top survivors
        out_smi, out_keys, out_form, out_sc = [], [], [], []
        seen: Set[str] = set()
        fz_top = None
        top_sc = None
        top_pop = 0.0

        for j in order:
            ik = str(ik14_ok[j])
            smi = str(smi_ok[j])
            if compute_sk:
                sk = _SK_CACHE.get(smi)
                if sk is None:
                    sk = chem.score_key(smi) or ik
                    _SK_CACHE[smi] = sk
            else:
                sk = ik
            if not sk or sk in seen:
                continue
            seen.add(sk)
            is_excl = (sk in excl or ik in excl) and (truth_key is None or (sk != truth_key and ik != truth_key))
            if is_excl:
                continue
            if top_sc is None:
                top_sc = float(sc[j])
                top_pop = float(pop[j])
            if fz_top is None or float(f[j]) > fz_top:
                fz_top = float(f[j])
            out_smi.append(smi)
            out_keys.append(sk)
            out_form.append(str(form_ok[j]))
            out_sc.append(float(sc[j]))
            if len(out_smi) >= top_k:
                break

        return dict(
            smiles=out_smi,
            keys=out_keys,
            formulas=out_form,
            scores=out_sc,
            fz_top=fz_top,
            top_sc=top_sc,
            top_pop=top_pop,
            n_win=int(table.get("n_win", n)),
        )


def _interleave(base_items: List[dict], pc_items: List[dict], slots: Tuple[int, ...], max_k: int = 25) -> List[dict]:
    bk = {x["key"] for x in base_items}
    pcs = [x for x in pc_items if x["key"] not in bk]
    out: List[dict] = []
    bi, pj = 0, 0
    slot_set = set(slots)
    for pos in range(1, max_k + 1):
        if pos in slot_set and pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
        elif bi < len(base_items):
            out.append(base_items[bi])
            bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj])
            pj += 1
    return out[:max_k]


def merge_main_and_pubchem(
    main_items: List[dict],
    pc_res: dict,
    lib_max: float,
    best_pool_fz: float,
    cfg: Optional[MergeConfig] = None,
) -> List[dict]:
    """Merge ranked Main Pool candidates (with optional generated derivatives) and PubChem proposals."""
    cfg = cfg or MergeConfig()
    if not pc_res["smiles"] or lib_max >= cfg.lib_tau:
        return main_items[: cfg.max_k]

    pc_items = [
        dict(smiles=s, key=k, formula=f, score=sc, source="pubchem")
        for s, k, f, sc in zip(pc_res["smiles"], pc_res["keys"], pc_res["formulas"], pc_res["scores"])
    ]
    fz_top = pc_res["fz_top"]
    rel = (fz_top - best_pool_fz) if (fz_top is not None and np.isfinite(best_pool_fz)) else 1e9
    top_sc = pc_res["top_sc"] if pc_res["top_sc"] is not None else -1e9
    top_pop = pc_res["top_pop"]

    if top_sc > cfg.s_promo and top_pop >= cfg.pop_promo:
        fallback = cfg.agg_slots if rel > cfg.rel_th else cfg.gentle_slots
        usual = _interleave(main_items, pc_items, fallback, max_k=cfg.max_k)
        lead = pc_items[0]
        return ([lead] + [x for x in usual if x["key"] != lead["key"]])[: cfg.max_k]

    if top_sc > cfg.s_early or rel > cfg.rel_th:
        return _interleave(main_items, pc_items, cfg.agg_slots, max_k=cfg.max_k)

    return _interleave(main_items, pc_items, cfg.gentle_slots, max_k=cfg.max_k)
