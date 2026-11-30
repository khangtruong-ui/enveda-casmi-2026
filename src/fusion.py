"""Metric-identity Two-Engine RRF Fusion, Engine-2 Rank-2 Insert, and Simulator Routing."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def dedup_items_by_key(items: Sequence[dict]) -> List[dict]:
    seen = set()
    out: List[dict] = []
    for it in items:
        k = it.get("key")
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def rrf_fuse_lists(
    lists_with_weights: Sequence[Tuple[Sequence[dict], float]],
    k: float = 3.0,
    max_n: int = 60,
    depth_per_list: Optional[int] = None,
) -> List[dict]:
    """Reciprocal-Rank Fusion strictly on official metric 2D identity (`key`)."""
    scores: Dict[str, float] = {}
    best_item: Dict[str, dict] = {}
    ranks_by_src: Dict[str, List[int]] = {}

    n_src = len(lists_with_weights)
    for src_idx, (items, w) in enumerate(lists_with_weights):
        dedup = dedup_items_by_key(items)
        if depth_per_list is not None:
            dedup = dedup[:depth_per_list]
        for r_idx, it in enumerate(dedup, start=1):
            key = it["key"]
            scores[key] = scores.get(key, 0.0) + float(w) / (float(k) + float(r_idx))
            if key not in best_item:
                best_item[key] = dict(it)
                ranks_by_src[key] = [10**6] * n_src
            ranks_by_src[key][src_idx] = r_idx

    ordered_keys = sorted(
        scores.keys(),
        key=lambda ky: (-scores[ky], tuple(ranks_by_src[ky])),
    )
    out: List[dict] = []
    for ky in ordered_keys[:max_n]:
        it = dict(best_item[ky])
        it["score"] = float(scores[ky])
        out.append(it)
    return out


def apply_rank2_insert(
    fused_items: List[dict],
    e2_items: Sequence[dict],
    lib_max: float,
    lib_tau: float = 0.90,
) -> List[dict]:
    """Insert Engine-2 Rank-1 into Rank-2 if lib_max < lib_tau and E2 top-1 != fused top-1."""
    if lib_max >= lib_tau or len(fused_items) < 2 or not e2_items:
        return fused_items
    e2_top = e2_items[0]
    if e2_top["key"] == fused_items[0]["key"]:
        return fused_items
    # Preserve rank 1, place e2_top at rank 2, keep rest in order
    rest = [it for it in fused_items[1:] if it["key"] != e2_top["key"]]
    # Ensure e2_top carries a sensible monotonic score for downstream formula reranking if needed
    item2 = dict(e2_top)
    item2["score"] = 0.5 * (float(fused_items[0]["score"]) + float(fused_items[1]["score"]))
    return [fused_items[0], item2] + rest


def build_n1a_proxy_raw_df(raw_df) -> object:
    """Rebuild [M+NH4]+ and [M-H2O+H]+ spectra as [M+H]+ proxies for GLACIER N1A/N1-challenger."""
    import pandas as pd

    PROTON = 1.00727645217
    NH4_D = 18.03382555318
    H2O_loss_D = -17.00328823157  # [M-H2O+H]+ delta

    # Only build proxies for molecules that have NO native [M+H]+ spectrum
    has_mh = set(raw_df.loc[raw_df["adduct"] == "[M+H]+", "molecule_id"].astype(str))
    sub = raw_df[(~raw_df["molecule_id"].astype(str).isin(has_mh)) & raw_df["adduct"].isin(["[M+NH4]+", "[M-H2O+H]+"])].copy()
    if len(sub) == 0:
        return sub.iloc[0:0]

    new_precs = []
    for prec, ad in zip(sub["precursor_mz"].to_numpy(dtype=np.float64), sub["adduct"].astype(str)):
        if ad == "[M+NH4]+":
            new_precs.append(float(prec - (NH4_D - PROTON)))
        else:
            new_precs.append(float(prec - (H2O_loss_D - PROTON)))
    sub["precursor_mz"] = new_precs
    sub["adduct"] = "[M+H]+"
    sub["ionization_mode"] = "positive"
    return sub


def rerank_with_simulators(
    items: List[dict],
    gl_fuse,
    gl_scores: Dict[str, Optional[float]],
    ice_scores: Dict[str, Optional[float]],
    gl_proxy_scores: Optional[Dict[str, Optional[float]]] = None,
    mode: str = "n1_challenger",
    lam_gl: float = 0.50,
    lam_ice: float = 0.50,
    top_n: int = 40,
    use_rank_base_score: bool = True,
    lib_max: float = 0.0,
    lib_lock_tau: float = 0.90,
) -> List[dict]:
    """Within-formula simulator reranking with strict library-hit lock & routing."""
    if len(items) < 2 or lib_max >= lib_lock_tau:
        return items

    smis = [it["smiles"] for it in items]
    keys = [it["key"] for it in items]
    formulas = [it.get("formula", "") for it in items]
    if use_rank_base_score:
        base_scores = [1.0 / (3.0 + float(i + 1)) for i in range(len(items))]
    else:
        base_scores = [float(it.get("score", 1.0 / (3.0 + i + 1))) for i, it in enumerate(items)]

    def _has_cov(sc_dict: Dict[str, Optional[float]]) -> bool:
        if not sc_dict:
            return False
        return sum(
            1
            for s, k in zip(smis[:top_n], keys[:top_n])
            if ((sc_dict.get(s) is not None and math.isfinite(sc_dict.get(s)))
                or (sc_dict.get(k) is not None and math.isfinite(sc_dict.get(k))))
        ) >= 2

    has_gl = _has_cov(gl_scores)
    has_ice = _has_cov(ice_scores)
    has_glp = _has_cov(gl_proxy_scores or {})

    if mode == "gl_ice_avg":
        dicts, lams = [gl_scores, ice_scores], [lam_gl, lam_ice]
    elif mode == "gl_first_ice_fb":
        if has_gl:
            dicts, lams = [gl_scores], [lam_gl]
        elif has_ice:
            dicts, lams = [ice_scores], [lam_ice]
        else:
            return items
    elif mode == "n1a":
        if has_gl:
            dicts, lams = [gl_scores], [lam_gl]
        elif has_ice:
            dicts, lams = [ice_scores], [lam_ice]
        elif has_glp:
            dicts, lams = [gl_proxy_scores], [lam_gl]
        else:
            return items
    elif mode == "n1_challenger":
        if has_gl:
            dicts, lams = [gl_scores], [lam_gl]
        elif has_ice and has_glp:
            dicts, lams = [gl_proxy_scores, ice_scores], [lam_gl, lam_ice]
        elif has_ice:
            dicts, lams = [ice_scores], [lam_ice]
        elif has_glp:
            dicts, lams = [gl_proxy_scores], [lam_gl]
        else:
            return items
    else:
        raise ValueError(f"Unknown simulator routing mode: {mode}")

    ord_idx = gl_fuse.rerank_multi(
        smis,
        keys,
        base_scores,
        formulas,
        dicts,
        lams,
        top_n=top_n,
    )
    return [items[i] for i in ord_idx]
