"""Evaluation metrics and deduplication utilities for CASMI 2026 (MRR@25)."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def deduplicate_by_ik14(
    smiles_list: Sequence[str],
    ik14_list: Optional[Sequence[str]] = None,
    max_k: int = 25,
) -> Tuple[List[str], List[str]]:
    """Preserve ranked order while deduplicating candidates by 14-char InChIKey."""
    if ik14_list is None:
        from src.chemistry import smiles_to_ik14

        ik14_list = [smiles_to_ik14(s) or "" for s in smiles_list]

    seen = set()
    out_smiles: List[str] = []
    out_ik14: List[str] = []
    for smi, ik14 in zip(smiles_list, ik14_list):
        if not ik14 or not smi:
            continue
        if ik14 in seen:
            continue
        seen.add(ik14)
        out_smiles.append(smi)
        out_ik14.append(ik14)
        if len(out_smiles) >= max_k:
            break
    return out_smiles, out_ik14


def evaluate_predictions(
    pred_ik14_dict: Dict[str, Sequence[str]],
    true_ik14_dict: Dict[str, str],
    ks: Iterable[int] = (1, 5, 10, 25),
    max_k: int = 25,
) -> Dict[str, float]:
    """Compute MRR@25 and Recall@K over molecule_ids."""
    ks_tuple = tuple(sorted(ks))
    n = len(true_ik14_dict)
    if n == 0:
        out = {f"recall@{k}": 0.0 for k in ks_tuple}
        out[f"mrr@{max_k}"] = 0.0
        out["n_molecules"] = 0
        return out

    mrr_sum = 0.0
    hits = {k: 0 for k in ks_tuple}

    for mol_id, true_ik in true_ik14_dict.items():
        preds = pred_ik14_dict.get(mol_id, ())
        # Deduplicate while preserving order up to max_k
        seen = set()
        deduped: List[str] = []
        for ik in preds:
            if not ik or ik in seen:
                continue
            seen.add(ik)
            deduped.append(ik)
            if len(deduped) >= max_k:
                break

        rank = None
        for idx, ik in enumerate(deduped, start=1):
            if ik == true_ik:
                rank = idx
                break

        if rank is not None:
            mrr_sum += 1.0 / rank
            for k in ks_tuple:
                if rank <= k:
                    hits[k] += 1

    res: Dict[str, float] = {f"mrr@{max_k}": mrr_sum / n}
    for k in ks_tuple:
        res[f"recall@{k}"] = hits[k] / n
    res["n_molecules"] = int(n)
    return res


def _self_test() -> None:
    true_map = {
        "m1": "AAAAAAAAAAAAAA",
        "m2": "BBBBBBBBBBBBBB",
        "m3": "CCCCCCCCCCCCCC",
        "m4": "DDDDDDDDDDDDDD",
        "m5": "EEEEEEEEEEEEEE",
    }
    pred_map = {
        "m1": ["AAAAAAAAAAAAAA", "X"],  # rank 1 -> 1.0
        "m2": ["X1", "X1", "BBBBBBBBBBBBBB"],  # dup X1 removed -> rank 2 -> 0.5
        "m3": [f"Z{i}" for i in range(24)] + ["CCCCCCCCCCCCCC"],  # rank 25 -> 0.04
        "m4": [f"Z{i}" for i in range(25)] + ["DDDDDDDDDDDDDD"],  # rank 26 -> 0.0
        "m5": [],  # missing -> 0.0
    }
    res = evaluate_predictions(pred_map, true_map)
    expected_mrr = (1.0 + 0.5 + 0.04 + 0.0 + 0.0) / 5.0
    assert abs(res["mrr@25"] - expected_mrr) < 1e-9, f"Expected {expected_mrr}, got {res['mrr@25']}"
    assert abs(res["recall@1"] - 0.2) < 1e-9
    assert abs(res["recall@5"] - 0.4) < 1e-9
    assert abs(res["recall@25"] - 0.6) < 1e-9

    dedup_smi, dedup_ik = deduplicate_by_ik14(
        ["s1", "s2", "s3"], ["IK1", "IK1", "IK2"], max_k=25
    )
    assert dedup_smi == ["s1", "s3"] and dedup_ik == ["IK1", "IK2"]
    print("metrics.py self-test PASSED:", res)


if __name__ == "__main__":
    _self_test()
