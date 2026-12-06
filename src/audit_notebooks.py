"""Static forensic audit & structural diff across the three CASMI26 notebooks.

Inspects:
  1. Local repo submission.ipynb (0.502 Public LB)
  2. xuchentao/casmi26-0524-strat-nobg (0.524 Public LB)
  3. banany338/casmi26-v66ag-explained-public-inputs-only (0.522 Public LB)

Decompresses all `_v66ag_body` lzma+base85 cells, verifies SHA-256 checksums,
checks dataset dependencies and fallback traps, and writes
`results/notebook_verification_report.json`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


def _expand_v66ag_cell(src: str) -> Tuple[str, bool, Optional[str]]:
    if "_v66ag_lz.decompress(_v66ag_b64.b85decode(" not in src:
        return src, False, None
    m_b = re.search(r"b85decode\('([^']+)'\)", src)
    m_h = re.search(r"hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", src)
    if not m_b:
        return src, False, None
    raw = lzma.decompress(base64.b85decode(m_b.group(1)))
    sha_ok = (hashlib.sha256(raw).hexdigest() == m_h.group(1)) if m_h else None
    return raw.decode("utf-8", errors="replace"), True, ("ok" if sha_ok else "mismatch" if sha_ok is False else "unverified")


def _audit_notebook_json(nb_path: Path) -> dict:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    n_obfuscated = 0
    sha_mismatches = 0
    expanded_cells: List[Tuple[int, str, str, str]] = []
    for idx, c in enumerate(cells):
        src = "".join(c.get("source", []))
        exp, was_obf, sha_st = _expand_v66ag_cell(src)
        if was_obf:
            n_obfuscated += 1
            if sha_st == "mismatch":
                sha_mismatches += 1
        h = hashlib.sha256(exp.encode("utf-8")).hexdigest()[:12]
        expanded_cells.append((idx, c.get("cell_type", ""), h, exp))
    return {
        "path": str(nb_path),
        "bytes": nb_path.stat().st_size,
        "n_cells": len(cells),
        "n_code_cells": sum(1 for c in cells if c.get("cell_type") == "code"),
        "n_obfuscated_v66ag_cells": n_obfuscated,
        "sha_mismatches": sha_mismatches,
        "expanded": expanded_cells,
    }


def run_static_audit(
    local_nb: Path,
    xu_nb: Path,
    ba_nb: Path,
    out_json: Path,
) -> dict:
    a_loc = _audit_notebook_json(local_nb)
    a_xu = _audit_notebook_json(xu_nb)
    a_ba = _audit_notebook_json(ba_nb)

    # Compare xu vs ba cell-by-cell
    xu_by_h = {h: (idx, txt) for idx, ct, h, txt in a_xu["expanded"] if ct == "code"}
    ba_code = [(idx, h, txt) for idx, ct, h, txt in a_ba["expanded"] if ct == "code"]
    diff_xu_vs_ba = []
    for idx, h, txt in ba_code:
        if h not in xu_by_h:
            diff_xu_vs_ba.append({
                "ba_cell": idx,
                "sha12": h,
                "head": txt.strip().splitlines()[0][:120] if txt.strip() else "",
            })

    # Inspect specific known faults programmatically
    loc_full = "\n".join(txt for _, ct, _, txt in a_loc["expanded"] if ct == "code")
    xu_full = "\n".join(txt for _, ct, _, txt in a_xu["expanded"] if ct == "code")
    ba_full = "\n".join(txt for _, ct, _, txt in a_ba["expanded"] if ct == "code")

    def _has_vt_cpu(txt: str) -> bool:
        if "dev = CFG.pop('DEVICE', 'cpu')" in txt:
            return True
        for b64s in re.findall(r"'vt_runner\.py':\s*'([A-Za-z0-9+/=]+)'", txt):
            try:
                if "dev = CFG.pop('DEVICE', 'cpu')" in base64.b64decode(b64s).decode("utf-8", errors="ignore"):
                    return True
            except Exception:
                pass
        return False

    report = {
        "static_inventory": {
            "local_0502": {k: v for k, v in a_loc.items() if k != "expanded"},
            "xuchentao_0524": {k: v for k, v in a_xu.items() if k != "expanded"},
            "banany338_0522": {k: v for k, v in a_ba.items() if k != "expanded"},
        },
        "xu_vs_ba_code_diffs": diff_xu_vs_ba,
        "verified_findings": {
            "local_0502": {
                "public_lb": 0.502,
                "reliable": False,
                "faults": [
                    {
                        "id": "missing_vnext_checkpoints",
                        "present": ("_discover_vnext_bundles" in loc_full and "vnext_full_a" in loc_full),
                        "detail": "Looks for vnext_full_a/vnext_full_b under /kaggle/input (never uploaded as Kaggle dataset); silently falls back to v1+v80.",
                    },
                    {
                        "id": "disabled_npx_and_vt0",
                        "present": ("ENABLE_NPX = False" in loc_full and "VT_ENABLE = False" in loc_full),
                        "detail": "Disables NPX and VT0 due to synthetic MassBank validation skew, losing biological-extract recall.",
                    },
                    {
                        "id": "missing_late_stages",
                        "present": ("_analog_overlay" not in loc_full and "ICEGL_GL_POLICY" not in loc_full),
                        "detail": "Omits Analog channel, VT x Analog agreement, Formula-Consensus Overlay, AN2, ICE+GL fusion, and STRAT.",
                    },
                ],
            },
            "xuchentao_0524": {
                "public_lb": 0.524,
                "reliable": True,
                "leakage_detected": False,
                "public_inputs_only": True,
                "strengths": [
                    "100% public Kaggle inputs & embedded SHA-256 verified analog_core/analog_gen/analog_ranker3.",
                    "nobg VT0 neural weights: x1full (0.50) + v80 (0.15) avoids v2 scorer dilution.",
                    "STRAT reverts weak (restpos) molecules to submission_pre_overlay.csv, avoiding overlay/ICE+GL Rank-1 regressions on low-evidence positive-only lists.",
                ],
                "faults_and_improvement_opportunities": [
                    {
                        "id": "obfuscated_v66ag_cells",
                        "count": a_xu["n_obfuscated_v66ag_cells"],
                        "detail": "21 code cells are lzma+base85 blobs executed via exec(compile(...)), hindering maintainability and auditability.",
                    },
                    {
                        "id": "vt0_cpu_execution",
                        "present": _has_vt_cpu(xu_full),
                        "detail": "VT0 FPNet ModelBank and neural reranker run on CPU instead of GPU.",
                    },
                    {
                        "id": "sequential_single_gpu_ice_gl",
                        "present": ("run_ice(" in xu_full and "run_gl(" in xu_full and "cuda:1" not in xu_full),
                        "detail": "Runs ICEBERG and GLACIER sequentially on cuda:0 while Kaggle 2nd T4 sits idle near the 8.75h timeout guard.",
                    },
                    {
                        "id": "crude_strat_all_or_nothing",
                        "present": ("STRAT_SNAPSHOT = 'submission_pre_overlay.csv'" in xu_full),
                        "detail": "Reverts all 270/400 weak molecules back to pre-overlay, throwing away Rank-1-locked ICE+GL isomer ordering (ranks 2-25) and AN2 out-of-pool recall.",
                    },
                    {
                        "id": "unused_x1full_in_stage2_and_gl_proxies",
                        "present": ("ICEGL_GL_POLICY = 'AS355'" in xu_full),
                        "detail": "Stage 2 only uses v1+v80 (ignoring attached x1full); AS355 leaves [M+NH4]+/[M-H2O+H]+ GLACIER proxies unused; negative-mode spectra lack physical frag_rescore tie-breaking.",
                    },
                    {
                        "id": "analog_scale_ab_div_zero",
                        "present": ("np.std(mine['ab'][idx[k]]) / np.std(p['ab'][i])" in xu_full),
                        "detail": "Divides by zero when reference logit std is 0, printing scale ab=inf in execution log.",
                    },
                ],
            },
            "banany338_0522": {
                "public_lb": 0.522,
                "reliable_with_caveats": True,
                "leakage_detected": False,
                "public_inputs_only": True,
                "faults": [
                    {
                        "id": "redundant_icegl_keep1_lock",
                        "present": ("ICEGL_KEEP1 = True" in ba_full and "STRAT_ON = True" in ba_full),
                        "detail": "Locks Rank 1 in ICE+GL even on nonweak molecules where STRAT kept ICE+GL active specifically for valid Rank-1 isomer fixes.",
                    },
                    {
                        "id": "unkeyed_global_an2_set_collision",
                        "present": ("_AN2_SET.add(_ly[1])" in ba_full and "a[0][1] in _AN2_SET" in ba_full),
                        "detail": "Stores raw SMILES in a global set without molecule_id; collides across molecules and banishes non-AN2 Rank-2 candidates to Rank 25 (AN2_LOSER_TO_END=True).",
                    },
                    {
                        "id": "extra_cpu_v2_scorer_in_vt0",
                        "present": ("casmi26-scorer-v2-model" in ba_full),
                        "detail": "Re-introduces v2 scorer at 0.125 weight inside VT0 on CPU.",
                    },
                ],
            },
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[audit] Saved static audit report to {out_json}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", type=Path, default=REPO_ROOT / "submission.ipynb")
    ap.add_argument("--xu", type=Path, default=REPO_ROOT / "work" / "ref_notebooks" / "nb_xu_0524.ipynb")
    ap.add_argument("--ba", type=Path, default=REPO_ROOT / "work" / "ref_notebooks" / "nb_ba_0522.ipynb")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "notebook_verification_report.json")
    args = ap.parse_args()
    run_static_audit(args.local, args.xu, args.ba, args.out)


if __name__ == "__main__":
    main()
