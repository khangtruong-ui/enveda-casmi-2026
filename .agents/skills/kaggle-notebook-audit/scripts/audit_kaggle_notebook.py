"""Pull and forensically audit one or two Kaggle notebooks and their execution logs."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _kaggle_auth() -> str:
    kj = Path.home() / ".kaggle" / "kaggle.json"
    creds = json.loads(kj.read_text(encoding="utf-8"))
    return base64.b64encode(f"{creds['username']}:{creds['key']}".encode()).decode()


def _get_json(url: str, auth: str) -> dict:
    req = urllib.request.Request(
        url, headers={"Authorization": f"Basic {auth}", "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def expand_cell(src: str) -> Tuple[str, bool, Optional[bool]]:
    if "_v66ag_lz.decompress(_v66ag_b64.b85decode(" not in src:
        return src, False, None
    m_b = re.search(r"b85decode\('([^']+)'\)", src)
    m_h = re.search(r"hexdigest\(\)\s*==\s*'([0-9a-f]{64})'", src)
    if not m_b:
        return src, False, None
    raw = lzma.decompress(base64.b85decode(m_b.group(1)))
    sha_ok = (hashlib.sha256(raw).hexdigest() == m_h.group(1)) if m_h else None
    return raw.decode("utf-8", errors="replace"), True, sha_ok


def audit_slug(slug: str, auth: str) -> dict:
    owner, kernel = slug.split("/", 1)
    pulled = _get_json(
        f"https://www.kaggle.com/api/v1/kernels/pull?userName={owner}&kernelSlug={kernel}",
        auth,
    )
    meta = pulled.get("metadata", {})
    nb = json.loads(pulled["blob"]["source"])

    cells_info = []
    n_obf, sha_bad = 0, 0
    full_code: List[str] = []
    for idx, c in enumerate(nb.get("cells", [])):
        src = "".join(c.get("source", []))
        exp, was_obf, sha_ok = expand_cell(src)
        if was_obf:
            n_obf += 1
            if sha_ok is False:
                sha_bad += 1
        h = hashlib.sha256(exp.encode("utf-8")).hexdigest()[:12]
        if c.get("cell_type") == "code":
            full_code.append(exp)
        cells_info.append(
            {
                "idx": idx,
                "type": c.get("cell_type"),
                "obfuscated": was_obf,
                "sha_ok": sha_ok,
                "hash12": h,
                "chars": len(exp),
                "head": exp.strip().splitlines()[0][:100] if exp.strip() else "",
            }
        )

    code_blob = "\n".join(full_code)
    vt_cpu = "dev = CFG.pop('DEVICE', 'cpu')" in code_blob
    if not vt_cpu:
        for b64s in re.findall(r"'vt_runner\.py':\s*'([A-Za-z0-9+/=]+)'", code_blob):
            try:
                if "dev = CFG.pop('DEVICE', 'cpu')" in base64.b64decode(b64s).decode("utf-8", errors="ignore"):
                    vt_cpu = True
                    break
            except Exception:
                pass
    flags = {
        "vt0_cpu_default": vt_cpu,
        "sequential_ice_gl": ("run_ice(" in code_blob and "run_gl(" in code_blob and "cuda:1" not in code_blob),
        "unkeyed_an2_set": ("_AN2_SET.add(" in code_blob and "a[0][1] in _AN2_SET" in code_blob),
        "icegl_keep1_lock": ("ICEGL_KEEP1 = True" in code_blob),
        "npx_disabled": ("ENABLE_NPX = False" in code_blob),
        "vt_disabled": ("VT_ENABLE = False" in code_blob),
        "private_vnext_discover": ("_discover_vnext_bundles" in code_blob),
    }

    log_warnings: List[str] = []
    try:
        out = _get_json(
            f"https://www.kaggle.com/api/v1/kernels/output?userName={owner}&kernelSlug={kernel}",
            auth,
        )
        log_str = out.get("log", "")
        if log_str:
            for ev in json.loads(log_str):
                for line in ev.get("data", "").splitlines():
                    low = line.lower()
                    if any(w in low for w in ("error", "traceback", "failed", "fallback", "unavailable", "scale ab=inf")):
                        log_warnings.append(line.strip()[:180])
    except Exception as exc:
        log_warnings.append(f"Could not fetch execution log: {exc}")

    return {
        "slug": slug,
        "title": meta.get("title"),
        "datasets": meta.get("datasetDataSources", []),
        "kernels": meta.get("kernelDataSources", []),
        "n_cells": len(cells_info),
        "n_obfuscated": n_obf,
        "sha_mismatches": sha_bad,
        "static_flags": flags,
        "log_warnings": log_warnings[:40],
        "cells": cells_info,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Forensic audit for Kaggle CASMI26 notebooks.")
    ap.add_argument("--slug", required=True, help="Primary Kaggle kernel slug (owner/kernel).")
    ap.add_argument("--compare-slug", default=None, help="Optional second kernel slug to diff code cells against.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args()

    auth = _kaggle_auth()
    res: Dict[str, object] = {"primary": audit_slug(args.slug, auth)}
    if args.compare_slug:
        sec = audit_slug(args.compare_slug, auth)
        res["secondary"] = sec
        p_hashes = {c["hash12"] for c in res["primary"]["cells"] if c["type"] == "code"}  # type: ignore[index]
        res["secondary_unique_code_cells"] = [
            c for c in sec["cells"] if c["type"] == "code" and c["hash12"] not in p_hashes
        ]
    txt = json.dumps(res, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
        print(f"Wrote audit to {args.out}")
    else:
        print(txt)


if __name__ == "__main__":
    main()
