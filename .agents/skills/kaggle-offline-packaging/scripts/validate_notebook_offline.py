"""Validate offline Kaggle readiness, size limits, AST syntax, and cleanliness of submission.ipynb."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import nbformat

KAGGLE_MAX_BYTES = 1_048_576
FORBIDDEN_LITERALS = ("/workspace/", "/root/", "/dev/shm/", "massbank_no_val")


def validate_notebook(nb_path: Path, allow_obfuscated: bool = False) -> dict:
    raw_bytes = nb_path.stat().st_size
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    code_cells = 0
    obf_cells = 0
    has_preflight = False
    forbidden_hits = []

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        code_cells += 1
        src = cell.source
        ast.parse(src)
        if "_v66ag_lz.decompress" in src:
            obf_cells += 1
        if "REQUIRED_SOURCES" in src or "verify_kaggle_inputs" in src:
            has_preflight = True
        for bad in FORBIDDEN_LITERALS:
            if bad in src:
                forbidden_hits.append((idx, bad))

    errors = []
    if raw_bytes >= KAGGLE_MAX_BYTES:
        errors.append(f"Notebook size {raw_bytes} >= Kaggle 1 MB limit ({KAGGLE_MAX_BYTES})")
    if not allow_obfuscated and obf_cells > 0:
        errors.append(f"Found {obf_cells} obfuscated _v66ag_lz cells")
    if not has_preflight:
        errors.append("Missing Cell 1 pre-flight Kaggle input verification")
    if forbidden_hits:
        errors.append(f"Forbidden local path literals found: {forbidden_hits}")

    report = {
        "notebook": str(nb_path),
        "bytes": raw_bytes,
        "under_1mb": raw_bytes < KAGGLE_MAX_BYTES,
        "total_cells": len(nb.cells),
        "code_cells": code_cells,
        "obfuscated_cells": obf_cells,
        "has_preflight_verify": has_preflight,
        "forbidden_hits": forbidden_hits,
        "passed": len(errors) == 0,
        "errors": errors,
    }
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate offline Kaggle notebook packaging.")
    ap.add_argument("notebook", type=Path, help="Path to .ipynb file.")
    ap.add_argument("--allow-obfuscated", action="store_true")
    args = ap.parse_args()
    validate_notebook(args.notebook, allow_obfuscated=args.allow_obfuscated)


if __name__ == "__main__":
    main()
