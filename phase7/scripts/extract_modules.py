"""Write the pinned helper modules (neural_scores.py, bundle.py, ...) of the 0.531 notebook to a directory.

    python -m src.decode_notebook_cells phase6/base_0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb /tmp/dec
    python phase7/scripts/extract_modules.py /tmp/dec/cell05.py /workspace/mods
"""
import sys
from pathlib import Path

ns = {}
exec(Path(sys.argv[1]).read_text(), ns)
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for name, text in ns['MODULES'].items():
    (out / name).write_text(text)
print(sorted(ns['MODULES']))
