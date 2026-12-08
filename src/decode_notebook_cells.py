"""Unpack the lossless lzma/base85 (V66AG) and zlib/base64 (e160) packed cells of a CASMI26 notebook into readable .py files.

    python -m src.decode_notebook_cells submission.ipynb <out_dir>

Packed cells exist only to stay under Kaggle's 1 MB source limit; each one checks a SHA-256 before exec on Kaggle.
"""
import base64
import json
import lzma
import os
import re
import sys
import zlib


def main(nb_path, out):
    os.makedirs(out, exist_ok=True)
    nb = json.load(open(nb_path))
    codes = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for i, c in enumerate(codes):
        body = c
        m = re.search(r"b85decode\('([^']+)'\)", c)
        if m and 'lzma' in c[:400]:
            body = lzma.decompress(base64.b85decode(m.group(1))).decode()
        m2 = re.search(r"_E160_CELL35_Z = '([^']+)'", c)
        if m2:
            body = zlib.decompress(base64.b64decode(m2.group(1))).decode()
        open(os.path.join(out, f'cell{i:02d}.py'), 'w').write(body)
        print(f'cell {i:02d}: {len(c):>7} -> {len(body):>7} chars{"  (unpacked)" if body is not c else ""}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
