#!/bin/bash
# Mirror every input of the 0.531 notebook into /kaggle/input for a local run.
# Large datasets are fetched FILE BY FILE (download -> unzip -> delete zip), so peak extra disk is about the largest
# single file (~6 GB), not a whole dataset zip (the PubChem prior is 80 GB uncompressed).
# Needs ~110 GB for inputs alone; see phase6/README.md for the full disk budget.
# Usage: bash phase6/scripts/fetch_kaggle_inputs.sh phase6/base_0531/kernel-metadata.json
set -u
HERE=$(dirname "$(realpath "$0")")
META=$(realpath "${1:-phase6/base_0531/kernel-metadata.json}")
BIG_GB=${BIG_GB:-2}
mkdir -p /kaggle/input /kaggle/working && cd /kaggle/input
C=enveda-CASMI26-molecule-id-mass-spectra; mkdir -p $C
for f in sample_submission.csv test.parquet train.parquet; do
  [ -f $C/$f ] || { kaggle competitions download $C -f $f -p $C -q && (cd $C && [ -f $f.zip ] && unzip -o -q $f.zip && rm -f $f.zip); }
done
python3 - "$META" "$BIG_GB" <<'PY' | while read -r mode d files; do
import json, sys
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
meta, big = json.load(open(sys.argv[1])), float(sys.argv[2]) * 1e9
for d in meta['dataset_sources']:
    fs, tok = [], None
    while True:
        r = api.dataset_list_files(d, page_token=tok, page_size=200); fs += r.files
        tok = getattr(r, 'next_page_token', None)
        if not tok: break
    size = sum(int(f.total_bytes or 0) for f in fs)
    print('perfile' if size > big else 'whole', d, '|'.join(f.name for f in fs) if size > big else '-')
PY
  slug=${d#*/}; mkdir -p "$slug"
  if [ "$mode" = whole ]; then
    kaggle datasets download "$d" -p "$slug" --unzip -q >/dev/null 2>&1 && echo "ok $d" && continue
    # The whole-dataset endpoint can 404 while per-file downloads still work (seen 2026-12-08 on
    # dmitriigluzdov/casmi26-fold-safe-fpnet, listed with size 0), so fall back to file by file.
    echo "whole-zip FAIL $d -> per file"; mode=perfile
    files=$(python3 -c "
from kaggle.api.kaggle_api_extended import KaggleApi
a=KaggleApi(); a.authenticate(); fs=[]; t=None
while True:
    r=a.dataset_list_files('$d', page_token=t, page_size=200); fs+=r.files; t=getattr(r,'next_page_token',None)
    if not t: break
print('|'.join(f.name for f in fs))")
  fi
  if [ "$mode" = perfile ]; then
    IFS='|' read -ra FS <<< "$files"
    for f in "${FS[@]}"; do
      [ -e "$slug/$f" ] && continue
      dir=$(dirname "$slug/$f"); mkdir -p "$dir"
      kaggle datasets download "$d" -f "$f" -p "$dir" -q >/dev/null 2>&1 || { echo "FAIL $d/$f"; continue; }
      z="$dir/$(basename "$f").zip"; [ -f "$z" ] && unzip -o -q "$z" -d "$dir" && rm -f "$z"
    done
    python3 "$HERE/fix_input_layout.py" --fix "$d"   # CLI 2.x can nest per-file downloads one level too deep
    echo "ok $d (per file)"
  fi
done
for k in $(python3 -c "import json,sys;print(' '.join(json.load(open('$META')).get('kernel_sources',[])))"); do
  s=${k#*/}; mkdir -p "$s"; kaggle kernels output "$k" -p "$s" >/dev/null 2>&1 && echo "ok kernel $k" || echo "FAIL kernel $k"
done
df -h /kaggle | tail -1
echo FETCH_DONE
