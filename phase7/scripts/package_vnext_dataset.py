"""Package trained vNext-A/B runs into a Kaggle dataset folder (bundle API of sanpier/casmi-spectrum-model-v1).

    python phase7/scripts/package_vnext_dataset.py --a <run_a_dir> --b <run_b_dir> --out /workspace/vnext_ds \
        --id khangtruong1108/casmi26-vnext-scorers-p7

Layout: <out>/vnext_a/{model.py, features.py, config.json, vnext_model.pt, training_result.json}, same for vnext_b.
The checkpoint is renamed to vnext_model.pt and config_used.json is NOT shipped, so no 'final_model.pt' glob in the
0.531 pipeline (_seed_folders, find_bundle, the e160 cell) can pick these bundles up by accident.
Then (outward-facing, private dataset): kaggle datasets create -p <out>   (or `kaggle datasets version -p <out> -m ...`)
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--id', required=True)
    ap.add_argument('--ckpt', default='best_validation_model.pt')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for tag, src in (('vnext_a', Path(a.a)), ('vnext_b', Path(a.b))):
        d = out / tag
        d.mkdir(exist_ok=True)
        for f in ('model.py', 'features.py', 'config.json'):
            shutil.copy2(src / f, d / f)
        shutil.copy2(src / a.ckpt, d / 'vnext_model.pt')
        if (src / 'training_result.json').is_file():
            shutil.copy2(src / 'training_result.json', d / 'training_result.json')
        manifest[tag] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(d.iterdir())}
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2))
    (out / 'dataset-metadata.json').write_text(json.dumps({
        'title': a.id.split('/')[1], 'id': a.id, 'licenses': [{'name': 'CC0-1.0'}],
        'description': 'vNext-A/B CASMI26 spectrum-structure scorers trained from scratch on the competition '
                       'train.parquet only (no external pretrained weights). Bundle API of sanpier/casmi-spectrum-model-v1.'},
        indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
