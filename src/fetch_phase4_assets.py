"""Resumable, disk-safe Phase-4 asset downloader & Kaggle input mirror builder.

Storage split (prevents ENOSPC on 32 GB `/` overlay while using 23 GB `/dev/shm`):
  - /dev/shm/casmi_data/  (~19.6 GB): competition parquet/csv, pubchem-popularity-prior (non-.bin), vt0/vtlp/vtpid
  - /workspace/casmi_assets/ (~11 GB): repro-assets (selective), fold-safe-fpnet, extlibs, scorers, panels, v80 output
  - /workspace/kaggle_input/: clean symlink mirror matching Kaggle's /kaggle/input layout
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import time
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
SHM_ROOT = Path("/dev/shm/casmi_data")
ASSET_ROOT = Path("/workspace/casmi_assets")
KAGGLE_MIRROR = Path("/workspace/kaggle_input")


def _load_kaggle_auth() -> Tuple[str, str]:
    kj = Path.home() / ".kaggle" / "kaggle.json"
    if not kj.is_file():
        raise FileNotFoundError(f"Missing {kj}")
    d = json.loads(kj.read_text())
    return d["username"], d["key"]


def _session() -> requests.Session:
    user, key = _load_kaggle_auth()
    s = requests.Session()
    token = base64.b64encode(f"{user}:{key}".encode()).decode()
    s.headers.update({"Authorization": f"Basic {token}", "User-Agent": "casmi26-phase4-fetcher/1.0"})
    return s


def _download_stream(s: requests.Session, url: str, dest: Path, expected_bytes: Optional[int] = None) -> None:
    if dest.is_file():
        if expected_bytes is not None and expected_bytes == 0:
            return
        if dest.stat().st_size > 0 and (expected_bytes is None or expected_bytes <= 0 or dest.stat().st_size == expected_bytes):
            return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(6):
        try:
            with s.get(url, stream=True, timeout=180, allow_redirects=True) as r:
                if r.status_code == 429:
                    wait_s = int(r.headers.get("Retry-After", 15 * (attempt + 1)))
                    print(f"    [429] rate-limited, sleeping {wait_s}s...", flush=True)
                    time.sleep(wait_s)
                    continue
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            # Check if response is a single-file zip wrapper from Kaggle API
            with open(tmp, "rb") as f:
                magic = f.read(4)
            if magic == b"PK\x03\x04" and not dest.name.endswith((".zip", ".whl", ".whl.ice", ".pt", ".pth", ".ckpt", ".npz")):
                with zipfile.ZipFile(tmp, "r") as zf:
                    names = [n for n in zf.namelist() if not n.endswith("/")]
                    if len(names) == 1 and Path(names[0]).name == dest.name:
                        with zf.open(names[0]) as src, open(dest, "wb") as dst:
                            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                        tmp.unlink(missing_ok=True)
                    else:
                        # File itself is a zip-formatted artifact (.pt, .ckpt, .npz, etc.)
                        tmp.replace(dest)
            else:
                tmp.replace(dest)
            return
        except Exception as e:
            tmp.unlink(missing_ok=True)
            if attempt == 5:
                raise RuntimeError(f"Failed downloading {url} -> {dest}: {e}") from e
            time.sleep(3.0 * (attempt + 1))


def download_dataset_zip(s: requests.Session, slug: str, target_dir: Path, exclude_fn=None) -> None:
    """Download a dataset as a single zip (1 API request, avoids 429) and extract selectively."""
    owner, ds = slug.split("/")
    marker = target_dir / ".download_complete"
    if marker.is_file():
        print(f"  [skip] {slug} (complete)", flush=True)
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir.parent / f"_{ds}.zip"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{ds}"
    print(f"  [dl-zip] {slug} -> {target_dir}", flush=True)
    try:
        _download_stream(s, url, zip_path, expected_bytes=None)
    except RuntimeError as e:
        if "404" in str(e):
            print(f"  [fallback-files] {slug} (zip 404 -> per-file download)", flush=True)
            flist = list_dataset_files(s, slug)
            download_dataset_files(s, slug, target_dir, flist, max_workers=2)
            marker.write_text("ok\n")
            return
        raise
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if exclude_fn is not None and exclude_fn(info.filename):
                continue
            out_p = target_dir / info.filename
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.is_file() and out_p.stat().st_size == info.file_size:
                continue
            with zf.open(info) as src, open(out_p, "wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
    zip_path.unlink(missing_ok=True)
    marker.write_text("ok\n")


def list_dataset_files(s: requests.Session, slug: str) -> List[dict]:
    owner, ds = slug.split("/")
    files: List[dict] = []
    tok = None
    while True:
        params = {"pageSize": 200}
        if tok:
            params["pageToken"] = tok
        r = s.get(f"https://www.kaggle.com/api/v1/datasets/list/{owner}/{ds}", params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        files.extend(data.get("datasetFiles", []))
        tok = data.get("nextPageToken")
        if not tok:
            break
    return files


def download_dataset_files(
    s: requests.Session,
    slug: str,
    target_dir: Path,
    files: List[dict],
    max_workers: int = 4,
) -> None:
    owner, ds = slug.split("/")
    target_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for f in files:
        name = f["name"]
        sz = int(f.get("totalBytes") or 0)
        dest = target_dir / name
        if dest.is_file() and dest.stat().st_size > 0 and (sz <= 0 or dest.stat().st_size == sz):
            continue
        q = urllib.parse.urlencode({"fileName": name})
        url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{ds}?{q}"
        todo.append((url, dest, sz))
    if not todo:
        print(f"  [skip] {slug}: all {len(files)} files already present at {target_dir}", flush=True)
        return
    print(f"  [dl] {slug}: {len(todo)}/{len(files)} files -> {target_dir}", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_download_stream, s, u, d, sz) for u, d, sz in todo]
        done = 0
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 20 == 0 or done == len(todo):
                print(f"    {slug}: {done}/{len(todo)}", flush=True)


def download_competition(s: requests.Session, comp_slug: str, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    r = s.get(f"https://www.kaggle.com/api/v1/competitions/data/list/{comp_slug}", timeout=60)
    r.raise_for_status()
    data = r.json()
    files = data if isinstance(data, list) else data.get("files", [])
    for f in files:
        name = f["name"]
        sz = int(f.get("totalBytes") or 0)
        dest = target_dir / name
        if dest.is_file() and dest.stat().st_size > 0 and (sz <= 0 or dest.stat().st_size == sz):
            print(f"  [skip] comp/{name}", flush=True)
            continue
        url = f"https://www.kaggle.com/api/v1/competitions/data/download/{comp_slug}/{name}"
        print(f"  [dl] comp/{name} ({sz / 1e9:.3f} GB) -> {dest}", flush=True)
        _download_stream(s, url, dest, sz)


def download_kernel_output(s: requests.Session, owner: str, slug: str, target_dir: Path, prefixes: Tuple[str, ...]) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    r = s.get(
        "https://www.kaggle.com/api/v1/kernels/output",
        params={"userName": owner, "kernelSlug": slug},
        timeout=60,
    )
    r.raise_for_status()
    files = r.json().get("files", [])
    selected = [f for f in files if any(f["fileName"].startswith(p) for p in prefixes)]
    print(f"  [dl] kernel output {owner}/{slug}: {len(selected)} files -> {target_dir}", flush=True)
    for f in selected:
        fn = f["fileName"]
        dest = target_dir / fn
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        url = f.get("url")
        if not url:
            q = urllib.parse.urlencode({"userName": owner, "kernelSlug": slug, "fileName": fn})
            url = f"https://www.kaggle.com/api/v1/kernels/output/download?{q}"
        _download_stream(s, url, dest, None)


def pull_reference_notebooks(s: requests.Session, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("khangtruong1108", "casmi26-parent-spectrum-evidence-layer-by-layer", "nb_0512.ipynb"),
        ("popwenman", "casmi26-scorer-train-v80", "nb_v80.py"),
        ("kozykappa", "casmi26-lb-0-520-v66ag-overlay-ice-gl", "nb_0520_kozy.ipynb"),
        ("dennis6886", "casmi26-parent-spectrum-reranking", "nb_dennis_tail.ipynb"),
    ]
    for owner, slug, fname in specs:
        dest = out_dir / fname
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        r = s.get(
            "https://www.kaggle.com/api/v1/kernels/pull",
            params={"userName": owner, "kernelSlug": slug},
            timeout=60,
        )
        r.raise_for_status()
        src = r.json()["blob"]["source"]
        dest.write_text(src, encoding="utf-8")
        print(f"  [saved] {dest} ({len(src)} chars)", flush=True)


def _symlink_force(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()

    s = _session()
    SHM_ROOT.mkdir(parents=True, exist_ok=True)
    ASSET_ROOT.mkdir(parents=True, exist_ok=True)
    KAGGLE_MIRROR.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, str] = {}

    # 1. Competition data -> /dev/shm/casmi_data/competition
    print("[1/6] Competition files -> /dev/shm/casmi_data/competition", flush=True)
    comp_dir = SHM_ROOT / "competition"
    download_competition(s, "enveda-CASMI26-molecule-id-mass-spectra", comp_dir)
    paths["competition"] = str(comp_dir)

    # 2. PubChem popularity prior (NO .bin!) -> /dev/shm/casmi_data/casmi26-pubchem-popularity-prior
    print("[2/6] PubChem popularity prior (non-.bin) -> /dev/shm", flush=True)
    pop_slug = "dmitriigluzdov/casmi26-pubchem-popularity-prior"
    pop_files = [f for f in list_dataset_files(s, pop_slug) if not f["name"].endswith(".bin")]
    pop_dir = SHM_ROOT / "casmi26-pubchem-popularity-prior"
    download_dataset_files(s, pop_slug, pop_dir, pop_files, max_workers=4)
    paths["pop_prior"] = str(pop_dir)
    paths["pubchem_tier"] = str(pop_dir / "casmi26-pubchem-tier")

    # 3. Virtual NP tiers (vt0, vtlp, vtpid) -> /dev/shm/casmi_data/
    print("[3/6] VT0 + VTLP + VTPID -> /dev/shm", flush=True)
    for key, slug in [
        ("vt0", "ishankarnick/casmi26-vt0"),
        ("vtlp", "ishankarnick/casmi26-vtlp"),
        ("vtpid", "ishankarnick/casmi26-vtpid"),
    ]:
        ds_name = slug.split("/")[1]
        d = SHM_ROOT / ds_name
        flist = list_dataset_files(s, slug)
        download_dataset_files(s, slug, d, flist, max_workers=3)
        paths[key] = str(d)

    # 4. Selective repro assets -> /workspace/casmi_assets/casmi26-attributed-v4g-reproduction-assets
    print("[4/6] Selective repro assets -> /workspace/casmi_assets", flush=True)
    repro_slug = "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
    repro_all = list_dataset_files(s, repro_slug)
    repro_skip_prefixes = (
        "hengck23-dreams-enveda-casmi26/",
        "pubchem_tier__",
        "rdkit-wheels/",
        "rdkit-2026-3-3-wheel/",
    )
    repro_selected = [
        f
        for f in repro_all
        if not f["name"].startswith(repro_skip_prefixes)
    ]
    repro_dir = ASSET_ROOT / "casmi26-attributed-v4g-reproduction-assets"
    download_dataset_files(s, repro_slug, repro_dir, repro_selected, max_workers=2)
    # Symlink pubchem_tier__pc_*.npy from /dev/shm so MANIFEST.json paths resolve with 0 extra disk
    for fn in ("pc_mass.npy", "pc_off.npy", "pc_smiles.npy"):
        src_p = Path(paths["pubchem_tier"]) / fn
        if src_p.exists():
            _symlink_force(src_p, repro_dir / f"pubchem_tier__{fn}")
    paths["repro_assets"] = str(repro_dir)

    # 5. Compact datasets -> /workspace/casmi_assets/
    print("[5/6] Compact datasets & scorers (single zip) -> /workspace/casmi_assets", flush=True)
    compact_datasets = [
        ("extlib_massbank", "samartalwar/casmi-2026-spectral-library-massbankharmonized"),
        ("scorer_v1", "sanpier/casmi-spectrum-model-v1"),
        ("extlib_gnps", "taeyangg4/casmi26-extlib-gnps-full"),
        ("fold_safe_fpnet", "dmitriigluzdov/casmi26-fold-safe-fpnet"),
        ("fr3to25", "taeyangg4/casmi26-fr3to25-clean"),
        ("np_knowledge", "dmitriigluzdov/casmi26-natural-product-knowledge-table"),
        ("np_panel", "dmitriigluzdov/casmi26-natural-product-panel-benchmark"),
        ("scorer_v2", "bgunshui/casmi26-scorer-v2-model"),
        ("scorer_x1full", "ishankarnick/casmi-scorer-x1full"),
        ("scorer_v8", "bgunshui/casmi26-scorer-v8-model"),
        ("scorer_own", "harrystalin/casmi26-scorer-own-model"),
        ("scorer_timstof", "srinath2495/casmi26-timstof-np-model-weights"),
        ("catalogue_saner", "sanpier/catalogue-experiment-saner"),
        ("fraghub_novel", "arsen123/casmi26-fraghub-novel-refs"),
        ("spec_cache", "ahmedberatozer/casmi26-spec-cache"),
    ]
    for key, slug in compact_datasets:
        ds_name = slug.split("/")[1]
        d = ASSET_ROOT / ds_name
        download_dataset_zip(s, slug, d)
        paths[key] = str(d)

    # 6. Kernel output (popwenman/casmi26-scorer-train-v80) + Reference notebooks
    print("[6/6] Kernel output (v80) + Reference notebooks + Kaggle mirror", flush=True)
    v80_dir = ASSET_ROOT / "casmi26-scorer-train-v80"
    download_kernel_output(s, "popwenman", "casmi26-scorer-train-v80", v80_dir, ("casmi_spectrum_model_ours_v80/",))
    paths["scorer_v80"] = str(v80_dir / "casmi_spectrum_model_ours_v80")

    ref_nb_dir = REPO_ROOT / "work" / "ref_notebooks"
    pull_reference_notebooks(s, ref_nb_dir)
    paths["ref_notebooks"] = str(ref_nb_dir)

    # Build Kaggle input mirror (/workspace/kaggle_input)
    _symlink_force(comp_dir, KAGGLE_MIRROR / "competitions" / "enveda-CASMI26-molecule-id-mass-spectra")
    _symlink_force(comp_dir, KAGGLE_MIRROR / "enveda-CASMI26-molecule-id-mass-spectra")

    mirror_datasets = [
        ("dmitriigluzdov/casmi26-pubchem-popularity-prior", pop_dir),
        ("ishankarnick/casmi26-vt0", Path(paths["vt0"])),
        ("ishankarnick/casmi26-vtlp", Path(paths["vtlp"])),
        ("ishankarnick/casmi26-vtpid", Path(paths["vtpid"])),
        ("dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets", repro_dir),
        ("ahmedberatozer/casmi26-pubchem-tier", Path(paths["pubchem_tier"])),
        ("ahmedberatozer/casmi26-v2-pool", repro_dir / "casmi26-v2-pool"),
        ("ahmedberatozer/casmi26-v4b-models", repro_dir / "casmi26-v4b-models"),
        ("ahmedberatozer/casmi26-v3-models", repro_dir / "casmi26-v3-models"),
        ("ahmedberatozer/casmi26-fpnet-full1", repro_dir / "casmi26-fpnet-full1"),
        ("ahmedberatozer/casmi26-glacier", repro_dir / "casmi26-glacier"),
        ("ahmedberatozer/casmi26-iceberg", repro_dir / "casmi26-iceberg"),
        ("prvsiyan/coconut-casmi26-candidates", repro_dir / "coconut-casmi26-candidates"),
    ] + [(slug, ASSET_ROOT / slug.split("/")[1]) for _, slug in compact_datasets]

    for slug, src_path in mirror_datasets:
        owner, ds = slug.split("/")
        if src_path.exists():
            _symlink_force(src_path, KAGGLE_MIRROR / "datasets" / owner / ds)
            _symlink_force(src_path, KAGGLE_MIRROR / ds)

    # Mirror v80 kernel output under notebooks/ and direct alias
    _symlink_force(v80_dir, KAGGLE_MIRROR / "notebooks" / "popwenman" / "casmi26-scorer-train-v80")
    _symlink_force(v80_dir, KAGGLE_MIRROR / "casmi26-scorer-train-v80")
    paths["kaggle_input_mirror"] = str(KAGGLE_MIRROR)

    manifest = REPO_ROOT / "work" / "phase4_asset_paths.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(paths, indent=2) + "\n")

    # Disk usage report
    root_du = shutil.disk_usage("/")
    shm_du = shutil.disk_usage("/dev/shm")
    print(f"\n[DONE] Manifest saved: {manifest}")
    print(f"  /        : used={root_du.used/1e9:.2f} GB, free={root_du.free/1e9:.2f} GB / {root_du.total/1e9:.2f} GB")
    print(f"  /dev/shm : used={shm_du.used/1e9:.2f} GB, free={shm_du.free/1e9:.2f} GB / {shm_du.total/1e9:.2f} GB")


if __name__ == "__main__":
    main()
