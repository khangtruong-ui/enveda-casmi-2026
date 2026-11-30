"""Fetch and organize all Phase-3 CASMI26 pretrained models, Engine 2 assets, external libraries, and priors."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List

import kagglehub
from kagglehub.clients import build_kaggle_client
from kagglesdk.datasets.types.dataset_api_service import ApiListDatasetFilesRequest


def list_dataset_files(slug: str) -> List[str]:
    c = build_kaggle_client()
    owner, ds = slug.split("/")
    files: List[str] = []
    tok = None
    while True:
        req = ApiListDatasetFilesRequest()
        req.owner_slug = owner
        req.dataset_slug = ds
        req.page_size = 200
        if tok:
            req.page_token = tok
        resp = c.datasets.dataset_api_client.list_dataset_files(req)
        files.extend(f.name for f in resp.dataset_files)
        tok = getattr(resp, "next_page_token", None)
        if not tok:
            break
    return files


def symlink_force(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    work_dir = repo_root / "work" / "casmi_assets_v2"
    work_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}

    # 1. Core compact full datasets
    full_datasets = {
        "spec_cache": "ahmedberatozer/casmi26-spec-cache",
        "v2_pool": "ahmedberatozer/casmi26-v2-pool",
        "v4b_models": "ahmedberatozer/casmi26-v4b-models",
        "fpnet_full1": "ahmedberatozer/casmi26-fpnet-full1",
        "np_panel": "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "e180_unseen": "aryanawasthiteykik/casmi26-e180-not-in-train",
        # New Phase-3 datasets
        "extlib_gnps": "taeyangg4/casmi26-extlib-gnps-full",
        "extlib_massbank": "samartalwar/casmi-2026-spectral-library-massbankharmonized",
        "fraghub_novel": "arsen123/casmi26-fraghub-novel-refs",
        "fr3to25": "taeyangg4/casmi26-fr3to25-clean",
        "x21_layers": "borisbezmenov/casmi26-x21-layers",
        "npx_ref": "ltcsmokeboi/casmi26-npx-val-250",
        "scorer_v8": "bgunshui/casmi26-scorer-v8-model",
        "scorer_own": "harrystalin/casmi26-scorer-own-model",
        "scorer_timstof": "srinath2495/casmi26-timstof-np-model-weights",
        "scorer_x1full": "ishankarnick/casmi-scorer-x1full",
        "timstof_iceberg": "hjyact/casmi26-timstof-iceberg",
        "vt0": "ishankarnick/casmi26-vt0",
        "vtlp": "ishankarnick/casmi26-vtlp",
    }
    for key, slug in full_datasets.items():
        t0 = time.time()
        print(f"[fetch] {key}: {slug}", flush=True)
        local_dir = kagglehub.dataset_download(slug)
        paths[key] = local_dir
        print(f"  -> {local_dir} ({time.time() - t0:.1f}s)", flush=True)

    # 2. Fold-safe FPNet (5-fold models + split + fp_bits)
    print("[fetch] fold_safe_fpnet: dmitriigluzdov/casmi26-fold-safe-fpnet", flush=True)
    fold_safe_files = [f"fpnet_fold{k}.pt" for k in range(5)] + [
        "split.parquet",
        "fp_bits.npy",
        "FIVEFOLD_VALIDATION.json",
        "MODEL_INPUTS.json",
    ]
    fold_dir = None
    for fname in fold_safe_files:
        p = Path(kagglehub.dataset_download("dmitriigluzdov/casmi26-fold-safe-fpnet", path=fname))
        fold_dir = str(p.parent)
    paths["fold_safe_fpnet"] = fold_dir

    # 3. Selective files from dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets
    repro_slug = "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"
    print(f"[fetch] Listing {repro_slug} for selective download", flush=True)
    repro_all = list_dataset_files(repro_slug)
    repro_prefixes = (
        "casmi26-glacier/",
        "casmi26-iceberg/",
        "casmi26-fp-models-v2/",
        "casmi26-ranker-features/",
        "casmi26-simulated-ranker-rows/",
        "casmi-chebi-lmsd-structures/",
        "casmi26-pubchemlite-cc0-candidate-fingerprints/",
        "casmi26-v3-models/",
    )
    repro_extra = {
        "MANIFEST.json",
        "README.md",
        "ATTRIBUTION.md",
    }
    repro_selected = [
        f
        for f in repro_all
        if (
            f.startswith(repro_prefixes)
            and not f.endswith("cp312-cp312-manylinux_2_28_x86_64.whl.ice")
        )
        or f in repro_extra
    ]
    repro_root = None
    for fname in repro_selected:
        p = Path(kagglehub.dataset_download(repro_slug, path=fname))
        if repro_root is None:
            repro_root = str(p.parents[len(Path(fname).parts) - 1])
    paths["repro_assets"] = repro_root
    print(f"  -> {repro_root} ({len(repro_selected)} files)", flush=True)

    # Convenience subpaths inside repro_assets
    rr = Path(repro_root)
    paths["e2_fp_models"] = str(rr / "casmi26-fp-models-v2")
    paths["e2_rank_train"] = str(rr / "casmi26-ranker-features")
    paths["e2_sim_rows"] = str(rr / "casmi26-simulated-ranker-rows")
    paths["bio_structures"] = str(rr / "casmi-chebi-lmsd-structures")
    paths["pubchemlite"] = str(rr / "casmi26-pubchemlite-cc0-candidate-fingerprints")
    paths["v3_models"] = str(rr / "casmi26-v3-models")

    # 4. PubChem Popularity Prior lightweight arrays + speed-gated 106M .bin shards
    pop_slug = "dmitriigluzdov/casmi26-pubchem-popularity-prior"
    print(f"[fetch] Downloading lightweight arrays from {pop_slug}", flush=True)
    pop_files = [
        "INDEX.json",
        "fingerprint_index.py",
        "aligned_public_priors.py",
        "pubchemlite_annotations.parquet",
        "pc_lsid.npy",
        "pc_lpmid.npy",
        "pc_np.npy",
        "pc_lotus_refs.npy",
        "pc_lsynonyms.npy",
        "pc_src_mask.npy",
        "pc_ik14.npy",
        "pc_lpatent.npy",
        "pc_lmesh.npy",
        "pc_n_depositors.npy",
        "pc_n_vendors.npy",
        "pc_formula_isomers.npy",
        "pool_lsid.npy",
        "pool_lpmid.npy",
        "pool_np.npy",
        "pool_lotus_refs.npy",
        "pool_lsynonyms.npy",
        "pool_src_mask.npy",
        "pool_popularity.csv",
        "delta_pc_mass.npy",
        "delta_pc_off.npy",
        "delta_pc_smiles.npy",
        "delta_pc_lsid.npy",
        "delta_pc_lpmid.npy",
        "delta_pc_np.npy",
        "delta_pc_lotus_refs.npy",
        "delta_pc_lsynonyms.npy",
        "delta_pc_ik14.npy",
        "delta_pc_src_mask.npy",
        "growth_pc_mass.npy",
        "growth_pc_off.npy",
        "growth_pc_smiles.npy",
        "growth_pc_lsid.npy",
        "growth_pc_lpmid.npy",
        "growth_pc_np.npy",
        "growth_pc_lotus_refs.npy",
        "growth_pc_lsynonyms.npy",
        "growth_pc_ik14.npy",
        "growth_pc_src_mask.npy",
    ]
    pop_root = None
    for fname in pop_files:
        p = Path(kagglehub.dataset_download(pop_slug, path=fname))
        if pop_root is None:
            pop_root = str(p.parent)
    paths["pop_prior"] = pop_root

    # Speed-gated check for full 106M .bin shards
    free_gb = shutil.disk_usage(pop_root).free / (1024**3)
    print(f"[fetch] Disk free at {pop_root}: {free_gb:.1f} GB", flush=True)
    has_all_bins = all((Path(pop_root) / f"fingerprints-{i:03d}.bin").is_file() for i in range(12))
    if has_all_bins:
        print("[fetch] All 12 fingerprints-*.bin shards already present!", flush=True)
        paths["has_106m_fp_shards"] = "true"
    elif free_gb > 200.0:
        t0 = time.time()
        p0 = Path(kagglehub.dataset_download(pop_slug, path="fingerprints-000.bin"))
        dt0 = max(time.time() - t0, 1e-3)
        mb0 = p0.stat().st_size / (1024**2)
        speed_mbs = mb0 / dt0
        print(f"[fetch] fingerprints-000.bin ({mb0:.1f} MB) downloaded in {dt0:.1f}s ({speed_mbs:.1f} MB/s)", flush=True)
        if speed_mbs >= 40.0 or dt0 <= 150.0:
            for i in range(1, 12):
                ti = time.time()
                pi = Path(kagglehub.dataset_download(pop_slug, path=f"fingerprints-{i:03d}.bin"))
                print(f"  -> fingerprints-{i:03d}.bin ({pi.stat().st_size/(1024**2):.1f} MB in {time.time()-ti:.1f}s)", flush=True)
            paths["has_106m_fp_shards"] = "true"
        else:
            print(f"[fetch] Speed {speed_mbs:.1f} MB/s < 40 MB/s; skipping shards 001..011 and using wide ECFP4+Pop locally.", flush=True)
            paths["has_106m_fp_shards"] = "false"
    else:
        print(f"[fetch] Disk free {free_gb:.1f} GB <= 200 GB; skipping 106M .bin shards.", flush=True)
        paths["has_106m_fp_shards"] = "false"

    # 5. Mounted local datasets
    paths["pubchem_tier"] = "/kaggle/input/datasets/ahmedberatozer/casmi26-pubchem-tier"
    paths["np_knowledge"] = "/kaggle/input/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table"
    paths["coconut_candidates"] = "/kaggle/input/datasets/prvsiyan/coconut-casmi26-candidates"

    # 6. Build unified_work (spec_cache/cache/* + v2_pool/*)
    unified = work_dir / "unified_work"
    unified.mkdir(parents=True, exist_ok=True)
    spec_cache_dir = Path(paths["spec_cache"]) / "cache"
    if not spec_cache_dir.is_dir():
        spec_cache_dir = Path(paths["spec_cache"])
    for f in spec_cache_dir.iterdir():
        symlink_force(f, unified / f.name)
    for f in Path(paths["v2_pool"]).iterdir():
        symlink_force(f, unified / f.name)
    paths["unified_work"] = str(unified)

    # 7. Build pop_prior_view (pop_prior/* + casmi26-pubchem-tier symlink)
    pop_unified = work_dir / "pop_prior_view"
    pop_unified.mkdir(parents=True, exist_ok=True)
    for f in Path(pop_root).iterdir():
        if f.name != "casmi26-pubchem-tier":
            symlink_force(f, pop_unified / f.name)
    symlink_force(Path(paths["pubchem_tier"]), pop_unified / "casmi26-pubchem-tier")
    paths["pop_prior_view"] = str(pop_unified)

    manifest_path = repo_root / "work" / "asset_paths_v2.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(paths, indent=2) + "\n")
    print(f"\n[fetch] Saved {manifest_path}", flush=True)

    # Verify all paths exist
    missing = []
    for k, v in paths.items():
        if k == "has_106m_fp_shards":
            continue
        if not Path(v).exists():
            missing.append((k, v))
    assert not missing, f"Missing asset paths: {missing}"
    print("[fetch] All Phase-3 asset paths verified OK!", flush=True)


if __name__ == "__main__":
    main()
