"""Fetch and organize pretrained public CASMI26 models, caches, and priors via kagglehub."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import kagglehub
from kagglesdk.datasets.types.dataset_api_service import ApiListDatasetFilesRequest
from kagglehub.clients import build_kaggle_client


def list_dataset_files(slug: str) -> List[str]:
    c = build_kaggle_client()
    owner, ds = slug.split("/")
    files, tok = [], None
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
    os.symlink(src, dst)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    work_dir = repo_root / "work" / "casmi_assets"
    work_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, str] = {}

    # 1. Full datasets that are compact and fully needed
    full_datasets = {
        "spec_cache": "ahmedberatozer/casmi26-spec-cache",
        "v2_pool": "ahmedberatozer/casmi26-v2-pool",
        "v4b_models": "ahmedberatozer/casmi26-v4b-models",
        "dreamsfp_d2": "ahmedberatozer/casmi26-dreamsfp-d2",
        "fpnet_full1": "ahmedberatozer/casmi26-fpnet-full1",
        "hardneg": "ahmedberatozer/casmi26-native-full1-hardneg",
        "np_panel": "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "e180_unseen": "aryanawasthiteykik/casmi26-e180-not-in-train",
    }
    for key, slug in full_datasets.items():
        print(f"[fetch] Downloading full dataset: {slug}", flush=True)
        local_dir = kagglehub.dataset_download(slug)
        paths[key] = local_dir
        print(f"  -> {local_dir}", flush=True)

    # 2. Fold-safe FPNet (5-fold models + split + fp_bits)
    print("[fetch] Downloading dmitriigluzdov/casmi26-fold-safe-fpnet", flush=True)
    fold_safe_files = [
        f"fpnet_fold{k}.pt" for k in range(5)
    ] + ["split.parquet", "fp_bits.npy", "FIVEFOLD_VALIDATION.json", "MODEL_INPUTS.json"]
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
        "casmi26-spec2mol/",
        "casmi26-spec2mol-r/",
        "casmi26-iceberg/",
        "casmi26-glacier/",
    )
    repro_extra = {
        "casmi-chebi-lmsd-structures/bio_structures.parquet",
        "rdkit-wheels/rdkit-2025.3.6-cp313-cp313-manylinux_2_28_x86_64.whl",
        "ATTRIBUTION.md",
        "MANIFEST.json",
    }
    repro_selected = [
        f for f in repro_all
        if (f.startswith(repro_prefixes) and not f.endswith("cp312-cp312-manylinux_2_28_x86_64.whl.ice"))
        or f in repro_extra
    ]
    repro_root = None
    for fname in repro_selected:
        p = Path(kagglehub.dataset_download(repro_slug, path=fname))
        if repro_root is None:
            # Find dataset version root by walking up len(Path(fname).parts)
            repro_root = str(p.parents[len(Path(fname).parts) - 1])
    paths["repro_assets"] = repro_root
    print(f"  -> {repro_root} ({len(repro_selected)} files)", flush=True)

    # 4. Selective lightweight files from dmitriigluzdov/casmi26-pubchem-popularity-prior (NO fingerprints-*.bin!)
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

    # 5. Mounted local datasets
    paths["pubchem_tier"] = "/kaggle/input/datasets/ahmedberatozer/casmi26-pubchem-tier"
    paths["np_knowledge"] = "/kaggle/input/datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table"
    paths["coconut_candidates"] = "/kaggle/input/datasets/prvsiyan/coconut-casmi26-candidates"

    # 6. Build unified symlink directory work/casmi_assets/unified_work for casmi.Library / Pool
    unified = work_dir / "unified_work"
    unified.mkdir(parents=True, exist_ok=True)
    spec_cache_dir = Path(paths["spec_cache"]) / "cache"
    for f in spec_cache_dir.iterdir():
        symlink_force(f, unified / f.name)
    pool_dir = Path(paths["v2_pool"])
    for f in pool_dir.iterdir():
        symlink_force(f, unified / f.name)
    paths["unified_work"] = str(unified)

    # Also build unified pop_prior dir with casmi26-pubchem-tier symlink so CandidateView works seamlessly
    pop_unified = work_dir / "pop_prior_view"
    pop_unified.mkdir(parents=True, exist_ok=True)
    for f in Path(pop_root).iterdir():
        if f.name != "casmi26-pubchem-tier":
            symlink_force(f, pop_unified / f.name)
    tier_link = pop_unified / "casmi26-pubchem-tier"
    if tier_link.is_symlink() or tier_link.exists():
        tier_link.unlink()
    os.symlink(Path(paths["pubchem_tier"]), tier_link)
    paths["pop_prior_view"] = str(pop_unified)

    manifest_path = repo_root / "work" / "asset_paths.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(paths, f, indent=2)
    print(f"[fetch] Saved asset manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
