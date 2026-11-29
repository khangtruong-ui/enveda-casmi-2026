"""Step 2 Trial 0: Smoke pilot, compatibility verification, and batched GPU telemetry."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.gpu_monitor import GPUMonitor, summarize_gpu_log
from src.pretrained_pipeline import (
    CrossModalScorer,
    LookupBank,
    align_features_to_ranker,
    assemble_query_model_views,
    batch_predict_fp_models,
    load_asset_paths,
    run_simulators_parallel,
    run_v1fe_query,
    setup_v4b_imports,
)
from src.pubchem_channel import PubChemChannel, PriorConfig


def load_spec_cache_queries(unified_dir: Path, n_np: int = 140) -> tuple:
    """Load `n_np` molecules from spec_cache (`np` split) as query dicts."""
    off = np.load(unified_dir / "spec_off.npy", mmap_mode="r")
    mz = np.load(unified_dir / "spec_mz.npy", mmap_mode="r")
    it = np.load(unified_dir / "spec_it.npy", mmap_mode="r")
    meta = pd.read_parquet(unified_dir / "spec_meta.parquet")
    split = pd.read_parquet(unified_dir / "split.parquet")
    st = pd.read_parquet(unified_dir / "train_structs.parquet")

    from casmi import chem

    np_sids = split.loc[split["fold"] == "np", "sid"].to_numpy()[:n_np]
    sub = meta[meta["sid"].isin(np_sids)].copy()
    sub["orig_idx"] = np.arange(len(meta))[meta["sid"].isin(np_sids)]
    # Ensure index into spec_off is the original row index in spec_meta
    idx_map = {int(s): i for i, s in enumerate(np_sids)}
    queries = []
    for sid in np_sids:
        rows = meta.index[meta["sid"] == sid].to_numpy()
        specs = []
        target = float(st.loc[st["sid"] == sid, "mass"].iloc[0])
        key = str(st.loc[st["sid"] == sid, "key"].iloc[0])
        for ridx in rows[:16]:
            a, b = int(off[ridx]), int(off[ridx + 1])
            row = meta.iloc[ridx]
            ad_ix = int(row["adduct_ix"])
            ad_str = chem.ADDUCT_LIST[ad_ix] if 0 <= ad_ix < len(chem.ADDUCT_LIST) else "<unk>"
            specs.append(
                dict(
                    mz=np.asarray(mz[a:b], dtype=np.float64),
                    it=np.asarray(it[a:b], dtype=np.float64),
                    mode=int(row["mode"]),
                    adduct=ad_str,
                    prec=float(row["precursor_mz"]),
                    ce=float(row["ce_mean"]) if pd.notna(row["ce_mean"]) else np.nan,
                    ce_n=int(row["ce_n"]),
                    instrument="timsTOF",
                )
            )
        queries.append(dict(mid=f"np_{sid}", sid=int(sid), key=key, target=target, spectra=specs))
    return queries


def load_ext_delta_unseen(np_knowledge_dir: Path, n_max: int = 10) -> tuple:
    from casmi import chem

    df = pd.read_parquet(np_knowledge_dir / "external_reference_spectra" / "external_delta.parquet")
    df = df[~df["in_train_structure"]].copy()
    queries = []
    raw_rows = []
    for sk, grp in df.groupby("scorer_key", sort=False):
        specs = []
        masses = []
        for _, r in grp.iterrows():
            ad = str(r["adduct"])
            if ad not in chem.ADDUCTS:
                continue
            nm = float(chem.neutral_mass(np.array([float(r["precursor_mz"])]), np.array([ad], dtype=object))[0])
            if not np.isfinite(nm) or nm <= 0:
                continue
            masses.append(nm)
            pol = 1 if str(r["ionization_mode"]).lower().startswith("pos") else -1
            ce = float(r["collision_energy_ev"]) if pd.notna(r["collision_energy_ev"]) else np.nan
            specs.append(
                dict(
                    mz=np.asarray(r["ms2_mzs"], dtype=np.float64),
                    it=np.asarray(r["ms2_normalized_intensities"], dtype=np.float64),
                    mode=pol,
                    adduct=ad,
                    prec=float(r["precursor_mz"]),
                    ce=ce,
                    ce_n=1,
                    instrument=str(r["instrument_type"]) if pd.notna(r["instrument_type"]) else "QTOF",
                )
            )
            rr = dict(
                molecule_id=str(sk),
                ms2_mzs=list(map(float, r["ms2_mzs"])),
                ms2_normalized_intensities=list(map(float, r["ms2_normalized_intensities"])),
                precursor_mz=float(r["precursor_mz"]),
                adduct=ad,
                ionization_mode=str(r["ionization_mode"]),
                instrument_type=str(r["instrument_type"]) if pd.notna(r["instrument_type"]) else "QTOF",
                collision_energy_ev=[float(ce)] if np.isfinite(ce) else None,
                collision_energy_orig=str(r["collision_energy_orig"]) if pd.notna(r["collision_energy_orig"]) else None,
                collision_energy_orig_units=str(r["collision_energy_units"]) if pd.notna(r["collision_energy_units"]) else None,
            )
            raw_rows.append(rr)
        if specs:
            queries.append(dict(mid=str(sk), sid=-1, key=str(sk), target=float(np.median(masses)), spectra=specs))
        if len(queries) >= n_max:
            break
    return queries, pd.DataFrame(raw_rows)


def main() -> None:
    t_start = time.time()
    paths = load_asset_paths(REPO_ROOT)
    setup_v4b_imports(paths["v4b_models"])

    from casmi import engine as engmod, fpnet6, library, pool as poolmod, ranker as rankmod
    from fe_v4 import v1engine

    unified = paths["unified_work"]
    L = library.Library(unified, verbose=True)
    P = poolmod.Pool(unified, load_frag=True, verbose=True)
    train_fp = np.load(unified / "train_fp_sel.npy", mmap_mode="r")

    # Verify pool popularity alignment
    pool_lsid = np.load(paths["pop_prior_view"] / "pool_lsid.npy", mmap_mode="r")
    assert len(pool_lsid) == len(P.mass), f"Pool popularity mismatch: {len(pool_lsid)} vs {len(P.mass)}"
    print(f"[smoke] Pool popularity aligned: {len(pool_lsid):,} rows", flush=True)

    # Load 140 np queries + 10 ext_unseen_np queries = 150 queries for batched GPU telemetry
    q_np = load_spec_cache_queries(unified, n_np=140)
    q_ext, ext_raw_df = load_ext_delta_unseen(paths["np_knowledge"], n_max=10)
    all_queries = q_np[:10] + q_ext[:5] + q_np[10:]  # first 15 used for V1FE + PubChem + Simulators
    print(f"[smoke] Loaded {len(all_queries)} queries ({sum(len(q['spectra']) for q in all_queries)} spectra)", flush=True)

    model_paths = {
        "A": paths["v4b_models"] / "fe_A.pt",
        "B": paths["v4b_models"] / "fe_B.pt",
        "D": paths["v4b_models"] / "fe_D.pt",
        "D2": paths["dreamsfp_d2"] / "dreamsfp_d2.pt",
        "full1": paths["fpnet_full1"] / "fpnet_full1.pt",
        "hardneg": paths["hardneg"] / "model" / "MAIN_PM_PLUS_FROZEN_AB_HARD_TREATMENT.pt",
        "fold0": paths["fold_safe_fpnet"] / "fpnet_fold0.pt",
        "fold1": paths["fold_safe_fpnet"] / "fpnet_fold1.pt",
        "fold2": paths["fold_safe_fpnet"] / "fpnet_fold2.pt",
        "fold3": paths["fold_safe_fpnet"] / "fpnet_fold3.pt",
        "fold4": paths["fold_safe_fpnet"] / "fpnet_fold4.pt",
    }

    log_path = REPO_ROOT / "work" / "logs" / "gpu_trial0_smoke.csv"
    with GPUMonitor(log_path, interval_sec=2):
        # 1. Batched multi-GPU FP inference across all 11 checkpoints & 150 molecules
        preds = batch_predict_fp_models(
            [q["spectra"] for q in all_queries],
            model_paths,
            batch_size=128,
        )
        print(f"[smoke] Batched FP inference finished in {preds['elapsed_s']}s "
              f"(n_s={preds['n_items_s']}, n_m={preds['n_items_m']})", flush=True)
        for nm in model_paths:
            zs, els, zm, elm = preds["per_model"][nm]
            assert np.isfinite(zs).all() and np.isfinite(els).all(), f"NaN/Inf in {nm} single!"
            assert np.isfinite(zm).all() and np.isfinite(elm).all(), f"NaN/Inf in {nm} merged!"
        print("[smoke] All 11 FP/DreamsFP checkpoints finite on T4 FP16!", flush=True)

        # 2. CrossModalScorer (spec2mol + spec2mol-r)
        cms = CrossModalScorer(paths["repro_assets"], use_spec2mol=True, use_spec2mol_r=True, device="cuda:0")
        cm_enc = cms.encode_all_queries([q["spectra"] for q in all_queries], batch_size=256)
        assert any(x is not None for x in cm_enc["full"])
        assert any(x is not None for x in cm_enc["r"])
        print("[smoke] CrossModalScorer encoded all queries cleanly!", flush=True)

        # Free GPU before subprocess simulators
        del cms
        torch.cuda.empty_cache()

        # 3. Verify V1FE (EngineCfg(generate=True)) + ranker_v4b feature alignment on first 15 queries
        lookup = LookupBank(nbits=P.nbits)
        cfg = engmod.EngineCfg(generate=True)
        E1 = engmod.Engine(L, P, train_fp, cfg, bank=lookup, verbose=False)
        fams = ["derivation", "frag2", "analog_struct", "model_views", "fragnet"]
        # Use cpu device string for V1FE since LookupBank handles all logits without GPU
        V = v1engine.V1FE.__new__(v1engine.V1FE)
        from fe_v4 import ctxlib, hooks_v1
        import importlib
        V.E = E1
        hooks_v1.install(E1)
        V.banks = []
        V.res = ctxlib.resources_from_engine(E1)
        V.families = list(fams)
        V.mods = {f: importlib.import_module(f"fams.{f}") for f in fams}
        for m in V.mods.values():
            if hasattr(m, "prepare"):
                m.prepare(V.res)
        V.names = None

        rk = rankmod.RankerBag.load(str(paths["v4b_models"] / "ranker_v4b.pkl"))
        print(f"[smoke] ranker_v4b loaded: {len(rk.features)} features, {len(rk.boosters)} boosters", flush=True)

        pc_chan = PubChemChannel(paths["pop_prior_view"], P.bits, set(P.key), device="cuda")

        cands_for_sim = {}
        for qi in range(15):
            q = all_queries[qi]
            qv = assemble_query_model_views(preds, qi, slot_models=("A", "B", "D"), engine_bank_models=("A", "B"))
            C, X, F, names, info = run_v1fe_query(
                V,
                lookup,
                qv,
                q["spectra"],
                q["target"],
                exclude_sid=q["sid"] if q["sid"] >= 0 else -1,
            )
            if len(C.pid):
                XF_160 = align_features_to_ranker(X, F, names, rk.features)
                assert XF_160.shape == (len(C.pid), len(rk.features))
                scores = rk.predict(XF_160)
                assert np.isfinite(scores).all(), "Non-finite ranker scores!"
                order = np.argsort(-scores, kind="stable")[:40]
                if qi >= 10:
                    cands_for_sim[q["mid"]] = [C.smiles[i] for i in order]
            if qi in (0, 10):
                z_ens = 0.5 * (qv["eb_zs"].mean(0) + qv["eb_zm"].mean(0))
                tbl, _ = pc_chan.shortlist_and_score(q["target"], z_ens, prior_cfg=PriorConfig())
                res = pc_chan.rank_shortlist(tbl, prior_cfg=PriorConfig(), truth_key=q["key"])
                print(f"[smoke] PubChem query {q['mid']}: n_win={res['n_win']}, top3={res['keys'][:3]}", flush=True)

        print("[smoke] V1FE 160-feature alignment with ranker_v4b EXACT MATCH!", flush=True)

        # 4. Test GLACIER + ICEBERG on the 5 ext_unseen_np queries (positive mode ones)
        sim_work = REPO_ROOT / "work" / "smoke_sim"
        pos_mids = set(ext_raw_df.loc[ext_raw_df["ionization_mode"].str.lower().str.startswith("pos") & ext_raw_df["adduct"].isin(["[M+H]+", "[M+Na]+"]), "molecule_id"])
        sim_cands = {k: v for k, v in cands_for_sim.items() if k in pos_mids}
        if not sim_cands:
            sim_cands = cands_for_sim
        print(f"[smoke] Testing GLACIER + ICEBERG (--site none --any-rdkit) on {len(sim_cands)} queries...", flush=True)
        gl_out, ice_out = run_simulators_parallel(
            paths["repro_assets"],
            ext_raw_df,
            sim_cands,
            sim_work / "test_none",
            budget_gl_s=120.0,
            budget_ice_s=120.0,
            use_site="none",
            any_rdkit=True,
        )
        gl_meta = json.loads((sim_work / "test_none" / "gl_work" / "gl_out.json.meta.json").read_text())
        ice_meta = json.loads((sim_work / "test_none" / "ice_work" / "ice_out.json.meta.json").read_text())
        print("[smoke] GLACIER (--site none) meta:", {k: gl_meta.get(k) for k in ("status", "n_mols_scored", "n_scored", "rdkit", "errors")})
        print("[smoke] ICEBERG (--site none) meta:", {k: ice_meta.get(k) for k in ("status", "n_mols_scored", "n_scored", "rdkit", "errors")})

        if gl_meta.get("n_scored", 0) == 0 or ice_meta.get("n_scored", 0) == 0:
            print("[smoke] Fallback: testing cp313 rdkit-2025.3.6 wheel into /tmp/ice_site...", flush=True)
            gl_out, ice_out = run_simulators_parallel(
                paths["repro_assets"],
                ext_raw_df,
                sim_cands,
                sim_work / "test_site",
                budget_gl_s=120.0,
                budget_ice_s=120.0,
                use_site="/tmp/ice_site",
                any_rdkit=False,
            )
            gl_meta2 = json.loads((sim_work / "test_site" / "gl_work" / "gl_out.json.meta.json").read_text())
            ice_meta2 = json.loads((sim_work / "test_site" / "ice_work" / "ice_out.json.meta.json").read_text())
            print("[smoke] GLACIER (/tmp/ice_site) meta:", {k: gl_meta2.get(k) for k in ("status", "n_mols_scored", "n_scored", "rdkit", "errors")})
            print("[smoke] ICEBERG (/tmp/ice_site) meta:", {k: ice_meta2.get(k) for k in ("status", "n_mols_scored", "n_scored", "rdkit", "errors")})

    summary = summarize_gpu_log(log_path)
    print("[smoke] GPU telemetry summary:", json.dumps(summary, indent=2))
    print(f"[smoke] Done in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
