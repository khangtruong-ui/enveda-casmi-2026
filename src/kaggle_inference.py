"""Self-contained offline Kaggle Notebook inference script template for CASMI 2026.

Usage inside a Kaggle Code Competition notebook (internet disabled):
1. Attach trained checkpoints (`resnet_fold0_ema.pt`, `transformer_fold0_ema.pt`,
   plus saved GBDT rankers and `desc_stats.npz`) as a Kaggle Dataset/Model.
2. Attach offline candidate indices (`coco_candidates.parquet`, `natural_products.parquet`,
   `casmi26-pubchem-tier`, and `train.parquet` reference library).
3. Run this script to generate `/kaggle/working/submission.csv`.
"""

from __future__ import annotations

from pathlib import Path

from src.candidates import CandidateEngine
from src.predict import main as write_submission
from src.verify_submission import main as verify_submission


def run_offline_kaggle_pipeline() -> None:
    # Step 1: Retrieve exact-mass candidates for competition test.parquet
    import pandas as pd
    from src.prepare_data import cache_test_spectra

    cache_test_spectra()
    test_meta = pd.read_parquet("/kaggle/working/casmi26_work/cache/test_meta.parquet")
    engine = CandidateEngine(include_fold0_in_train=True)
    engine.retrieve_for_molecules(
        test_meta,
        ppm_tier12=15.0,
        ppm_tier3=10.0,
        max_pc_per_query=1500,
        split_name="test",
        evaluate_true=False,
    )

    # Step 2: Run neural inference + Stage-2 reranking + submission generation
    from src.infer_neural import main as infer_neural

    infer_neural()
    write_submission()
    rc = verify_submission()
    if rc != 0:
        raise RuntimeError(f"Submission verification failed with exit code {rc}")
    print("Offline Kaggle inference completed successfully -> /kaggle/working/casmi26_work/submission.csv")


if __name__ == "__main__":
    run_offline_kaggle_pipeline()
