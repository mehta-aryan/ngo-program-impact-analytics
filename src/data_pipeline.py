"""
data_pipeline.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 2: End-to-End Pipeline Orchestrator

Runs the full analytics pipeline in order:
    1. data_generation.py    -> data/raw/*.csv        (synthetic, messy)
    2. cleaning.py            -> data/processed/*_clean.csv
    3. feature_engineering.py -> data/processed/*_features.csv
    4. stats_analysis.py      -> reports/STATS_REPORT.txt + figures
    5. modeling.py            -> reports/MODELING_REPORT.txt + figures +
                                 data/processed/{state_clusters, logit_coefficients,
                                 states_to_watch}.csv

Usage
-----
    python src/data_pipeline.py                 # run all 3 stages
    python src/data_pipeline.py --skip-generation  # reuse existing raw data
    python src/data_pipeline.py --only cleaning    # run a single stage

This script is intentionally a thin orchestrator: all actual logic lives in
data_generation.py / cleaning.py / feature_engineering.py so each stage can
still be run standalone (as in Phase 1 and earlier in Phase 2) without
depending on this file. Re-running the full pipeline is idempotent - each
stage overwrites its own output files deterministically (fixed random seed),
so results are reproducible run after run.
====================================================================
"""

import argparse
import logging
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

logger = logging.getLogger("data_pipeline")
logger.setLevel(logging.INFO)
logger.handlers = []
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(ch)

STAGE_ORDER = ["generation", "cleaning", "feature_engineering", "stats_analysis", "modeling"]


def run_stage(stage_name):
    """Import and execute a single pipeline stage's main() function."""
    t0 = time.time()
    logger.info("\n" + "#" * 78)
    logger.info("# PIPELINE STAGE: %s", stage_name.upper())
    logger.info("#" * 78)

    if stage_name == "generation":
        import data_generation
        data_generation.main()
    elif stage_name == "cleaning":
        import cleaning
        cleaning.main()
    elif stage_name == "feature_engineering":
        import feature_engineering
        feature_engineering.main()
    elif stage_name == "stats_analysis":
        import stats_analysis
        stats_analysis.main()
    elif stage_name == "modeling":
        import modeling
        modeling.main()
    else:
        raise ValueError(f"Unknown pipeline stage: {stage_name}")

    elapsed = time.time() - t0
    logger.info("\n>>> Stage '%s' completed in %.2f seconds.", stage_name, elapsed)


def main():
    parser = argparse.ArgumentParser(
        description="Run the NGO Analytics data pipeline "
                     "(generation -> cleaning -> feature_engineering)."
    )
    parser.add_argument(
        "--skip-generation", action="store_true",
        help="Skip the data generation stage and reuse existing data/raw/*.csv "
             "(useful for re-running cleaning/feature-engineering iterations "
             "without regenerating the synthetic dataset)."
    )
    parser.add_argument(
        "--only", choices=STAGE_ORDER, default=None,
        help="Run only a single named stage instead of the full pipeline."
    )
    args = parser.parse_args()

    pipeline_start = time.time()
    logger.info("=" * 78)
    logger.info("NGO PROGRAM IMPACT & VOLUNTEER ANALYTICS - FULL DATA PIPELINE")
    logger.info("=" * 78)

    if args.only:
        stages_to_run = [args.only]
    else:
        stages_to_run = list(STAGE_ORDER)
        if args.skip_generation:
            stages_to_run.remove("generation")
            logger.info("--skip-generation flag set: reusing existing data/raw/*.csv")

    for stage in stages_to_run:
        run_stage(stage)

    total_elapsed = time.time() - pipeline_start
    logger.info("\n" + "=" * 78)
    logger.info("PIPELINE COMPLETE. Stages run: %s", ", ".join(stages_to_run))
    logger.info("Total elapsed time: %.2f seconds.", total_elapsed)
    logger.info("=" * 78)


if __name__ == "__main__":
    main()
