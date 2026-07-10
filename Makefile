# ============================================================================
# Makefile - NGO Program Impact & Volunteer Analytics Platform
#
# Convenience shortcuts around src/data_pipeline.py and other project tasks.
# Usage examples:
#   make pipeline          # run full pipeline: generate -> clean -> engineer
#   make generate          # regenerate synthetic raw data only
#   make clean-data        # run cleaning stage only (reuses existing raw data)
#   make features          # run feature engineering stage only
#   make install           # install pip dependencies
#   make clean-outputs     # remove generated data/processed and data/raw outputs
# ============================================================================

PYTHON := python3

.PHONY: install pipeline generate clean-data features stats models test clean-outputs help

help:
	@echo "Available targets:"
	@echo "  make install        - install Python dependencies from requirements.txt"
	@echo "  make pipeline       - run full pipeline (generate -> clean -> engineer -> stats -> model)"
	@echo "  make generate       - run synthetic data generation only"
	@echo "  make clean-data     - run the cleaning stage only (reuses data/raw)"
	@echo "  make features       - run feature engineering stage only"
	@echo "  make stats          - run EDA & hypothesis-testing stage only"
	@echo "  make models         - run clustering & exploratory modeling stage only"
	@echo "  make test           - run the automated pytest suite"
	@echo "  make clean-outputs  - delete generated CSVs/reports under data/ and reports/"

install:
	$(PYTHON) -m pip install -r requirements.txt

pipeline:
	$(PYTHON) src/data_pipeline.py

generate:
	$(PYTHON) src/data_pipeline.py --only generation

clean-data:
	$(PYTHON) src/data_pipeline.py --only cleaning

features:
	$(PYTHON) src/data_pipeline.py --only feature_engineering

stats:
	$(PYTHON) src/data_pipeline.py --only stats_analysis

models:
	$(PYTHON) src/data_pipeline.py --only modeling

test:
	$(PYTHON) -m pytest tests/ -v

clean-outputs:
	rm -f data/raw/*.csv data/raw/*.txt
	rm -f data/processed/*.csv data/processed/*.txt
	rm -f reports/*.txt reports/figures/*.png
	@echo "Removed generated data files under data/raw/, data/processed/, and reports/."
