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

.PHONY: install pipeline generate clean-data features clean-outputs help

help:
	@echo "Available targets:"
	@echo "  make install        - install Python dependencies from requirements.txt"
	@echo "  make pipeline       - run full pipeline (generate -> clean -> engineer)"
	@echo "  make generate       - run synthetic data generation only"
	@echo "  make clean-data     - run the cleaning stage only (reuses data/raw)"
	@echo "  make features       - run feature engineering stage only"
	@echo "  make clean-outputs  - delete generated CSVs under data/raw and data/processed"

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

clean-outputs:
	rm -f data/raw/*.csv data/raw/*.txt
	rm -f data/processed/*.csv data/processed/*.txt
	@echo "Removed generated data files under data/raw/ and data/processed/."
