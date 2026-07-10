# NGO Program Impact & Volunteer Analytics Platform

> **Status:** 🚧 Work in progress — built in sequential phases. This README is a
> skeleton for Phase 1 and will be fully expanded with architecture diagrams,
> methodology, and results in **Phase 6**.

## Overview

A portfolio-grade, end-to-end data analytics project simulating a 6-week Data
Analytics internship engagement for a nonprofit ("InAmigos Foundation" —
**synthetic demo instance**, see disclosure below). The platform analyzes
volunteer participation and program delivery data to identify engagement and
retention drivers, and to classify regional (state-level) performance tiers,
producing data-driven resource-allocation recommendations for NGO leadership.

## ⚠️ Data Disclosure

**All data in this repository is synthetically generated.** No real NGO
records, volunteer PII, or beneficiary data are used anywhere in this project.
The synthetic dataset is engineered to *mirror the structure and realistic
messiness* of genuine field-collected NGO data (missing values, inconsistent
formatting, duplicates, outliers, seasonality, and regional heterogeneity) so
that the cleaning, analysis, and modeling work is genuinely meaningful.

Full disclosure and generation methodology: [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)
(added in Phase 6; interim details live in `src/data_generation.py` docstring
and `data/raw/GENERATION_LOG.txt` in the meantime).

## Project Roadmap

| Phase | Focus | Status |
|---|---|---|
| 1 | Setup & Synthetic Data Generation | ✅ Complete |
| 2 | Data Cleaning & Feature Engineering Pipeline | ⏳ Pending |
| 3 | EDA & Statistical Hypothesis Testing | ⏳ Pending |
| 4 | Clustering (State Performance Tiers) & Exploratory Logistic Regression | ⏳ Pending |
| 5 | Streamlit Dashboard & Static Visual Reports | ⏳ Pending |
| 6 | Automated Testing & Final Documentation | ⏳ Pending |

## Repository Structure (current, Phase 1)

```
ngo-program-impact-analytics/
├── README.md                      <- this file
├── requirements.txt                <- pip dependencies
├── environment.yml                 <- conda environment (alternative)
├── config/
│   └── config.yaml                 <- all generation parameters (single source of truth)
├── src/
│   └── data_generation.py          <- synthetic data generation engine
├── data/
│   ├── raw/                        <- generated raw (intentionally messy) CSVs
│   └── processed/                  <- (Phase 2) cleaned & engineered data
├── notebooks/                       <- (Phase 3) EDA notebooks
├── reports/
│   └── figures/                     <- (Phase 5) exported static charts
├── dashboard/                        <- (Phase 5) Streamlit app
├── tests/                            <- (Phase 6) pytest suite
└── docs/                              <- (Phase 6) methodology & data dictionary
```

## Phase 1 — What's Included

- **`config/config.yaml`** — single source of truth for all synthetic-data
  parameters: 6 programs, 28 Indian states (with region + synthetic
  development index driving heterogeneity), volunteer counts, and all
  "messiness" injection rates (missing values, duplicates, outliers,
  inconsistent formatting, seasonality multipliers).
- **`src/data_generation.py`** — a fully offline (no external API / network
  dependency), seeded, reproducible script that generates four interlinked
  tables:
  - `programs_raw.csv` — 6 programs (dimension table)
  - `states_raw.csv` — 28 states with region/tier metadata (dimension table)
  - `volunteers_raw.csv` — 240+ synthetic volunteers with realistic messiness
  - `program_activity_raw.csv` — thousands of activity log rows (fact table)
    spanning Jan 2020 – Dec 2025, with seasonality, state heterogeneity,
    missing values, duplicates, and outliers deliberately injected.
  - A full audit trail of every injected data quality issue is written to
    `data/raw/GENERATION_LOG.txt` on each run.

### How to run Phase 1

```bash
# 1. Create environment
pip install -r requirements.txt
# (or: conda env create -f environment.yml && conda activate ngo-analytics)

# 2. Generate the synthetic dataset
python src/data_generation.py
```

This produces `data/raw/{programs_raw.csv, states_raw.csv, volunteers_raw.csv,
program_activity_raw.csv}` plus `data/raw/GENERATION_LOG.txt`.

## Coming in Later Phases

- **Phase 2:** Robust cleaning (deduplication, date/state standardization,
  imputation strategy) + engineered features (reach-per-volunteer-hour,
  retention rate, month-over-month growth) with a runnable end-to-end
  pipeline script.
- **Phase 3:** Exploratory data analysis, time-series trend analysis,
  correlation study, chi-square test of independence, and two-sample t-tests
  — each translated into plain-language business recommendations.
- **Phase 4:** PCA + K-Means clustering to segment states into performance
  tiers (with justified choice of *k*), and a logistic regression model
  framed strictly as a **lightweight exploratory proof-of-concept** for
  flagging at-risk states — **not** a production prediction system.
- **Phase 5:** A Streamlit dashboard with interactive filters, KPI cards, a
  cluster/tier map, and hypothesis-test result panels; plus static exported
  charts for the written report.
- **Phase 6:** Automated pytest test suite, and finalized documentation
  (methodology, data dictionary, data provenance/disclosure statement).

## License & Attribution

This is an educational/portfolio project built to demonstrate data analytics
engineering skills. It is not affiliated with, and does not represent real
data from, any actual NGO. "InAmigos Foundation" is used here as a fictional
placeholder name for a synthetic demo instance.
