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
| 2 | Data Cleaning & Feature Engineering Pipeline | ✅ Complete |
| 3 | EDA & Statistical Hypothesis Testing | ⏳ Pending |
| 4 | Clustering (State Performance Tiers) & Exploratory Logistic Regression | ⏳ Pending |
| 5 | Streamlit Dashboard & Static Visual Reports | ⏳ Pending |
| 6 | Automated Testing & Final Documentation | ⏳ Pending |

## Repository Structure (current, through Phase 2)

```
ngo-program-impact-analytics/
├── README.md                      <- this file
├── Makefile                        <- convenience shortcuts for pipeline stages
├── requirements.txt                <- pip dependencies
├── environment.yml                 <- conda environment (alternative)
├── config/
│   └── config.yaml                 <- all generation/cleaning parameters (single source of truth)
├── src/
│   ├── data_generation.py          <- synthetic data generation engine (Phase 1)
│   ├── cleaning.py                  <- missing values, dedup, standardization (Phase 2)
│   ├── feature_engineering.py       <- derived analysis-ready feature tables (Phase 2)
│   └── data_pipeline.py             <- orchestrates generation -> cleaning -> features
├── data/
│   ├── raw/                        <- generated raw (intentionally messy) CSVs + generation log
│   └── processed/                  <- cleaned tables, feature tables, cleaning/FE audit logs
├── notebooks/                       <- (Phase 3) EDA notebooks
├── reports/
│   └── figures/                     <- (Phase 5) exported static charts
├── dashboard/                        <- (Phase 5) Streamlit app
├── tests/                            <- (Phase 6) pytest suite
└── docs/                              <- (Phase 6) methodology & data dictionary
```

## Phase 2 — What's Included

- **`src/cleaning.py`** — reads the messy raw tables and produces clean,
  analysis-ready tables in `data/processed/`:
  - Standardizes all 28 state names from 55-137 messy raw string variants
    (whitespace, casing, abbreviations) back to a canonical list.
  - Parses 5 different real-world date string formats into a single
    canonical datetime column.
  - Detects and resolves near-duplicate volunteer registrations (keeping the
    earliest / most-complete record) and drops exact-duplicate activity logs.
  - Imputes missing values using **documented, defensible strategies**
    (group-wise medians, not blind global means/constants) — age by
    (state, program), hours by activity type, beneficiaries via an
    effort-based ratio estimate. Contact fields (email/phone) are **never
    fabricated** — missing values become an explicit `"Not Provided"`.
  - Caps implausible outliers (e.g. 9999-hour activity logs, ages of 5 or
    108) via non-destructive winsorization, always preserving the original
    raw value in a parallel `_raw` column plus a boolean flag column.
  - Every transformation is counted and logged to
    `data/processed/CLEANING_REPORT.txt`.

- **`src/feature_engineering.py`** — derives three analysis-ready feature
  tables from the cleaned data:
  - `volunteer_features.csv` — tenure, total hours/beneficiaries,
    reach-per-hour, active-months count, recency (months since last
    activity), engagement consistency, and a retention flag.
  - `state_monthly_features.csv` — monthly active volunteers, hours,
    beneficiaries reached, and month-over-month growth % per state.
  - `state_summary_features.csv` — all-time per-state rollups (retention
    rate, avg reach per volunteer, avg engagement consistency) joined with
    region/development-index/tier metadata, ready for Phase 4 clustering.
  - Logged to `data/processed/FEATURE_ENGINEERING_LOG.txt`.

- **`src/data_pipeline.py`** + **`Makefile`** — orchestrate all three stages
  end-to-end, with flags to skip regeneration or run a single stage.

### How to run Phase 1 + 2

```bash
# 1. Create environment
pip install -r requirements.txt
# (or: conda env create -f environment.yml && conda activate ngo-analytics)

# 2. Run the full pipeline (generation -> cleaning -> feature engineering)
python src/data_pipeline.py
# or: make pipeline

# Other useful commands:
python src/data_pipeline.py --skip-generation   # reuse existing data/raw/*.csv
python src/data_pipeline.py --only cleaning     # run a single stage
make clean-outputs                               # remove all generated CSVs
```

This produces:
- `data/raw/{programs_raw.csv, states_raw.csv, volunteers_raw.csv, program_activity_raw.csv, GENERATION_LOG.txt}`
- `data/processed/{programs_clean.csv, states_clean.csv, volunteers_clean.csv, program_activity_clean.csv, CLEANING_REPORT.txt}`
- `data/processed/{volunteer_features.csv, state_monthly_features.csv, state_summary_features.csv, FEATURE_ENGINEERING_LOG.txt}`

## Coming in Later Phases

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
