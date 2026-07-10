# NGO Program Impact & Volunteer Analytics Platform

> **Status:** 🚧 Work in progress — built in sequential phases (currently
> through Phase 3 of 6). This README will be fully expanded with architecture
> diagrams, methodology, and results in **Phase 6**.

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
| 3 | EDA & Statistical Hypothesis Testing | ✅ Complete |
| 4 | Clustering (State Performance Tiers) & Exploratory Logistic Regression | ⏳ Pending |
| 5 | Streamlit Dashboard & Static Visual Reports | ⏳ Pending |
| 6 | Automated Testing & Final Documentation | ⏳ Pending |

## Repository Structure (current, through Phase 3)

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
│   ├── data_pipeline.py             <- orchestrates generation -> cleaning -> features
│   └── stats_analysis.py            <- EDA, correlations, chi-square, t-test (Phase 3)
├── data/
│   ├── raw/                        <- generated raw (intentionally messy) CSVs + generation log
│   └── processed/                  <- cleaned tables, feature tables, cleaning/FE audit logs
├── notebooks/
│   ├── 01_EDA.ipynb                 <- thin notebook wrapper around stats_analysis.py
│   └── _build_eda_notebook.py       <- utility that (re)generates the notebook JSON
├── reports/
│   ├── STATS_REPORT.txt             <- full plain-language statistical report
│   └── figures/                     <- 6 exported static PNG charts
├── dashboard/                        <- (Phase 5) Streamlit app
├── tests/                            <- (Phase 6) pytest suite
└── docs/                              <- (Phase 6) methodology & data dictionary
```

## Phase 3 — What's Included

- **`src/stats_analysis.py`** — the full Phase 3 analysis engine, covering:
  1. **Summary statistics** — volunteer demographics (gender, age, education,
     status), program/state distribution, and activity-volume descriptive
     stats.
  2. **Time-series trend analysis** — monthly activity volume with a 3-month
     rolling average, plus an explicit seasonality check (average hours by
     calendar month) that empirically confirms the Nov festive-season peak
     and Jun monsoon-slump trough engineered into the data back in Phase 1.
  3. **Correlation analysis** — Pearson correlation matrices at both the
     volunteer level (tenure, hours, reach, engagement consistency, age vs.
     retention) and the state level (development index vs. retention/reach),
     exported as a dual heatmap.
  4. **Chi-square test of independence** — tests whether volunteer retention
     is associated with program category, with contingency table, Cramer's V
     effect size, and a plain-language business interpretation either way.
  5. **Two-sample t-test** — compares average engagement consistency (share
     of eligible months with any logged activity) between Tier 1 (more
     developed) and Tier 3 (less developed) states, including a Levene's-test
     check to correctly choose Student's vs. Welch's t-test, Cohen's d effect
     size, and a business interpretation. This test was deliberately run on
     engagement consistency rather than raw hours contributed, since raw
     hours proved heavily right-skewed by a small number of outlier-capped
     activity logs — engagement consistency is bounded [0,1] and gives a
     more statistically defensible comparison.
  - Every statistic is accompanied by a **plain-language interpretation**
    written for NGO leadership, not just raw output — and every result
    (significant or not) is reported honestly.
  - All 6 charts are exported as static PNGs to `reports/figures/`, and the
    complete numeric + narrative report is persisted to
    `reports/STATS_REPORT.txt`.

- **`notebooks/01_EDA.ipynb`** — a deliberately thin notebook that imports
  and calls the exact same functions from `stats_analysis.py`, so the
  notebook can never drift out of sync with the "real" pipeline script.
  Regenerate it any time with `python notebooks/_build_eda_notebook.py`.

### How to run Phase 1 + 2 + 3

```bash
# 1. Create environment
pip install -r requirements.txt
# (or: conda env create -f environment.yml && conda activate ngo-analytics)

# 2. Run the full data pipeline (generation -> cleaning -> feature engineering)
python src/data_pipeline.py
# or: make pipeline

# 3. Run the EDA & statistical testing analysis
python src/stats_analysis.py
# or open notebooks/01_EDA.ipynb and "Run All"
```

This additionally produces:
- `reports/STATS_REPORT.txt` — full statistical report with business interpretations
- `reports/figures/{01_volunteer_demographics, 02_monthly_hours_trend, 03_seasonality_pattern, 04_correlation_heatmaps, 05_chi_square_retention_by_program, 06_ttest_engagement_by_tier}.png`

## Key Findings So Far (Phase 3)

| Test | Result | Business Implication |
|---|---|---|
| Chi-square: retention × program category | Not significant (p = 0.368) | Retention interventions should be organization-wide, not program-specific |
| Two-sample t-test: engagement consistency, Tier1 vs Tier3 | **Significant** (p = 0.0017, Cohen's d ≈ 0.51) | Lagging states need coordination-capacity investment, not just recruitment |

## Coming in Later Phases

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
