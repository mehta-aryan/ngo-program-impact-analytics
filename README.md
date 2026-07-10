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
| 4 | Clustering (State Performance Tiers) & Exploratory Logistic Regression | ✅ Complete |
| 5 | Streamlit Dashboard & Static Visual Reports | ✅ Complete |
| 6 | Automated Testing & Final Documentation | ⏳ Pending |

## Repository Structure (current, through Phase 5)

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
│   ├── data_pipeline.py             <- orchestrates all 5 pipeline stages
│   ├── stats_analysis.py            <- EDA, correlations, chi-square, t-test (Phase 3)
│   └── modeling.py                  <- PCA/K-Means clustering + exploratory logistic regression (Phase 4)
├── data/
│   ├── raw/                        <- generated raw (intentionally messy) CSVs + generation log
│   └── processed/                  <- cleaned tables, feature tables, cluster/risk outputs, audit logs
├── notebooks/
│   ├── 01_EDA.ipynb                 <- thin notebook wrapper around stats_analysis.py
│   └── _build_eda_notebook.py       <- utility that (re)generates the notebook JSON
├── reports/
│   ├── STATS_REPORT.txt             <- full plain-language statistical report (Phase 3)
│   ├── MODELING_REPORT.txt          <- full plain-language clustering/modeling report (Phase 4)
│   └── figures/                     <- 10 exported static PNG charts + index README
├── dashboard/
│   ├── app.py                        <- interactive Streamlit dashboard (Phase 5)
│   └── state_geo.py                  <- static lat/lon centroids for the 28-state bubble map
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

## Phase 4 — What's Included

> ⚠️ **Modeling framing notice:** every model in this phase is a
> **lightweight, exploratory proof-of-concept** built on a small (28-state,
> 240-volunteer), entirely synthetic dataset. Nothing here is a validated
> predictive system, a causal model, or a production decision engine — see
> the disclosure at the top of `src/modeling.py` for the full statement.

- **`src/modeling.py`** — the full Phase 4 clustering + modeling engine:
  - **PCA + K-Means state clustering.** Six state-level features (retention
    rate, engagement consistency, log-transformed reach-per-volunteer,
    hours-per-volunteer, volunteer count, development index) are
    standardized and clustered. *k* is chosen empirically — inertia (elbow)
    and silhouette score are computed across k=2–6, and rather than
    blindly taking the silhouette argmax (which at n=28 can pick out an
    unstable singleton cluster), the script selects the smallest k that is
    within a small margin of the best silhouette score **and** keeps every
    cluster at a viable size (≥3 states). This lands on **k=3**, which also
    conveniently maps onto the existing High-Performing / Emerging /
    Needs-Support framing. Clusters are labeled from their actual centroid
    characteristics, not arbitrary indices.
  - **Exploratory logistic regression.** Modeled at the *volunteer* level
    (n=240, not the 28 states) for a statistically defensible sample size,
    predicting `at_risk` (= not retained) from engagement consistency,
    tenure, average monthly hours, state development index, and program
    category. Reports accuracy/precision/recall/F1/ROC-AUC (with an
    explicit small-sample caveat), a confusion matrix, and — the more
    useful output for an exploratory model — **odds ratios per predictor**
    with plain-language interpretation.
  - **Combined "states to watch" table** — aggregates predicted volunteer
    risk up to the state level and merges it with the cluster labels,
    surfacing a genuinely interesting finding: a couple of states (e.g.
    Telangana) cluster as "High-Performing" on aggregate output metrics
    while still showing low retention and high individual-level predicted
    risk — flagged explicitly as a real, useful disagreement between the
    two models rather than smoothed over.

### How to run Phase 1 + 2 + 3 + 4

```bash
# 1. Create environment
pip install -r requirements.txt
# (or: conda env create -f environment.yml && conda activate ngo-analytics)

# 2. Run the entire pipeline end-to-end (generation -> cleaning ->
#    feature engineering -> stats/EDA -> clustering/modeling)
python src/data_pipeline.py
# or: make pipeline

# Run an individual stage:
python src/data_pipeline.py --only modeling
# or: make models
```

This additionally produces:
- `reports/MODELING_REPORT.txt` — full clustering + modeling report with business interpretations
- `reports/figures/{07_kmeans_k_selection, 08_state_clusters_pca, 09_logit_coefficients, 10_logit_roc_curve}.png`
- `data/processed/state_clusters.csv` — all 28 states with cluster assignment + tier label
- `data/processed/logit_coefficients.csv` — exploratory model coefficients & odds ratios
- `data/processed/states_to_watch.csv` — combined clustering + risk-model output for Phase 5

## Phase 5 — What's Included

- **`dashboard/app.py`** — an interactive Streamlit dashboard, purely a
  *consumption* layer over `data/processed/` (it never regenerates,
  re-cleans, or re-fits anything itself — if the processed data is
  missing, it shows a clear, actionable error pointing at
  `python src/data_pipeline.py` rather than a raw traceback).
  - **Sidebar filters**: region, state, program category, and activity
    date range — all KPIs and charts react live.
  - **KPI row**: total volunteers, retention rate, total hours, total
    beneficiaries reached — recomputed from the filtered data every time.
  - **Overview tab**: monthly activity trend (dual-axis: hours + active
    volunteers), volunteer counts and retention by program category,
    status breakdown.
  - **State Explorer tab**: an approximate bubble map (state centroid
    coordinates, honestly labeled as approximate rather than a true
    choropleth) colored by K-Means performance tier and sized by
    volunteer count, plus a full state-level KPI table.
  - **Hypothesis Tests tab**: the Phase 3 chi-square and t-test,
    **recomputed live** on whatever subset of volunteers the current
    filters leave in play (using the same scipy methodology as
    `src/stats_analysis.py`), with graceful fallback messaging if a
    filter selection leaves too little variation to run a test (e.g., a
    single program category selected) rather than crashing.
  - **Exploratory Model tab**: cluster profiles, logistic regression
    coefficients/odds ratios, and the "states to watch" table — with the
    same explicit "lightweight exploratory proof-of-concept, not a
    production system" warning carried into the UI itself, not just the
    underlying code comments.
- **`dashboard/state_geo.py`** — static, publicly-known latitude/longitude
  centroids for all 28 states, used only to place approximate bubble-map
  markers.

### How to run the dashboard

```bash
# Make sure the pipeline has been run at least once first:
python src/data_pipeline.py

# Then launch the dashboard:
streamlit run dashboard/app.py
```

## Key Findings So Far

| Analysis | Result | Business Implication |
|---|---|---|
| Chi-square: retention × program category | Not significant (p = 0.368) | Retention interventions should be organization-wide, not program-specific |
| Two-sample t-test: engagement consistency, Tier1 vs Tier3 | **Significant** (p = 0.0017, Cohen's d ≈ 0.51) | Lagging states need coordination-capacity investment, not just recruitment |
| K-Means clustering (k=3) | 14 High-Performing / 4 Emerging / 10 Needs-Support states | Gives leadership a concrete shortlist for coordination-capacity investment |
| Exploratory logistic regression | Engagement consistency ↓ risk (OR≈0.45); tenure ↑ risk (OR≈2.06) | Consistency-building engagement tactics likely matter more than tenure alone |

## Coming in Later Phases

- **Phase 6:** Automated pytest test suite, and finalized documentation
  (methodology, data dictionary, data provenance/disclosure statement).

## License & Attribution

This is an educational/portfolio project built to demonstrate data analytics
engineering skills. It is not affiliated with, and does not represent real
data from, any actual NGO. "InAmigos Foundation" is used here as a fictional
placeholder name for a synthetic demo instance.
