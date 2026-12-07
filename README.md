# 🌍 NGO Program Performance & Volunteer Analytics Platform

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg) ![Streamlit](https://img.shields.io/badge/Streamlit-Live-FF4B4B.svg) ![Dataset](https://img.shields.io/badge/Operational_Dataset-100%25_Synthetic-orange.svg)

Developed during a **Data Analytics internship at InAmigos Foundation**, this end-to-end analytics platform focuses on **NGO program-monitoring and volunteer-management workflows**. It analyzes volunteer participation and program-delivery data to explore engagement and retention patterns, assess regional performance, and surface decision-support insights for program planning and resource allocation.

The platform combines synthetic data generation, data cleaning, feature engineering, statistical analysis, exploratory modeling, and an interactive dashboard in a reproducible, six-phase workflow driven by a fixed random seed (`config/config.yaml`).

---

## 🚀 Live Dashboard

> **[View the Live Application](https://ngo-program-impact-analytics.streamlit.app/)**

The Streamlit dashboard (`dashboard/app.py`) is deployed on Streamlit Community Cloud.

* **Filter** by region, state, program category, and date range.
* **Explore** state performance tiers on an interactive bubble map.
* **Review** hypothesis-test and exploratory-model results on filtered data.

---

## ⚠️ Data Disclosure

**All operational records used in the analysis are 100% synthetically generated.** This includes volunteer, program, activity, and state-level performance data. No real InAmigos Foundation records, volunteer PII, or beneficiary data are included. The synthetic dataset is designed to represent realistic NGO operational data structures and data-quality challenges—including missing values, inconsistent formatting, duplicates, outliers, seasonality, and regional variation.

The dashboard also uses approximate state-centroid coordinates as geographic reference data for map-marker placement. The generated records and analytical outcomes are illustrative and should not be interpreted as measured results from InAmigos Foundation or any other NGO.

For the generation methodology and full disclosure, see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

---

## ⚡ Quick Start

```bash
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate it
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the analytics pipeline end-to-end
python src/data_pipeline.py
# Alternatively: make pipeline

# 5. Launch the dashboard locally
streamlit run dashboard/app.py

# 6. Run the automated test suite
pytest tests/ -v
# Alternatively: make test
```

Individual stages can be run on their own. See `python src/data_pipeline.py --help` or `make help`.

---

## 🗺️ Project Phases

| Phase | Focus | Key Artifacts |
| --- | --- | --- |
| 1 | Setup & Synthetic Data Generation | `src/data_generation.py`, `data/raw/*.csv` |
| 2 | Data Cleaning & Feature Engineering | `src/cleaning.py`, `src/feature_engineering.py`, `data/processed/*.csv` |
| 3 | EDA & Statistical Hypothesis Testing | `src/stats_analysis.py`, `notebooks/01_EDA.ipynb`, `reports/STATS_REPORT.txt` |
| 4 | Clustering & Exploratory Logistic Regression | `src/modeling.py`, `data/processed/state_clusters.csv`, `data/processed/logit_coefficients.csv` |
| 5 | Streamlit Dashboard & Static Visual Reports | `dashboard/app.py`, `reports/figures/` (10 charts) |
| 6 | Automated Testing & Documentation | `tests/` (37 pytest tests), `docs/` |

All six phases are complete. See [`docs/methodology.md`](docs/methodology.md) for the reasoning behind key methodological choices, including revisions to the t-test target metric and the K-Means `k`-selection logic.

The overall project has six phases; `src/data_pipeline.py` orchestrates the five data-processing stages.

---

## 📁 Repository Structure

```text
ngo-program-impact-analytics/
├── README.md                         <- this file
├── Makefile                          <- convenience shortcuts for pipeline stages
├── pytest.ini                        <- pytest configuration
├── requirements.txt                  <- Python dependencies
├── config/
│   └── config.yaml                   <- centralized configuration (seed, schemas, rates)
├── src/
│   ├── data_generation.py            <- Phase 1: synthetic data generation
│   ├── cleaning.py                   <- Phase 2: missing values, deduplication, standardization
│   ├── feature_engineering.py        <- Phase 2: analysis-ready feature tables
│   ├── data_pipeline.py              <- orchestrates the five data-processing stages
│   ├── stats_analysis.py             <- Phase 3: EDA, correlations, chi-square, t-test
│   └── modeling.py                   <- Phase 4: PCA/K-Means + exploratory logistic regression
├── data/
│   ├── raw/                          <- generated raw CSVs and generation log
│   └── processed/                    <- cleaned tables, features, model outputs, audit logs
├── notebooks/
│   ├── 01_EDA.ipynb                  <- thin notebook wrapper around stats_analysis.py
│   └── _build_eda_notebook.py        <- utility to regenerate the notebook
├── reports/
│   ├── STATS_REPORT.txt              <- plain-language statistical report
│   └── figures/                      <- exported static PNG charts and figure index
├── dashboard/
│   ├── app.py                        <- interactive Streamlit dashboard
│   └── state_geo.py                  <- latitude/longitude centroids for state map
├── tests/
│   ├── conftest.py                   <- shared pytest configuration
│   ├── test_pipeline.py              <- generation, cleaning, feature-engineering tests
│   └── test_stats.py                 <- statistical-analysis and modeling tests
└── docs/
    ├── methodology.md                <- methodology and design-decision rationale
    ├── data_dictionary.md             <- documented columns and tables
    └── DATA_PROVENANCE.md             <- synthetic-data disclosure and methodology
```

---

## What's In Each Phase

### Phase 1 — Synthetic Data Generation

`src/data_generation.py` produces four interlinked tables covering 6 programs, 28 Indian states, **240 cleaned volunteer profiles**, and approximately **3,700 raw activity logs** spanning January 2020–December 2025. Using a fixed random seed, it injects config-controlled data-quality challenges—missing values, near-duplicate records, inconsistent state-name and date formatting, implausible outliers, seasonal activity patterns, and state-level behavioral variation—and logs every injection to `data/raw/GENERATION_LOG.txt`.

Identity fields (names, emails, and phone numbers) are generated by a lightweight, dependency-free `SyntheticIdentityGenerator`; no third-party PII library is required.

### Phase 2 — Cleaning & Feature Engineering

`src/cleaning.py` standardizes **55 state-name variants in volunteer records and 137 in activity records** down to the canonical 28 states, and parses five raw date formats. It deduplicates volunteer registrations and activity logs, enforces referential integrity, imputes missing values using group-wise strategies, and non-destructively winsorizes outliers with an audit trail (`_raw` and `_flag` columns). Missing contact details are never fabricated.

`src/feature_engineering.py` derives volunteer-level, state-monthly, and state-summary feature tables, including `engagement_consistency` (the share of eligible months with logged activity), which is evaluated alongside raw activity volume in downstream analyses.

### Phase 3 — EDA & Statistical Hypothesis Testing

`src/stats_analysis.py` (wrapped in `notebooks/01_EDA.ipynb`) covers summary statistics, seasonality and time-series trends, correlation analysis, a chi-square test of independence, and a two-sample t-test. Results are paired with plain-language interpretations, including when findings are not statistically significant.

### Phase 4 — Clustering & Exploratory Modeling

> ⚠️ **The models in this phase are lightweight exploratory proof-of-concepts** on a small, synthetic dataset. They are not validated predictive systems, causal models, or production decision engines. See the disclosure at the top of `src/modeling.py`.

`src/modeling.py` segments the 28 states into three performance tiers using PCA and K-Means, selecting `k = 3` through silhouette-score evaluation and minimum-cluster-size constraints. It also fits an exploratory logistic regression at the volunteer level to examine candidate factors associated with non-retention, then aggregates predicted risk to the state level.

### Phase 5 — Interactive Dashboard

`dashboard/app.py` is a Streamlit application — **[live here](https://ngo-program-impact-analytics.streamlit.app/)** — that reads from `data/processed/`; it does not regenerate data or refit models. Sidebar filters for region, state, program category, and date range drive the KPI row and four tabs: Overview, State Explorer (approximate bubble map), Hypothesis Tests, and Exploratory Model.

Hypothesis tests are recomputed on the filtered subset. Filtered results should be treated as exploratory: changing filters alters the sample being analyzed and does not constitute confirmatory evidence.

### Phase 6 — Testing & Documentation

`tests/test_pipeline.py` and `tests/test_stats.py` contain **37 automated pytest tests** across data generation, cleaning, feature engineering, statistical analysis, and modeling. The `docs/` directory contains the methodology write-up, data dictionary, and data-provenance disclosure.

---

## 📊 Key Findings

| Analysis | Result | Interpretation |
| --- | --- | --- |
| Chi-square: retention × program category | Not statistically significant ($p = 0.368$) | No statistically significant association was detected in this synthetic sample; this does not establish that retention is independent of program category. |
| Two-sample t-test: engagement consistency, Tier 1 vs. Tier 3 | **Significant** ($p = 0.0017$, Cohen's $d \approx 0.51$) | The sample shows a medium-sized difference in engagement consistency between tiers, supporting further investigation rather than identifying a specific causal intervention. |
| K-Means clustering ($k = 3$) | 14 High-Performing / 4 Emerging / 10 Needs-Support states | Groups states into interpretable tiers for further review; clusters alone do not establish resource-allocation priorities. |
| Exploratory logistic regression | Engagement consistency: $\text{OR} \approx 0.45$; tenure: $\text{OR} \approx 2.06$ | In this fitted model, these features are associated with modeled non-retention risk; odds ratios reflect predictor scaling and outcome encoding and are not causal effects. |
| Cross-model disagreement | Telangana and Sikkim: High-Performing cluster, but low retention and high individual risk | Aggregate state-level tiers can mask volunteer-level retention risk, making both levels worth examining together. |

**Interpretation note:** These results describe patterns in a synthetic dataset, not measured outcomes from real NGO operations. Statistical associations do not establish causation, and exploratory clusters or risk estimates should not be used as operational recommendations without validation on real-world data.

---

## 🛠️ Deployment

The dashboard is deployed on **Streamlit Community Cloud**, using `dashboard/app.py` as its entry point and `requirements.txt` as its dependency manifest. For local setup and execution, follow the Quick Start instructions above.

---

## 📝 License & Attribution

Released under the [MIT License](LICENSE).

This project focuses on NGO program monitoring and volunteer management. All records, program data, activity logs, and analytical outcomes in this repository and deployed demo are synthetic and do not represent actual foundation operations.
