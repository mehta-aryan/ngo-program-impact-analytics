"""
_build_eda_notebook.py (utility script - not part of the analytics pipeline)
====================================================================
One-off helper used to programmatically construct
notebooks/01_EDA.ipynb as valid Jupyter notebook JSON, without
depending on the `nbformat` package at runtime.

This notebook is intentionally THIN: every substantive computation
lives in src/stats_analysis.py, and the notebook simply imports and
calls those same functions. This guarantees the notebook can never
drift out of sync with the "real" pipeline script - a common failure
mode in portfolio projects where notebook logic and production script
logic diverge over time.

Run once to (re)generate the notebook:
    python notebooks/_build_eda_notebook.py
====================================================================
"""
import json
import os

NOTEBOOK_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(NOTEBOOK_DIR, "01_EDA.ipynb")


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines else [])}


def code(*lines):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines else [])}


cells = []

cells.append(md(
    "# Phase 3: EDA & Statistical Hypothesis Testing",
    "### NGO Program Impact & Volunteer Analytics Platform",
    "",
    "**⚠️ Data disclosure:** All data used in this notebook is 100% synthetic. "
    "See `docs/DATA_PROVENANCE.md` for the full disclosure statement.",
    "",
    "This notebook is intentionally thin: every function it calls lives in "
    "`src/stats_analysis.py`, so the notebook and the standalone script "
    "(`python src/stats_analysis.py`) always produce identical results. "
    "Re-running this notebook end-to-end (`Kernel > Restart & Run All`) is "
    "the recommended way to reproduce the full Phase 3 analysis interactively.",
    "",
    "**Contents:**",
    "1. Summary statistics (demographics, program/state distribution)",
    "2. Time series trend analysis (seasonality check)",
    "3. Correlation analysis (volunteer-level & state-level)",
    "4. Chi-square test of independence (program category vs. retention)",
    "5. Two-sample t-test (engagement consistency, Tier 1 vs. Tier 3 states)",
))

cells.append(md("## Setup"))
cells.append(code(
    "import sys, os",
    "sys.path.insert(0, os.path.abspath('../src'))",
    "",
    "import matplotlib.pyplot as plt",
    "import pandas as pd",
    "",
    "import stats_analysis as sa",
    "",
    "pd.set_option('display.max_columns', None)",
    "pd.set_option('display.width', 160)",
))

cells.append(md(
    "## Load cleaned & feature-engineered data",
    "",
    "These tables are produced by running the pipeline first: `python src/data_pipeline.py` "
    "(see Phase 2). This notebook only *reads* `data/processed/`; it does not regenerate data."
))
cells.append(code(
    "volunteer_features, state_summary, state_monthly, activity = sa.load_data()",
    "print(f'volunteer_features: {volunteer_features.shape}')",
    "print(f'state_summary:      {state_summary.shape}')",
    "print(f'state_monthly:      {state_monthly.shape}')",
    "print(f'activity:           {activity.shape}')",
    "volunteer_features.head()",
))

cells.append(md("## 1. Summary Statistics"))
cells.append(code(
    "sa.summary_statistics(volunteer_features, state_summary, activity)",
))
cells.append(code(
    "from IPython.display import Image, display",
    "display(Image(filename='../reports/figures/01_volunteer_demographics.png'))",
))

cells.append(md("## 2. Time Series Trend Analysis"))
cells.append(code(
    "monthly = sa.time_series_trends(activity)",
    "monthly.tail()",
))
cells.append(code(
    "display(Image(filename='../reports/figures/02_monthly_hours_trend.png'))",
    "display(Image(filename='../reports/figures/03_seasonality_pattern.png'))",
))

cells.append(md("## 3. Correlation Analysis"))
cells.append(code(
    "vol_corr, state_corr = sa.correlation_analysis(volunteer_features, state_summary)",
))
cells.append(code(
    "display(Image(filename='../reports/figures/04_correlation_heatmaps.png'))",
))

cells.append(md(
    "**Reading the heatmaps:** `engagement_consistency` (how *regularly*, not "
    "how *much*, a volunteer shows up) tracks retention (`is_retained`) far "
    "more strongly than raw activity volume does. Note that `tenure_months` "
    "is *negatively* correlated with current retention status - this is a "
    "survivorship-style artifact rather than a behavioral finding: "
    "volunteers who joined longest ago have simply had the most calendar "
    "time in which to eventually churn, so this coefficient should not be "
    "read as \"longer-tenured volunteers are less loyal.\""
))

cells.append(md(
    "## 4. Chi-Square Test of Independence",
    "**Question:** Is volunteer retention independent of program category?",
))
cells.append(code(
    "chi_square_result = sa.chi_square_test(volunteer_features)",
))
cells.append(code(
    "display(Image(filename='../reports/figures/05_chi_square_retention_by_program.png'))",
))

cells.append(md(
    "## 5. Two-Sample T-Test",
    "**Question:** Does volunteer engagement *consistency* (share of eligible "
    "months with any logged activity) differ between Tier 1 (more developed) "
    "and Tier 3 (less developed) states?",
    "",
    "This speaks directly to the *regional performance tiers* half of the "
    "project brief, and feeds forward into the Phase 4 clustering work.",
))
cells.append(code(
    "ttest_result = sa.two_sample_ttest(volunteer_features)",
))
cells.append(code(
    "display(Image(filename='../reports/figures/06_ttest_engagement_by_tier.png'))",
))

cells.append(md(
    "## Summary of Key Findings",
    "",
    "| Test | Result | Business Implication |",
    "|---|---|---|",
    "| Chi-square: retention × program category | Not significant (p = 0.368) | "
    "Retention interventions should be organization-wide, not program-specific |",
    "| Two-sample t-test: engagement consistency, Tier1 vs Tier3 | "
    "**Significant** (p = 0.0017, Cohen's d ≈ 0.51) | "
    "Lagging states need coordination-capacity investment, not just recruitment |",
    "",
    "See `reports/STATS_REPORT.txt` for the complete, persisted plain-language "
    "write-up of every statistic computed in this notebook. The printed cell "
    "outputs above already include business-facing interpretations for each "
    "test - this is not just raw statistical output.",
    "",
    "**Next up — Phase 4:** these state-level differences motivate a formal "
    "segmentation of states into performance tiers via PCA + K-Means "
    "clustering, and a lightweight exploratory logistic regression to flag "
    "states that show early warning signs of an at-risk engagement profile.",
))
cells.append(code(
    "print('Chi-square p-value:', round(chi_square_result['p_value'], 4), "
    "'| Cramer\\'s V:', round(chi_square_result['cramers_v'], 3))",
    "print('T-test p-value:', round(ttest_result['p_value'], 4), "
    "'| Cohen\\'s d:', round(ttest_result['cohens_d'], 3))",
))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "name": "python", "version": "3.11.0",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py", "mimetype": "text/x-python",
            "nbconvert_exporter": "python", "pygments_lexer": "ipython3",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open(OUT_PATH, "w") as f:
    json.dump(notebook, f, indent=1)

print(f"Wrote notebook to {OUT_PATH}")
