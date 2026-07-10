"""
stats_analysis.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 3: EDA & Statistical Hypothesis Testing

Reads the cleaned + feature-engineered tables from data/processed/
and produces:
  1. Summary statistics (demographics, program/state distribution,
     activity volume descriptives)
  2. Time-series trend analysis (monthly activity volume, rolling
     average, validating the seasonality built into the synthetic
     data in Phase 1)
  3. Correlation matrices (volunteer-level and state-level numeric
     features) with an exported heatmap
  4. Chi-square test of independence: program_category vs retention
  5. Two-sample t-test: engagement consistency, Tier 1 vs Tier 3 states

Every statistical result is accompanied by a plain-language,
business-facing interpretation (not just raw output), and all
figures are exported as static PNGs to reports/figures/ for use in
the final written report / dashboard (Phase 5).

All numeric results + interpretations are also persisted to
reports/STATS_REPORT.txt so the full analysis is reviewable without
re-running the script.

NOTE: notebooks/01_EDA.ipynb (added alongside this script) is a thin,
genuinely-runnable notebook that imports and calls these same
functions, so notebook and script never diverge.
====================================================================
"""

import os
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless rendering - no display server required
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
import yaml

# --------------------------------------------------------------------------
# PATH & CONFIG SETUP
# --------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.yaml")

with open(CONFIG_PATH, "r") as f:
    CFG = yaml.safe_load(f)

PROCESSED_DIR = os.path.join(PROJECT_ROOT, CFG["paths"]["processed_dir"])
FIGURES_DIR = os.path.join(PROJECT_ROOT, CFG["paths"]["figures_dir"])
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

ALPHA = 0.05  # significance threshold used throughout

# --------------------------------------------------------------------------
# PLOTTING STYLE
# --------------------------------------------------------------------------
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["font.size"] = 10

# --------------------------------------------------------------------------
# LOGGING
# --------------------------------------------------------------------------
LOG_PATH = os.path.join(REPORTS_DIR, "STATS_REPORT.txt")
logger = logging.getLogger("stats_analysis")
logger.setLevel(logging.INFO)
logger.handlers = []

fh = logging.FileHandler(LOG_PATH, mode="w")
fh.setFormatter(logging.Formatter("%(message)s"))
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(fh)
logger.addHandler(ch)


def section(title):
    logger.info("\n" + "=" * 78)
    logger.info(title)
    logger.info("=" * 78)


# ==========================================================================
# LOAD DATA
# ==========================================================================
def load_data():
    volunteer_features = pd.read_csv(
        os.path.join(PROCESSED_DIR, "volunteer_features.csv"),
        parse_dates=["join_date", "last_activity_date", "first_activity_date"],
    )
    state_summary = pd.read_csv(os.path.join(PROCESSED_DIR, "state_summary_features.csv"))
    state_monthly = pd.read_csv(os.path.join(PROCESSED_DIR, "state_monthly_features.csv"))
    activity = pd.read_csv(
        os.path.join(PROCESSED_DIR, "program_activity_clean.csv"),
        parse_dates=["activity_date"],
    )
    return volunteer_features, state_summary, state_monthly, activity


# ==========================================================================
# 1. SUMMARY STATISTICS
# ==========================================================================
def summary_statistics(vf, ssf, activity):
    section("1. SUMMARY STATISTICS")

    logger.info("\n--- Volunteer demographics (n=%d) ---", len(vf))
    logger.info("Gender distribution:\n%s", vf["gender"].value_counts().to_string())
    logger.info("\nAge bracket distribution:\n%s", vf["age_bracket"].value_counts().sort_index().to_string())
    logger.info("\nEducation level distribution:\n%s", vf["education_level"].value_counts().to_string())
    logger.info("\nStatus distribution:\n%s", vf["status"].value_counts().to_string())
    logger.info("\nOverall retention rate: %.1f%%", vf["is_retained"].mean() * 100)

    logger.info("\n--- Program distribution (primary program assignment) ---")
    logger.info("%s", vf["program_category"].value_counts().to_string())

    logger.info("\n--- Regional distribution (volunteers by region) ---")
    logger.info("%s", vf["region"].value_counts().to_string())

    logger.info("\n--- Activity volume descriptive statistics ---")
    desc_cols = ["hours_contributed", "beneficiaries_reached"]
    logger.info("\n%s", activity[desc_cols].describe().round(2).to_string())

    logger.info("\n--- Volunteer-level engagement descriptive statistics ---")
    eng_cols = ["tenure_months", "total_hours", "total_beneficiaries",
                "reach_per_hour", "engagement_consistency"]
    logger.info("\n%s", vf[eng_cols].describe().round(2).to_string())

    logger.info("\n--- State-level summary (top 5 by avg_reach_per_volunteer) ---")
    top5 = ssf.sort_values("avg_reach_per_volunteer", ascending=False).head(5)
    logger.info("\n%s", top5[["state", "state_tier", "total_volunteers",
                               "retention_rate", "avg_reach_per_volunteer"]].to_string(index=False))

    logger.info("\n--- State-level summary (bottom 5 by retention_rate) ---")
    bottom5 = ssf.sort_values("retention_rate", ascending=True).head(5)
    logger.info("\n%s", bottom5[["state", "state_tier", "total_volunteers",
                                  "retention_rate", "avg_reach_per_volunteer"]].to_string(index=False))

    # --- Export a demographic summary figure -------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    gender_counts = vf["gender"].value_counts()
    axes[0].pie(gender_counts.values, labels=gender_counts.index, autopct="%1.0f%%",
                colors=sns.color_palette("deep", len(gender_counts)), startangle=90)
    axes[0].set_title("Volunteer Gender Distribution")

    age_order = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    age_counts = vf["age_bracket"].value_counts().reindex(age_order).fillna(0)
    sns.barplot(x=age_counts.index, y=age_counts.values, ax=axes[1], color=sns.color_palette("deep")[0])
    axes[1].set_title("Volunteer Age Distribution")
    axes[1].set_xlabel("Age Bracket")
    axes[1].set_ylabel("Volunteer Count")
    axes[1].tick_params(axis="x", rotation=30)

    status_counts = vf["status"].value_counts()
    sns.barplot(x=status_counts.index, y=status_counts.values, ax=axes[2], color=sns.color_palette("deep")[2])
    axes[2].set_title("Volunteer Status Distribution")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Volunteer Count")
    axes[2].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "01_volunteer_demographics.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("\nExported figure: %s", out_path)


# ==========================================================================
# 2. TIME SERIES TREND ANALYSIS
# ==========================================================================
def time_series_trends(activity):
    section("2. TIME SERIES TREND ANALYSIS")

    monthly = activity.groupby("year_month").agg(
        total_hours=("hours_contributed", "sum"),
        total_beneficiaries=("beneficiaries_reached", "sum"),
        active_volunteers=("volunteer_id", "nunique"),
        total_activities=("activity_id", "count"),
    ).reset_index()
    monthly["year_month_dt"] = pd.to_datetime(monthly["year_month"])
    monthly = monthly.sort_values("year_month_dt").reset_index(drop=True)
    monthly["hours_rolling_3mo"] = monthly["total_hours"].rolling(window=3, min_periods=1).mean()

    logger.info("\nMonthly activity volume computed across %d months "
                "(%s to %s).", len(monthly),
                monthly["year_month"].iloc[0], monthly["year_month"].iloc[-1])

    # --- Seasonality check: average total_hours by calendar month -----------
    monthly["calendar_month"] = monthly["year_month_dt"].dt.month
    seasonal_avg = monthly.groupby("calendar_month")["total_hours"].mean().round(1)
    peak_month = seasonal_avg.idxmax()
    trough_month = seasonal_avg.idxmin()
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    logger.info("\nAverage total_hours by calendar month (seasonality check):\n%s",
                seasonal_avg.rename(index=lambda m: month_names[m-1]).to_string())
    logger.info("\nPlain-language interpretation: Volunteer activity peaks in "
                "%s and is lowest in %s, consistent with a festive-season "
                "volunteering surge and a summer/monsoon slowdown. Program "
                "coordinators should plan staffing, supply pre-positioning, "
                "and recruitment drives around this predictable annual cycle "
                "rather than assuming flat month-to-month demand.",
                month_names[peak_month-1], month_names[trough_month-1])

    # --- Export time series figure --------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(monthly["year_month_dt"], monthly["total_hours"], marker="o", markersize=3,
            linewidth=1, alpha=0.5, label="Monthly Total Hours", color=sns.color_palette("deep")[0])
    ax.plot(monthly["year_month_dt"], monthly["hours_rolling_3mo"], linewidth=2.5,
            label="3-Month Rolling Average", color=sns.color_palette("deep")[3])
    ax.set_title("Monthly Volunteer Hours Contributed Over Time (2020-2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Hours Contributed")
    ax.legend(loc="upper left")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "02_monthly_hours_trend.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("\nExported figure: %s", out_path)

    # --- Export seasonality bar chart --------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [sns.color_palette("deep")[3] if m in (peak_month, trough_month)
              else sns.color_palette("deep")[0] for m in seasonal_avg.index]
    ax.bar([month_names[m-1] for m in seasonal_avg.index], seasonal_avg.values, color=colors)
    ax.set_title("Average Monthly Hours by Calendar Month (Seasonality Pattern)")
    ax.set_xlabel("Calendar Month")
    ax.set_ylabel("Average Total Hours")
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "03_seasonality_pattern.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported figure: %s", out_path)

    return monthly


# ==========================================================================
# 3. CORRELATION ANALYSIS
# ==========================================================================
def correlation_analysis(vf, ssf):
    section("3. CORRELATION ANALYSIS")

    vol_numeric_cols = ["age", "tenure_months", "total_hours", "total_beneficiaries",
                         "reach_per_hour", "avg_monthly_hours", "engagement_consistency",
                         "is_retained"]
    vol_corr = vf[vol_numeric_cols].corr(method="pearson").round(2)
    logger.info("\n--- Volunteer-level correlation matrix (Pearson) ---\n%s",
                vol_corr.to_string())

    # Highlight the correlation most relevant to retention drivers
    retention_corrs = vol_corr["is_retained"].drop("is_retained").sort_values(
        key=lambda s: s.abs(), ascending=False
    )
    top_driver = retention_corrs.index[0]
    top_corr_val = retention_corrs.iloc[0]
    logger.info("\nPlain-language interpretation: Among volunteer-level "
                "features, '%s' shows the strongest linear association with "
                "retention (r = %.2f). %s This suggests %s is a useful signal "
                "to monitor for early identification of disengagement risk, "
                "though correlation alone does not establish causation.",
                top_driver, top_corr_val,
                "A positive value means higher values of this feature tend to "
                "accompany continued engagement." if top_corr_val > 0 else
                "A negative value means higher values of this feature tend to "
                "accompany disengagement.",
                top_driver)

    state_numeric_cols = ["development_index", "retention_rate", "avg_engagement_consistency",
                           "avg_reach_per_volunteer", "avg_hours_per_volunteer", "avg_tenure_months"]
    state_corr = ssf[state_numeric_cols].corr(method="pearson").round(2)
    logger.info("\n--- State-level correlation matrix (Pearson) ---\n%s",
                state_corr.to_string())

    dev_retention_corr = state_corr.loc["development_index", "retention_rate"]
    logger.info("\nPlain-language interpretation: The correlation between a "
                "state's development_index and its volunteer retention_rate "
                "is r = %.2f. %s",
                dev_retention_corr,
                "This indicates more-developed states tend to retain "
                "volunteers somewhat better, possibly reflecting stronger "
                "local program infrastructure and support." if dev_retention_corr > 0.3 else
                "This is a weak relationship, suggesting retention is driven "
                "more by program- or volunteer-level factors than by "
                "state-level development alone.")

    # --- Export correlation heatmaps -------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    sns.heatmap(vol_corr, annot=True, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                ax=axes[0], square=True, cbar_kws={"shrink": 0.8}, fmt=".2f")
    axes[0].set_title("Volunteer-Level Feature Correlations")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].tick_params(axis="y", rotation=0)

    sns.heatmap(state_corr, annot=True, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                ax=axes[1], square=True, cbar_kws={"shrink": 0.8}, fmt=".2f")
    axes[1].set_title("State-Level Feature Correlations")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].tick_params(axis="y", rotation=0)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "04_correlation_heatmaps.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("\nExported figure: %s", out_path)

    return vol_corr, state_corr


# ==========================================================================
# 4. CHI-SQUARE TEST OF INDEPENDENCE
# Question: Is volunteer retention independent of the program category
# they serve in? This directly informs whether certain program lines
# need targeted retention interventions.
# ==========================================================================
def chi_square_test(vf):
    section("4. CHI-SQUARE TEST OF INDEPENDENCE: Program Category vs. Retention")

    logger.info("\nNull Hypothesis (H0): Volunteer retention status is "
                "independent of program category (i.e., retention does not "
                "differ meaningfully by program).")
    logger.info("Alternative Hypothesis (H1): Volunteer retention status is "
                "associated with program category (i.e., some programs "
                "retain volunteers at meaningfully different rates).")

    vf = vf.copy()
    vf["retention_label"] = np.where(vf["is_retained"] == 1, "Retained", "Not Retained")

    contingency = pd.crosstab(vf["program_category"], vf["retention_label"])
    logger.info("\nContingency table (observed counts):\n%s", contingency.to_string())

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    # Cramer's V effect size
    n = contingency.values.sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = np.sqrt((chi2 / n) / min_dim) if min_dim > 0 else np.nan

    logger.info("\nTest statistic: chi2 = %.3f, degrees of freedom = %d, "
                "p-value = %.4f", chi2, dof, p_value)
    logger.info("Effect size (Cramer's V): %.3f", cramers_v)

    if p_value < ALPHA:
        conclusion = (
            f"Since p = {p_value:.4f} is below the {ALPHA} significance "
            f"threshold, we reject the null hypothesis. There IS a "
            f"statistically significant association between program "
            f"category and volunteer retention."
        )
        effect_note = (
            "small" if cramers_v < 0.2 else "moderate" if cramers_v < 0.4 else "large"
        )
        business_take = (
            f"Business interpretation: Retention genuinely varies by program "
            f"line (effect size is {effect_note}, Cramer's V = {cramers_v:.2f}). "
            f"Leadership should review the specific programs with the lowest "
            f"retention rates in the contingency table above and investigate "
            f"program-specific causes (workload, burnout, volunteer-role fit) "
            f"rather than applying a single organization-wide retention "
            f"policy."
        )
    else:
        conclusion = (
            f"Since p = {p_value:.4f} is above the {ALPHA} significance "
            f"threshold, we FAIL to reject the null hypothesis. There is "
            f"NOT enough statistical evidence to conclude that program "
            f"category and volunteer retention are associated in this "
            f"dataset."
        )
        business_take = (
            "Business interpretation: Retention challenges appear to be "
            "broadly distributed across all program lines rather than "
            "concentrated in specific programs. Retention interventions "
            "(e.g., recognition programs, workload management, onboarding "
            "improvements) are likely to benefit the organization more when "
            "applied organization-wide rather than targeted at a single "
            "program."
        )

    logger.info("\n%s", conclusion)
    logger.info("%s", business_take)

    # --- Export contingency table as a grouped bar chart --------------------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    contingency_pct = contingency.div(contingency.sum(axis=1), axis=0) * 100
    contingency_pct.plot(kind="bar", stacked=True, ax=ax,
                          color=[sns.color_palette("deep")[3], sns.color_palette("deep")[2]])
    ax.set_title("Volunteer Retention Rate by Program Category\n"
                 f"(Chi-square p-value = {p_value:.4f})")
    ax.set_xlabel("Program Category")
    ax.set_ylabel("Share of Volunteers (%)")
    ax.legend(title="Status")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "05_chi_square_retention_by_program.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("\nExported figure: %s", out_path)

    return {
        "chi2": chi2, "p_value": p_value, "dof": dof,
        "cramers_v": cramers_v, "contingency_table": contingency,
    }


# ==========================================================================
# 5. TWO-SAMPLE T-TEST
# Question: Do Tier 1 (more developed) states differ significantly from
# Tier 3 (less developed) states in average hours contributed per
# volunteer? Directly informs resource allocation / support prioritization.
# ==========================================================================
def two_sample_ttest(vf):
    section("5. TWO-SAMPLE T-TEST: Engagement Consistency, Tier 1 vs. Tier 3 States")

    logger.info("\nNull Hypothesis (H0): The mean engagement_consistency "
                "(share of eligible months with any logged activity) is the "
                "same for Tier 1 states and Tier 3 states.")
    logger.info("Alternative Hypothesis (H1): The mean engagement_consistency "
                "differs between Tier 1 and Tier 3 states.")

    tier1 = vf.loc[vf["state_tier"] == "Tier1", "engagement_consistency"].dropna()
    tier3 = vf.loc[vf["state_tier"] == "Tier3", "engagement_consistency"].dropna()

    logger.info("\nTier 1 states: n = %d, mean = %.4f, std = %.4f",
                len(tier1), tier1.mean(), tier1.std())
    logger.info("Tier 3 states: n = %d, mean = %.4f, std = %.4f",
                len(tier3), tier3.mean(), tier3.std())

    # Levene's test to check equal-variance assumption before choosing
    # Student's vs Welch's t-test.
    levene_stat, levene_p = stats.levene(tier1, tier3)
    equal_var = levene_p >= ALPHA
    logger.info("\nLevene's test for equal variances: stat = %.3f, p = %.4f "
                "-> %s equal variances assumed (%s t-test used).",
                levene_stat, levene_p,
                "Yes," if equal_var else "No,",
                "Student's" if equal_var else "Welch's")

    t_stat, p_value = stats.ttest_ind(tier1, tier3, equal_var=equal_var)

    # Cohen's d effect size (pooled standard deviation)
    n1, n2 = len(tier1), len(tier3)
    pooled_std = np.sqrt(((n1 - 1) * tier1.var() + (n2 - 1) * tier3.var()) / (n1 + n2 - 2))
    cohens_d = (tier1.mean() - tier3.mean()) / pooled_std if pooled_std > 0 else np.nan

    logger.info("\nTest statistic: t = %.3f, degrees of freedom approx = %d, "
                "p-value = %.4f", t_stat, n1 + n2 - 2, p_value)
    logger.info("Effect size (Cohen's d): %.3f", cohens_d)

    if p_value < ALPHA:
        direction = "higher" if tier1.mean() > tier3.mean() else "lower"
        conclusion = (
            f"Since p = {p_value:.4f} is below the {ALPHA} significance "
            f"threshold, we reject the null hypothesis. Volunteers in Tier 1 "
            f"states show a statistically significantly {direction} average "
            f"engagement consistency than volunteers in Tier 3 states."
        )
        effect_note = (
            "negligible" if abs(cohens_d) < 0.2 else
            "small" if abs(cohens_d) < 0.5 else
            "medium" if abs(cohens_d) < 0.8 else "large"
        )
        pct_gap = abs(tier1.mean() - tier3.mean()) * 100
        business_take = (
            f"Business interpretation: The gap in how consistently "
            f"volunteers stay engaged month-to-month between more-developed "
            f"(Tier 1) and less-developed (Tier 3) states is real and not "
            f"due to chance (effect size: {effect_note}, Cohen's d = "
            f"{cohens_d:.2f}). Concretely, Tier 1 volunteers are active in "
            f"roughly {pct_gap:.0f} more percentage points of their eligible "
            f"months on average than Tier 3 volunteers. This points to a "
            f"behavioral engagement gap rather than a volunteer-count gap: "
            f"Tier 3 states are not just under-recruited, their existing "
            f"volunteers participate less regularly - consistent with "
            f"under-resourced local coordination (fewer field staff, "
            f"unreliable connectivity for reporting, less frequent local "
            f"events) rather than volunteer disinterest. This motivates "
            f"investing in local program-coordination capacity in lagging "
            f"states, not just volunteer recruitment drives."
        )
    else:
        conclusion = (
            f"Since p = {p_value:.4f} is above the {ALPHA} significance "
            f"threshold, we FAIL to reject the null hypothesis. There is NOT "
            f"enough statistical evidence to conclude that engagement "
            f"consistency differs between Tier 1 and Tier 3 states."
        )
        business_take = (
            "Business interpretation: State development level does not "
            "appear to be a meaningful driver of engagement consistency on "
            "its own. Resource-allocation decisions should look to other "
            "factors identified in this analysis (e.g., program category) "
            "rather than state development tier."
        )

    logger.info("\n%s", conclusion)
    logger.info("%s", business_take)

    # --- Export box plot comparison --------------------------------------------
    plot_df = vf[vf["state_tier"].isin(["Tier1", "Tier2", "Tier3"])]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    order = ["Tier1", "Tier2", "Tier3"]
    sns.boxplot(data=plot_df, x="state_tier", y="engagement_consistency", order=order,
                hue="state_tier", legend=False, ax=ax, palette="deep")
    sns.stripplot(data=plot_df, x="state_tier", y="engagement_consistency", order=order,
                  ax=ax, color="black", alpha=0.25, size=3, jitter=0.2)
    ax.set_title(f"Volunteer Engagement Consistency by State Tier\n"
                 f"(Tier 1 vs Tier 3 t-test p-value = {p_value:.4f})")
    ax.set_xlabel("State Development Tier")
    ax.set_ylabel("Engagement Consistency (share of eligible months active)")
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "06_ttest_engagement_by_tier.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("\nExported figure: %s", out_path)

    return {
        "t_stat": t_stat, "p_value": p_value, "cohens_d": cohens_d,
        "tier1_mean": tier1.mean(), "tier3_mean": tier3.mean(),
        "equal_var_assumed": equal_var,
    }


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    logger.info("=" * 78)
    logger.info("NGO Program Impact & Volunteer Analytics Platform")
    logger.info("PHASE 3: EDA & STATISTICAL HYPOTHESIS TESTING - REPORT")
    logger.info("=" * 78)

    vf, ssf, smf, activity = load_data()
    logger.info("\nLoaded feature tables: volunteer_features=%d rows, "
                "state_summary_features=%d rows, state_monthly_features=%d rows, "
                "program_activity_clean=%d rows.",
                len(vf), len(ssf), len(smf), len(activity))

    summary_statistics(vf, ssf, activity)
    time_series_trends(activity)
    correlation_analysis(vf, ssf)
    chi_square_result = chi_square_test(vf)
    ttest_result = two_sample_ttest(vf)

    section("PHASE 3 ANALYSIS COMPLETE")
    logger.info("\nAll figures exported to: %s", FIGURES_DIR)
    logger.info("Full statistical report persisted to: %s", LOG_PATH)
    logger.info("\nKey statistical findings:")
    logger.info("  - Chi-square (program category vs retention): "
                "p = %.4f, Cramer's V = %.3f",
                chi_square_result["p_value"], chi_square_result["cramers_v"])
    logger.info("  - Two-sample t-test (engagement consistency, Tier1 vs Tier3): "
                "p = %.4f, Cohen's d = %.3f",
                ttest_result["p_value"], ttest_result["cohens_d"])


if __name__ == "__main__":
    main()
