"""
app.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 5: Streamlit Dashboard

Run with:
    streamlit run dashboard/app.py

--------------------------------------------------------------------
WHAT THIS DASHBOARD IS AND ISN'T
--------------------------------------------------------------------
This is a CONSUMPTION layer only. It reads the already-cleaned,
already-engineered, already-modeled outputs from data/processed/
(produced by src/data_pipeline.py) and presents them interactively. It
does NOT regenerate synthetic data, re-run cleaning, or re-fit models -
if data/processed/ is empty, run `python src/data_pipeline.py` (or
`make pipeline`) first.

All data shown is SYNTHETIC (see docs/DATA_PROVENANCE.md). All
clustering / logistic-regression content is explicitly labeled as a
lightweight exploratory proof-of-concept, consistent with
src/modeling.py - this dashboard does not present model output as a
validated production system anywhere.

--------------------------------------------------------------------
LAYOUT
--------------------------------------------------------------------
1. Sidebar filters: region, state, program category, date range.
   All KPIs and charts below react live to these filters.
2. KPI row: total volunteers, retention rate, total hours, total
   beneficiaries reached (all filter-aware).
3. Tabs:
   a. Overview        - activity trend, program/category breakdown
   b. State Explorer   - bubble "map" of states colored by performance
                         tier, with state-level KPI table
   c. Hypothesis Tests  - Phase 3 chi-square + t-test results, recomputed
                         live (via the same scipy methodology as
                         src/stats_analysis.py) on whatever subset of
                         volunteers the current sidebar filters leave in
                         play, with graceful fallback messaging if a
                         filter selection leaves too little variation to
                         run a given test
   d. Exploratory Model - Phase 4 cluster profiles, logistic regression
                         coefficients, and the "states to watch" table,
                         all clearly labeled as exploratory
====================================================================
"""

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------------------
# PATH SETUP - dashboard/state_geo.py holds static state-centroid lookup
# data for the approximate bubble map in the State Explorer tab. SRC_DIR is
# added to the path for convenience/future extension, though hypothesis
# tests below are recomputed directly with scipy rather than importing
# src/stats_analysis.py, since that module's functions are written to run
# on the full dataset and print/plot as a side effect rather than return
# a clean, filter-friendly result object.
# --------------------------------------------------------------------------
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DASHBOARD_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
sys.path.insert(0, SRC_DIR)
sys.path.insert(0, DASHBOARD_DIR)

PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

from state_geo import STATE_CENTROIDS  # noqa: E402

sns.set_style("whitegrid")

st.set_page_config(
    page_title="NGO Program Impact & Volunteer Analytics",
    page_icon="📊",
    layout="wide",
)


# ==========================================================================
# DATA LOADING (cached)
# ==========================================================================
@st.cache_data
def load_all_data():
    """Load every processed table the dashboard needs. Raises a clear,
    actionable error in the UI (not a raw traceback) if the pipeline
    hasn't been run yet."""
    required_files = [
        "volunteer_features.csv",
        "program_activity_clean.csv",
        "state_summary_features.csv",
        "state_monthly_features.csv",
        "state_clusters.csv",
        "logit_coefficients.csv",
        "states_to_watch.csv",
    ]
    missing = [f for f in required_files if not os.path.exists(os.path.join(PROCESSED_DIR, f))]
    if missing:
        return None, missing

    volunteer_features = pd.read_csv(
        os.path.join(PROCESSED_DIR, "volunteer_features.csv"),
        parse_dates=["join_date", "last_activity_date", "first_activity_date"],
    )
    activity = pd.read_csv(
        os.path.join(PROCESSED_DIR, "program_activity_clean.csv"),
        parse_dates=["activity_date"],
    )
    state_summary = pd.read_csv(os.path.join(PROCESSED_DIR, "state_summary_features.csv"))
    state_monthly = pd.read_csv(os.path.join(PROCESSED_DIR, "state_monthly_features.csv"))
    state_clusters = pd.read_csv(os.path.join(PROCESSED_DIR, "state_clusters.csv"))
    logit_coefficients = pd.read_csv(os.path.join(PROCESSED_DIR, "logit_coefficients.csv"))
    states_to_watch = pd.read_csv(os.path.join(PROCESSED_DIR, "states_to_watch.csv"))

    data = {
        "volunteer_features": volunteer_features,
        "activity": activity,
        "state_summary": state_summary,
        "state_monthly": state_monthly,
        "state_clusters": state_clusters,
        "logit_coefficients": logit_coefficients,
        "states_to_watch": states_to_watch,
    }
    return data, []


data, missing_files = load_all_data()

if data is None:
    st.title("📊 NGO Program Impact & Volunteer Analytics Platform")
    st.error(
        "**Processed data not found.** This dashboard reads from "
        "`data/processed/`, which is produced by the analytics pipeline - "
        "it does not generate or model data itself."
    )
    st.markdown("Missing files: " + ", ".join(f"`{f}`" for f in missing_files))
    st.markdown(
        "### To fix this, run the full pipeline from the project root:\n"
        "```bash\n"
        "python src/data_pipeline.py\n"
        "# or: make pipeline\n"
        "```"
    )
    st.stop()


# ==========================================================================
# SIDEBAR FILTERS
# ==========================================================================
st.sidebar.title("Filters")
st.sidebar.caption(
    "All KPIs and charts update live based on these filters. "
    "Data is 100% synthetic - see docs/DATA_PROVENANCE.md."
)

vf_all = data["volunteer_features"]
act_all = data["activity"]

regions = sorted(vf_all["region"].dropna().unique().tolist())
selected_regions = st.sidebar.multiselect("Region", regions, default=regions)

states_available = sorted(
    vf_all.loc[vf_all["region"].isin(selected_regions), "state"].dropna().unique().tolist()
)
selected_states = st.sidebar.multiselect("State", states_available, default=states_available)

program_categories = sorted(vf_all["program_category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Program Category", program_categories, default=program_categories
)

min_date = act_all["activity_date"].min().date()
max_date = act_all["activity_date"].max().date()
selected_date_range = st.sidebar.slider(
    "Activity Date Range",
    min_value=min_date, max_value=max_date,
    value=(min_date, max_date),
    format="MMM YYYY",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**⚠️ Data disclosure:** All volunteer, program, and activity data in "
    "this dashboard is synthetically generated for portfolio/demonstration "
    "purposes. No real NGO or volunteer data is used."
)

# --------------------------------------------------------------------------
# APPLY FILTERS
# --------------------------------------------------------------------------
vf = vf_all[
    vf_all["region"].isin(selected_regions)
    & vf_all["state"].isin(selected_states)
    & vf_all["program_category"].isin(selected_categories)
].copy()

act = act_all[
    act_all["region"].isin(selected_regions)
    & act_all["state"].isin(selected_states)
    & (act_all["activity_date"].dt.date >= selected_date_range[0])
    & (act_all["activity_date"].dt.date <= selected_date_range[1])
].copy()
# Also constrain activity by program category via the volunteer's category
vol_id_to_category = dict(zip(vf_all["volunteer_id"], vf_all["program_category"]))
act = act[act["volunteer_id"].map(vol_id_to_category).isin(selected_categories)]

if len(vf) == 0:
    st.warning("No volunteers match the current filter selection. Try widening your filters.")
    st.stop()


# ==========================================================================
# HEADER + KPI ROW
# ==========================================================================
st.title("📊 NGO Program Impact & Volunteer Analytics Platform")
st.caption(
    "Synthetic demo instance — see `docs/DATA_PROVENANCE.md` for full disclosure. "
    "Volunteer participation and program delivery analytics for resource-allocation planning."
)

kpi_cols = st.columns(4)

total_volunteers = len(vf)
retention_rate = vf["is_retained"].mean() * 100
total_hours = act["hours_contributed"].sum()
total_beneficiaries = act["beneficiaries_reached"].sum()

kpi_cols[0].metric("Total Volunteers", f"{total_volunteers:,}")
kpi_cols[1].metric("Retention Rate", f"{retention_rate:.1f}%")
kpi_cols[2].metric("Total Hours Contributed", f"{total_hours:,.0f}")
kpi_cols[3].metric("Total Beneficiaries Reached", f"{total_beneficiaries:,.0f}")

st.markdown("---")


# ==========================================================================
# TABS
# ==========================================================================
tab_overview, tab_states, tab_stats, tab_model = st.tabs(
    ["📈 Overview", "🗺️ State Explorer", "🧪 Hypothesis Tests", "🔬 Exploratory Model"]
)


# --------------------------------------------------------------------------
# TAB 1: OVERVIEW
# --------------------------------------------------------------------------
with tab_overview:
    st.subheader("Monthly Activity Trend")
    monthly = act.groupby("year_month").agg(
        total_hours=("hours_contributed", "sum"),
        total_beneficiaries=("beneficiaries_reached", "sum"),
        active_volunteers=("volunteer_id", "nunique"),
    ).reset_index().sort_values("year_month")

    if len(monthly) > 0:
        fig, ax1 = plt.subplots(figsize=(11, 4.5))
        ax1.bar(monthly["year_month"], monthly["total_hours"], color="#4C72B0", alpha=0.7, label="Total Hours")
        ax1.set_ylabel("Total Hours Contributed", color="#4C72B0")
        ax1.tick_params(axis="y", labelcolor="#4C72B0")
        ax1.set_xticks(range(len(monthly["year_month"])))
        ax1.set_xticklabels(monthly["year_month"], rotation=60, ha="right", fontsize=7)

        ax2 = ax1.twinx()
        ax2.plot(monthly["year_month"], monthly["active_volunteers"], color="#C44E52",
                 marker="o", markersize=3, linewidth=1.5, label="Active Volunteers")
        ax2.set_ylabel("Active Volunteers", color="#C44E52")
        ax2.tick_params(axis="y", labelcolor="#C44E52")
        ax2.grid(False)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No activity data in the selected date range.")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Volunteers by Program Category")
        cat_counts = vf["program_category"].value_counts()
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.barh(cat_counts.index[::-1], cat_counts.values[::-1], color="#55A868")
        ax.set_xlabel("Number of Volunteers")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        st.subheader("Retention Rate by Program Category")
        retention_by_cat = vf.groupby("program_category")["is_retained"].mean().mul(100).sort_values()
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.barh(retention_by_cat.index, retention_by_cat.values, color="#DD8452")
        ax.set_xlabel("Retention Rate (%)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Volunteer Status Breakdown")
    status_counts = vf["status"].value_counts()
    st.bar_chart(status_counts)


# --------------------------------------------------------------------------
# TAB 2: STATE EXPLORER (bubble map + table)
# --------------------------------------------------------------------------
with tab_states:
    st.subheader("State Performance — Approximate Bubble Map")
    st.caption(
        "⚠️ Marker positions use approximate state-centroid coordinates, "
        "not true state boundary polygons — this is a spatial orientation "
        "aid, not a precise choropleth map."
    )

    state_clusters = data["state_clusters"]
    map_df = state_clusters[state_clusters["state"].isin(selected_states)].copy()
    map_df["lat"] = map_df["state"].map(lambda s: STATE_CENTROIDS.get(s, (None, None))[0])
    map_df["lon"] = map_df["state"].map(lambda s: STATE_CENTROIDS.get(s, (None, None))[1])
    map_df = map_df.dropna(subset=["lat", "lon"])

    tier_color_map = {
        "High-Performing": [85, 168, 104],
        "Emerging / Moderate": [221, 132, 82],
        "Needs Support": [196, 78, 82],
    }
    map_df["color"] = map_df["performance_tier_label"].map(
        lambda t: tier_color_map.get(t, [128, 128, 128])
    )
    map_df["radius"] = 15000 + (map_df["total_volunteers"] * 3000)

    if len(map_df) > 0:
        st.map(
            map_df.rename(columns={"lat": "latitude", "lon": "longitude"}),
            latitude="latitude", longitude="longitude", size="radius", color="color",
        )
        legend_cols = st.columns(3)
        legend_cols[0].markdown("🟢 **High-Performing**")
        legend_cols[1].markdown("🟠 **Emerging / Moderate**")
        legend_cols[2].markdown("🔴 **Needs Support**")
    else:
        st.info("No states match the current filter selection.")

    st.subheader("State-Level KPI Table")
    state_summary_filtered = data["state_summary"][
        data["state_summary"]["state"].isin(selected_states)
    ].sort_values("retention_rate", ascending=False)
    st.dataframe(
        state_summary_filtered[
            ["state", "region", "state_tier", "total_volunteers", "retention_rate",
             "avg_engagement_consistency", "avg_reach_per_volunteer", "avg_hours_per_volunteer"]
        ],
        use_container_width=True, hide_index=True,
    )


# --------------------------------------------------------------------------
# TAB 3: HYPOTHESIS TESTS (recomputed live on the filtered volunteer set,
# using the same scipy logic as src/stats_analysis.py so the numbers can
# never silently diverge from the Phase 3 methodology - just re-applied to
# whatever subset of volunteers the current sidebar filters leave in play)
# --------------------------------------------------------------------------
with tab_stats:
    from scipy import stats as scipy_stats

    st.subheader("Chi-Square Test: Retention × Program Category")
    st.caption(
        "H0: retention is independent of program category. "
        "Computed live on the currently filtered volunteer set."
    )

    if vf["program_category"].nunique() >= 2 and vf["is_retained"].nunique() == 2:
        contingency = pd.crosstab(vf["program_category"], vf["is_retained"])
        contingency.columns = ["Not Retained", "Retained"]
        chi2, p_value, dof, expected = scipy_stats.chi2_contingency(contingency)

        st.dataframe(contingency, use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Chi-square statistic", f"{chi2:.3f}")
        m2.metric("p-value", f"{p_value:.4f}")
        m3.metric("Degrees of freedom", f"{dof}")

        if p_value < 0.05:
            st.success(
                f"**Significant (p={p_value:.4f} < 0.05):** retention is "
                f"statistically associated with program category in the "
                f"current filter selection."
            )
        else:
            st.info(
                f"**Not significant (p={p_value:.4f} ≥ 0.05):** no strong "
                f"evidence that retention differs by program category in "
                f"the current filter selection. Retention efforts likely "
                f"belong at the organization-wide level rather than being "
                f"targeted at a specific program."
            )
    else:
        st.warning(
            "Not enough variation in the current filter selection to run "
            "this test (need at least 2 program categories and both "
            "retained/non-retained volunteers present)."
        )

    st.markdown("---")
    st.subheader("Two-Sample T-Test: Engagement Consistency, Tier 1 vs. Tier 3 States")
    st.caption(
        "H0: mean engagement consistency is equal between Tier 1 and Tier 3 "
        "states. Computed live on the currently filtered volunteer set."
    )

    tier1 = vf.loc[vf["state_tier"] == "Tier1", "engagement_consistency"].dropna()
    tier3 = vf.loc[vf["state_tier"] == "Tier3", "engagement_consistency"].dropna()

    if len(tier1) >= 2 and len(tier3) >= 2:
        levene_stat, levene_p = scipy_stats.levene(tier1, tier3)
        equal_var = levene_p >= 0.05
        t_stat, p_value_t = scipy_stats.ttest_ind(tier1, tier3, equal_var=equal_var)

        m1, m2, m3 = st.columns(3)
        m1.metric("Tier 1 mean", f"{tier1.mean():.3f}", help=f"n={len(tier1)}")
        m2.metric("Tier 3 mean", f"{tier3.mean():.3f}", help=f"n={len(tier3)}")
        m3.metric("p-value", f"{p_value_t:.4f}")

        if p_value_t < 0.05:
            higher = "Tier 1" if tier1.mean() > tier3.mean() else "Tier 3"
            st.success(
                f"**Significant (p={p_value_t:.4f} < 0.05):** {higher} states "
                f"show significantly higher engagement consistency in the "
                f"current filter selection. This points to a coordination/"
                f"infrastructure gap rather than a recruitment gap."
            )
        else:
            st.info(
                f"**Not significant (p={p_value_t:.4f} ≥ 0.05)** in the "
                f"current filter selection."
            )
    else:
        st.warning(
            "Not enough Tier 1 / Tier 3 volunteers in the current filter "
            "selection to run this test."
        )

    st.markdown("---")
    st.caption(
        "Full narrative report with additional detail (summary statistics, "
        "seasonality, correlation analysis) available in "
        "`reports/STATS_REPORT.txt`."
    )


# --------------------------------------------------------------------------
# TAB 4: EXPLORATORY MODEL (clustering + logistic regression - Phase 4)
# --------------------------------------------------------------------------
with tab_model:
    st.warning(
        "⚠️ **Exploratory proof-of-concept only.** The clustering and "
        "logistic regression shown here are lightweight, illustrative "
        "analyses on a small (28-state, 240-volunteer) synthetic dataset. "
        "They are NOT validated predictive systems and are NOT intended "
        "for automated decision-making about real volunteers or programs. "
        "See `src/modeling.py` for the full methodology and caveats."
    )

    st.subheader("State Performance Tiers (K-Means Clustering, k=3)")
    cluster_profile = (
        data["state_clusters"]
        .groupby("performance_tier_label")[
            ["retention_rate", "avg_engagement_consistency", "avg_reach_per_volunteer",
             "avg_hours_per_volunteer", "total_volunteers"]
        ]
        .mean()
        .round(2)
    )
    st.dataframe(cluster_profile, use_container_width=True)

    states_by_tier = data["state_clusters"].groupby("performance_tier_label")["state"].apply(
        lambda s: ", ".join(sorted(s))
    )
    for tier_label, states_str in states_by_tier.items():
        st.markdown(f"**{tier_label}:** {states_str}")

    st.markdown("---")
    st.subheader("Exploratory Logistic Regression — At-Risk Volunteer Factors")
    st.caption(
        "Target: at_risk = 1 if a volunteer is NOT retained. Odds ratios "
        "> 1 are associated with higher at-risk odds; < 1 with lower "
        "at-risk odds. Illustrative only — see caveats above."
    )

    coef_df = data["logit_coefficients"].sort_values("odds_ratio", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#C44E52" if c > 0 else "#4C72B0" for c in coef_df["coefficient"]]
    ax.barh(coef_df["feature"], coef_df["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coefficient (standardized numeric features)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        data["logit_coefficients"].sort_values("odds_ratio", ascending=False),
        use_container_width=True, hide_index=True,
    )

    st.markdown("---")
    st.subheader('"States to Watch" — Combined Cluster + Risk Signal')
    st.caption(
        "Combines the cluster tier assignment with the average predicted "
        "at-risk probability (aggregated from the volunteer-level model) "
        "for each state. A starting point for conversation, not a final "
        "verdict."
    )
    watch_df = data["states_to_watch"][
        data["states_to_watch"]["state"].isin(selected_states)
    ].sort_values("avg_predicted_risk", ascending=False)
    st.dataframe(watch_df, use_container_width=True, hide_index=True)


st.markdown("---")
st.caption(
    "NGO Program Impact & Volunteer Analytics Platform — a portfolio/demonstration "
    "project built on 100% synthetic data. See `docs/DATA_PROVENANCE.md` for full disclosure."
)
