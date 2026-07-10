"""
feature_engineering.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 2: Feature Engineering

Reads the cleaned tables from data/processed/ (produced by
src/cleaning.py) and derives analysis-ready feature tables used
throughout Phase 3 (EDA/stats), Phase 4 (clustering/modeling), and
Phase 5 (dashboard).

--------------------------------------------------------------------
FEATURE TABLES PRODUCED
--------------------------------------------------------------------
1. volunteer_features.csv (one row per volunteer)
   - tenure_days / tenure_months     : time since join_date
   - total_activities                : count of activity logs
   - total_hours                     : sum of hours_contributed
   - total_beneficiaries             : sum of beneficiaries_reached
   - reach_per_hour                  : total_beneficiaries / total_hours
   - active_months_count             : distinct year_month values with activity
   - months_since_last_activity      : recency signal (engagement decay)
   - avg_monthly_hours               : total_hours / active_months_count
   - is_retained                     : 1 if status is Active/On Leave (i.e.
                                        not Dropped Out/Inactive), else 0
   - engagement_consistency          : active_months_count / tenure_months
                                        (proportion of eligible months with
                                        any logged activity - a retention-
                                        adjacent behavioral signal)

2. state_monthly_features.csv (one row per state x year_month)
   - active_volunteers               : distinct volunteers active that month
   - total_hours / total_beneficiaries
   - reach_per_volunteer             : total_beneficiaries / active_volunteers
   - mom_growth_hours_pct            : month-over-month %% change in hours
   - mom_growth_beneficiaries_pct    : month-over-month %% change in reach

3. state_summary_features.csv (one row per state, all-time aggregates)
   - total_volunteers, total_activities, total_hours, total_beneficiaries
   - avg_reach_per_volunteer
   - retention_rate                  : share of that state's volunteers with
                                        is_retained == 1
   - avg_engagement_consistency
   - development_index, region, state_tier (carried through from dimension
     data for convenience in downstream clustering/dashboard use)

All computations are logged to data/processed/FEATURE_ENGINEERING_LOG.txt
for auditability, consistent with the rest of the pipeline.
====================================================================
"""

import os
import logging

import numpy as np
import pandas as pd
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
ANALYSIS_END_DATE = pd.Timestamp(CFG["project"]["end_date"])

# --------------------------------------------------------------------------
# LOGGING
# --------------------------------------------------------------------------
LOG_PATH = os.path.join(PROCESSED_DIR, "FEATURE_ENGINEERING_LOG.txt")
logger = logging.getLogger("feature_engineering")
logger.setLevel(logging.INFO)
logger.handlers = []

fh = logging.FileHandler(LOG_PATH, mode="w")
fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(fh)
logger.addHandler(ch)

logger.info("=" * 78)
logger.info("NGO Program Impact & Volunteer Analytics Platform - "
            "FEATURE ENGINEERING LOG")
logger.info("=" * 78)


# ==========================================================================
# LOAD CLEANED TABLES
# ==========================================================================
def load_clean_tables():
    logger.info("\n--- Loading cleaned tables from %s ---", PROCESSED_DIR)
    volunteers = pd.read_csv(os.path.join(PROCESSED_DIR, "volunteers_clean.csv"),
                              parse_dates=["join_date"])
    activity = pd.read_csv(os.path.join(PROCESSED_DIR, "program_activity_clean.csv"),
                            parse_dates=["activity_date"])
    states = pd.read_csv(os.path.join(PROCESSED_DIR, "states_clean.csv"))
    programs = pd.read_csv(os.path.join(PROCESSED_DIR, "programs_clean.csv"))
    logger.info("Loaded: volunteers=%d, activity=%d, states=%d, programs=%d rows",
                len(volunteers), len(activity), len(states), len(programs))
    return volunteers, activity, states, programs


# ==========================================================================
# 1. VOLUNTEER-LEVEL FEATURES
# ==========================================================================
def build_volunteer_features(volunteers, activity):
    logger.info("\n" + "=" * 78)
    logger.info("BUILDING: volunteer_features")
    logger.info("=" * 78)

    df = volunteers.copy()

    # --- Tenure -----------------------------------------------------------
    df["tenure_days"] = (ANALYSIS_END_DATE - df["join_date"]).dt.days.clip(lower=1)
    df["tenure_months"] = (df["tenure_days"] / 30.44).round(1)
    logger.info("Computed tenure_days / tenure_months for %d volunteers "
                "relative to analysis end date %s.", len(df), ANALYSIS_END_DATE.date())

    # --- Aggregate activity per volunteer -----------------------------------
    agg = activity.groupby("volunteer_id").agg(
        total_activities=("activity_id", "count"),
        total_hours=("hours_contributed", "sum"),
        total_beneficiaries=("beneficiaries_reached", "sum"),
        active_months_count=("year_month", "nunique"),
        last_activity_date=("activity_date", "max"),
        first_activity_date=("activity_date", "min"),
    ).reset_index()

    df = df.merge(agg, on="volunteer_id", how="left")

    # Volunteers with zero logged activity: fill numeric aggregates with 0,
    # leave date fields as NaT (no activity ever occurred).
    n_zero_activity = df["total_activities"].isna().sum()
    fill_zero_cols = ["total_activities", "total_hours", "total_beneficiaries", "active_months_count"]
    df[fill_zero_cols] = df[fill_zero_cols].fillna(0)
    logger.info("%d volunteers had zero logged activity rows after cleaning; "
                "their activity aggregates are set to 0 (not dropped from the "
                "volunteer table, since they remain valid registered volunteers).",
                n_zero_activity)

    # --- Reach per hour (avoid divide-by-zero) --------------------------------
    df["reach_per_hour"] = np.where(
        df["total_hours"] > 0,
        (df["total_beneficiaries"] / df["total_hours"]).round(2),
        0.0,
    )

    # --- Average monthly hours (avoid divide-by-zero) --------------------------
    df["avg_monthly_hours"] = np.where(
        df["active_months_count"] > 0,
        (df["total_hours"] / df["active_months_count"]).round(2),
        0.0,
    )

    # --- Recency: months since last activity -------------------------------------
    df["months_since_last_activity"] = np.where(
        df["last_activity_date"].notna(),
        ((ANALYSIS_END_DATE - df["last_activity_date"]).dt.days / 30.44).round(1),
        np.nan,
    )

    # --- Engagement consistency: active months / eligible months since join -------
    # Eligible months = number of calendar months between join_date and the
    # analysis end date (minimum 1 to avoid divide-by-zero for very recent joiners).
    df["_eligible_months"] = (
        (ANALYSIS_END_DATE.year - df["join_date"].dt.year) * 12
        + (ANALYSIS_END_DATE.month - df["join_date"].dt.month)
        + 1
    ).clip(lower=1)
    df["engagement_consistency"] = (df["active_months_count"] / df["_eligible_months"]).clip(upper=1.0).round(3)
    df = df.drop(columns=["_eligible_months"])
    logger.info("Computed engagement_consistency = active_months_count / "
                "eligible_months_since_join (capped at 1.0).")

    # --- Retention flag ------------------------------------------------------------
    # A volunteer is considered "retained" if their current status reflects
    # ongoing engagement (Active or On Leave), as opposed to having formally
    # disengaged (Dropped Out or Inactive).
    retained_statuses = {"Active", "On Leave"}
    df["is_retained"] = df["status"].isin(retained_statuses).astype(int)
    retention_rate = df["is_retained"].mean()
    logger.info("Retention flag derived from status field. Statuses %s counted "
                "as retained. Overall dataset retention rate: %.1f%%.",
                sorted(retained_statuses), retention_rate * 100)

    logger.info("volunteer_features complete: %d rows, %d columns.",
                len(df), len(df.columns))
    return df


# ==========================================================================
# 2. STATE x MONTH FEATURES
# ==========================================================================
def build_state_monthly_features(activity):
    logger.info("\n" + "=" * 78)
    logger.info("BUILDING: state_monthly_features")
    logger.info("=" * 78)

    monthly = activity.groupby(["state", "region", "year_month"]).agg(
        active_volunteers=("volunteer_id", "nunique"),
        total_activities=("activity_id", "count"),
        total_hours=("hours_contributed", "sum"),
        total_beneficiaries=("beneficiaries_reached", "sum"),
    ).reset_index()

    monthly["reach_per_volunteer"] = (
        monthly["total_beneficiaries"] / monthly["active_volunteers"]
    ).round(2)

    # Sort so pct_change is computed correctly within each state's own timeline
    monthly = monthly.sort_values(["state", "year_month"]).reset_index(drop=True)
    monthly["mom_growth_hours_pct"] = (
        monthly.groupby("state")["total_hours"].pct_change() * 100
    ).round(1)
    monthly["mom_growth_beneficiaries_pct"] = (
        monthly.groupby("state")["total_beneficiaries"].pct_change() * 100
    ).round(1)

    logger.info("Computed month-over-month %% growth in hours and beneficiaries "
                "reached, per state, using pandas pct_change() ordered "
                "chronologically within each state group.")
    logger.info("state_monthly_features complete: %d rows (states x active "
                "months), %d columns.", len(monthly), len(monthly.columns))
    return monthly


# ==========================================================================
# 3. STATE-LEVEL SUMMARY FEATURES (all-time aggregates)
# ==========================================================================
def build_state_summary_features(volunteer_features, activity, states):
    logger.info("\n" + "=" * 78)
    logger.info("BUILDING: state_summary_features")
    logger.info("=" * 78)

    vol_agg = volunteer_features.groupby("state").agg(
        total_volunteers=("volunteer_id", "count"),
        retention_rate=("is_retained", "mean"),
        avg_engagement_consistency=("engagement_consistency", "mean"),
        avg_tenure_months=("tenure_months", "mean"),
    ).reset_index()

    act_agg = activity.groupby("state").agg(
        total_activities=("activity_id", "count"),
        total_hours=("hours_contributed", "sum"),
        total_beneficiaries=("beneficiaries_reached", "sum"),
    ).reset_index()

    summary = vol_agg.merge(act_agg, on="state", how="left")
    summary["avg_reach_per_volunteer"] = (
        summary["total_beneficiaries"] / summary["total_volunteers"]
    ).round(2)
    summary["avg_hours_per_volunteer"] = (
        summary["total_hours"] / summary["total_volunteers"]
    ).round(2)

    summary["retention_rate"] = (summary["retention_rate"] * 100).round(1)
    summary["avg_engagement_consistency"] = summary["avg_engagement_consistency"].round(3)
    summary["avg_tenure_months"] = summary["avg_tenure_months"].round(1)

    # Attach dimension metadata (region, development_index, tier)
    summary = summary.merge(
        states[["state", "region", "development_index", "tier"]],
        on="state", how="left"
    ).rename(columns={"tier": "state_tier"})

    logger.info("Computed all-time per-state aggregates: volunteer counts, "
                "retention_rate (%%), avg_engagement_consistency, total "
                "activity volume, and avg_reach_per_volunteer.")
    logger.info("state_summary_features complete: %d rows (one per state), "
                "%d columns.", len(summary), len(summary.columns))
    return summary


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    volunteers, activity, states, programs = load_clean_tables()

    volunteer_features = build_volunteer_features(volunteers, activity)
    state_monthly_features = build_state_monthly_features(activity)
    state_summary_features = build_state_summary_features(
        volunteer_features, activity, states
    )

    # --- Persist feature tables --------------------------------------------------
    volunteer_features.to_csv(
        os.path.join(PROCESSED_DIR, "volunteer_features.csv"), index=False
    )
    state_monthly_features.to_csv(
        os.path.join(PROCESSED_DIR, "state_monthly_features.csv"), index=False
    )
    state_summary_features.to_csv(
        os.path.join(PROCESSED_DIR, "state_summary_features.csv"), index=False
    )

    logger.info("\n" + "=" * 78)
    logger.info("FEATURE ENGINEERING SUMMARY")
    logger.info("=" * 78)
    logger.info("volunteer_features.csv:        %d rows", len(volunteer_features))
    logger.info("state_monthly_features.csv:    %d rows", len(state_monthly_features))
    logger.info("state_summary_features.csv:    %d rows", len(state_summary_features))
    logger.info("\nAll feature tables written to: %s", PROCESSED_DIR)
    logger.info("Full feature engineering log persisted to: %s", LOG_PATH)


if __name__ == "__main__":
    main()
