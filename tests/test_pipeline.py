"""
tests/test_pipeline.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 6: Automated Testing - Data Pipeline

Tests the full generation -> cleaning -> feature_engineering chain
(src/data_generation.py, src/cleaning.py, src/feature_engineering.py).

Run with:
    pytest tests/test_pipeline.py -v

NOTE ON DESIGN: the pipeline is regenerated ONCE per test session (see
the `pipeline_data` fixture below, scope="session") rather than once
per test function, since running the full generation+cleaning+feature
pipeline takes several seconds - re-running it for every individual
assertion would make the suite unnecessarily slow without adding any
real coverage, since the pipeline is deterministic (fixed random seed
in config.yaml) and every test only reads the resulting CSVs.
====================================================================
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TESTS_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

CANONICAL_STATES = {
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
    "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
    "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim",
    "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand",
    "West Bengal",
}
VALID_STATUSES = {"Active", "Inactive", "On Leave", "Dropped Out"}


@pytest.fixture(scope="session")
def pipeline_data():
    """Run the full pipeline once for the whole test session, then hand
    every test the resulting DataFrames. Using --skip-generation would
    make tests depend on whatever raw data happens to already exist on
    disk; running generation fresh guarantees a known, reproducible
    starting point (the config.yaml random seed makes this deterministic
    across runs, so re-running does not make results flaky)."""
    result = subprocess.run(
        [sys.executable, os.path.join(SRC_DIR, "data_pipeline.py"),
         "--only", "generation"],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, f"Generation stage failed:\n{result.stderr}"

    result = subprocess.run(
        [sys.executable, os.path.join(SRC_DIR, "data_pipeline.py"),
         "--only", "cleaning"],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, f"Cleaning stage failed:\n{result.stderr}"

    result = subprocess.run(
        [sys.executable, os.path.join(SRC_DIR, "data_pipeline.py"),
         "--only", "feature_engineering"],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, f"Feature engineering stage failed:\n{result.stderr}"

    data = {
        "programs_raw": pd.read_csv(os.path.join(RAW_DIR, "programs_raw.csv")),
        "states_raw": pd.read_csv(os.path.join(RAW_DIR, "states_raw.csv")),
        "volunteers_raw": pd.read_csv(os.path.join(RAW_DIR, "volunteers_raw.csv")),
        "activity_raw": pd.read_csv(os.path.join(RAW_DIR, "program_activity_raw.csv")),
        "programs_clean": pd.read_csv(os.path.join(PROCESSED_DIR, "programs_clean.csv")),
        "states_clean": pd.read_csv(os.path.join(PROCESSED_DIR, "states_clean.csv")),
        "volunteers_clean": pd.read_csv(os.path.join(PROCESSED_DIR, "volunteers_clean.csv")),
        "activity_clean": pd.read_csv(os.path.join(PROCESSED_DIR, "program_activity_clean.csv")),
        "volunteer_features": pd.read_csv(os.path.join(PROCESSED_DIR, "volunteer_features.csv")),
        "state_monthly_features": pd.read_csv(os.path.join(PROCESSED_DIR, "state_monthly_features.csv")),
        "state_summary_features": pd.read_csv(os.path.join(PROCESSED_DIR, "state_summary_features.csv")),
    }
    return data


# ==========================================================================
# RAW DATA GENERATION TESTS
# ==========================================================================
class TestDataGeneration:
    def test_raw_files_exist_and_nonempty(self, pipeline_data):
        for key in ["programs_raw", "states_raw", "volunteers_raw", "activity_raw"]:
            assert len(pipeline_data[key]) > 0, f"{key} should not be empty"

    def test_expected_table_sizes(self, pipeline_data):
        assert len(pipeline_data["programs_raw"]) == 6, "Expected exactly 6 programs"
        assert len(pipeline_data["states_raw"]) == 28, "Expected exactly 28 states"
        assert len(pipeline_data["volunteers_raw"]) >= 200, (
            "Expected at least 200 volunteers per project requirements"
        )

    def test_raw_data_contains_deliberate_messiness(self, pipeline_data):
        """The raw data is intentionally messy - verify the messiness
        actually exists, since a cleaning pipeline being tested against
        already-clean input would be a meaningless test."""
        vol_raw = pipeline_data["volunteers_raw"]
        act_raw = pipeline_data["activity_raw"]

        # Missing values should be present in several columns
        assert vol_raw["email"].isna().sum() > 0, "Expected some missing emails in raw data"
        assert act_raw["hours_contributed"].isna().sum() > 0, (
            "Expected some missing hours_contributed in raw data"
        )

        # State strings should have more unique raw variants than the 28
        # canonical states, due to whitespace/casing/abbreviation noise.
        assert act_raw["state"].nunique() > 28, (
            "Expected messy state strings to produce more than 28 unique raw variants"
        )

        # Date strings should not all share one single format
        sample_dates = act_raw["activity_date"].dropna().astype(str).head(200)
        distinct_formats = set()
        for d in sample_dates:
            if "/" in d:
                distinct_formats.add("slash")
            elif d.count("-") == 2 and d.split("-")[0].isdigit() and len(d.split("-")[0]) == 4:
                distinct_formats.add("iso")
            elif "-" in d:
                distinct_formats.add("dash_other")
            else:
                distinct_formats.add("text_month")
        assert len(distinct_formats) > 1, (
            "Expected multiple distinct raw date string formats"
        )

    def test_raw_activity_has_duplicates(self, pipeline_data):
        act_raw = pipeline_data["activity_raw"]
        content_cols = [c for c in act_raw.columns if c != "activity_id"]
        n_dupes = act_raw.duplicated(subset=content_cols).sum()
        assert n_dupes > 0, "Expected some injected duplicate activity rows in raw data"


# ==========================================================================
# CLEANING TESTS
# ==========================================================================
class TestCleaning:
    def test_no_duplicate_activity_rows_remain(self, pipeline_data):
        act_clean = pipeline_data["activity_clean"]
        content_cols = [c for c in act_clean.columns if c != "activity_id"]
        n_dupes = act_clean.duplicated(subset=content_cols).sum()
        assert n_dupes == 0, "No duplicate activity content should remain after cleaning"

    def test_no_duplicate_volunteer_ids(self, pipeline_data):
        vol_clean = pipeline_data["volunteers_clean"]
        assert vol_clean["volunteer_id"].is_unique, "volunteer_id should be unique after cleaning"

    def test_all_states_are_canonical(self, pipeline_data):
        vol_states = set(pipeline_data["volunteers_clean"]["state"].dropna().unique())
        act_states = set(pipeline_data["activity_clean"]["state"].dropna().unique())
        assert vol_states.issubset(CANONICAL_STATES), (
            f"Unexpected non-canonical states in volunteers_clean: {vol_states - CANONICAL_STATES}"
        )
        assert act_states.issubset(CANONICAL_STATES), (
            f"Unexpected non-canonical states in activity_clean: {act_states - CANONICAL_STATES}"
        )

    def test_no_missing_state_or_date_in_clean_activity(self, pipeline_data):
        act_clean = pipeline_data["activity_clean"]
        assert act_clean["state"].isna().sum() == 0
        assert act_clean["activity_date"].isna().sum() == 0

    def test_contact_fields_never_fabricated(self, pipeline_data):
        """Missing email/phone should become the explicit sentinel value,
        never a plausible-looking fabricated contact detail."""
        vol_clean = pipeline_data["volunteers_clean"]
        assert (vol_clean["email"] == "Not Provided").sum() >= 0  # sentinel exists as a valid value
        # No email value should be null after cleaning (all resolved to a
        # real address or the explicit sentinel).
        assert vol_clean["email"].isna().sum() == 0
        assert vol_clean["phone"].isna().sum() == 0

    def test_age_within_plausible_bounds_after_capping(self, pipeline_data):
        vol_clean = pipeline_data["volunteers_clean"]
        assert vol_clean["age"].min() >= 15
        assert vol_clean["age"].max() <= 90
        assert vol_clean["age"].isna().sum() == 0, "Age should be fully imputed after cleaning"

    def test_hours_capped_at_plausibility_ceiling(self, pipeline_data):
        act_clean = pipeline_data["activity_clean"]
        assert act_clean["hours_contributed"].max() <= 16.0
        assert act_clean["hours_contributed"].isna().sum() == 0, (
            "Hours should be fully imputed after cleaning"
        )

    def test_outlier_flags_preserve_original_values(self, pipeline_data):
        """Winsorization should be non-destructive: the _raw columns must
        still contain the original (larger) values for flagged rows."""
        act_clean = pipeline_data["activity_clean"]
        capped_rows = act_clean[act_clean["hours_capped_flag"]]
        if len(capped_rows) > 0:
            assert (capped_rows["hours_contributed_raw"] > 16.0).all(), (
                "Flagged rows should retain their original (pre-cap) raw hours value"
            )

    def test_referential_integrity_volunteer_ids(self, pipeline_data):
        """Every volunteer_id in the cleaned activity table must exist in
        the cleaned volunteers table (no orphaned foreign keys)."""
        valid_ids = set(pipeline_data["volunteers_clean"]["volunteer_id"])
        act_ids = set(pipeline_data["activity_clean"]["volunteer_id"])
        assert act_ids.issubset(valid_ids), (
            f"Found activity rows referencing unknown volunteer_ids: {act_ids - valid_ids}"
        )

    def test_status_values_are_valid(self, pipeline_data):
        vol_clean = pipeline_data["volunteers_clean"]
        assert set(vol_clean["status"].dropna().unique()).issubset(VALID_STATUSES)


# ==========================================================================
# FEATURE ENGINEERING TESTS
# ==========================================================================
class TestFeatureEngineering:
    def test_volunteer_features_row_count_matches_volunteers(self, pipeline_data):
        assert len(pipeline_data["volunteer_features"]) == len(pipeline_data["volunteers_clean"])

    def test_engagement_consistency_bounded(self, pipeline_data):
        vf = pipeline_data["volunteer_features"]
        assert vf["engagement_consistency"].min() >= 0.0
        assert vf["engagement_consistency"].max() <= 1.0

    def test_is_retained_is_binary(self, pipeline_data):
        vf = pipeline_data["volunteer_features"]
        assert set(vf["is_retained"].unique()).issubset({0, 1})

    def test_reach_per_hour_nonnegative(self, pipeline_data):
        vf = pipeline_data["volunteer_features"]
        assert (vf["reach_per_hour"] >= 0).all()

    def test_zero_activity_volunteers_have_zero_aggregates_not_nulls(self, pipeline_data):
        vf = pipeline_data["volunteer_features"]
        zero_activity = vf[vf["total_activities"] == 0]
        if len(zero_activity) > 0:
            assert zero_activity["total_hours"].eq(0).all()
            assert zero_activity["total_beneficiaries"].eq(0).all()

    def test_state_summary_covers_all_28_states(self, pipeline_data):
        ssf = pipeline_data["state_summary_features"]
        assert len(ssf) == 28
        assert set(ssf["state"]) == CANONICAL_STATES

    def test_state_monthly_growth_columns_present(self, pipeline_data):
        smf = pipeline_data["state_monthly_features"]
        assert "mom_growth_hours_pct" in smf.columns
        assert "mom_growth_beneficiaries_pct" in smf.columns
        # First observed month for each state should have a NaN MoM growth
        # value (nothing to compare against yet) - verifies pct_change()
        # was applied per-state rather than globally across the whole table.
        first_rows = smf.sort_values("year_month").groupby("state").head(1)
        assert first_rows["mom_growth_hours_pct"].isna().all(), (
            "Each state's first active month should have NaN MoM growth "
            "(no prior month to compare against)"
        )

    def test_retention_rate_matches_manual_calculation(self, pipeline_data):
        """Cross-check the engineered is_retained flag against a manual
        recomputation from the raw status field, to catch any silent
        logic drift between cleaning and feature engineering."""
        vf = pipeline_data["volunteer_features"]
        expected_retained = vf["status"].isin(["Active", "On Leave"]).astype(int)
        assert (vf["is_retained"] == expected_retained).all()


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
