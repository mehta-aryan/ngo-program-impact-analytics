"""
cleaning.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 2: Data Cleaning & Standardization

Reads the intentionally messy raw tables from data/raw/ (see
src/data_generation.py + docs/DATA_PROVENANCE.md for why they are
messy) and produces clean, analysis-ready tables in data/processed/.

--------------------------------------------------------------------
CLEANING PHILOSOPHY (documented so every decision is defensible)
--------------------------------------------------------------------
1. NOTHING IS SILENTLY DESTROYED. Every drop, imputation, or
   correction is counted and written to a persisted cleaning report
   (data/processed/CLEANING_REPORT.txt) so the transformation from
   raw -> clean is fully auditable.

2. STATE NAME STANDARDIZATION: raw state strings contain whitespace
   noise, inconsistent casing, and informal abbreviations (see
   data_generation.py::messify_state_string). We normalize all
   variants back to the canonical 28-state list from config.yaml.

3. DATE STANDARDIZATION: raw date strings are stored in 5 different
   real-world formats. We parse every variant into a single
   canonical pandas datetime column. Rows that still fail to parse
   after trying all known formats are logged and flagged (not
   silently dropped), so they can be reviewed.

4. DEDUPLICATION:
   - program_activity: exact content-duplicates (same volunteer,
     program, state, date, type, hours, beneficiaries) that differ
     only by activity_id are dropped, keeping the first occurrence.
   - volunteers: near-duplicate registrations (same normalized name
     + same state) are flagged as duplicate_registration and the
     most complete / earliest record is kept as canonical.

5. MISSING VALUES - explicit, defensible strategy per column:
   - age: imputed using the MEDIAN age within the same
     (state, primary_program_id) group, falling back to the global
     median if the group itself has no observed ages. Group-wise
     median is used instead of a blind global mean because age
     distributions differ meaningfully by program (see EDA, Phase 3).
   - email / phone: NEVER fabricated. Missing contact fields are
     made explicit as "Not Provided" so downstream consumers cannot
     mistake absence-of-data for a real value.
   - hours_contributed: imputed using the MEDIAN hours for the same
     activity_type, since typical effort varies meaningfully by
     activity type (a Training Session and a Community Meeting are
     not interchangeable in duration).
   - beneficiaries_reached: imputed using a per-record ratio
     estimate: (state-and-program median beneficiaries-per-hour) *
     that record's hours_contributed. This preserves the real
     relationship between effort and reach rather than inserting a
     flat constant.

6. OUTLIER HANDLING: extreme values are NOT silently deleted or
   silently capped in place. We create a `_capped` boolean flag
   column plus a winsorized `*_clean` value, so analysts can always
   trace back to see what was adjusted and why. Thresholds:
   - hours_contributed: capped at 16 hours/day (a physically
     plausible single-day ceiling for volunteer field activity).
   - age: capped to the plausible working-volunteer range [15, 90].
====================================================================
"""

import os
import re
import logging
from datetime import datetime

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

RAW_DIR = os.path.join(PROJECT_ROOT, CFG["paths"]["raw_dir"])
PROCESSED_DIR = os.path.join(PROJECT_ROOT, CFG["paths"]["processed_dir"])
os.makedirs(PROCESSED_DIR, exist_ok=True)

STATES_CFG = CFG["states"]
CANONICAL_STATES = [s["state"] for s in STATES_CFG]
STATE_LOOKUP = {s["state"]: s for s in STATES_CFG}

# Same abbreviation map used during messification in data_generation.py,
# needed here in reverse to standardize back to canonical names.
STATE_ABBREV_MAP = {
    "AP": "Andhra Pradesh", "UP": "Uttar Pradesh", "MP": "Madhya Pradesh",
    "HP": "Himachal Pradesh", "AR": "Arunachal Pradesh", "WB": "West Bengal",
    "TN": "Tamil Nadu",
}

DATE_FORMATS_TO_TRY = ("%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y", "%d %b %Y")

HOURS_MAX_PLAUSIBLE = 16.0     # hours/day ceiling for a single activity log
AGE_MIN_PLAUSIBLE = 15
AGE_MAX_PLAUSIBLE = 90

# --------------------------------------------------------------------------
# LOGGING
# --------------------------------------------------------------------------
LOG_PATH = os.path.join(PROCESSED_DIR, "CLEANING_REPORT.txt")
logger = logging.getLogger("cleaning")
logger.setLevel(logging.INFO)
logger.handlers = []

fh = logging.FileHandler(LOG_PATH, mode="w")
fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(fh)
logger.addHandler(ch)

logger.info("=" * 78)
logger.info("NGO Program Impact & Volunteer Analytics Platform - CLEANING REPORT")
logger.info("=" * 78)


# ==========================================================================
# STATE STANDARDIZATION
# ==========================================================================
def standardize_state(raw_value):
    """Normalize a messy state string back to the canonical 28-state list.
    Handles: leading/trailing whitespace, arbitrary casing, and known
    informal abbreviations. Returns np.nan if no confident match is found
    (so the failure is visible rather than guessed away)."""
    if pd.isna(raw_value):
        return np.nan
    s = str(raw_value).strip()
    if s == "":
        return np.nan

    # 1. Direct abbreviation match (case-insensitive)
    upper = s.upper()
    if upper in STATE_ABBREV_MAP:
        return STATE_ABBREV_MAP[upper]

    # 2. Case-insensitive exact match against canonical list
    for canon in CANONICAL_STATES:
        if canon.lower() == s.lower():
            return canon

    # 3. Title-cased fallback match (handles odd internal spacing/casing)
    title_guess = " ".join(w.capitalize() for w in s.split())
    for canon in CANONICAL_STATES:
        if canon.lower() == title_guess.lower():
            return canon

    return np.nan  # unresolved - flagged downstream, not guessed


def standardize_state_column(df, col="state"):
    original_unique = df[col].nunique(dropna=True)
    df[col] = df[col].apply(standardize_state)
    unresolved = df[col].isna().sum()
    resolved_unique = df[col].nunique(dropna=True)
    logger.info("State standardization on '%s': %d raw unique variants -> "
                "%d canonical states. %d rows unresolved (set to NaN).",
                col, original_unique, resolved_unique, unresolved)
    return df


# ==========================================================================
# DATE STANDARDIZATION
# ==========================================================================
def parse_messy_date(raw_value):
    """Try each known raw date format in turn; return pd.NaT if none match."""
    if pd.isna(raw_value):
        return pd.NaT
    s = str(raw_value).strip()
    for fmt in DATE_FORMATS_TO_TRY:
        try:
            return pd.Timestamp(datetime.strptime(s, fmt))
        except ValueError:
            continue
    return pd.NaT


def standardize_date_column(df, raw_col, new_col):
    df[new_col] = df[raw_col].apply(parse_messy_date)
    n_failed = df[new_col].isna().sum()
    logger.info("Date standardization on '%s' -> '%s': %d/%d rows parsed "
                "successfully, %d rows unparseable (set to NaT).",
                raw_col, new_col, len(df) - n_failed, len(df), n_failed)
    return df


# ==========================================================================
# LOAD RAW TABLES
# ==========================================================================
def load_raw_tables():
    logger.info("\n--- Loading raw tables from %s ---", RAW_DIR)
    programs = pd.read_csv(os.path.join(RAW_DIR, CFG["paths"]["programs_file"]))
    states = pd.read_csv(os.path.join(RAW_DIR, CFG["paths"]["states_file"]))
    volunteers = pd.read_csv(os.path.join(RAW_DIR, CFG["paths"]["volunteers_file"]))
    activity = pd.read_csv(os.path.join(RAW_DIR, CFG["paths"]["activity_file"]))
    logger.info("Loaded: programs=%d, states=%d, volunteers=%d, activity=%d rows",
                len(programs), len(states), len(volunteers), len(activity))
    return programs, states, volunteers, activity


# ==========================================================================
# CLEAN VOLUNTEERS TABLE
# ==========================================================================
def normalize_name(name):
    if pd.isna(name):
        return ""
    return re.sub(r"\s+", " ", str(name).strip().lower())


def clean_volunteers(volunteers_raw, programs_clean):
    logger.info("\n" + "=" * 78)
    logger.info("CLEANING: volunteers table")
    logger.info("=" * 78)
    df = volunteers_raw.copy()
    n_start = len(df)

    # --- Standardize state -------------------------------------------------
    df = standardize_state_column(df, "state")

    # --- Standardize join_date ----------------------------------------------
    df = standardize_date_column(df, "join_date", "join_date_clean")

    # --- Normalize name for duplicate detection ------------------------------
    df["_name_norm"] = df["full_name"].apply(normalize_name)

    # --- Flag & resolve near-duplicate registrations -------------------------
    # A duplicate registration = same normalized name + same standardized state.
    # We keep the record with the EARLIEST join_date_clean (assumed to be the
    # true original registration); if tied, keep the one with more non-null
    # fields (most complete record).
    df["_completeness_score"] = df.notna().sum(axis=1)
    dup_mask = df.duplicated(subset=["_name_norm", "state"], keep=False) & (df["_name_norm"] != "")
    n_dup_groups = df.loc[dup_mask, ["_name_norm", "state"]].drop_duplicates().shape[0]
    n_dup_rows = dup_mask.sum()

    df = df.sort_values(
        by=["_name_norm", "state", "join_date_clean", "_completeness_score"],
        ascending=[True, True, True, False]
    )
    df["_is_duplicate_registration"] = df.duplicated(
        subset=["_name_norm", "state"], keep="first"
    ) & (df["_name_norm"] != "")

    n_flagged = df["_is_duplicate_registration"].sum()
    df_deduped = df.loc[~df["_is_duplicate_registration"]].copy()

    logger.info("Duplicate registration detection: %d duplicate groups found "
                "(%d total rows involved). Kept earliest/most-complete record "
                "per group; dropped %d redundant duplicate rows.",
                n_dup_groups, n_dup_rows, n_flagged)

    # --- Impute missing age: group-median by (state, primary_program_id) -----
    n_missing_age_before = df_deduped["age"].isna().sum()
    group_median_age = df_deduped.groupby(
        ["state", "primary_program_id"], dropna=False
    )["age"].transform("median")
    global_median_age = df_deduped["age"].median()
    df_deduped["age_imputed_flag"] = df_deduped["age"].isna()
    df_deduped["age"] = df_deduped["age"].fillna(group_median_age)
    df_deduped["age"] = df_deduped["age"].fillna(global_median_age)
    logger.info("Age imputation: %d missing values filled using group median "
                "(state, primary_program_id), falling back to global median "
                "(%.1f) where a group had no observed ages.",
                n_missing_age_before, global_median_age)

    # --- Cap implausible ages (outlier handling, non-destructive) --------------
    raw_age = df_deduped["age"].copy()
    n_capped_age = ((raw_age < AGE_MIN_PLAUSIBLE) | (raw_age > AGE_MAX_PLAUSIBLE)).sum()
    df_deduped["age_raw"] = raw_age
    df_deduped["age_capped_flag"] = (raw_age < AGE_MIN_PLAUSIBLE) | (raw_age > AGE_MAX_PLAUSIBLE)
    df_deduped["age"] = raw_age.clip(lower=AGE_MIN_PLAUSIBLE, upper=AGE_MAX_PLAUSIBLE)
    logger.info("Age outlier capping: %d implausible values (outside [%d, %d]) "
                "winsorized. Original values preserved in 'age_raw'; "
                "'age_capped_flag' marks affected rows.",
                n_capped_age, AGE_MIN_PLAUSIBLE, AGE_MAX_PLAUSIBLE)

    # --- Re-derive age_bracket after cleaning (source of truth is clean age) ---
    def bracket(age):
        if age < 25: return "18-24"
        elif age < 35: return "25-34"
        elif age < 45: return "35-44"
        elif age < 55: return "45-54"
        elif age < 65: return "55-64"
        else: return "65+"
    df_deduped["age_bracket"] = df_deduped["age"].apply(bracket)

    # --- Contact fields: explicit "Not Provided", never fabricated -------------
    n_missing_email = df_deduped["email"].isna().sum()
    n_missing_phone = df_deduped["phone"].isna().sum()
    df_deduped["email"] = df_deduped["email"].fillna("Not Provided")
    df_deduped["phone"] = df_deduped["phone"].fillna("Not Provided")
    # phone was read as float64 due to NaNs; format to canonical string
    def format_phone(p):
        if p == "Not Provided":
            return p
        try:
            return str(int(float(p)))
        except (ValueError, TypeError):
            return str(p)
    df_deduped["phone"] = df_deduped["phone"].apply(format_phone)
    logger.info("Contact fields: %d missing emails and %d missing phones set "
                "to explicit 'Not Provided' (never fabricated).",
                n_missing_email, n_missing_phone)

    # --- Standardize categorical text fields --------------------------------
    df_deduped["full_name"] = df_deduped["full_name"].str.strip()
    df_deduped["gender"] = df_deduped["gender"].str.strip().str.title()
    df_deduped["education_level"] = df_deduped["education_level"].str.strip()
    df_deduped["status"] = df_deduped["status"].str.strip()

    # --- Drop rows where state could not be resolved at all ---------------------
    n_unresolved_state = df_deduped["state"].isna().sum()
    df_final = df_deduped.dropna(subset=["state"]).copy()
    logger.info("Dropped %d rows with unresolvable state values (cannot be "
                "reliably analyzed at state level).", n_unresolved_state)

    # --- Attach region / development_index / tier from states config ----------
    df_final["region"] = df_final["state"].map(lambda s: STATE_LOOKUP[s]["region"])
    df_final["development_index"] = df_final["state"].map(lambda s: STATE_LOOKUP[s]["development_index"])
    df_final["state_tier"] = df_final["state"].map(lambda s: STATE_LOOKUP[s]["tier"])

    # --- Attach program name/category for convenience --------------------------
    prog_name_map = dict(zip(programs_clean["program_id"], programs_clean["program_name"]))
    prog_cat_map = dict(zip(programs_clean["program_id"], programs_clean["category"]))
    df_final["program_name"] = df_final["primary_program_id"].map(prog_name_map)
    df_final["program_category"] = df_final["primary_program_id"].map(prog_cat_map)

    # --- Final column selection & rename ---------------------------------------
    df_final = df_final.drop(columns=["join_date", "_name_norm", "_completeness_score",
                                       "_is_duplicate_registration"])
    df_final = df_final.rename(columns={"join_date_clean": "join_date"})

    ordered_cols = [
        "volunteer_id", "full_name", "gender", "age", "age_raw", "age_capped_flag",
        "age_imputed_flag", "age_bracket", "education_level", "state", "region",
        "state_tier", "development_index", "primary_program_id", "program_name",
        "program_category", "join_date", "email", "phone", "status",
    ]
    df_final = df_final[ordered_cols].reset_index(drop=True)

    logger.info("Volunteers cleaning complete: %d raw rows -> %d clean rows "
                "(%d duplicate registrations removed, %d unresolved-state rows removed).",
                n_start, len(df_final), n_flagged, n_unresolved_state)
    return df_final


# ==========================================================================
# CLEAN PROGRAM ACTIVITY TABLE
# ==========================================================================
def clean_activity(activity_raw, volunteers_clean, programs_clean):
    logger.info("\n" + "=" * 78)
    logger.info("CLEANING: program_activity table")
    logger.info("=" * 78)
    df = activity_raw.copy()
    n_start = len(df)

    # --- Standardize state & date --------------------------------------------
    df = standardize_state_column(df, "state")
    df = standardize_date_column(df, "activity_date", "activity_date_clean")

    # --- Drop exact content-duplicates (ignore activity_id) --------------------
    content_cols = ["volunteer_id", "program_id", "state", "activity_date_clean",
                     "activity_type", "hours_contributed", "beneficiaries_reached"]
    n_exact_dupes = df.duplicated(subset=content_cols, keep="first").sum()
    df = df.drop_duplicates(subset=content_cols, keep="first").copy()
    logger.info("Exact-duplicate activity logs removed: %d rows (same volunteer, "
                "program, state, date, type, hours, and beneficiaries; kept "
                "first occurrence).", n_exact_dupes)

    # --- Drop rows with unresolved state or unparseable date --------------------
    n_bad_state = df["state"].isna().sum()
    n_bad_date = df["activity_date_clean"].isna().sum()
    df = df.dropna(subset=["state", "activity_date_clean"]).copy()
    logger.info("Dropped %d rows with unresolvable state and %d rows with "
                "unparseable activity_date (some rows may overlap both).",
                n_bad_state, n_bad_date)

    # --- Outlier handling: hours_contributed -------------------------------------
    raw_hours = df["hours_contributed"].copy()
    n_capped_hours = (raw_hours > HOURS_MAX_PLAUSIBLE).sum()
    df["hours_contributed_raw"] = raw_hours
    df["hours_capped_flag"] = raw_hours > HOURS_MAX_PLAUSIBLE
    df["hours_contributed"] = raw_hours.clip(upper=HOURS_MAX_PLAUSIBLE)
    logger.info("Hours outlier capping: %d values above the %.0f-hour/day "
                "plausibility ceiling winsorized. Original values preserved "
                "in 'hours_contributed_raw'.", n_capped_hours, HOURS_MAX_PLAUSIBLE)

    # --- Impute missing hours_contributed: median by activity_type ---------------
    n_missing_hours = df["hours_contributed"].isna().sum()
    df["hours_imputed_flag"] = df["hours_contributed"].isna()
    type_median_hours = df.groupby("activity_type")["hours_contributed"].transform("median")
    global_median_hours = df["hours_contributed"].median()
    df["hours_contributed"] = df["hours_contributed"].fillna(type_median_hours)
    df["hours_contributed"] = df["hours_contributed"].fillna(global_median_hours)
    logger.info("Hours imputation: %d missing values filled using the median "
                "hours for the same activity_type (fallback: global median "
                "%.2f).", n_missing_hours, global_median_hours)

    # --- Impute missing beneficiaries_reached: effort-based ratio estimate --------
    n_missing_ben = df["beneficiaries_reached"].isna().sum()
    df["beneficiaries_imputed_flag"] = df["beneficiaries_reached"].isna()
    # Ratio = beneficiaries per hour, computed per (state, program_id) group
    # on OBSERVED (non-missing) rows only, to avoid circularity.
    observed = df.loc[df["beneficiaries_reached"].notna()].copy()
    observed["_ratio"] = observed["beneficiaries_reached"] / observed["hours_contributed"].replace(0, np.nan)
    ratio_lookup = observed.groupby(["state", "program_id"])["_ratio"].median()
    global_ratio = observed["_ratio"].median()

    def estimate_beneficiaries(row):
        if pd.notna(row["beneficiaries_reached"]):
            return row["beneficiaries_reached"]
        key = (row["state"], row["program_id"])
        ratio = ratio_lookup.get(key, global_ratio)
        if pd.isna(ratio):
            ratio = global_ratio
        return round(ratio * row["hours_contributed"])

    df["beneficiaries_reached"] = df.apply(estimate_beneficiaries, axis=1)
    logger.info("Beneficiaries imputation: %d missing values estimated using "
                "the observed median beneficiaries-per-hour ratio for the same "
                "(state, program_id) group, applied to that record's hours "
                "(fallback: global ratio %.2f benef/hr).", n_missing_ben, global_ratio)

    # --- Ensure valid volunteer_id foreign key (drop orphaned activity rows) -----
    valid_vol_ids = set(volunteers_clean["volunteer_id"])
    n_orphaned = (~df["volunteer_id"].isin(valid_vol_ids)).sum()
    df = df[df["volunteer_id"].isin(valid_vol_ids)].copy()
    logger.info("Dropped %d activity rows referencing a volunteer_id that did "
                "not survive volunteer-table cleaning (orphaned foreign keys).",
                n_orphaned)

    # --- Derive time features ----------------------------------------------------
    df["year"] = df["activity_date_clean"].dt.year
    df["month"] = df["activity_date_clean"].dt.month
    df["year_month"] = df["activity_date_clean"].dt.to_period("M").astype(str)

    # --- Attach region / program metadata for convenience --------------------------
    df["region"] = df["state"].map(lambda s: STATE_LOOKUP[s]["region"])
    prog_name_map = dict(zip(programs_clean["program_id"], programs_clean["program_name"]))
    df["program_name"] = df["program_id"].map(prog_name_map)

    # --- Final column selection --------------------------------------------------
    df = df.drop(columns=["activity_date"]).rename(columns={"activity_date_clean": "activity_date"})
    ordered_cols = [
        "activity_id", "volunteer_id", "program_id", "program_name", "state", "region",
        "activity_date", "year", "month", "year_month", "activity_type",
        "hours_contributed", "hours_contributed_raw", "hours_capped_flag", "hours_imputed_flag",
        "beneficiaries_reached", "beneficiaries_imputed_flag",
    ]
    df = df[ordered_cols].reset_index(drop=True)

    logger.info("Program activity cleaning complete: %d raw rows -> %d clean rows.",
                n_start, len(df))
    return df


# ==========================================================================
# CLEAN DIMENSION TABLES (light touch - already clean by construction, but
# we still standardize defensively in case of future upstream changes)
# ==========================================================================
def clean_programs(programs_raw):
    df = programs_raw.copy()
    df["program_name"] = df["program_name"].str.strip()
    df["category"] = df["category"].str.strip()
    df["launch_date"] = pd.to_datetime(df["launch_date"], errors="coerce")
    return df


def clean_states(states_raw):
    df = states_raw.copy()
    df["state"] = df["state"].str.strip()
    df["region"] = df["region"].str.strip()
    return df


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    programs_raw, states_raw, volunteers_raw, activity_raw = load_raw_tables()

    programs_clean = clean_programs(programs_raw)
    states_clean = clean_states(states_raw)
    volunteers_clean = clean_volunteers(volunteers_raw, programs_clean)
    activity_clean = clean_activity(activity_raw, volunteers_clean, programs_clean)

    # --- Persist cleaned tables -------------------------------------------------
    programs_clean.to_csv(os.path.join(PROCESSED_DIR, "programs_clean.csv"), index=False)
    states_clean.to_csv(os.path.join(PROCESSED_DIR, "states_clean.csv"), index=False)
    volunteers_clean.to_csv(os.path.join(PROCESSED_DIR, "volunteers_clean.csv"), index=False)
    activity_clean.to_csv(os.path.join(PROCESSED_DIR, "program_activity_clean.csv"), index=False)

    logger.info("\n" + "=" * 78)
    logger.info("CLEANING SUMMARY")
    logger.info("=" * 78)
    logger.info("programs_clean.csv:           %d rows", len(programs_clean))
    logger.info("states_clean.csv:             %d rows", len(states_clean))
    logger.info("volunteers_clean.csv:         %d rows", len(volunteers_clean))
    logger.info("program_activity_clean.csv:   %d rows", len(activity_clean))
    logger.info("\nAll cleaned files written to: %s", PROCESSED_DIR)
    logger.info("Full cleaning audit log persisted to: %s", LOG_PATH)


if __name__ == "__main__":
    main()
