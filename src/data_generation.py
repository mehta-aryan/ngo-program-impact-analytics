"""
data_generation.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 1: Synthetic Data Generation

*** ALL DATA PRODUCED BY THIS SCRIPT IS 100% SYNTHETIC. ***
No real InAmigos Foundation (or any other NGO) data, volunteer PII,
or beneficiary records are used, referenced, or approximated here.
Names, contact details, and IDs are machine-generated via Faker with
a fixed random seed purely for structural realism. See
docs/DATA_PROVENANCE.md for the full disclosure statement.

--------------------------------------------------------------------
WHY THE DATA IS DELIBERATELY MESSY
--------------------------------------------------------------------
A core objective of this project is to demonstrate genuine data
cleaning and engineering skill (Phase 2). Real-world NGO field data
collected across 28 states, multiple field officers, and paper/mobile
hybrid reporting is never clean. This script therefore deliberately
injects, in a controlled and REPRODUCIBLE (seeded) way:

  1. Missing values          -> emails, phones, ages, hours, beneficiaries
  2. Inconsistent formatting -> state name casing/whitespace/abbreviations,
                                 mixed date string formats
  3. Duplicate records        -> near-duplicate volunteers & activity logs
  4. Outliers                 -> implausible ages, implausible activity hours
  5. Seasonality               -> monthly multipliers (monsoon dip, festive
                                 season spike) applied to activity volume
  6. State-level heterogeneity -> a synthetic development_index drives
                                 differences in reporting completeness,
                                 volunteer engagement, and beneficiary reach

Every injection is logged to data/raw/GENERATION_LOG.txt so that the
Phase 2 cleaning script (and any reviewer) has a full audit trail of
what was injected and why.
====================================================================
"""

import os
import random
import string
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yaml
from dateutil.relativedelta import relativedelta

# --------------------------------------------------------------------------
# PATH & CONFIG SETUP
# --------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.yaml")

with open(CONFIG_PATH, "r") as f:
    CFG = yaml.safe_load(f)

RAW_DIR = os.path.join(PROJECT_ROOT, CFG["paths"]["raw_dir"])
os.makedirs(RAW_DIR, exist_ok=True)

SEED = CFG["project"]["random_seed"]
random.seed(SEED)
np.random.seed(SEED)

START_YEAR = CFG["project"]["start_year"]
END_DATE = datetime.strptime(CFG["project"]["end_date"], "%Y-%m-%d")
START_DATE = datetime(START_YEAR, 1, 1)

# --------------------------------------------------------------------------
# LOGGING (both to console and to a persisted generation log file used as
# an audit trail / evidence of intentional messiness for Phase 2)
# --------------------------------------------------------------------------
LOG_PATH = os.path.join(RAW_DIR, "GENERATION_LOG.txt")
logger = logging.getLogger("data_generation")
logger.setLevel(logging.INFO)
logger.handlers = []

fh = logging.FileHandler(LOG_PATH, mode="w")
fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
ch = logging.StreamHandler()
ch.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(fh)
logger.addHandler(ch)

logger.info("=" * 78)
logger.info("NGO Program Impact & Volunteer Analytics Platform - DATA GENERATION LOG")
logger.info("100%% SYNTHETIC DATA. Random seed = %s", SEED)
logger.info("=" * 78)


# --------------------------------------------------------------------------
# REFERENCE DATA FROM CONFIG
# --------------------------------------------------------------------------
PROGRAMS = CFG["programs"]
STATES = CFG["states"]
MESS = CFG["messiness"]
MONTHLY_MULT = MESS["seasonality"]["monthly_multiplier"]

PROGRAM_IDS = [p["program_id"] for p in PROGRAMS]
STATE_NAMES = [s["state"] for s in STATES]
STATE_LOOKUP = {s["state"]: s for s in STATES}

EDUCATION_LEVELS = ["No Formal Education", "Secondary", "Higher Secondary",
                    "Undergraduate", "Postgraduate", "Doctorate"]
GENDERS = ["Male", "Female", "Other"]
AGE_BRACKETS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
ACTIVITY_TYPES = ["Field Visit", "Awareness Camp", "Training Session",
                  "Distribution Drive", "Health Camp", "Skill Workshop",
                  "Community Meeting", "Remote/Virtual Session"]
VOLUNTEER_STATUS = ["Active", "Inactive", "On Leave", "Dropped Out"]


# --------------------------------------------------------------------------
# LIGHTWEIGHT, FULLY OFFLINE SYNTHETIC IDENTITY GENERATOR
# --------------------------------------------------------------------------
# Deliberately avoids third-party PII/name-generation libraries so the
# pipeline has zero external runtime dependency for identity fields and
# remains 100% reproducible offline. All names below are common, generic
# Indian first/last names used purely as structural placeholders - they do
# not reference or resemble any real individual.
FIRST_NAMES_MALE = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Reyansh", "Krishna",
    "Ishaan", "Rohan", "Kabir", "Anirudh", "Dev", "Karan", "Manish", "Nikhil",
    "Pranav", "Rahul", "Sameer", "Tarun", "Varun", "Yash", "Aryan", "Harsh",
    "Siddharth", "Rajesh", "Suresh", "Vikram", "Amit", "Sanjay", "Deepak",
]
FIRST_NAMES_FEMALE = [
    "Ananya", "Diya", "Ishita", "Kavya", "Meera", "Priya", "Riya", "Saanvi",
    "Tara", "Vidya", "Aditi", "Bhavna", "Chitra", "Divya", "Esha", "Gauri",
    "Kritika", "Lakshmi", "Neha", "Pooja", "Radhika", "Sneha", "Swati",
    "Trisha", "Urmila", "Anjali", "Nisha", "Rekha", "Shreya", "Vandana",
]
FIRST_NAMES_OTHER = FIRST_NAMES_MALE[:15] + FIRST_NAMES_FEMALE[:15]
LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Iyer", "Nair", "Reddy", "Rao", "Patel",
    "Mehta", "Joshi", "Kulkarni", "Chowdhury", "Bose", "Das", "Menon",
    "Pillai", "Naidu", "Agarwal", "Bhatt", "Chauhan", "Desai", "Ghosh",
    "Kapoor", "Malhotra", "Pandey", "Saxena", "Singh", "Thakur", "Yadav",
    "Mukherjee",
]
EMAIL_DOMAINS = ["example.com", "mailbox-demo.org", "sample-mail.net", "test-inbox.com"]


class SyntheticIdentityGenerator:
    """Deterministic, dependency-free generator for synthetic names, emails,
    and phone numbers. Not linked to any real individual."""

    def __init__(self, rng: random.Random):
        self._rng = rng

    def name(self, gender):
        if gender == "Male":
            first = self._rng.choice(FIRST_NAMES_MALE)
        elif gender == "Female":
            first = self._rng.choice(FIRST_NAMES_FEMALE)
        else:
            first = self._rng.choice(FIRST_NAMES_OTHER)
        last = self._rng.choice(LAST_NAMES)
        return f"{first} {last}"

    def email(self, full_name):
        handle = full_name.lower().replace(" ", ".")
        suffix = self._rng.randint(1, 999)
        domain = self._rng.choice(EMAIL_DOMAINS)
        return f"{handle}{suffix}@{domain}"

    def phone(self):
        # Synthetic 10-digit Indian-style mobile number, clearly fictional
        # prefix (starts with 9) with a demo-safe pattern.
        return "9" + "".join(str(self._rng.randint(0, 9)) for _ in range(9))


# ==========================================================================
# 1. PROGRAMS TABLE (clean reference table - dimension table)
# ==========================================================================
def generate_programs_table():
    logger.info("\n--- Generating programs_raw.csv (dimension table) ---")
    df = pd.DataFrame(PROGRAMS)
    df = df.rename(columns={"base_monthly_activity_rate": "activity_intensity_index"})
    out_path = os.path.join(RAW_DIR, CFG["paths"]["programs_file"])
    df.to_csv(out_path, index=False)
    logger.info("Wrote %d programs to %s", len(df), out_path)
    return df


# ==========================================================================
# 2. STATES TABLE (clean reference table - dimension table)
# ==========================================================================
def generate_states_table():
    logger.info("\n--- Generating states_raw.csv (dimension table) ---")
    df = pd.DataFrame(STATES)
    out_path = os.path.join(RAW_DIR, CFG["paths"]["states_file"])
    df.to_csv(out_path, index=False)
    logger.info("Wrote %d states to %s", len(df), out_path)
    return df


# ==========================================================================
# 3. HELPER: messy state string formatting
# ==========================================================================
STATE_ABBREV_MAP = {
    "Andhra Pradesh": "AP", "Uttar Pradesh": "UP", "Madhya Pradesh": "MP",
    "Himachal Pradesh": "HP", "Arunachal Pradesh": "AR", "West Bengal": "WB",
    "Tamil Nadu": "TN",
}

def messify_state_string(state_name, rng):
    """Randomly corrupt a clean state name into a realistic messy variant:
    extra whitespace, wrong casing, or an informal abbreviation."""
    if rng.random() >= MESS["inconsistent_state_formatting_rate"]:
        return state_name
    choice = rng.choice(["whitespace", "lower", "upper", "abbrev", "trailing_space"])
    if choice == "whitespace":
        return "  " + state_name
    elif choice == "lower":
        return state_name.lower()
    elif choice == "upper":
        return state_name.upper()
    elif choice == "trailing_space":
        return state_name + "   "
    elif choice == "abbrev" and state_name in STATE_ABBREV_MAP:
        return STATE_ABBREV_MAP[state_name]
    return state_name


def messify_date_string(dt, rng):
    """Return a date formatted in one of several inconsistent real-world
    formats field officers might use across different states/devices."""
    if rng.random() >= MESS["inconsistent_date_format_rate"]:
        return dt.strftime("%Y-%m-%d")  # canonical ISO format (majority case)
    fmt_choice = rng.choice(["dmy_slash", "mdy_dash", "dmy_dash", "text_month"])
    if fmt_choice == "dmy_slash":
        return dt.strftime("%d/%m/%Y")
    elif fmt_choice == "mdy_dash":
        return dt.strftime("%m-%d-%Y")
    elif fmt_choice == "dmy_dash":
        return dt.strftime("%d-%m-%Y")
    elif fmt_choice == "text_month":
        return dt.strftime("%d %b %Y")
    return dt.strftime("%Y-%m-%d")


# ==========================================================================
# 4. VOLUNTEERS TABLE
# ==========================================================================
def weighted_state_choice(rng):
    """States with higher development_index get modestly more volunteers,
    reflecting easier field-office access & recruitment infrastructure."""
    weights = np.array([STATE_LOOKUP[s]["development_index"] + 0.3 for s in STATE_NAMES])
    weights = weights / weights.sum()
    return rng.choice(STATE_NAMES, p=weights)


def generate_volunteers_table():
    logger.info("\n--- Generating volunteers_raw.csv ---")
    rng = np.random.default_rng(SEED)
    py_rng = random.Random(SEED)

    n_volunteers = CFG["volunteer_counts"]["n_volunteers"]
    identity_gen = SyntheticIdentityGenerator(py_rng)
    records = []

    for i in range(1, n_volunteers + 1):
        vol_id = f"VOL{i:05d}"
        gender = py_rng.choice(GENDERS)
        full_name = identity_gen.name(gender)

        state_clean = weighted_state_choice(rng)
        dev_index = STATE_LOOKUP[state_clean]["development_index"]

        # Join date: uniformly distributed across the program's active window,
        # weighted slightly toward earlier years (org growth over time means
        # more volunteers joined in later years -> use a mild recency skew)
        days_range = (END_DATE - START_DATE).days
        skew = py_rng.random() ** 1.5  # skews toward later dates
        join_date = START_DATE + timedelta(days=int(skew * days_range))

        # Age: realistic volunteer age distribution (skews young-adult)
        age = int(np.clip(rng.normal(loc=32, scale=10), 18, 75))
        # Inject rare extreme age outliers (data entry errors)
        if py_rng.random() < MESS["outlier_rate"]["volunteer_age_extreme"]:
            age = py_rng.choice([5, 14, 99, 108])

        age_bracket = (
            "18-24" if age < 25 else
            "25-34" if age < 35 else
            "35-44" if age < 45 else
            "45-54" if age < 55 else
            "55-64" if age < 65 else
            "65+"
        )

        education = py_rng.choices(
            EDUCATION_LEVELS,
            weights=[0.05, 0.20, 0.25, 0.30, 0.17, 0.03]
        )[0]

        # Higher-development states show modestly higher primary-program
        # assignment stability (less random program churn) - a subtle
        # heterogeneity signal for downstream feature engineering.
        program_id = py_rng.choices(
            PROGRAM_IDS,
            weights=[p["base_monthly_activity_rate"] for p in PROGRAMS]
        )[0]

        # Attrition: dropout probability increases with tenure & is higher
        # for the burnout-prone Disaster Relief program.
        tenure_years = (END_DATE - join_date).days / 365.25
        dropout_rate = MESS["attrition"]["base_annual_dropout_rate"]
        if program_id == "PRG05":
            dropout_rate *= MESS["attrition"]["disaster_relief_dropout_multiplier"]
        prob_dropped = 1 - (1 - dropout_rate) ** tenure_years
        if py_rng.random() < prob_dropped:
            status = "Dropped Out"
        else:
            status = py_rng.choices(
                ["Active", "Inactive", "On Leave"], weights=[0.72, 0.18, 0.10]
            )[0]

        email = identity_gen.email(full_name)
        if py_rng.random() < MESS["missing_value_rate"]["volunteer_email"]:
            email = np.nan

        phone = identity_gen.phone()
        if py_rng.random() < MESS["missing_value_rate"]["volunteer_phone"]:
            phone = np.nan

        age_out = age
        if py_rng.random() < MESS["missing_value_rate"]["volunteer_age"]:
            age_out = np.nan

        state_out = messify_state_string(state_clean, py_rng)
        join_date_out = messify_date_string(join_date, py_rng)

        records.append({
            "volunteer_id": vol_id,
            "full_name": full_name,
            "gender": gender,
            "age": age_out,
            "age_bracket": age_bracket,
            "education_level": education,
            "state": state_out,
            "primary_program_id": program_id,
            "join_date": join_date_out,
            "email": email,
            "phone": phone,
            "status": status,
        })

    df = pd.DataFrame(records)

    # ---- Inject near-duplicate volunteer rows (data-entry re-registration) ---
    n_dupes = int(len(df) * MESS["duplicate_rate"]["volunteers"])
    dupe_rows = df.sample(n=n_dupes, random_state=SEED).copy()
    new_id_start = n_volunteers + 1
    dupe_ids = [f"VOL{new_id_start + j:05d}" for j in range(n_dupes)]
    dupe_rows["volunteer_id"] = dupe_ids
    # Introduce minor inconsistencies typical of manual re-entry
    dupe_rows["full_name"] = dupe_rows["full_name"].apply(
        lambda n: n + " " if py_rng.random() < 0.5 else n.upper()
    )
    dupe_rows["email"] = np.nan  # re-registration often misses contact re-entry
    df = pd.concat([df, dupe_rows], ignore_index=True)

    logger.info("Generated %d base volunteers + %d injected near-duplicate rows "
                "(duplicate_rate=%.2f) = %d total rows",
                n_volunteers, n_dupes, MESS["duplicate_rate"]["volunteers"], len(df))
    logger.info("Missing value injection -> email: %.0f%%, phone: %.0f%%, age: %.0f%%",
                MESS["missing_value_rate"]["volunteer_email"] * 100,
                MESS["missing_value_rate"]["volunteer_phone"] * 100,
                MESS["missing_value_rate"]["volunteer_age"] * 100)
    logger.info("Inconsistent state-string formatting rate: %.0f%%",
                MESS["inconsistent_state_formatting_rate"] * 100)
    logger.info("Age outlier injection rate: %.0f%% (values like 5, 14, 99, 108)",
                MESS["outlier_rate"]["volunteer_age_extreme"] * 100)

    out_path = os.path.join(RAW_DIR, CFG["paths"]["volunteers_file"])
    df.to_csv(out_path, index=False)
    logger.info("Wrote volunteers table to %s (%d rows)", out_path, len(df))
    return df


# ==========================================================================
# 5. PROGRAM ACTIVITY TABLE (the core transactional fact table)
# ==========================================================================
def month_range(start, end):
    months = []
    cur = datetime(start.year, start.month, 1)
    while cur <= end:
        months.append(cur)
        cur = cur + relativedelta(months=1)
    return months


def generate_activity_table(volunteers_df, programs_df):
    logger.info("\n--- Generating program_activity_raw.csv (fact table) ---")
    py_rng = random.Random(SEED + 1)
    rng = np.random.default_rng(SEED + 1)

    # Only "clean-ish" state used internally for logic; the *stored* value
    # will be messified independently, same pattern as volunteers table.
    def clean_state_of(row_state):
        s = row_state.strip()
        # reverse abbreviations/casing just for internal logic robustness
        for full, abbr in STATE_ABBREV_MAP.items():
            if s.upper() == abbr:
                return full
        return s

    volunteers_df = volunteers_df.copy()
    volunteers_df["_clean_state"] = volunteers_df["state"].apply(clean_state_of)
    volunteers_df["_clean_state"] = volunteers_df["_clean_state"].str.strip().str.title()
    # Title-casing can mangle multi-word names like "Tamil Nadu" -> fine since
    # str.title() already handles that correctly; verify against STATE_NAMES,
    # falling back to nearest match by simple containment.
    valid_states_set = set(STATE_NAMES)
    def reconcile(s):
        if s in valid_states_set:
            return s
        for real in STATE_NAMES:
            if real.lower() == s.lower():
                return real
        return py_rng.choice(STATE_NAMES)  # extreme fallback, rare
    volunteers_df["_clean_state"] = volunteers_df["_clean_state"].apply(reconcile)

    programs_lookup = {p["program_id"]: p for p in PROGRAMS}
    months = month_range(START_DATE, END_DATE)

    records = []
    activity_counter = 1

    for _, vol in volunteers_df.iterrows():
        vol_id = vol["volunteer_id"]
        program_id = vol["primary_program_id"]
        state_clean = vol["_clean_state"]
        dev_index = STATE_LOOKUP[state_clean]["development_index"]
        program_rate = programs_lookup[program_id]["base_monthly_activity_rate"]

        # Parse join date robustly (it may be in a messy format already)
        raw_join = vol["join_date"]
        join_dt = None
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y", "%d %b %Y"):
            try:
                join_dt = datetime.strptime(str(raw_join).strip(), fmt)
                break
            except ValueError:
                continue
        if join_dt is None:
            join_dt = START_DATE  # safety fallback

        active_months = [m for m in months if m >= datetime(join_dt.year, join_dt.month, 1)]

        # Volunteers marked "Dropped Out" stop generating activity partway
        # through their tenure (simulates real attrition timing)
        if vol["status"] == "Dropped Out" and len(active_months) > 2:
            cutoff = py_rng.randint(1, len(active_months) - 1)
            active_months = active_months[:cutoff]

        for m in active_months:
            month_mult = MONTHLY_MULT[m.month]
            # Probability this volunteer logs an activity in this month:
            # driven by program intensity, state development index, and
            # seasonality. Higher dev_index -> slightly MORE consistent
            # reporting (better connectivity/admin support).
            base_prob = 0.55 * program_rate * (0.7 + 0.3 * dev_index) * month_mult
            base_prob = min(base_prob, 0.97)

            if py_rng.random() > base_prob:
                continue  # no activity logged this month for this volunteer

            # Some volunteers log 1-3 activities in an active month
            n_activities_this_month = py_rng.choices([1, 2, 3], weights=[0.7, 0.22, 0.08])[0]

            for _ in range(n_activities_this_month):
                day = py_rng.randint(1, 28)
                activity_dt = datetime(m.year, m.month, day)

                hours = float(np.clip(rng.normal(loc=4.5, scale=2.0), 0.5, 16))
                hours = round(hours, 1)
                if py_rng.random() < MESS["outlier_rate"]["activity_hours_extreme"]:
                    hours = py_rng.choice([500, 720, 9999, 1000.5])

                if py_rng.random() < MESS["missing_value_rate"]["activity_hours"]:
                    hours_out = np.nan
                else:
                    hours_out = hours

                # Beneficiaries reached scales with hours, program category,
                # and state development index (more developed states have
                # denser populations to reach in similar effort -> heterogeneity)
                base_beneficiaries = hours * py_rng.uniform(2, 6) * (0.6 + 0.6 * dev_index)
                beneficiaries = int(max(0, round(base_beneficiaries)))
                if py_rng.random() < MESS["missing_value_rate"]["activity_beneficiaries"]:
                    beneficiaries_out = np.nan
                else:
                    beneficiaries_out = beneficiaries

                activity_type = py_rng.choice(ACTIVITY_TYPES)
                if program_id == "PRG05":  # Disaster Relief skews toward field/distribution
                    activity_type = py_rng.choices(
                        ACTIVITY_TYPES,
                        weights=[0.30, 0.10, 0.05, 0.35, 0.05, 0.05, 0.05, 0.05]
                    )[0]

                state_stored = messify_state_string(state_clean, py_rng)
                date_stored = messify_date_string(activity_dt, py_rng)

                records.append({
                    "activity_id": f"ACT{activity_counter:07d}",
                    "volunteer_id": vol_id,
                    "program_id": program_id,
                    "state": state_stored,
                    "activity_date": date_stored,
                    "activity_type": activity_type,
                    "hours_contributed": hours_out,
                    "beneficiaries_reached": beneficiaries_out,
                })
                activity_counter += 1

    df = pd.DataFrame(records)

    # ---- Inject duplicate activity log rows (double data-entry submissions) --
    n_dupes = int(len(df) * MESS["duplicate_rate"]["activity"])
    dupe_rows = df.sample(n=n_dupes, random_state=SEED).copy()
    dupe_start = activity_counter
    dupe_rows["activity_id"] = [f"ACT{dupe_start + j:07d}" for j in range(n_dupes)]
    df = pd.concat([df, dupe_rows], ignore_index=True)

    # Shuffle row order to remove any artificial ordering signal
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    logger.info("Generated %d base activity logs across %d volunteers", 
                len(df) - n_dupes, volunteers_df["volunteer_id"].nunique())
    logger.info("Injected %d exact-duplicate activity rows (duplicate_rate=%.2f)",
                n_dupes, MESS["duplicate_rate"]["activity"])
    logger.info("Missing value injection -> hours_contributed: %.0f%%, "
                "beneficiaries_reached: %.0f%%",
                MESS["missing_value_rate"]["activity_hours"] * 100,
                MESS["missing_value_rate"]["activity_beneficiaries"] * 100)
    logger.info("Extreme hours outlier injection rate: %.0f%% (values like 500-9999)",
                MESS["outlier_rate"]["activity_hours_extreme"] * 100)
    logger.info("Seasonality applied via monthly multipliers (monsoon dip Jun-Jul, "
                "festive peak Oct-Nov) per config.yaml")

    out_path = os.path.join(RAW_DIR, CFG["paths"]["activity_file"])
    df.to_csv(out_path, index=False)
    logger.info("Wrote program_activity table to %s (%d rows)", out_path, len(df))
    return df


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    logger.info("\nStarting synthetic data generation for: %s",
                CFG["project"]["org_name_synthetic"])
    logger.info("Target: 6 programs | 28 states | 200+ volunteers | active since %d",
                START_YEAR)

    programs_df = generate_programs_table()
    states_df = generate_states_table()
    volunteers_df = generate_volunteers_table()
    activity_df = generate_activity_table(volunteers_df, programs_df)

    logger.info("\n" + "=" * 78)
    logger.info("GENERATION SUMMARY")
    logger.info("=" * 78)
    logger.info("Programs:          %d rows", len(programs_df))
    logger.info("States:            %d rows", len(states_df))
    logger.info("Volunteers (raw):  %d rows (%d unique base + duplicates)",
                len(volunteers_df), CFG["volunteer_counts"]["n_volunteers"])
    logger.info("Program Activity:  %d rows", len(activity_df))
    logger.info("Date range:        %s to %s", START_DATE.date(), END_DATE.date())
    logger.info("\nAll files written to: %s", RAW_DIR)
    logger.info("Full audit log persisted to: %s", LOG_PATH)
    logger.info("\n*** REMINDER: ALL DATA IS SYNTHETIC. See docs/DATA_PROVENANCE.md ***")


if __name__ == "__main__":
    main()
