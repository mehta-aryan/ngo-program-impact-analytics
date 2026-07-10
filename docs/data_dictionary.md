# Data Dictionary

Complete reference for every table produced by the pipeline. Raw tables
(`data/raw/`) are described briefly since they are largely superseded by
their `_clean` counterparts; the bulk of this document covers
`data/processed/`, which is what Phases 3–5 actually consume.

All tables are 100% synthetic — see [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).

---

## Raw Tables (`data/raw/`)

Produced by `src/data_generation.py`. Deliberately messy — see
`GENERATION_LOG.txt` (written fresh on every run) for exact counts of
injected missing values, duplicates, and outliers.

| File | Grain | Notes |
|---|---|---|
| `programs_raw.csv` | 1 row per program (6 rows) | Clean dimension table |
| `states_raw.csv` | 1 row per state (28 rows) | Clean dimension table |
| `volunteers_raw.csv` | 1 row per volunteer registration (240+ rows incl. duplicates) | Messy: missing values, duplicate registrations, inconsistent state strings, age outliers |
| `program_activity_raw.csv` | 1 row per logged activity | Messy: missing values, duplicate logs, inconsistent state/date strings, hour outliers |

---

## Cleaned Tables (`data/processed/`)

Produced by `src/cleaning.py`.

### `programs_clean.csv` — 6 rows, one per program

| Column | Type | Description |
|---|---|---|
| `program_id` | string | Primary key (e.g. `PRG01`) |
| `program_name` | string | Human-readable program name |
| `category` | string | Program category (Education, Health, Livelihood, Environment, Disaster Relief, Women Empowerment) |
| `launch_date` | date | Program launch date |
| `activity_intensity_index` | float | Synthetic relative-activity-volume multiplier used during data generation |

### `states_clean.csv` — 28 rows, one per state

| Column | Type | Description |
|---|---|---|
| `state` | string | Canonical state name (primary key) |
| `region` | string | Geographic grouping (North/South/East/West/Central/Northeast) |
| `development_index` | float | **Synthetic**, invented 0–1 scalar used to drive heterogeneity — not a real published index (see DATA_PROVENANCE.md) |
| `tier` | string | Coarse Tier1/Tier2/Tier3 label derived from `development_index` at generation time (distinct from the Phase 4 K-Means `performance_tier_label`, which is empirically derived from behavioral data) |

### `volunteers_clean.csv` — 240 rows, one per volunteer

| Column | Type | Description |
|---|---|---|
| `volunteer_id` | string | Primary key |
| `full_name` | string | Synthetic name (see DATA_PROVENANCE.md) |
| `gender` | string | Male / Female / Other |
| `age` | float | Cleaned age (imputed + winsorized to [15, 90]) |
| `age_raw` | float | Original age value before winsorization (NaN if it was missing, not just capped) |
| `age_capped_flag` | bool | True if the original value fell outside [15, 90] and was capped |
| `age_imputed_flag` | bool | True if age was originally missing and filled via group-median imputation |
| `age_bracket` | string | Re-derived from cleaned `age`: 18-24, 25-34, 35-44, 45-54, 55-64, 65+ |
| `education_level` | string | Highest education level attained |
| `state` | string | Canonical state name (standardized from messy raw variants) |
| `region` | string | Joined from `states_clean` |
| `state_tier` | string | Joined from `states_clean.tier` |
| `development_index` | float | Joined from `states_clean` |
| `primary_program_id` | string | FK to `programs_clean.program_id` |
| `program_name` | string | Joined from `programs_clean` |
| `program_category` | string | Joined from `programs_clean` |
| `join_date` | date | Standardized from 5 possible raw date formats |
| `email` | string | Email address, or the literal string `"Not Provided"` if originally missing (never fabricated) |
| `phone` | string | Phone number, or `"Not Provided"` if originally missing |
| `status` | string | Active / Inactive / On Leave / Dropped Out |

### `program_activity_clean.csv` — 3,540 rows, one per activity log

| Column | Type | Description |
|---|---|---|
| `activity_id` | string | Primary key |
| `volunteer_id` | string | FK to `volunteers_clean.volunteer_id` |
| `program_id` | string | FK to `programs_clean.program_id` |
| `program_name` | string | Joined from `programs_clean` |
| `state` | string | Canonical state name |
| `region` | string | Joined from `states_clean` |
| `activity_date` | date | Standardized from 5 possible raw date formats |
| `year` | int | Derived from `activity_date` |
| `month` | int | Derived from `activity_date` (1–12) |
| `year_month` | string | `YYYY-MM` period string, used as the time-series grain throughout the project |
| `activity_type` | string | Field Visit, Awareness Camp, Training Session, Distribution Drive, Health Camp, Skill Workshop, Community Meeting, Remote/Virtual Session |
| `hours_contributed` | float | Cleaned hours (imputed + winsorized to a 16-hour/day ceiling) |
| `hours_contributed_raw` | float | Original value before winsorization (NaN if originally missing) |
| `hours_capped_flag` | bool | True if the original value exceeded the 16-hour ceiling |
| `hours_imputed_flag` | bool | True if hours were originally missing and filled via activity-type median |
| `beneficiaries_reached` | float | Cleaned beneficiary count (imputed via an effort-based ratio estimate where missing) |
| `beneficiaries_imputed_flag` | bool | True if beneficiaries were originally missing |

---

## Feature Tables (`data/processed/`)

Produced by `src/feature_engineering.py`.

### `volunteer_features.csv` — 240 rows, one per volunteer

Superset of `volunteers_clean.csv` plus:

| Column | Type | Description |
|---|---|---|
| `tenure_days` / `tenure_months` | int / float | Time since `join_date`, relative to the analysis end date (2025-12-31) |
| `total_activities` | float | Count of activity logs for this volunteer (0 if none) |
| `total_hours` | float | Sum of `hours_contributed` across all their activity logs |
| `total_beneficiaries` | float | Sum of `beneficiaries_reached` |
| `active_months_count` | float | Count of distinct `year_month` values with at least one activity log |
| `last_activity_date` / `first_activity_date` | date | NaT if the volunteer has zero logged activity |
| `reach_per_hour` | float | `total_beneficiaries / total_hours` (0 if no hours logged) |
| `avg_monthly_hours` | float | `total_hours / active_months_count` (0 if never active) |
| `months_since_last_activity` | float | Recency signal; NaN if never active |
| `engagement_consistency` | float | `active_months_count / eligible_months_since_join`, capped at 1.0 — the core behavioral engagement metric used throughout Phases 3–5 |
| `is_retained` | int (0/1) | 1 if `status` is Active or On Leave, else 0 |

### `state_monthly_features.csv` — 1,427 rows, one per (state × active month)

| Column | Type | Description |
|---|---|---|
| `state`, `region`, `year_month` | string | Grain keys |
| `active_volunteers` | int | Distinct volunteers with at least one activity log that month |
| `total_activities` | int | Count of activity logs that month |
| `total_hours` / `total_beneficiaries` | float | Sums for that state-month |
| `reach_per_volunteer` | float | `total_beneficiaries / active_volunteers` |
| `mom_growth_hours_pct` / `mom_growth_beneficiaries_pct` | float | Month-over-month % change within each state's own timeline (NaN for each state's first observed month, by design) |

### `state_summary_features.csv` — 28 rows, one per state (all-time aggregates)

| Column | Type | Description |
|---|---|---|
| `state` | string | Primary key |
| `total_volunteers` | int | Count of volunteers whose primary state is this one |
| `retention_rate` | float | % of this state's volunteers with `is_retained == 1` |
| `avg_engagement_consistency` | float | Mean `engagement_consistency` across this state's volunteers |
| `avg_tenure_months` | float | Mean `tenure_months` |
| `total_activities` / `total_hours` / `total_beneficiaries` | int/float | All-time sums |
| `avg_reach_per_volunteer` | float | `total_beneficiaries / total_volunteers` |
| `avg_hours_per_volunteer` | float | `total_hours / total_volunteers` |
| `region`, `development_index`, `state_tier` | — | Joined from `states_clean` |

---

## Modeling Output Tables (`data/processed/`)

Produced by `src/modeling.py`. **All labeled outputs below are from a
lightweight exploratory proof-of-concept — see the framing notice in
`src/modeling.py` and `docs/methodology.md`.**

### `state_clusters.csv` — 28 rows (superset of `state_summary_features.csv`)

| Column | Type | Description |
|---|---|---|
| `avg_reach_per_volunteer_log` | float | `log1p(avg_reach_per_volunteer)`, used only as a clustering input to reduce right-skew |
| `pca_1` / `pca_2` | float | 2D PCA projection coordinates, for visualization only (clustering itself runs on the full 6-feature standardized space) |
| `cluster` | int | Raw K-Means cluster index (0, 1, 2 — arbitrary, not ordered by performance) |
| `performance_tier_label` | string | Plain-language label ("High-Performing" / "Emerging / Moderate" / "Needs Support") derived from each cluster's centroid characteristics |

### `logit_coefficients.csv` — 9 rows, one per model predictor

| Column | Type | Description |
|---|---|---|
| `feature` | string | Predictor name (numeric features standardized; program categories one-hot encoded) |
| `coefficient` | float | Logistic regression coefficient (in standardized-feature units) |
| `odds_ratio` | float | `exp(coefficient)` — >1 means associated with higher at-risk odds, <1 means lower |

### `states_to_watch.csv` — 28 rows, one per state

Combines `state_clusters.csv`'s tier label with the volunteer-level
exploratory risk model's predictions, aggregated up to the state level.

| Column | Type | Description |
|---|---|---|
| `avg_predicted_risk` | float | Mean predicted at-risk probability (0–1) across this state's volunteers, from the exploratory logistic regression |
| `n_volunteers` | int | Number of volunteers this average is computed over |

---

## Notes on grain and joins

- `volunteers_clean` / `volunteer_features` are at **volunteer grain**.
- `program_activity_clean` is at **activity-log grain** (many rows per
  volunteer).
- `state_monthly_features` is at **state × month grain**.
- `state_summary_features` / `state_clusters` / `states_to_watch` are at
  **state grain** (28 rows each, always).
- Joining `program_activity_clean` back to `volunteers_clean` on
  `volunteer_id` is always safe post-cleaning: referential integrity is
  enforced in `src/cleaning.py` (orphaned activity rows referencing a
  removed duplicate volunteer are dropped) and covered by
  `tests/test_pipeline.py::TestCleaning::test_referential_integrity_volunteer_ids`.
