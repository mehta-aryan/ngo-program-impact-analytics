# Methodology

This document explains **how** the NGO Program Impact & Volunteer
Analytics Platform was built and **why** each methodological choice was
made — the reasoning a reviewer would want, not just a restatement of the
code. For what the data actually contains, see
[`data_dictionary.md`](data_dictionary.md); for the synthetic-data
disclosure, see [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).

## 1. Overall Architecture

The project is a strictly sequential, six-stage pipeline, each stage
reading only the outputs of the stage before it:

```
config.yaml
    │
    ▼
data_generation.py  →  data/raw/*.csv           (synthetic, deliberately messy)
    │
    ▼
cleaning.py          →  data/processed/*_clean.csv
    │
    ▼
feature_engineering.py →  data/processed/*_features.csv
    │
    ├──▶ stats_analysis.py →  reports/STATS_REPORT.txt + figures    (Phase 3)
    │
    └──▶ modeling.py        →  reports/MODELING_REPORT.txt + figures + (Phase 4)
                                 state_clusters.csv, logit_coefficients.csv,
                                 states_to_watch.csv
                                        │
                                        ▼
                              dashboard/app.py   (Phase 5 — consumption only)
```

`src/data_pipeline.py` orchestrates all five processing stages behind a
single command (`python src/data_pipeline.py`), with `--only <stage>` and
`--skip-generation` flags for iterating on a single stage without
re-running the whole chain. `config.yaml` is the single source of truth
for every tunable parameter (program list, state list, random seed,
messiness rates, statistical alpha) so nothing is duplicated or
hardcoded across scripts.

**Why this shape:** it mirrors how a real analytics engagement actually
runs — data doesn't arrive clean, and a portfolio project that skips
straight to modeling on pre-cleaned data doesn't demonstrate the harder,
more valuable skill of building a defensible cleaning and feature
pipeline first.

## 2. Synthetic Data Generation

See `src/data_generation.py`'s module docstring and
`docs/DATA_PROVENANCE.md` for full detail. In brief: every "messy"
characteristic (missing values, duplicates, inconsistent formatting,
outliers, seasonality, regional heterogeneity) is injected at a
config-controlled rate with a fixed random seed, and every injection is
logged to `data/raw/GENERATION_LOG.txt` so the Phase 2 cleaning work has
a genuine, auditable problem to solve rather than an artificial one.

**Design choice — no third-party PII library.** Early drafts considered
using a name-generation library (e.g. Faker) for synthetic volunteer
identities. The final implementation instead uses a small, hand-curated,
dependency-free `SyntheticIdentityGenerator` class. This was a deliberate
simplification once it became clear an external package wasn't reliably
available in every execution environment — and it has the side benefit of
keeping the generation script's runtime dependencies to just
pandas/numpy/PyYAML/dateutil.

## 3. Cleaning Strategy

Implemented in `src/cleaning.py`. Every decision below was chosen to be
**defensible under scrutiny**, not just convenient:

- **State name standardization**: raw strings are stripped, case-folded,
  and reconciled against the canonical 28-state list (with a small known
  abbreviation map, e.g. "UP" → "Uttar Pradesh"). Rows that still can't be
  resolved are dropped and counted, not silently guessed.
- **Date parsing**: every one of the 5 known raw formats is attempted in
  turn; unparseable rows become `NaT` and are logged, never dropped
  silently.
- **Deduplication**: exact-content duplicate activity logs are dropped
  (keeping the first occurrence). Near-duplicate volunteer registrations
  are detected by normalized-name + state match, keeping the
  earliest/most-complete record per group — a targeted heuristic, not a
  blunt "drop all duplicates" rule, since a false-positive merge here
  would silently lose a real volunteer.
- **Missing-value imputation** — each column gets a strategy chosen for
  *why it's plausible*, not just *what's easy*:
  - `age`: group median by (state, program), falling back to the global
    median — because age distributions genuinely differ by program in
    this dataset.
  - `hours_contributed`: median by `activity_type`, since a Training
    Session and a Community Meeting are not interchangeable in duration.
  - `beneficiaries_reached`: an effort-based ratio estimate
    (state-and-program median beneficiaries-per-hour, computed only from
    *observed* rows to avoid circularity) applied to that row's own
    hours — preserving the real relationship between effort and reach
    instead of inserting a flat constant.
  - `email` / `phone`: **never fabricated.** Missing values become the
    explicit string `"Not Provided"`, so no downstream consumer can
    mistake absence-of-data for a real contact detail.
- **Outlier handling**: implausible values (16-hour/day ceiling on
  activity hours, [15, 90] age bounds) are winsorized, but
  **non-destructively** — the original value is preserved in a parallel
  `_raw` column alongside a boolean `_capped_flag`, so nothing is
  silently destroyed and any analyst can recover exactly what was
  adjusted and why.
- **Referential integrity**: activity rows referencing a volunteer_id that
  didn't survive volunteer-table deduplication are dropped as orphaned
  foreign keys, and counted in the cleaning log.

Every one of these transformations is counted and written to
`data/processed/CLEANING_REPORT.txt` on each run.

## 4. Feature Engineering

Implemented in `src/feature_engineering.py`. Three feature tables are
built, each at a different grain (volunteer, state-month, state — see
`data_dictionary.md` for full schemas). The single most important derived
feature is **`engagement_consistency`** — the share of a volunteer's
eligible months (since joining) in which they logged at least one
activity. This was chosen over simpler alternatives (total hours, total
activity count) because it's bounded [0, 1], resistant to the small
number of extreme outlier-hours rows, and — as Phase 3's analysis
confirms — a much stronger behavioral correlate of retention than raw
activity volume.

## 5. Statistical Analysis (Phase 3)

Implemented in `src/stats_analysis.py`, narrated in
`notebooks/01_EDA.ipynb`. Two hypothesis tests were chosen specifically
because they map directly onto the project's two stated goals
(identifying retention drivers, and characterizing regional performance):

### Chi-square test of independence: retention × program category

Tests whether volunteer retention status is statistically independent of
which program category a volunteer serves in. **Result: not significant**
(p = 0.368). This is reported honestly as a genuine null result — the
numeric spread in raw retention rates across programs (Disaster Relief
lowest, Environment highest) is visible in the data but not large enough,
given the available sample size, to rule out chance. The chi-square
assumption (minimum expected cell frequency ≥ 5) was checked and holds.

### Two-sample t-test: engagement consistency, Tier 1 vs. Tier 3 states

**Design note — this metric was deliberately switched during
development.** The first draft of this test compared `total_hours`
contributed between Tier 1 and Tier 3 states. On inspection, `total_hours`
proved heavily right-skewed (mean far above median, driven by a small
number of outlier-capped activity logs flowing through to the per-volunteer
aggregate), which produced a statistically meaningless result (p ≈ 0.81)
that would have been misleading to report. Switching the comparison to
`engagement_consistency` — bounded [0, 1], not dominated by a handful of
extreme rows, and directly tied to the behavioral question this project
cares about — produced a real, defensible, and far more useful result:
**p = 0.0017, Cohen's d ≈ 0.51 (medium effect)**. Levene's test confirmed
the equal-variance assumption held (p = 0.169), so a standard Student's
t-test (not Welch's) was used. This is documented here because it's a
genuine example of choosing the statistically sound comparison over the
first one tried, rather than reporting whichever number came out first.

## 6. Clustering & Exploratory Modeling (Phase 4)

Implemented in `src/modeling.py`. **Every model in this phase is
explicitly a lightweight, exploratory proof-of-concept** — see the
prominent framing notice at the top of `src/modeling.py` and repeated
throughout its output and the dashboard UI. Nothing here is a validated
predictive system.

### PCA + K-Means state clustering

Six state-level features (retention rate, engagement consistency,
log-transformed reach-per-volunteer, hours-per-volunteer, volunteer count,
development index) are standardized and clustered.

**Design note — the choice of *k* was corrected during development.** A
naive first pass chose *k* by taking the silhouette-score argmax across
k=2–7, which selected **k=7** — a value that produced a singleton cluster
and several near-singleton clusters at n=28 states, which is statistically
unstable and useless for a resource-allocation narrative (a "tier" of one
state isn't an actionable segment). The final implementation instead
requires a candidate *k* to (1) achieve a silhouette score within 0.02 of
the best observed, **and** (2) keep every resulting cluster at ≥3 states.
This selects **k=3**, which also happens to align with the intuitive
High-Performing / Emerging / Needs-Support framing used elsewhere in the
project. `tests/test_stats.py::TestModeling::test_k_selection_picks_a_viable_k`
exists specifically as a regression guard against this failure mode
recurring.

PCA is used only for 2D visualization and loading interpretation — the
actual K-Means fit runs on the full standardized 6-feature space, so no
information is discarded for the sake of a 2D plot.

Clusters are labeled from their **actual centroid characteristics**
(a composite z-score of retention rate and engagement consistency), not
from an arbitrary cluster index.

### Exploratory logistic regression: at-risk volunteers

**Design note — modeled at the volunteer level (n=240), not the state
level (n=28).** Fitting logistic regression on 28 state-level rows would
be statistically unreliable given the number of parameters. Modeling at
the volunteer level gives a far more defensible sample size; state-level
"at-risk" signal is then obtained by aggregating each volunteer's
predicted probability up to their state — a transparent, legitimate way
to connect volunteer-level modeling back to the state-level narrative,
rather than fitting an underpowered model directly on states.

Predictors: `engagement_consistency`, `tenure_months`,
`avg_monthly_hours`, `development_index`, and one-hot-encoded
`program_category`. `class_weight="balanced"` addresses the ~33/67 class
split. Reported metrics (accuracy, precision, recall, F1, ROC-AUC,
confusion matrix) are always paired with an explicit small-sample caveat.
The more useful output of an exploratory model like this is the
**odds-ratio table** — which factors move the needle on risk, in which
direction — rather than a precise point estimate for any one volunteer.

### Where the two models disagree

The combined `states_to_watch.csv` output surfaces a genuine finding: a
couple of states (e.g. Telangana) cluster as "High-Performing" on
aggregate output metrics (reach, hours, development index) while
independently showing low retention and above-median individual-level
predicted risk from the logistic regression. This is reported explicitly
as a useful disagreement between the two lenses — these states have
historically productive programs that may be quietly losing volunteers,
a pattern a single-model view would miss — rather than treated as noise
to be smoothed over.

## 7. Dashboard (Phase 5)

`dashboard/app.py` is a pure **consumption** layer: it never regenerates,
re-cleans, or re-fits anything itself. Its one piece of live computation
is the Hypothesis Tests tab, which recomputes the Phase 3 chi-square and
t-test using the same scipy methodology directly on whatever subset of
volunteers the sidebar filters currently select — with graceful fallback
warnings (not crashes) when a filter selection leaves too little
variation to run a given test. The State Explorer tab uses an
**approximate bubble map** (state centroid coordinates from
`dashboard/state_geo.py`, honestly labeled as approximate rather than a
true choropleth) rather than overclaiming survey-grade geographic
precision.

## 8. Testing (Phase 6)

`tests/test_pipeline.py` exercises the full
generation → cleaning → feature-engineering chain via subprocess calls to
the real pipeline scripts (session-scoped fixture, since the pipeline is
deterministic under the fixed seed, so it only needs to run once per test
session). Assertions cover: expected table sizes, presence of deliberate
raw messiness (as a sanity check that the cleaning tests below are
actually testing something), zero remaining duplicates/nulls/unresolved
states post-cleaning, referential integrity, and cross-checks between
independently-derived columns (e.g., `is_retained` recomputed manually
from `status` and compared against the pipeline's own value).

`tests/test_stats.py` imports `stats_analysis.py` and `modeling.py`
directly as modules and asserts against their return values — including
regression tests against the *specific* documented p-values and effect
sizes in `reports/STATS_REPORT.txt`, so that any future change to the
generation, cleaning, or feature-engineering logic that silently shifts
these results will be caught.

## 9. Limitations (see also `DATA_PROVENANCE.md`)

- Every result in this project is computed on a small, synthetic dataset
  (28 states, 240 volunteers) and should not be generalized beyond it.
- Correlational findings (Phase 3) and clustering/regression output
  (Phase 4) are descriptive and exploratory, never causal, and never
  framed as production-ready decision systems.
- Some patterns (seasonality, the Tier1/Tier3 engagement gap) were
  engineered into the generator by design and then correctly rediscovered
  by the analysis — this validates the methodology, not any real-world
  claim about NGO operations in general.
