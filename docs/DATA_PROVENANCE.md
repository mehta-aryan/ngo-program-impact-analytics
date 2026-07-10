# Data Provenance & Disclosure Statement

## Summary

**Every dataset in this repository is synthetically generated.** No real
NGO records, volunteer personally identifiable information (PII), or
beneficiary data are used, referenced, approximated, or derived from any
real organization anywhere in this project — including "InAmigos
Foundation," which is a fictional placeholder name for a synthetic demo
instance, not a real organization this project has data from.

This document exists so that anyone reviewing this repository — a hiring
manager, an engineering reviewer, or a future contributor — has a single,
authoritative place to confirm exactly what the data is, how it was made,
and what its limitations are.

## What was generated, and why it mirrors real-world structure

The project brief called for realistic *complexity*, not just realistic
*shape*. A dataset that's merely the right number of rows and columns
would make Phase 2 (cleaning) trivial and unconvincing. Instead,
`src/data_generation.py` deliberately engineers:

| Real-world data problem | How it's simulated |
|---|---|
| Missing values | Configurable per-column missing rates (e.g., ~12% missing email, ~9% missing phone, ~4% missing activity hours, ~9% missing beneficiary counts) |
| Inconsistent formatting | State names stored with random whitespace, casing, and informal abbreviations (e.g., "AP", "  Andhra Pradesh", "ANDHRA PRADESH"); dates stored in 5 different string formats |
| Duplicate records | ~3% near-duplicate volunteer registrations (re-entry with minor name/contact drift); ~2% exact-duplicate activity logs (double data-entry submissions) |
| Outliers | Rare implausible ages (5, 14, 99, 108) and implausible activity-hour entries (500–9999 hours in a single log) |
| Seasonality | Monthly activity-volume multipliers reflecting a mid-year (summer heat / monsoon onset) slowdown and an Oct–Nov festive-season surge |
| Regional heterogeneity | A synthetic per-state "development index" that drives differences in recruitment ease, reporting consistency, and beneficiary reach — used to make cross-state comparisons in Phases 3–4 meaningful rather than arbitrary |
| Volunteer attrition | Tenure-dependent dropout probability, elevated for a burnout-prone program category, so retention analysis has a genuine pattern to find |

All of this is controlled by a single seeded random number generator
(`config.yaml: project.random_seed`), so the entire dataset — and every
downstream statistic, chart, and model in this repository — is **fully
reproducible**. Running `python src/data_pipeline.py` from a clean checkout
will always produce byte-for-byte the same tables and the same reported
p-values, coefficients, and cluster assignments documented throughout this
project.

## What real-world facts were used as reference parameters

To make the synthetic data structurally realistic, a small number of
genuinely public, non-sensitive facts were used as generation *parameters*
(not as data about any real person or organization):

- **The names and count of India's states/union territories** used in
  `config.yaml` (28 states) and their approximate geographic
  region groupings and centroid coordinates (`dashboard/state_geo.py`) —
  ordinary public geographic knowledge.
- **The general shape of NGO program categories** (education, health,
  livelihood, environment, disaster relief, women's empowerment) — generic,
  non-proprietary categories common across the nonprofit sector, not
  copied from any specific organization's actual program names or
  descriptions.
- **A synthetic per-state "development index"** — this is an **invented**
  0–1 scalar for this project only. It does not correspond to any real
  published human development index, HDI ranking, or government statistic,
  and should not be treated as one. It exists purely to drive believable,
  internally-consistent heterogeneity in the synthetic dataset.

No volunteer names, emails, phone numbers, activity logs, or beneficiary
counts are real. Volunteer names are drawn from a small, hand-curated list
of common generic first/last names (`src/data_generation.py:
SyntheticIdentityGenerator`) with no connection to any real individual;
emails and phone numbers are programmatically constructed placeholders
(e.g., `@example.com`-style domains, clearly-synthetic phone patterns) and
are not real, reachable contact details.

## What "InAmigos Foundation" refers to in this project

The internship context and project brief refer to a "6-week Data Analytics
role at InAmigos Foundation." Throughout this codebase, that name is used
strictly as a **fictional label for a synthetic demo instance** — a
stand-in identity for the purposes of framing a portfolio project, not a
real organization whose data appears anywhere in this repository. If a
real organization by a similar name exists, this project makes no claim
about, and has no relationship to, its actual data, programs, or
operations.

## How synthetic-vs-real is distinguished throughout the repo

- Every raw and processed data file lives under `data/raw/` or
  `data/processed/` and is produced exclusively by the scripts in `src/`
  — there is no path by which external, real-world data enters this
  pipeline.
- `src/data_generation.py` carries this same disclosure in its module
  docstring.
- The Streamlit dashboard (`dashboard/app.py`) renders this disclosure in
  an always-visible expander at the top of the page.
- The main `README.md` leads with a "Data Disclosure" section before any
  other content.
- This file (`docs/DATA_PROVENANCE.md`) is the canonical, complete version
  of the statement; all other mentions are intentionally-brief pointers
  back to this document.

## Limitations to keep in mind when reading this project's results

- **Small sample size.** 28 states and ~240 volunteers is enough to
  demonstrate real statistical methodology, but not enough for any result
  in this repository to generalize beyond this synthetic dataset. Phase 3
  and Phase 4 both report results (including non-significant ones)
  honestly, and Phase 4's models are explicitly labeled as lightweight
  exploratory proofs-of-concept for exactly this reason.
- **Synthetic relationships, not discovered ones.** Some patterns in this
  data (e.g., the Nov festive-season activity peak, the Tier1-vs-Tier3
  engagement-consistency gap) were *engineered into* the generator by
  design, then *rediscovered* by the analysis — this demonstrates that the
  analytical methodology correctly detects real signal, but it is not
  evidence about any actual NGO's real-world seasonality or regional
  performance.
- **No causal claims.** Every correlation, cluster, and regression
  coefficient in this project is descriptive/associational. Nothing here
  should be read as establishing that any factor *causes* volunteer
  attrition or program underperformance, in this synthetic dataset or in
  any real-world analog.
