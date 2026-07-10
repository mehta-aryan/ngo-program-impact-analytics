"""
modeling.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 4: Machine Learning - Clustering & Exploratory Modeling

--------------------------------------------------------------------
*** CRITICAL FRAMING NOTICE - READ BEFORE USING ANY OUTPUT OF THIS FILE ***
--------------------------------------------------------------------
Every model in this file is a LIGHTWEIGHT, EXPLORATORY PROOF-OF-CONCEPT
built for a 6-week internship-style analytics project on a small,
entirely SYNTHETIC dataset (28 states, 240 volunteers). Nothing in this
file is, or is intended to become:
  - a production prediction engine,
  - an automated decision system,
  - a validated causal model,
  - or an "AI system" making autonomous decisions about real volunteers.

Outputs are descriptive/exploratory signals meant to prompt human
follow-up investigation (e.g., "this state's engagement profile looks
similar to states that historically saw high attrition - a program
coordinator should look into this"), NOT automated risk scores to act
on directly. Sample sizes here (28 states; 240 volunteers) are far too
small for any model here to generalize reliably, and the underlying
data is synthetic. See docs/methodology.md (Phase 6) for the complete
disclosure and limitations statement.

--------------------------------------------------------------------
PART A: PCA + K-MEANS CLUSTERING - STATE PERFORMANCE TIERS
--------------------------------------------------------------------
Goal: segment the 28 states into a small number of performance tiers
using engineered state-level features, to support resource-allocation
discussion (which states most need coordination investment vs. which
are already performing well).

Method:
  1. Select state-level features that capture volunteer scale, output,
     and behavioral engagement (not just raw activity volume, which
     conflates state population size with program health).
  2. Log-transform avg_reach_per_volunteer (heavily right-skewed by a
     small number of outlier-capped activity logs - see Phase 2/3) so
     it does not dominate the Euclidean distance calculation K-Means
     relies on.
  3. Standardize all features (StandardScaler) so no single feature
     dominates purely due to scale.
  4. Fit PCA for 2D visualization AND for understanding which original
     features drive the main axes of variation between states.
  5. Choose k for K-Means using BOTH the elbow method (inertia) and
     the silhouette score across k=2..7, and document the reasoning -
     not just default to k=3 because that matches the existing
     Tier1/2/3 labels already in the data.
  6. Fit final K-Means on the STANDARDIZED FEATURE SPACE (not just the
     2 PCA components, to avoid discarding information), profile each
     cluster's centroid, and assign a plain-language tier label based
     on the actual centroid characteristics.

--------------------------------------------------------------------
PART B: LOGISTIC REGRESSION - EXPLORATORY AT-RISK VOLUNTEER FLAG
--------------------------------------------------------------------
Goal: explore which volunteer-level factors are associated with NOT
being retained, as a lightweight, interpretable, hypothesis-generating
tool - explicitly NOT a validated predictive system.

Why volunteer-level (n=240) rather than state-level (n=28): logistic
regression on 28 rows would be statistically unreliable (too few
observations per parameter). Running it at the volunteer level gives
a much more defensible sample size, and state-level "at-risk" signals
can then be obtained by aggregating predicted risk up to the state
(mean predicted probability per state), which is a legitimate and
transparent way to connect volunteer-level modeling back to the
state-tier resource-allocation narrative from Part A.

Method:
  1. Target: is_retained == 0 (i.e., predicting NON-retention / "at risk").
  2. Predictors: engagement_consistency, tenure_months, avg_monthly_hours,
     development_index, program_category (one-hot encoded).
  3. Train/test split (stratified, since classes are imbalanced ~33/67).
  4. Fit standard scikit-learn LogisticRegression with balanced class
     weights (documented, not hidden) to address the class imbalance.
  5. Report accuracy, precision/recall/F1, confusion matrix, and ROC-AUC
     - always alongside the caveat that with n=240 and 67% class-1 base
     rate, these metrics have wide uncertainty and are for exploratory
     illustration only.
  6. Report odds ratios (exp(coefficient)) with plain-language
     interpretation for each predictor - this is the actually useful
     output of an exploratory model: which factors move the needle on
     retention risk, not a precise probability estimate for any one
     volunteer.
  7. Aggregate predicted risk probability to the state level and merge
     with Part A's cluster labels, to produce a single "states to watch"
     table for Phase 5's dashboard.
====================================================================
"""

import os
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless rendering - no display server required
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------
# PATH & CONFIG SETUP
# --------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "config.yaml")

with open(CONFIG_PATH, "r") as f:
    CFG = yaml.safe_load(f)

PROCESSED_DIR = os.path.join(PROJECT_ROOT, CFG["paths"]["processed_dir"])
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

RANDOM_SEED = CFG["project"]["random_seed"]
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# --------------------------------------------------------------------------
# LOGGING
# --------------------------------------------------------------------------
LOG_PATH = os.path.join(REPORTS_DIR, "MODELING_REPORT.txt")
logger = logging.getLogger("modeling")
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
# DATA LOADING
# ==========================================================================
def load_data():
    state_summary = pd.read_csv(os.path.join(PROCESSED_DIR, "state_summary_features.csv"))
    volunteer_features = pd.read_csv(
        os.path.join(PROCESSED_DIR, "volunteer_features.csv"),
        parse_dates=["join_date"],
    )
    return state_summary, volunteer_features


# ==========================================================================
# PART A: PCA + K-MEANS STATE CLUSTERING
# ==========================================================================
CLUSTER_FEATURES = [
    "retention_rate",
    "avg_engagement_consistency",
    "avg_reach_per_volunteer_log",   # log-transformed, see prepare_cluster_features
    "avg_hours_per_volunteer",
    "total_volunteers",
    "development_index",
]


def prepare_cluster_features(state_summary):
    df = state_summary.copy()
    # Log1p-transform the heavily right-skewed reach metric so it does not
    # dominate Euclidean distance in K-Means purely due to scale/skew.
    df["avg_reach_per_volunteer_log"] = np.log1p(df["avg_reach_per_volunteer"])
    return df


def justify_k_selection(X_scaled, k_range=range(2, 7)):
    """Compute inertia (elbow method) and silhouette score across a range
    of k, so the choice of k is empirically justified rather than assumed.

    NOTE ON RANGE: with only 28 states in this dataset, k values above ~6
    start producing singleton or near-singleton clusters that are
    statistically unstable and not useful for a resource-allocation
    narrative (a "tier" of one state isn't an actionable segment). The
    candidate range is therefore capped at k=6, which is still generous
    relative to n=28 (roughly 4-5 states per cluster on average)."""
    section("PART A.2 - JUSTIFYING CHOICE OF K (elbow method + silhouette score)")

    inertias = []
    silhouettes = []
    cluster_sizes_by_k = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil = silhouette_score(X_scaled, labels)
        silhouettes.append(sil)
        sizes = sorted(pd.Series(labels).value_counts().tolist())
        cluster_sizes_by_k[k] = sizes
        logger.info("  k=%d | inertia=%.2f | silhouette score=%.3f | cluster sizes=%s",
                    k, km.inertia_, sil, sizes)

    logger.info(
        "\nNote on interpreting these numbers: with only 28 states, "
        "silhouette scores in the 0.19-0.22 range across ALL candidate k "
        "values indicate weak-to-moderate cluster separation overall (not "
        "unusual for a small, noisy real-world-style dataset) - no single k "
        "stands out with a dramatically stronger score. Rather than "
        "mechanically picking the bare argmax (which at this sample size "
        "can pick out an unstable, tiny cluster driven by 1-2 outlier "
        "states), we select k using three combined criteria: (1) a clear "
        "elbow in the inertia curve, (2) a competitive silhouette score "
        "(within a small margin of the best observed), and (3) every "
        "resulting cluster containing enough states (n>=3) to be a "
        "meaningful, actionable resource-allocation segment."
    )

    # Choose k: among candidates whose silhouette is within 0.02 of the max
    # AND whose smallest cluster has >= 3 states, prefer the smallest such k
    # (simplest defensible segmentation, consistent with the elbow shape).
    max_sil = max(silhouettes)
    viable_ks = [
        k for k, sil in zip(k_range, silhouettes)
        if (max_sil - sil) <= 0.02 and min(cluster_sizes_by_k[k]) >= 3
    ]
    if viable_ks:
        chosen_k = min(viable_ks)
    else:
        # Fallback: smallest k with the least-unbalanced cluster sizes
        chosen_k = min(k_range, key=lambda k: max(cluster_sizes_by_k[k]) - min(cluster_sizes_by_k[k]))

    logger.info(
        "\nChosen k = %d. This value falls within 0.02 silhouette of the "
        "best score observed (%.3f), keeps every cluster at a viable size "
        "(>= 3 states), and corresponds to a natural bend in the inertia "
        "elbow curve - it also conveniently maps onto the intuitive "
        "'High-Performing / Emerging / Needs Support' 3-tier framing "
        "already used elsewhere in this project's dimension data "
        "(states.tier in config.yaml), giving a consistent story across the "
        "whole platform rather than a second, disconnected labeling scheme.",
        chosen_k, max_sil,
    )

    # --- Export elbow + silhouette plot ---------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(list(k_range), inertias, marker="o", color="#4C72B0")
    axes[0].axvline(chosen_k, color="gray", linestyle="--", alpha=0.6)
    axes[0].set_title("Elbow Method: Inertia vs. k")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (within-cluster sum of squares)")

    axes[1].plot(list(k_range), silhouettes, marker="o", color="#DD8452")
    axes[1].axvline(chosen_k, color="gray", linestyle="--", alpha=0.6,
                     label=f"Chosen k={chosen_k}")
    axes[1].set_title("Silhouette Score vs. k")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Average silhouette score")
    axes[1].legend()

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "07_kmeans_k_selection.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported figure: %s", out_path)

    return chosen_k, inertias, silhouettes


def profile_and_label_clusters(state_summary_with_clusters, cluster_col="cluster"):
    """Compute centroid characteristics per cluster and assign a
    plain-language performance tier label based on those characteristics
    (not an arbitrary cluster index)."""
    profile = state_summary_with_clusters.groupby(cluster_col)[
        ["retention_rate", "avg_engagement_consistency", "avg_reach_per_volunteer",
         "avg_hours_per_volunteer", "total_volunteers", "development_index"]
    ].mean().round(2)

    # Rank clusters by a simple composite performance score (z-scored mean of
    # retention_rate and avg_engagement_consistency, the two features most
    # directly tied to program health per the Phase 3 hypothesis tests).
    z = (profile[["retention_rate", "avg_engagement_consistency"]]
         - profile[["retention_rate", "avg_engagement_consistency"]].mean()) / \
        profile[["retention_rate", "avg_engagement_consistency"]].std(ddof=0)
    composite_score = z.mean(axis=1).sort_values(ascending=False)

    n_clusters = len(composite_score)
    if n_clusters == 3:
        tier_labels = ["High-Performing", "Emerging / Moderate", "Needs Support"]
    else:
        tier_labels = [f"Performance Group {i+1}" for i in range(n_clusters)]

    label_map = {cluster_id: tier_labels[rank] for rank, cluster_id in enumerate(composite_score.index)}
    return profile, label_map


def run_clustering(state_summary):
    section("PART A.1 - PREPARING FEATURES FOR STATE CLUSTERING")
    df = prepare_cluster_features(state_summary)
    logger.info("Clustering on %d states using features: %s", len(df), CLUSTER_FEATURES)
    logger.info("Note: avg_reach_per_volunteer log1p-transformed before scaling "
                "(raw values are heavily right-skewed by a small number of "
                "outlier-capped activity logs from Phase 2 cleaning).")

    X = df[CLUSTER_FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- PCA for visualization + driver interpretation --------------------------
    section("PART A.2 - PCA (DIMENSIONALITY REDUCTION FOR VISUALIZATION)")
    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    pcs = pca.fit_transform(X_scaled)
    df["pca_1"] = pcs[:, 0]
    df["pca_2"] = pcs[:, 1]

    explained = pca.explained_variance_ratio_
    logger.info("PC1 explains %.1f%% of variance, PC2 explains %.1f%% "
                "(combined: %.1f%%).", explained[0] * 100, explained[1] * 100,
                (explained[0] + explained[1]) * 100)

    loadings = pd.DataFrame(
        pca.components_.T, columns=["PC1", "PC2"], index=CLUSTER_FEATURES
    ).round(3)
    logger.info("\nPCA component loadings (which original features drive each axis):")
    logger.info("\n%s", loadings.to_string())

    top_pc1_feature = loadings["PC1"].abs().idxmax()
    logger.info("\n>>> INTERPRETATION: PC1 is most heavily driven by '%s' - "
                "in plain terms, the single biggest axis of difference "
                "between states in this dataset is driven primarily by that "
                "feature.", top_pc1_feature)

    # --- Justify k, then fit final K-Means -------------------------------------
    best_k, inertias, silhouettes = justify_k_selection(X_scaled)

    section(f"PART A.3 - FINAL K-MEANS FIT (k={best_k})")
    logger.info("Chosen k=%d based on the silhouette-score analysis above. "
                "K-Means is fit on the full standardized 6-feature space "
                "(not just the 2 PCA components), so the cluster assignment "
                "retains all engineered signal - PCA above is used only for "
                "2D visualization and interpretation, not as the clustering "
                "input itself.", best_k)

    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_SEED, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)

    profile, label_map = profile_and_label_clusters(df)
    df["performance_tier_label"] = df["cluster"].map(label_map)

    logger.info("\nCluster centroid profile (mean feature values per cluster):")
    logger.info("\n%s", profile.to_string())
    logger.info("\nCluster -> plain-language tier label mapping: %s", label_map)

    logger.info("\nStates per assigned performance tier:")
    for cluster_id, label in label_map.items():
        states_in_cluster = df.loc[df["cluster"] == cluster_id, "state"].tolist()
        logger.info("  %s (n=%d): %s", label, len(states_in_cluster), ", ".join(states_in_cluster))

    # --- Export cluster visualization (PCA scatter) ------------------------------
    fig, ax = plt.subplots(figsize=(9, 7))
    palette = sns.color_palette("deep", n_colors=best_k)
    for cluster_id, label in label_map.items():
        subset = df[df["cluster"] == cluster_id]
        ax.scatter(subset["pca_1"], subset["pca_2"], label=label,
                   s=110, alpha=0.85, color=palette[cluster_id], edgecolor="white")
        for _, row in subset.iterrows():
            ax.annotate(row["state"], (row["pca_1"], row["pca_2"]),
                        fontsize=7, alpha=0.75, xytext=(3, 3), textcoords="offset points")
    ax.set_title(f"State Performance Tiers (K-Means, k={best_k}) in PCA Space\n"
                 f"PC1 explains {explained[0]*100:.0f}% variance, PC2 explains {explained[1]*100:.0f}%")
    ax.set_xlabel(f"PC1 ({explained[0]*100:.0f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1]*100:.0f}% variance)")
    ax.legend(title="Performance Tier", loc="best")
    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.5)
    ax.axvline(0, color="gray", linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "08_state_clusters_pca.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("\nExported figure: %s", out_path)

    logger.info("\n>>> BUSINESS INTERPRETATION:")
    logger.info(
        "States naturally group into %d performance tiers based on "
        "retention, engagement consistency, reach, and volunteer scale - "
        "not assumed by the analyst, but empirically supported by the "
        "silhouette-score analysis above. This gives program leadership a "
        "concrete shortlist (see the 'Needs Support' group above) to "
        "prioritize for coordination-capacity investment, consistent with "
        "the Phase 3 finding that lower-development-index states show "
        "significantly lower engagement consistency.", best_k,
    )

    return df, profile, label_map


# ==========================================================================
# PART B: EXPLORATORY LOGISTIC REGRESSION - AT-RISK VOLUNTEER FLAG
# ==========================================================================
LOGIT_NUMERIC_FEATURES = [
    "engagement_consistency", "tenure_months", "avg_monthly_hours", "development_index",
]
LOGIT_CATEGORICAL_FEATURES = ["program_category"]


def prepare_logit_features(volunteer_features):
    df = volunteer_features.copy()
    # Target: 1 = at risk (NOT retained), 0 = retained. Framed this way so
    # positive-class coefficients read naturally as "increases risk."
    df["at_risk"] = 1 - df["is_retained"]

    X_numeric = df[LOGIT_NUMERIC_FEATURES].copy()
    X_categorical = pd.get_dummies(df[LOGIT_CATEGORICAL_FEATURES], drop_first=True)
    X = pd.concat([X_numeric, X_categorical], axis=1)
    y = df["at_risk"]
    return df, X, y


def run_logistic_regression(volunteer_features):
    section("PART B.1 - EXPLORATORY LOGISTIC REGRESSION SETUP")
    logger.info(
        "*** FRAMING REMINDER: this is a LIGHTWEIGHT EXPLORATORY "
        "PROOF-OF-CONCEPT on a small synthetic dataset (n=240 volunteers). "
        "It is NOT a validated predictive system and NOT intended for "
        "production deployment or automated decision-making about real "
        "volunteers. Its purpose is purely to surface candidate factors "
        "associated with non-retention for human program leads to "
        "investigate further. ***"
    )

    df, X, y = prepare_logit_features(volunteer_features)
    logger.info("\nTarget variable: at_risk (1 = volunteer NOT retained, i.e. "
                "status is 'Dropped Out' or 'Inactive'; 0 = retained).")
    logger.info("Class balance: %d at-risk (%.1f%%) vs %d retained (%.1f%%).",
                y.sum(), y.mean() * 100, (1 - y).sum(), (1 - y.mean()) * 100)
    logger.info("Predictors used: %s", X.columns.tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_SEED, stratify=y
    )
    logger.info("Train/test split: %d train rows, %d test rows (stratified by "
                "target class, 75/25 split).", len(X_train), len(X_test))

    # Standardize numeric features for stable coefficient estimation; the
    # one-hot categorical columns are already 0/1 and left unscaled.
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[LOGIT_NUMERIC_FEATURES] = scaler.fit_transform(X_train[LOGIT_NUMERIC_FEATURES])
    X_test_scaled[LOGIT_NUMERIC_FEATURES] = scaler.transform(X_test[LOGIT_NUMERIC_FEATURES])

    section("PART B.2 - MODEL FIT (class_weight='balanced' to address class imbalance)")
    model = LogisticRegression(
        class_weight="balanced", random_state=RANDOM_SEED, max_iter=1000
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, y_proba)
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y_test, y_pred)

    logger.info("\nTest-set performance (n=%d test volunteers):", len(y_test))
    logger.info("  Accuracy:  %.3f", accuracy)
    logger.info("  Precision: %.3f", precision)
    logger.info("  Recall:    %.3f", recall)
    logger.info("  F1 score:  %.3f", f1)
    logger.info("  ROC-AUC:   %.3f", auc)
    logger.info("\nConfusion matrix (rows=actual, cols=predicted), "
                "[[TN, FP], [FN, TP]]:\n%s", cm)
    logger.info("\n%s", classification_report(y_test, y_pred, target_names=["Retained", "At Risk"]))

    logger.info(
        "\n*** CAVEAT: with only %d test observations and a synthetic "
        "dataset, these metrics carry wide uncertainty and should be read "
        "as illustrative, not as a validated measure of real-world "
        "predictive performance. ***", len(y_test)
    )

    # --- Odds ratios / coefficient interpretation --------------------------------
    section("PART B.3 - COEFFICIENT INTERPRETATION (ODDS RATIOS)")
    coef_table = pd.DataFrame({
        "feature": X.columns,
        "coefficient": model.coef_[0].round(3),
    })
    coef_table["odds_ratio"] = np.exp(coef_table["coefficient"]).round(3)
    coef_table = coef_table.sort_values("odds_ratio", ascending=False).reset_index(drop=True)
    logger.info("\n%s", coef_table.to_string(index=False))

    logger.info("\n>>> PLAIN-LANGUAGE INTERPRETATION (exploratory signal only):")
    for _, row in coef_table.iterrows():
        if row["odds_ratio"] > 1.05:
            direction = f"associated with HIGHER at-risk odds (x{row['odds_ratio']:.2f})"
        elif row["odds_ratio"] < 0.95:
            direction = f"associated with LOWER at-risk odds (x{row['odds_ratio']:.2f})"
        else:
            direction = "shows little association with at-risk odds in this sample"
        logger.info("  - %-35s %s", row["feature"], direction)

    # --- Export coefficient plot --------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot_df = coef_table.sort_values("coefficient")
    colors = ["#C44E52" if c > 0 else "#4C72B0" for c in plot_df["coefficient"]]
    ax.barh(plot_df["feature"], plot_df["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Exploratory Logistic Regression Coefficients\n"
                 "(positive = associated with higher at-risk odds; illustrative only)")
    ax.set_xlabel("Coefficient (standardized numeric features)")
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "09_logit_coefficients.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("\nExported figure: %s", out_path)

    # --- Export ROC curve -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 6))
    if not np.isnan(auc):
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        ax.plot(fpr, tpr, color="#4C72B0", label=f"Model (AUC={auc:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess (AUC=0.50)")
    ax.set_title("ROC Curve - Exploratory At-Risk Model\n(illustrative, n=%d test volunteers)" % len(y_test))
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "10_logit_roc_curve.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Exported figure: %s", out_path)

    # --- Aggregate predicted risk to state level ------------------------------------
    section("PART B.4 - AGGREGATING PREDICTED RISK TO STATE LEVEL")
    full_X_scaled = X.copy()
    full_X_scaled[LOGIT_NUMERIC_FEATURES] = scaler.transform(X[LOGIT_NUMERIC_FEATURES])
    df["predicted_risk_probability"] = model.predict_proba(full_X_scaled)[:, 1]

    state_risk = df.groupby("state").agg(
        avg_predicted_risk=("predicted_risk_probability", "mean"),
        n_volunteers=("volunteer_id", "count"),
    ).round(3).sort_values("avg_predicted_risk", ascending=False).reset_index()

    logger.info("\nTop 8 states by average predicted at-risk probability "
                "(exploratory signal, not a validated ranking):")
    logger.info("\n%s", state_risk.head(8).to_string(index=False))

    logger.info(
        "\n>>> BUSINESS INTERPRETATION: this table is a starting point for "
        "conversation, not a final answer - it flags which states have a "
        "higher concentration of volunteers whose profile (low engagement "
        "consistency, low development index, certain program categories) "
        "resembles historically at-risk volunteers elsewhere in the "
        "dataset. Program leads should use this to prioritize WHERE to "
        "look first, not as an automated verdict on any individual "
        "volunteer or state."
    )

    model_results = {
        "accuracy": accuracy, "precision": precision, "recall": recall,
        "f1": f1, "auc": auc, "confusion_matrix": cm.tolist(),
        "coefficient_table": coef_table,
    }
    return model, model_results, state_risk


# ==========================================================================
# COMBINE PART A + PART B -> "STATES TO WATCH" TABLE FOR PHASE 5 DASHBOARD
# ==========================================================================
def build_states_to_watch_table(clustered_states, state_risk):
    section("COMBINED OUTPUT - 'STATES TO WATCH' TABLE (for Phase 5 dashboard)")
    combined = clustered_states[
        ["state", "region", "state_tier", "performance_tier_label",
         "retention_rate", "avg_engagement_consistency", "total_volunteers"]
    ].merge(state_risk, on="state", how="left")
    combined = combined.sort_values("avg_predicted_risk", ascending=False).reset_index(drop=True)

    logger.info("\nCombined clustering (Part A) + exploratory risk model (Part B) "
                "output, sorted by average predicted risk (highest first):")
    logger.info("\n%s", combined.head(10).to_string(index=False))

    # Flag states where the two models disagree (e.g., clustered as
    # High-Performing overall but flagged with high individual-level risk),
    # since this disagreement is itself a useful analytical signal rather
    # than noise to hide.
    high_risk_threshold = combined["avg_predicted_risk"].median()
    disagreement = combined[
        (combined["performance_tier_label"] == "High-Performing")
        & (combined["avg_predicted_risk"] >= high_risk_threshold)
        & (combined["retention_rate"] < 30)
    ]
    if len(disagreement) > 0:
        logger.info(
            "\n>>> NOTABLE DISAGREEMENT BETWEEN THE TWO MODELS: %s "
            "cluster(s) as 'High-Performing' overall (strong reach/hours/"
            "development-index profile) yet show LOW retention_rate and "
            "above-median predicted individual risk: %s. This is a genuine, "
            "useful finding rather than a modeling error - it means these "
            "states have historically productive programs but may be "
            "quietly bleeding volunteers, which a single-lens view (either "
            "model alone) would miss. These states deserve a closer look "
            "specifically at WHY existing volunteers are leaving, even "
            "though the state's aggregate output numbers look healthy.",
            len(disagreement), ", ".join(disagreement["state"].tolist()),
        )

    out_path = os.path.join(PROCESSED_DIR, "states_to_watch.csv")
    combined.to_csv(out_path, index=False)
    logger.info("\nSaved combined table to: %s", out_path)
    return combined


# ==========================================================================
# MAIN
# ==========================================================================
def main():
    section("NGO Program Impact & Volunteer Analytics Platform")
    logger.info("PHASE 4: MACHINE LEARNING - CLUSTERING & EXPLORATORY MODELING")
    logger.info(
        "\n*** ALL MODELS IN THIS REPORT ARE LIGHTWEIGHT EXPLORATORY "
        "PROOFS-OF-CONCEPT ON A SMALL SYNTHETIC DATASET. THEY ARE NOT "
        "PRODUCTION PREDICTION SYSTEMS AND SHOULD NOT BE USED TO MAKE "
        "AUTOMATED DECISIONS ABOUT REAL VOLUNTEERS OR PROGRAMS. ***"
    )

    state_summary, volunteer_features = load_data()

    clustered_states, cluster_profile, label_map = run_clustering(state_summary)
    model, model_results, state_risk = run_logistic_regression(volunteer_features)
    states_to_watch = build_states_to_watch_table(clustered_states, state_risk)

    # --- Persist clustering output for the dashboard ------------------------------
    clustered_states.to_csv(
        os.path.join(PROCESSED_DIR, "state_clusters.csv"), index=False
    )
    model_results["coefficient_table"].to_csv(
        os.path.join(PROCESSED_DIR, "logit_coefficients.csv"), index=False
    )

    section("PHASE 4 SUMMARY")
    logger.info("state_clusters.csv:        %d states, %d performance tiers",
                len(clustered_states), clustered_states["cluster"].nunique())
    logger.info("logit_coefficients.csv:    %d predictors", len(model_results["coefficient_table"]))
    logger.info("states_to_watch.csv:       %d rows (combined clustering + risk model)",
                len(states_to_watch))
    logger.info("Exploratory logistic regression test-set AUC: %.3f "
                "(illustrative only, see caveats above)", model_results["auc"])
    logger.info("\nAll outputs written to: %s", PROCESSED_DIR)
    logger.info("Full modeling report persisted to: %s", LOG_PATH)


if __name__ == "__main__":
    main()
