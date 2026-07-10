"""
tests/test_stats.py
====================================================================
NGO Program Impact & Volunteer Analytics Platform
Phase 6: Automated Testing - Statistics & Modeling

Tests src/stats_analysis.py (Phase 3) and src/modeling.py (Phase 4)
directly at the function level, importing them as modules rather than
re-running the CLI scripts, since these functions accept DataFrames
and return structured results that are straightforward to assert
against.

Run with:
    pytest tests/test_stats.py -v

NOTE: because config.yaml pins a fixed random seed, the underlying
dataset (and therefore every statistic computed from it) is fully
deterministic. Several tests below assert against the SPECIFIC known
values documented in reports/STATS_REPORT.txt and
reports/MODELING_REPORT.txt (e.g., chi-square p ~= 0.368, t-test
p ~= 0.0017) - this doubles as a regression test: if a future change
to the generation, cleaning, or feature-engineering logic silently
shifts these results, the test suite will catch it.
====================================================================
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(TESTS_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
sys.path.insert(0, SRC_DIR)


def _processed_data_available():
    required = [
        "volunteer_features.csv", "state_summary_features.csv",
        "state_monthly_features.csv", "program_activity_clean.csv",
    ]
    return all(os.path.exists(os.path.join(PROCESSED_DIR, f)) for f in required)


pytestmark = pytest.mark.skipif(
    not _processed_data_available(),
    reason="data/processed/*.csv not found - run `python src/data_pipeline.py` first",
)


@pytest.fixture(scope="module")
def loaded_data():
    import stats_analysis as sa
    return sa.load_data()  # (volunteer_features, state_summary, state_monthly, activity)


@pytest.fixture(scope="module")
def volunteer_features(loaded_data):
    return loaded_data[0]


@pytest.fixture(scope="module")
def state_summary(loaded_data):
    return loaded_data[1]


# ==========================================================================
# CHI-SQUARE TEST
# ==========================================================================
class TestChiSquareTest:
    def test_returns_expected_keys(self, volunteer_features):
        import stats_analysis as sa
        result = sa.chi_square_test(volunteer_features)
        expected_keys = {"chi2", "p_value", "dof", "cramers_v", "contingency_table"}
        assert expected_keys.issubset(result.keys())

    def test_p_value_in_valid_range(self, volunteer_features):
        import stats_analysis as sa
        result = sa.chi_square_test(volunteer_features)
        assert 0.0 <= result["p_value"] <= 1.0

    def test_chi2_statistic_nonnegative(self, volunteer_features):
        import stats_analysis as sa
        result = sa.chi_square_test(volunteer_features)
        assert result["chi2"] >= 0

    def test_degrees_of_freedom_matches_categories(self, volunteer_features):
        import stats_analysis as sa
        result = sa.chi_square_test(volunteer_features)
        n_categories = volunteer_features["program_category"].nunique()
        # dof = (rows - 1) * (cols - 1); cols = 2 (Retained / Not Retained)
        assert result["dof"] == (n_categories - 1) * (2 - 1)

    def test_known_result_reproduces(self, volunteer_features):
        """Regression check against the documented Phase 3 finding: with
        the fixed random seed, this test is expected to be NOT
        significant (p > 0.05), consistent with reports/STATS_REPORT.txt."""
        import stats_analysis as sa
        result = sa.chi_square_test(volunteer_features)
        assert result["p_value"] == pytest.approx(0.3678, abs=0.01), (
            "Chi-square p-value drifted from the documented Phase 3 result - "
            "if this is expected (e.g. config.yaml parameters changed "
            "intentionally), update this test's expected value alongside "
            "reports/STATS_REPORT.txt."
        )


# ==========================================================================
# TWO-SAMPLE T-TEST
# ==========================================================================
class TestTwoSampleTTest:
    def test_returns_expected_keys(self, volunteer_features):
        import stats_analysis as sa
        result = sa.two_sample_ttest(volunteer_features)
        expected_keys = {"t_stat", "p_value", "cohens_d", "tier1_mean", "tier3_mean", "equal_var_assumed"}
        assert expected_keys.issubset(result.keys())

    def test_p_value_in_valid_range(self, volunteer_features):
        import stats_analysis as sa
        result = sa.two_sample_ttest(volunteer_features)
        assert 0.0 <= result["p_value"] <= 1.0

    def test_means_are_within_bounded_range(self, volunteer_features):
        """engagement_consistency is bounded [0, 1], so both group means
        must fall within that same range."""
        import stats_analysis as sa
        result = sa.two_sample_ttest(volunteer_features)
        assert 0.0 <= result["tier1_mean"] <= 1.0
        assert 0.0 <= result["tier3_mean"] <= 1.0

    def test_known_result_reproduces(self, volunteer_features):
        """Regression check against the documented Phase 3 finding: this
        test is expected to be significant (p < 0.05) with a medium
        effect size, per reports/STATS_REPORT.txt."""
        import stats_analysis as sa
        result = sa.two_sample_ttest(volunteer_features)
        assert result["p_value"] == pytest.approx(0.0017, abs=0.001)
        assert result["p_value"] < 0.05, "Expected this result to be statistically significant"
        assert result["cohens_d"] == pytest.approx(0.506, abs=0.02)


# ==========================================================================
# SUMMARY STATISTICS & CORRELATION (smoke tests - structure, not exact values)
# ==========================================================================
class TestSummaryAndCorrelation:
    def test_summary_statistics_runs_without_error(self, loaded_data):
        import stats_analysis as sa
        vf, ssf, smf, activity = loaded_data
        # Should execute without raising, and print output (side effect) -
        # this is primarily a smoke test that the function is callable
        # against real pipeline output.
        sa.summary_statistics(vf, ssf, activity)

    def test_correlation_analysis_returns_two_matrices(self, loaded_data):
        import stats_analysis as sa
        vf, ssf, smf, activity = loaded_data
        vol_corr, state_corr = sa.correlation_analysis(vf, ssf)
        assert isinstance(vol_corr, pd.DataFrame)
        assert isinstance(state_corr, pd.DataFrame)
        # Correlation matrices must be square
        assert vol_corr.shape[0] == vol_corr.shape[1]
        assert state_corr.shape[0] == state_corr.shape[1]
        # Diagonal of a correlation matrix is always 1.0
        assert np.allclose(np.diag(vol_corr.values), 1.0)


# ==========================================================================
# MODELING TESTS (Phase 4) - clustering + exploratory logistic regression
# ==========================================================================
class TestModeling:
    @pytest.fixture(scope="class")
    def modeling_module(self):
        import modeling
        return modeling

    def test_k_selection_picks_a_viable_k(self, modeling_module, state_summary):
        """The chosen k must fall within the tested candidate range and
        must not produce a degenerate (near-singleton) cluster."""
        import numpy as np
        from sklearn.preprocessing import StandardScaler

        df = modeling_module.prepare_cluster_features(state_summary)
        X = df[modeling_module.CLUSTER_FEATURES].values
        X_scaled = StandardScaler().fit_transform(X)
        chosen_k, inertias, silhouettes = modeling_module.justify_k_selection(X_scaled)

        assert 2 <= chosen_k <= 6
        # With only 28 states, a "viable" cluster should have at least 3
        # members - this specifically guards against the earlier bug where
        # a naive silhouette-argmax picked an unstable k=7 with a
        # singleton cluster (see project history / README Phase 4 notes).
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=chosen_k, random_state=modeling_module.RANDOM_SEED, n_init=10)
        labels = km.fit_predict(X_scaled)
        cluster_sizes = pd.Series(labels).value_counts()
        assert cluster_sizes.min() >= 3, (
            f"Chosen k={chosen_k} produced a cluster with fewer than 3 states, "
            f"which is not an actionable resource-allocation segment"
        )

    def test_clustering_produces_all_28_states_labeled(self, modeling_module, state_summary):
        clustered_states, profile, label_map = modeling_module.run_clustering(state_summary)
        assert len(clustered_states) == 28
        assert clustered_states["performance_tier_label"].notna().all()
        assert set(clustered_states["state"]) == set(state_summary["state"])

    def test_logistic_regression_returns_valid_metrics(self, modeling_module):
        volunteer_features = pd.read_csv(
            os.path.join(PROCESSED_DIR, "volunteer_features.csv"),
            parse_dates=["join_date"],
        )
        model, model_results, state_risk = modeling_module.run_logistic_regression(volunteer_features)

        for metric_name in ["accuracy", "precision", "recall", "f1", "auc"]:
            value = model_results[metric_name]
            assert 0.0 <= value <= 1.0, f"{metric_name} should be a valid proportion/AUC"

        # Predicted risk aggregated to state level must be a valid probability
        assert (state_risk["avg_predicted_risk"] >= 0).all()
        assert (state_risk["avg_predicted_risk"] <= 1).all()

    def test_logistic_regression_coefficient_table_structure(self, modeling_module):
        volunteer_features = pd.read_csv(
            os.path.join(PROCESSED_DIR, "volunteer_features.csv"),
            parse_dates=["join_date"],
        )
        model, model_results, state_risk = modeling_module.run_logistic_regression(volunteer_features)
        coef_table = model_results["coefficient_table"]

        assert {"feature", "coefficient", "odds_ratio"}.issubset(coef_table.columns)
        # Odds ratio must always be positive (it's exp() of a real number)
        assert (coef_table["odds_ratio"] > 0).all()
        # exp(coefficient) should equal the reported odds_ratio for every row
        np.testing.assert_allclose(
            np.exp(coef_table["coefficient"]), coef_table["odds_ratio"], rtol=1e-2,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
