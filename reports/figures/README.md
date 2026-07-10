# Static Exported Figures

All figures below are generated automatically by `src/stats_analysis.py`
(Phase 3) and `src/modeling.py` (Phase 4). Regenerate them any time with:

```bash
python src/data_pipeline.py --only stats_analysis
python src/data_pipeline.py --only modeling
```

| # | File | Source | Description |
|---|---|---|---|
| 01 | `01_volunteer_demographics.png` | stats_analysis.py | Volunteer breakdown by gender, age bracket, and education level |
| 02 | `02_monthly_hours_trend.png` | stats_analysis.py | Full monthly time series of hours contributed, with 3-month rolling average |
| 03 | `03_seasonality_pattern.png` | stats_analysis.py | Average hours by calendar month (pooled across years), showing the Jun monsoon dip / Nov festive-season peak |
| 04 | `04_correlation_heatmaps.png` | stats_analysis.py | Dual Pearson correlation heatmap — volunteer-level and state-level engineered features |
| 05 | `05_chi_square_retention_by_program.png` | stats_analysis.py | Retention rate by program category, with chi-square test result annotated |
| 06 | `06_ttest_engagement_by_tier.png` | stats_analysis.py | Boxplot of engagement consistency by state development tier, with t-test result annotated |
| 07 | `07_kmeans_k_selection.png` | modeling.py | Elbow method (inertia) and silhouette score across candidate k values, with the chosen k marked |
| 08 | `08_state_clusters_pca.png` | modeling.py | All 28 states plotted in 2D PCA space, colored by K-Means performance tier |
| 09 | `09_logit_coefficients.png` | modeling.py | Exploratory logistic regression coefficients (standardized), colored by direction of association with at-risk odds |
| 10 | `10_logit_roc_curve.png` | modeling.py | ROC curve for the exploratory at-risk classifier on the held-out test set |

See `reports/STATS_REPORT.txt` and `reports/MODELING_REPORT.txt` for the
full plain-language write-up accompanying each figure.
