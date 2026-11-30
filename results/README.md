# Results

The report uses the saved [plots](figures/) and [tables](tables/) in this folder.

| What I checked | Where to look |
|---|---|
| How the drivers compared in Australia | [Race pace and finishing position](figures/targets/pace_vs_finish.png) |
| Which inputs were available at each race | [Coverage by round](figures/features/feature_coverage.png) |
| How closely each input followed the finishing order | [Rank correlations](tables/feature_target_correlations.csv) |
| Unusual values and the races they came from | [Outliers](tables/outliers.csv) |
| What happened when I left out one input | [Pace model](tables/pace_feature_ablation.csv) and [finish model](tables/feature_ablation.csv) |
| How close the finish predictions were | [Average errors](tables/finish_model_comparison.csv) |

Running `make all` writes new reports and plots under `targets/`, `feature_eda/`, and `pace_finish/` in this folder. Running `make linear` writes the finish-model comparison with different inputs under `linear_training/`.
