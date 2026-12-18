# Results

Run `make report` from the app directory to rebuild the [race-by-race comparison](walk_forward/report.md) and [team chart](walk_forward/team_pace.png). The README scores rounds 6–16 using only earlier races for training.

The [team table](walk_forward/team_weekends.csv) covers rounds 1–21. Each row uses the same drivers for practice and race pace. The `friday_` columns use FP1 and FP2 when available on weekends with a Sunday race. The `without_late_runs_` columns show what happens when I drop practice runs whose timed laps all started at or after the chequered flag. The main models use the original runs. I [checked both models again](walk_forward/report.md#what-if-i-leave-out-late-practice-runs) with the late runs removed.

The earlier [plots](figures/) and [tables](tables/) include exploratory models that left one race out at a time. Those fits could use later races, so their scores differ from the README's.

| What I checked | Where to look |
|---|---|
| How the drivers compared in Australia | [Race pace and finishing position](figures/targets/pace_vs_finish.png) |
| Which inputs were available at each race | [Coverage by round](figures/features/feature_coverage.png) |
| How closely each input followed the finishing order | [Rank correlations](tables/feature_target_correlations.csv) |
| Unusual values and the races they came from | [Outliers](tables/outliers.csv) |
| What happened when I left out one input | [Pace model](tables/pace_feature_ablation.csv) and [finish model](tables/feature_ablation.csv) |
| How close the finish predictions were | [Average errors](tables/finish_model_comparison.csv) |

Running `make all` writes new reports and plots under `targets/`, `feature_eda/`, and `pace_finish/` in this folder. Running `make linear` writes the finish-model comparison with different inputs under `linear_training/`.
