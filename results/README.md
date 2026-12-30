# Results

Run `make report` from the app directory to rebuild both studies. They answer different questions.

## Race pace

The [scatterplots](walk_forward/actual_race_pace_by_input.png) use the actual race gap for each driver in rounds 1–21. The vertical axis is `race_pace_gap_pct`, calculated as 100 times `median_gap_l` in the [race lap summaries](../data/csv/lap_summaries/race_pace.csv). Each panel skips missing pairs. The orange diamonds mark the median input and median race gap for each fifth of the observations, sorted by that input. No model outputs enter these plots.

The [pace study](walk_forward/pace_study.csv) covers all 343 entries with a measured pace in rounds 6–21, including drivers who retired. The [settings and scores](walk_forward/pace_study.json) include the first forecast equation and a separate check for Las Vegas. In that check I left out earlier qualifying gaps above 10%. Only Bortoleto's São Paulo result met that condition. The alternative predictions are under `last_round_forecast_check` and don't count toward the scores.

The [coefficient plot](walk_forward/pre_race_coefficients.png) shows the four weights I used before each race. The [round-by-round table](walk_forward/pace_coefficients.csv) also gives the constant term and the number of driver records. Each row uses every measured result from round 1 through the previous round. The 189 records I used for round 10 grew to 210 for round 11.

| Output column | How to read it |
|---|---|
| `basic_pace` | Four pre-race inputs. The [Monaco histogram](walk_forward/monaco_pace.png) uses the first 21 forecasts. |
| `pred_pace` | Adds the team's earlier changes in percentage points, using session-weighted practice pace. |
| `seconds_pace`, `rank_pace` | Each adds one pre-race input, the team's earlier gains in seconds or places from long runs. |
| `without_*` | Refit the four-input model without the named input before each race. |
| `race_pace_gap_pct` | Measured after the race. The [box plots](walk_forward/normalized_gaps.png) show the same drivers' race pace in seconds and as a percentage gap at four tracks. |
| `fitted_gap` | A separate equation fitted once to all 343 measured results from rounds 6–21. These values stay out of the coefficient plot and every forecast score. |

## Team comparisons

The [team table](walk_forward/team_weekends.csv) covers rounds 1–21 and uses FP1, FP2 and FP3 whenever available. Each comparison matches the same drivers on both sides. The `long_run_` columns feed the [team chart](walk_forward/team_pace.png). The other columns show the original weighted practice calculation, with `without_late_runs_` giving the version used for the pace study. It drops runs whose timed laps outside the pits all started at or after the chequered flag.

For the stopwatch comparison I excluded lap one, pit entry and exit, laps overlapping caution periods, laps starting at or after a recorded chequered flag and laps over 107% of the stint's best time. Where pit entry was missing, I also excluded the lap just before a pit exit. I kept stints with at least five remaining laps, pooled those laps per driver and took the median. The team time is the median of the matched drivers' times. Positive changes mean seconds saved or places gained. A missing time excludes the team from both rankings.

All three team inputs use a five-round window ending before the forecast weekend. They require two earlier observations and have a three-round half-life. Same-weekend changes are post-race results.

## Finish positions

The [separate finish comparison](walk_forward/report.md) preserves the original rounds 6–16 analysis. It scores 199 classified finishes with measured pace, then checks podium picks and retirements on the full grid. The original four-input pace model cut the average finish miss from 2.90 places for the grid to 2.50. The grid picked 21 of 33 podium places and the model picked 20. The retirement rule caught 3 of 50 retirements.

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
