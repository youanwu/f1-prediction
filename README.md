# F1 2026 Race-Pace Prediction

A modeling project for the 2026 Formula 1 season. The
project studies a simple question:

> How much can pre-race information explain clean race pace, and how much does
> that pace then explain finish position?

We include python scripts for obtaining data, a 2026 data snapshot, feature
construction and study, two notebooks, a small linear model, and preliminary result.

---

## 1. Project summary

### Motivation

A large amount of pre-race information: practice long runs,
qualifying pace, grid position, recent form, pit-crew performance, and team
reliability can be obtained from F1 races. A useful and intuitive prediction project should connect these inputs to a well-defined performance target.

The project therefore separates:

1. **data collection and cleaning**;
2. **feature construction**;
3. **target definition**;
4. **exploratory analysis**;
5. **a transparent baseline model**.

### Scope and limitations

- **Season:** 2026 only, Rounds 1–21 (as of Nov 25th, 2026).
- **Data snapshot:** 105 complete sessions, 61,996 lap rows, 462 driver-race
  feature rows (one row per driver per race).
- **Modeling scope:** training-only analysis with leave-one-round-out
  validation. Leave-one-round-out (LORO) holds out one race round at a time,
  refits on the other thirteen, and scores the held-out round; LORO MAE is the
  average absolute error over those held-out predictions. This is internal
  validation on R3–R16, not an out-of-sample test on future races; here
  “out-of-sample” means a later race round that was not used to fit or select
  the model.
- **Targets:** clean race pace, finish position, and grid-to-finish change.
- **Not modeled:** full race simulation, safety-car timing, team orders, fuel
  load, dirty air, and complete pit-lane loss.

The project is intentionally small. It lays out basic framework for further work, not a
finished race predictor.

---

## 2. Data collection

### Sources
From a brief search, we found the following free sources that provide reliable data.
- **FastF1 Ergast client / Jolpica** — race and qualifying classifications,
  race/qualifying lap times, grid positions, and pit stops.
- **OpenF1** — FP1/FP2/FP3 (free-practice sessions) timing, sectors, tyre
  compounds, stints, weather, and race-control messages.

We store the data into csv files. 

### Pipeline

```text
raw HTTP/cache
  → interim per-round Parquet
  → processed star schema
  → DuckDB views
  → feature matrix
  → notebooks and model reports
```

The static snapshot is under `data/`. To refresh it:

```bash
make setup
make data          # Jolpica/FastF1 core data
make enrich        # OpenF1 practice/tyre/weather/race-control
make features
```

The OpenF1 client respects the free-tier limits (3 requests/second and
30 requests/minute), uses `Retry-After` and exponential backoff, and caches
historical responses under `data/raw/openf1_cache/`.

### Data cleaning principles

- natural keys rather than random IDs;
- UTC timestamps and seconds;
- explicit missingness; missing practice timing is not treated as a slow lap;
- separate source and coverage fields;
- no fabricated total race time for lapped cars.

Race-pace cleaning removes lap 1, pit-in/out laps, yellow/SC/VSC/red-flag laps
(safety car, virtual safety car, and red flag), and laps more than 7% slower
than the fastest lap in the same stint. A one-lap stint far from the race
median is treated as a degenerate in/out/session-end lap.

---

## 3. Features: intuition, distributions, and renormalization

### Main features

| Feature | Intuition | Definition | Timing |
|---|---|---|---|
| `fp_longrun_pace` | practice long-run pace on race fuel | Clean FP laps, turned into percent gaps to each session median; longer stints and FP2 count more. | pre-qualifying |
| `quali_gap_pct` | one-lap pace relative to the field | Fastest lap from the Q session as a whole, as a percent gap to that round's median fastest Q lap. | pre-race |
| `grid_position` | actual starting slot | Official grid after penalties; pit-lane starts are flagged separately. | pre-race |
| `teammate_quali_gap` | qualifying gap to teammate | Own fastest Q lap minus the teammate's fastest Q lap, in seconds. | pre-race |
| `driver_form` | recent finish form | Average of prior classified finishes, with more weight on recent races, over a 5-race window. | pre-race |
| `dnf_rate` | team reliability | Team DNFs divided by team entries over the prior 10 races, with more weight on recent races. | pre-race |
| `pit_crew_median` | pit-stop execution | Team's median time stopped in the pit box in each prior race, averaged over 5 races with more weight on recent ones. | pre-race |
| `teammate_race_pace_gap` | historical pace gap to teammate | Own median clean race lap minus the teammate's average, over 5 races with more weight on recent ones. | lagged post-race |

The timing column distinguishes information available before qualifying
(`pre-qualifying`) from information available after qualifying but before the
race (`pre-race`); the teammate pace gap is lagged, so it only uses earlier
races. All historical features use only races before the target round; exact
window and half-life settings are in `configs/features.yaml`. “More weight on
recent races” just means older results fade out gradually, with a half-life
measured in race weekends.

### Why normalization matters

Raw lap times are not comparable across circuits. A 90-second lap at one track
can be fast; at another it can be slow. The project therefore uses:

```text
gap_l = lap_time / session_median - 1
```

and for qualifying:

```text
quali_gap_pct = quali_lap / round_quali_median - 1
```

A value of 0 means the lap equals the session median; 0.01 means it is 1%
slower. This removes track-length and session-level pace effects. Raw
`quali_pace` is retained for inspection but is not used as a cross-circuit
feature.

### Coverage

![Feature coverage](results/figures/features/feature_coverage.png)

Coverage is the share of the 462 driver-race rows with a non-missing value.
Current-week features have high coverage; rolling historical features are
naturally missing in the first two rounds, when there are no prior races to
average over.

| Feature group | Coverage |
|---|---:|
| `grid_position` | 100.0% |
| `fp_longrun_pace` | 99.8% |
| `quali_gap_pct` / `quali_rank` | 98.3% |
| `teammate_quali_gap` | 96.5% |
| `dnf_rate` | 90.5% |
| `pit_crew_median` | 90.0% |
| `driver_form` / `finish_grid_delta` | 85.1% |
| `teammate_race_pace_gap` | 86.6% |

### Distribution examples

![fp_longrun_pace](results/figures/features/01_fp_longrun_pace.png)

`fp_longrun_pace` is right-skewed: most laps sit near the session median, while
a small tail is much slower. The R5 cluster is a sprint weekend with only FP1;
it is a session-structure effect, not eleven independent driver mistakes.

![quali_gap_pct](results/figures/features/03_quali_gap_pct.png)

`quali_gap_pct` is centered near zero with a long right tail. The tail contains
wet/dry qualifying transitions and damaged laps, which is why the report keeps
outlier case studies rather than silently deleting them.

### Cleaning and renormalization rules

1. Remove lap 1 and pit-in/out laps from pace features.
2. Remove flag-affected laps.
3. Apply a 107% stint filter.
4. Remove a single-lap stint only when it is far from the session median.
5. Report sample size and coverage instead of forcing a hard five-lap gate.
6. Use training-only medians for missing predictors.

The five-lap gate was removed after it hid a driver with 30 FP2 laps but no
single five-lap clean stint. Short stints are retained with lower weight.

---

## 4. Targets and their implications

“Clean race pace” here means a median race lap after removing lap 1, pit stops,
and flag-affected laps; it is a pace estimate, not an official classification.
A “classified” finish is a driver who completed enough of the race distance to
be ranked.

| Target | Definition | What it answers | Main limitation |
|---|---|---|---|
| `race_pace_gap_pct` | clean race median relative to race median | How fast was the car in clean air? | fuel, traffic, tyre age |
| `non_sc_mean_lap_s` | mean lap time on non-safety-car laps, including pit stops | What was the net lap cost? | mixes pace and pit loss |
| `race_time_total` | official total race time | Who completed the race fastest? | lead-lap cars only |
| `finish_position` | classified finish position | Who finished ahead? | grid, strategy, incidents |
| `race_delta` | grid − finish | Who gained/lost positions? | biased by grid |

The project treats **race pace as the primary dependent variable** and finish
position as a second-stage outcome. Finish is bounded 1–22 and contains grid,
strategy, safety-car, and reliability effects; a model trained directly on
finish naturally compresses predictions toward the middle.

“Lead-lap cars only” means the winner and drivers still on the winner’s lap;
lapped cars do not receive a made-up total time.

The data also expose a useful distinction:

- **Conditional on actual race pace**, finish gives an explanatory upper bound.
- **Conditional on predicted race pace**, finish is a genuine pre-race model.

---

## 5. Correlations and scatter plots

The three target figures below are from R1 only. They illustrate the target
definitions and relationships in one race; they are not a season-wide sample.

### Race pace (R1)

![R1 race pace strip](results/figures/targets/race_pace_strip.png)

### Pace vs finish (R1)

![R1 pace vs finish](results/figures/targets/pace_vs_finish.png)

### Grid to finish (R1)

![R1 grid to finish](results/figures/targets/grid_finish_delta.png)

### Feature-to-feature correlation

![Feature correlations](results/figures/features/feature_correlations.png)

Spearman’s ρ is a rank correlation: 1 means two orderings agree perfectly,
0 means no monotonic relationship, and −1 means they reverse. Here `n` is the
number of driver-race rows with both values.

| Feature | ρ with finish | n |
|---|---:|---:|
| `quali_rank` | 0.801 | 373 |
| `quali_gap_pct` | 0.780 | 373 |
| `driver_form` | 0.737 | 325 |
| `grid_position` | 0.734 | 378 |
| `fp_longrun_pace` | 0.470 | 377 |
| `dnf_rate` | 0.358 | 347 |
| `pit_crew_median` | 0.264 | 345 |

`quali_gap_pct`, `quali_rank`, and `grid_position` are highly correlated
(≈0.92–0.97). They are different views of starting order, not independent
causes. The project therefore avoids putting all of them in one model.

---

## 6. Basic model and feature importance

### Stage 1: race-pace model

A high-school-level multiple linear regression is used. Ordinary least squares
(OLS) picks the coefficients that minimise the sum of squared prediction
errors.

```text
pace_gap = -0.567
         + 0.098 × fp_longrun_pace
         + 0.687 × quali_gap_pct
         + 0.104 × teammate_race_pace_gap
         + 0.073 × driver_form
```

Training: R3–R16; validation: leave-one-round-out. No R17–R21 test set is used.

| Metric | Value |
|---|---:|
| MAE | 0.476 percentage points |
| R² | 0.797 |
| Spearman | 0.900 |
| std(pred)/std(actual) | 0.898 |
| compression slope | 0.994 |

MAE is the average absolute error, and R² is the share of variance explained.
The standard-deviation ratio compares the spread of predictions with the spread
of actual values; a compression slope below 1 means predictions are narrower
than reality. Here the slope is close to 1, so the pace predictions do not
collapse toward the middle.

![Pace predictions](results/figures/models/pace_actual_vs_predicted.png)

### Feature ablation: pace

Feature ablation removes one predictor, refits the model, and compares the
error. A larger LORO MAE after removal means the feature was carrying useful
information.

| Model | LORO MAE |
|---|---:|
| full 4 | 0.476 |
| without `fp_longrun_pace` | 0.477 |
| without `teammate_race_pace_gap` | 0.480 |
| without `driver_form` | 0.498 |
| without `quali_gap_pct` | 0.712 |

`quali_gap_pct` is the essential feature. The other variables provide smaller
increments, but they reflect current-week pace and historical form.

### Stage 2: finish given pace

The two-stage model first predicts pace, then feeds that prediction into a
finish model. The “actual pace” row instead uses the realised race pace; it is
an explanatory upper bound, not something available before the race.

| Model | Predictors | LORO MAE | R² | compression slope |
|---|---|---:|---:|---:|
| Direct finish | grid, driver_form, dnf_rate | 2.532 | 0.587 | 0.979 |
| Two-stage, predicted pace | predicted pace, grid, dnf_rate | **2.489** | 0.608 | 0.976 |
| Conditional on actual pace | actual pace, grid, dnf_rate | **2.276** | 0.664 | 0.989 |

The actual-pace model is explanatory, not pre-race. The predicted-pace model is
the honest pre-race version. It improves the direct finish model modestly but
does not eliminate finish compression.

![Finish predictions](results/figures/models/finish_actual_vs_predicted.png)

### Feature ablation: direct finish

The compact model uses `grid_position`, `driver_form`, and `dnf_rate`; the
full model adds `fp_longrun_pace` and `pit_crew_median`.

| Model | LORO MAE |
|---|---:|
| selected compact | 2.532 |
| without `fp_longrun_pace` | 2.542 |
| full 5 | 2.620 |
| without `driver_form` | 2.729 |
| without `grid_position` | 3.049 |

Grid position and historical form are the robust finish features. Pit-stop and
DNF rates are useful context but noisy at team level.

---

## 7. Limitations and future work

### Limitations

- One season, 21 rounds; training-only LORO results.
- No final out-of-sample test.
- No fuel load, traffic, safety-car timing, team orders, or full pit loss.
- Race pace still contains tyre-age and strategy effects.
- Finish is ordinal (a ranking rather than a continuous measurement); OLS is an
  approximation.
- Historical features are missing in the first two rounds.
- Correlations are descriptive, not causal.

### Future directions

1. Add a proper time-based out-of-sample evaluation after freezing the model.
2. Improve race-pace features with fuel correction, tyre degradation, and traffic.
3. Add track-level pit loss, safety-car probability, and overtaking difficulty.
4. Implement cause-specific DNF rates and a reliability model.
5. Use an ordinal model for finish position.
6. Build a two-stage model that carries the uncertainty of pace prediction into
   the finish distribution.
7. Separate car pace from driver skill using teammate contrasts.

---

## Repository layout

```text
app/
  README.md
  Makefile
  configs/
    data.yaml
    features.yaml
  data/
    processed/          # static Parquet snapshot
    catalog/            # DuckDB catalog
    features/           # feature matrix
  src/f1predict/        # data, features, targets, models
  scripts/
    fetch_data.py
    build_features.py
    run_target_eda.py
    run_feature_eda.py
    run_model.py
  notebooks/
    01_feature_eda.ipynb
    02_model_analysis.ipynb
  results/
    figures/
    tables/
```

## Quick start

```bash
cd app
python -m venv .venv
source .venv/bin/activate
make setup

# static snapshot is already included
python scripts/run_target_eda.py
python scripts/run_feature_eda.py
python scripts/run_model.py --study pace
```

To rebuild the snapshot from the public sources:

```bash
python scripts/fetch_data.py --rounds 1-21
python scripts/build_features.py
```

## Data and code availability

The included snapshot covers R1–R21 of the 2026 season. Raw HTTP caches are not
included. The fetch scripts reproduce the processed Parquet and DuckDB layers
from the public sources listed above.
