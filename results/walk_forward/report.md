# Walk-forward check for the finish models

The README's [pace study](pace_study.json) scores every measurable pace from round 6 onward,
including retirements. The separate comparison below keeps the original finish sample and practice inputs.

I trained on earlier rounds only. For example, when the finish model learned from my Monaco pace guesses,
those guesses had been made using rounds 1–5. [Weights and settings](results.json)

Rounds 6–16 gave 199 scored finishes and 199 scored pace gaps. Both checks require
a measured pace and a classified finish. The last row uses actual race pace, which I only knew afterward.

The four-input pace model uses practice, qualifying, the driver's gap to their teammate, and recent finishes.
The five-input model adds the team's practice-to-race gap from earlier rounds.
Both finish models use predicted pace, starting position and the team's past retirement rate.
The direct model uses recent finishes in place of predicted pace.
Bias is the average predicted value minus the measured value. The slope fits measured values against predictions.
Pace errors are in percentage points and finish errors are in places.

| Model | MAE | Bias | R² | Spearman | Slope | n |
|---|---:|---:|---:|---:|---:|---:|
| Pace (four inputs) | 0.413 | +0.072 | 0.825 | 0.892 | 0.912 | 199 |
| Pace (five inputs) | 0.415 | +0.099 | 0.820 | 0.893 | 0.900 | 199 |
| Grid only | 2.899 | +1.080 | 0.341 | 0.743 | 0.652 | 199 |
| Grid + retirement rate | 2.700 | -0.391 | 0.522 | 0.742 | 0.971 | 199 |
| Direct finish | 2.607 | -0.383 | 0.549 | 0.756 | 0.972 | 199 |
| Finish from four-input pace | 2.499 | -0.280 | 0.592 | 0.779 | 1.040 | 199 |
| Finish from five-input pace | 2.497 | -0.299 | 0.594 | 0.781 | 1.052 | 199 |
| Conditional on actual pace | 2.297 | -0.377 | 0.636 | 0.808 | 1.042 | 199 |

![Pace gaps in the first scored race](race_pace_distribution.png)

## Where did the predictions change?

I grouped drivers by my first prediction and kept them in the same group for the second one.
Each number is the group's average gap from the race reference.

| Four-input prediction | Entries | Four inputs | Five inputs | Measured |
|---|---:|---:|---:|---:|
| ≤ −1% | 54 | -1.44% | -1.43% | -1.51% |
| Above −1% to 0% | 52 | -0.50% | -0.48% | -0.35% |
| Above 0% to +1% | 51 | +0.44% | +0.48% | +0.36% |
| Above +1% | 42 | +1.88% | +1.93% | +1.55% |

The team's earlier practice-to-race gap had a Spearman correlation of -0.88
with the first model's predictions and -0.05 with its signed errors (prediction minus measurement).

### Did it help the same teams?

Each miss is an average absolute pace error in percentage points. Bias keeps the sign, so a positive number means I guessed too slow.

| Team | Entries | Miss, four | Miss, five | Bias, four | Bias, five |
|---|---:|---:|---:|---:|---:|
| Alpine F1 Team | 20 | 0.472 | 0.453 | -0.070 | -0.012 |
| Aston Martin | 11 | 0.433 | 0.646 | +0.303 | +0.569 |
| Audi | 20 | 0.390 | 0.374 | -0.010 | -0.035 |
| Cadillac F1 Team | 12 | 0.400 | 0.414 | +0.159 | +0.240 |
| Ferrari | 19 | 0.403 | 0.399 | +0.217 | +0.227 |
| Haas F1 Team | 19 | 0.412 | 0.397 | +0.151 | +0.146 |
| McLaren | 19 | 0.329 | 0.366 | -0.037 | -0.022 |
| Mercedes | 21 | 0.379 | 0.363 | +0.184 | +0.155 |
| RB F1 Team | 22 | 0.449 | 0.396 | -0.280 | -0.224 |
| Red Bull | 20 | 0.397 | 0.416 | +0.179 | +0.175 |
| Williams | 16 | 0.491 | 0.452 | +0.196 | +0.184 |

## What if I leave out late practice runs?

I dropped a run only if every timed lap outside the pits started at or after the chequered flag.
I kept runs when the end time was missing. I recalculated practice pace and each team's history,
then refitted both pace models in the same order on the same rounds. The main results use the original runs.
[All-session rankings and long runs](team_weekends.csv) · [Long-run team chart](team_pace.png)

| Pace model | Entries | Average miss (points) | Bias (points) | Slope |
|---|---:|---:|---:|---:|
| 4 inputs | 199 | 0.4108 | +0.067 | 0.912 |
| 5 inputs | 199 | 0.4125 | +0.095 | 0.900 |

## How much did I miss by at each race?

The first two errors are in percentage points. The last four are in finishing places.
[Pace predictions](pace_predictions.csv) · [Finish predictions](predictions.csv)

| Round | Drivers | Pace, four | Pace, five | Grid | Grid + retirement rate | Finish, four | Finish, five |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 16 | 0.618 | 0.620 | 3.875 | 3.033 | 2.955 | 2.959 |
| 7 | 17 | 0.503 | 0.516 | 3.059 | 2.297 | 2.549 | 2.586 |
| 8 | 18 | 0.303 | 0.284 | 1.667 | 2.443 | 2.187 | 2.151 |
| 9 | 20 | 0.277 | 0.272 | 4.050 | 3.186 | 3.119 | 3.142 |
| 10 | 19 | 0.420 | 0.389 | 2.211 | 2.807 | 2.532 | 2.482 |
| 11 | 19 | 0.453 | 0.499 | 1.842 | 2.275 | 2.080 | 2.127 |
| 12 | 17 | 0.412 | 0.422 | 2.235 | 2.313 | 2.153 | 2.121 |
| 13 | 19 | 0.473 | 0.466 | 3.316 | 3.273 | 2.450 | 2.470 |
| 14 | 18 | 0.350 | 0.330 | 1.500 | 1.503 | 1.620 | 1.542 |
| 15 | 16 | 0.355 | 0.318 | 4.188 | 2.921 | 2.583 | 2.528 |
| 16 | 20 | 0.410 | 0.472 | 4.000 | 3.511 | 3.185 | 3.262 |

## What about the whole grid?

I picked three drivers per race from all 242 entries, including anyone who later retired.
A pick counted if the driver finished on the podium in any order. I broke ties by starting position.
Of 33 podium spots, the grid picked 21, the four-input model
picked 20 and the five-input model picked 19.

Neither pace model predicts retirements. As a separate check, I flagged cars whose team's weighted
retirement rate over the previous ten rounds was at least 50%.
That flagged 10 entries and caught 3 of 50 retirements (6% recall).
