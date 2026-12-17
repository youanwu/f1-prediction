# Walk-forward check

Each test round is predicted using only races before it. The pace prediction
for a past race is also made only from races before that past race.

Rounds 6–16 gave 199 finish predictions and 199 pace predictions.

The four-input pace model uses practice, qualifying, the driver's gap to their teammate, and recent finishes.
The five-input model adds the team's practice-to-race gap from earlier rounds.
Bias is the average predicted value minus the measured value. The slope fits measured values against predictions.
Pace errors are in percentage points and finish errors are in places.

| Model | MAE | Bias | R² | Spearman | Slope | n |
|---|---:|---:|---:|---:|---:|---:|
| Pace (four inputs) | 0.413 | +0.072 | 0.825 | 0.892 | 0.912 | 199 |
| Pace (five inputs) | 0.415 | +0.099 | 0.820 | 0.893 | 0.900 | 199 |
| Grid only | 2.899 | +1.080 | 0.341 | 0.743 | 0.652 | 199 |
| Direct finish | 2.607 | -0.383 | 0.549 | 0.756 | 0.972 | 199 |
| Finish from four-input pace | 2.499 | -0.280 | 0.592 | 0.779 | 1.040 | 199 |
| Finish from five-input pace | 2.497 | -0.299 | 0.594 | 0.781 | 1.052 | 199 |
| Conditional on actual pace | 2.297 | -0.377 | 0.636 | 0.808 | 1.042 | 199 |

![Pace gaps in the first scored race](race_pace_distribution.png)
