# Walk-forward check

Each test round is predicted using only races before it. The pace prediction
for a past race is also made only from races before that past race.

Test rounds: R6–R16.
Finish predictions: 199; pace predictions: 199.

| Model | MAE | R² | Spearman | slope | n |
|---|---:|---:|---:|---:|---:|
| Pace (walk-forward) | 0.415 | 0.820 | 0.893 | 0.900 | 199 |
| Grid only | 2.899 | 0.341 | 0.743 | 0.652 | 199 |
| Direct finish | 2.607 | 0.549 | 0.756 | 0.972 | 199 |
| Two-stage predicted pace | 2.497 | 0.594 | 0.781 | 1.052 | 199 |
| Conditional on actual pace | 2.297 | 0.636 | 0.808 | 1.042 | 199 |

This is a stricter check than leave-one-round-out: a race cannot learn from
later races. The numbers will usually be less optimistic.
