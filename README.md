# Can practice and qualifying predict an F1 race?

My first guess was that each driver would finish where they started. Could I do better if I also looked at practice and qualifying? I tried this with the first 21 races of the 2026 season, up through Las Vegas.

For rounds 6 to 16, I worked through the races in order. Before each race, I used that weekend's practice and qualifying results and what the model had learned from earlier races. Across 199 finish predictions, I was off by **2.50 places** on average. Guessing the starting position was off by **2.90 places** for the same drivers. [Race-by-race results](results/walk_forward/report.md)

## A closer look at Australia

In Australia, Kimi Antonelli's median lap was 83.02 seconds and George Russell's was 83.09. Russell won, with Antonelli second. That got me interested in two questions. Could I tell how quick a driver would be on a typical race lap? And if I had a good guess for that, would it help me predict the finish?

![Drivers ranked by median lap time and by finishing position in Australia](results/figures/targets/pace_vs_finish.png)

To get a typical lap time, I left out the first lap and laps when a driver went into or came out of the pits. In practice I could follow a yellow flag or safety car until the sector or track was clear again. For race laps I used the time of each caution message. That can miss a later lap while the same flag is still out.

I also left out laps more than 7% slower than the driver's best lap on that set of tyres. For a run of just one or two laps, I dropped it if its median was over 10% slower than the session median. That took out several unusually slow runs from round 5, a sprint weekend with only one practice session. Fuel, traffic and tyre wear can still affect the laps I kept.

## What did I know before the start?

I had 61,996 laps from 105 sessions. I put the results in a table with one row per driver per race, which gave me 462 entries. I got race and qualifying results, starting positions and pit stops from Jolpica through FastF1. Practice times, tyre information and race-control messages came from OpenF1. [FastF1](https://docs.fastf1.dev/) · [Jolpica](https://github.com/jolpica/jolpica-f1) · [OpenF1](https://openf1.org/) · [Data files](data/README.md)

My table has 14 possible inputs. I used these seven across the pace and finish models.

| Input | What I used | When I knew it |
|---|---|---|
| Practice pace (`fp_longrun_pace`) | How quick a driver was compared with the field in practice. Longer runs and second practice count more. | After practice |
| Qualifying gap (`quali_gap_pct`) | The driver's best qualifying lap compared with the middle of the field. | After qualifying |
| Starting position (`grid_position`) | The driver's spot on the grid after penalties. | Before the start |
| Recent finishes (`driver_form`) | The driver's average classified finish over the past five races. | Before the weekend |
| Gap to teammate (`teammate_race_pace_gap`) | How many seconds faster or slower the driver was than their teammate on a typical race lap over the past five races. | Before the weekend |
| Team retirement rate (`dnf_rate`) | How often the team's cars failed to finish in the past ten races. | Before the weekend |
| Practice-to-race gap (`practice_race_gap`) | How much the team's pace usually changed from practice to the race, relative to everyone else. | Before the weekend |

I gave recent races more weight when using past results. If an input was missing, I filled it with the median from the races I used to train that model.

### Comparing laps at different tracks

A 90-second lap can be quick at one track and slow at another. For qualifying, I took each driver's best time and compared it with the median of those times. The median is the middle time when you put them in order.

```text
quali_gap_pct = 100 × (driver's best qualifying lap / median qualifying lap − 1)
```

If the median was 90 seconds, a 90.9-second lap was 1% slower. A negative gap means the driver beat the median.

![Qualifying gaps compared with finishing position, race pace and retirements](results/figures/features/03_quali_gap_pct.png)

Each dot in the finish-position plot is one driver at one race. Drivers with smaller qualifying gaps usually finished closer to the front. I used Spearman's rank correlation to check how closely the two rankings agreed. For the 373 entries with both values, I got 0.78. A value of 1 would mean the orders matched exactly. [Data notebook](notebooks/01_feature_eda.ipynb)

## Do teams look faster on race day?

I wondered if some teams usually looked quicker against the rest of the field on race day than they did in practice. I worked out this difference for each driver at earlier weekends.

```text
gap for that weekend = practice pace gap (%) − race pace gap (%)
```

A positive number means the driver looked slower relative to the field in practice. I took the median gap for the team's drivers that weekend, then averaged the team's values over the previous five races, giving more weight to recent ones. I had enough history to do this for 416 of the 462 entries.

![How the gap between practice and race pace varied across driver entries](results/figures/features/14_practice_race_gap.png)

| Team | Average practice-to-race gap (percentage points) |
|---|---:|
| Mercedes | +0.14 |
| Ferrari | −0.06 |
| McLaren | −0.18 |
| Aston Martin | −2.87 |

Mercedes looked a little quicker relative to the field on race day. Aston Martin tended to look quicker in practice. I wondered if teams were holding something back, but tyres, fuel and traffic could also explain the difference. The gap also tracked how well a team was doing overall. Its rank correlation was −0.75 with finishing position and −0.83 with race pace.

## My guess for race pace

I used linear regression to find the five weights below from rounds 3 to 16. It picks the weights that make the sum of the squared errors as small as possible. A miss of two percentage points counts four times as much as a miss of one.

```text
predicted race pace gap (%) = −0.549
                            + 0.085 × fp_longrun_pace
                            + 0.580 × quali_gap_pct
                            + 0.147 × teammate_race_pace_gap
                            + 0.038 × driver_form
                            − 0.320 × practice_race_gap
```

For example, if I give the model a qualifying gap that's 1 percentage point larger and keep the other inputs the same, it predicts a race pace gap about 0.58 points larger.

![Predicted race pace compared with measured pace for rounds 3 to 16](results/figures/models/pace_actual_vs_predicted.png)

For this plot, I left out one race at a time and fitted the model on the other 13. A dot on the diagonal is an exact guess. Across 300 entries, my average error was 0.475 percentage points. Leaving out qualifying raised it to 0.626. Leaving out practice pace lowered it slightly, to 0.472.

## How close did I get to the finish?

I counted a guess of fifth for a driver who finished eighth as a miss of three places. I could score a driver if I had both a classified finish and a measured race pace.

The table gives the average miss in places. In the race-by-race check, I trained on earlier races only and made a guess for each round from 6 to 16. In my first attempt, I left one race out of rounds 3 to 16 and learned from the other 13. That sometimes let the model see a later race while guessing an earlier one.

| How I guessed the finish | Earlier races only (199 entries) | Leaving one race out (253 entries) |
|---|---:|---:|
| Guess the starting position | 2.90 | 2.87 |
| Use the grid, recent finishes and team retirement rate | 2.61 | 2.53 |
| Use predicted pace, the grid and team retirement rate | 2.50 | 2.47 |
| Try the same calculation with the pace measured after the race | 2.30 | 2.28 |

Using predicted pace saved about a tenth of a place over the guess using the grid, recent finishes and retirements when I went in race order. I tried the last row because I was curious how close I could get if I already knew the drivers' actual lap times. [Model notebook](notebooks/02_model_analysis.ipynb) · [Finish results](results/tables/finish_model_comparison.csv)

The team practice-to-race gap made a much smaller difference. Adding it lowered the pace error from 0.478 to 0.475 percentage points. The finish error went from 2.474 to 2.466 places when I left one race out, and from 2.499 to 2.497 when I went in race order.

## What I'd try next

I'd like to write down my predictions before a new race starts and check them after the chequered flag. So far I've only checked one season. I'd also like to count how many of the three podium drivers I pick and try guessing who might retire. A finishing-position error leaves those questions open.

