# Can practice and qualifying predict an F1 race?

My first guess was that each driver would finish where they started. Could I do better if I also guessed how quick they would be on a typical race lap? I used the first 21 races of the 2026 season, up through Las Vegas, to try it.

## What am I trying to predict?

In Australia, Kimi Antonelli's median lap was 83.02 seconds and George Russell's was 83.09. Russell won. That small difference is why I looked at lap pace and finishing position separately. [Australia's race pace and finishing order](results/figures/targets/pace_vs_finish.png)

For each race, I find one **reference lap time**. I leave out lap one, laps going into or out of the pits, and laps containing a caution message. The median of the remaining timed laps from the whole field is my reference. For each driver's median, I also drop laps more than 7% slower than their best on that set of tyres and unusually slow one- or two-lap runs. [Lap data and cleaning rules](data/README.md)

```text
measured race pace gap (%) = 100 × (driver's median filtered lap / race reference lap − 1)
```

My **predicted race pace gap** is my guess for that number before the race starts. If I predict −1%, I expect the driver's typical lap to be 1% faster than the eventual race reference. Zero means the same pace as the reference. I only need the race lap times afterward to check my guess.

## Why I use percentages

A 90-second lap tells me very little until I know the track. In qualifying, I compare each driver's best lap with the median of all the drivers' best laps that weekend. A 90.9-second lap against a 90-second median and a 72.72-second lap against a 72-second median are both 1% slow. That gives the model something it can compare across tracks.

I do this in practice too, using each session's own median before combining the runs. That helps when the whole field slows down on a wet track. It still matters if one driver went out in the rain and another got a dry lap. Across 373 entries with both a qualifying time and a classified finish, the rank correlation between qualifying gap and finish was 0.78. A value of 1 would mean the orders matched exactly. [Qualifying plot](results/figures/features/03_quali_gap_pct.png)

## My first model used four inputs

By race morning I knew the driver's practice pace and qualifying gap, both in percent. For practice I gave more weight to longer runs and second practice. From the previous five races I also had the driver's lap-time gap to their teammate (seconds) and their average classified finish (places). I gave more weight to recent races.

I started checking predictions at Monaco, round 6. I used linear regression to fit the weights on rounds 1–5. If an input was missing, I used its median from those earlier races. My equation for Monaco was

```text
predicted race pace gap (%) = 0.280
                            + 0.421 × fp_longrun_pace
                            + 0.744 × quali_gap_pct
                            + 0.121 × teammate_race_pace_gap
                            + 0.013 × driver_form
```

![Monaco race pace histogram comparing four-input predictions and measured percentage gaps for the same 16 drivers](results/walk_forward/race_pace_distribution.png)

The bars count the 16 Monaco drivers with both a measured pace and a classified finish. Seven were between 0% and 1% slower than the reference. I guessed four would be in that group. For Antonelli I guessed −2.42%. His median lap was 76.6335 seconds against a reference of 78.818, giving a measured gap of −2.77%. I missed by 0.35 percentage points.

I refitted the weights using only earlier races each time, through round 16. Across 199 driver entries, my four-input model missed race pace by 0.413 percentage points on average. Using predicted pace, the starting grid and the team's past retirement rate to guess the finish gave an average miss of 2.50 places. Guessing the grid alone missed by 2.90.

## Does Ferrari really go “gogogo” on Friday and “nonono” on Sunday?

There's an F1 meme that Ferrari looks quick in practice and loses that speed on race day. It made me wonder if other teams might be keeping some speed in reserve. I could check whether teams gained or lost pace relative to the field, and whether knowing their history helped my predictions.

### What happened on track?

For each driver I subtracted their measured race pace gap from their practice pace gap. I used all the available practice sessions, including Saturday practice when there was one. If a driver was 2% faster than the field reference in practice (−2%) and 1% faster in the race (−1%), the difference was **−1 percentage point**. That's the direction the Ferrari joke predicts. A positive difference means the driver looked quicker relative to the field on race day.

I took the median across teammates to get one number per team per weekend. To make a pre-race input called `practice_race_gap`, I averaged the team's numbers from the previous five rounds. I needed at least two earlier weekends with data and gave recent ones more weight. The dots below show what happened that weekend. The line shows what I could have known before it.

![Ferrari's measured practice-to-race gaps over 21 rounds and its average from earlier rounds](results/figures/features/ferrari_practice_race_gap.png)

Ferrari looked quicker in practice on **10 of 21** weekends and quicker in the race on the other 11. Over the 19 rounds with enough history, Ferrari's pre-race gap averaged −0.06 percentage points, compared with +0.14 for Mercedes and −2.87 for Aston Martin. Tyre choice, fuel load and traffic could all move those numbers. Even the way I give short practice runs less weight can affect them. Lap times alone can't tell me whether anyone held back.

### Did the team gap improve my predictions?

I added `practice_race_gap` as a fifth input and refitted all the weights. For Monaco, its weight was −0.384. A team that had usually gained an extra percentage point on race day got a prediction about 0.38 points quicker, with the other inputs held fixed.

I checked **calibration** on the same 199 entries, in the same race order. When my guesses were a point apart, how far apart were the measured gaps? I fitted a line with my predictions on the horizontal axis and measured gaps on the vertical axis. A slope of 1 means a one-point difference in predictions corresponds to a one-point difference on track, on average.

| Across rounds 6–16 | Four inputs | With the team gap |
|---|---:|---:|
| Average size of a pace miss (percentage points) | 0.413 | 0.415 |
| Average predicted gap minus measured gap (percentage points) | +0.072 | +0.099 |
| Calibration slope | 0.912 | 0.900 |
| Average finish miss (places) | 2.499 | 2.497 |

Both models guessed slightly too slow on average. Adding the team gap made that bias a little larger and moved the slope farther from 1. The finish error barely changed. For my next race prediction I'd stick with the four inputs and write down my guesses before the start. [Race-by-race results](results/walk_forward/report.md)

I used 61,996 laps from 105 sessions. The race and qualifying results came from Jolpica through FastF1. Practice times, tyre information and race-control messages came from OpenF1. [FastF1](https://docs.fastf1.dev/) · [Jolpica](https://github.com/jolpica/jolpica-f1) · [OpenF1](https://openf1.org/) · [Data notebook](notebooks/01_feature_eda.ipynb) · [Model notebook](notebooks/02_model_analysis.ipynb)

