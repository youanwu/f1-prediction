# Can practice and qualifying predict an F1 race?

I used 21 races from the 2026 Formula 1 season to see how much I could tell before the start. First I used practice times, qualifying times, and recent results to estimate each driver's race pace. Then I used that estimate and the starting grid to predict where the driver would finish.

My first check covered 253 driver entries. Guessing that each driver would finish where they started was off by 2.87 places on average. My model was off by 2.49. Some of the races I trained on came after the race I was predicting, so I still need to try it on a new race.

## Run the project

From the folder that contains this README and the Makefile, run these commands in a terminal on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
make setup
make all
```

The race data and model inputs are included. `make all` draws the plots and runs the two-step model. To rebuild the inputs from the saved lap summaries, results, and pit stops, run `make features`. Run `make linear` to see what happens when you leave one input out of the finish model. You can also follow the analysis on GitHub. [Explore the race data](notebooks/01_feature_eda.ipynb) · [See how the models work](notebooks/02_model_analysis.ipynb)

## What data did I use?

The data covers rounds 1 to 21, through the Las Vegas Grand Prix. It includes 105 completed sessions and 61,996 recorded laps. The table I used for the model has 462 rows, one for each driver at each race.

The race results, qualifying results, grids, and pit-stop times came from Jolpica through FastF1. OpenF1 supplied practice timing, tyre data, and race-control messages. `make data` is an optional FastF1 download of raw race and qualifying files. The analysis runs from the included CSVs. [FastF1](https://docs.fastf1.dev/) · [Jolpica](https://github.com/jolpica/jolpica-f1) · [OpenF1](https://openf1.org/) · [Data files](data/README.md)

### What information did I use?

The table has 13 possible inputs. These are the ones used in the pace model or the two finish models compared below.

| Input | What I measured | When I know it |
|---|---|---|
| Practice pace (`fp_longrun_pace`) | How fast a driver lapped compared with the rest of that practice session. Longer runs and second practice count more. | After practice |
| Qualifying gap (`quali_gap_pct`) | The driver's best qualifying lap compared with the middle of the field. | After qualifying |
| Starting position (`grid_position`) | Where the driver starts after grid penalties. | Before the race |
| Recent finishes (`driver_form`) | The driver's average classified finishing position over the previous five races, giving more weight to recent races. | Before the race |
| Gap to teammate (`teammate_race_pace_gap`) | How many seconds faster or slower the driver was than their teammate on a typical race lap over the previous five races. | Before the race, using earlier races |
| Team retirement rate (`dnf_rate`) | How often the team's cars failed to finish over the previous ten races, giving more weight to recent races. | Before the race |

A lap of 90 seconds can be quick at one track and slow at another. I compared each driver's best qualifying lap with the median of the drivers' best laps at that track. The median is the middle value when the times are sorted.

```text
quali_gap_pct = 100 × (driver's best qualifying lap / median qualifying lap − 1)
```

For example, 90.9 seconds against a median of 90 seconds gives a gap of +1%. Negative numbers mean the driver was faster than the median. I left missing times blank. When fitting a model, I filled missing inputs with the median from its training races.

## What did the data show?

### Qualifying and finishing position

![Qualifying gaps across 21 rounds, with plots of finishing position, race pace, and retirements](results/figures/features/03_quali_gap_pct.png)

Each dot in the finish-position panel is one driver at one race. Drivers who qualified closer to the front usually finished closer to the front. I checked how often the two rankings agreed using Spearman's rank correlation. A value of 1 would mean exactly the same order. Qualifying gap and finish had a correlation of 0.78 across the 373 entries with both values.

### A closer look at Australia

![Each driver's median race pace and finishing position at the Australian Grand Prix](results/figures/targets/pace_vs_finish.png)

In Australia, Kimi Antonelli's median lap was 83.02 seconds and George Russell's was 83.09. Russell still won, with Antonelli second. That small difference is one reason I looked at lap pace and finishing position separately.

To estimate race pace, I used each driver's median lap after filtering out lap one, pit-in and pit-out laps, and laps containing a caution message. That last check can miss a race lap while a flag stays out. For practice laps, I could follow each warning until the track or sector was clear. In both cases I dropped laps more than 7% slower than the driver's best lap on the same set of tyres. Fuel load, traffic, and tyre age can still affect the laps that make it through.

## How did I predict race pace?

I fitted a linear regression on rounds 3 to 16. It gives each input a weight. The weights are chosen to make the sum of squared errors as small as possible. Using the column names from the data, the fitted equation was

```text
predicted race pace gap (%) = −0.567
                            + 0.102 × fp_longrun_pace
                            + 0.686 × quali_gap_pct
                            + 0.107 × teammate_race_pace_gap
                            + 0.073 × driver_form
```

The answer is a percentage gap from the median race lap. For example, with the other inputs held fixed, qualifying 1 percentage point further behind adds about 0.69 percentage points to the predicted race pace gap.

![Actual and predicted race pace for drivers in rounds 3 to 16](results/figures/models/pace_actual_vs_predicted.png)

I checked one round at a time, fitting the pace model on the other 13. A dot on the diagonal means the prediction matched the measured pace. Across 300 entries, the average error was 0.48 percentage points. When I left qualifying gap out, the error rose to 0.71. Leaving practice pace out changed the error by less than 0.01 percentage points.

## How close were the finish predictions?

I compared the models on the same 253 entries from rounds 3 to 16. These drivers had both a classified finish and a measured race pace. A guess of fifth for a driver who finished eighth is an error of three places.

| How I guessed the finish | Average error in places |
|---|---:|
| Use the starting position | 2.87 |
| Use the grid, recent finishes, and team retirement rate | 2.53 |
| Predict pace first, then use it with the grid and team retirement rate | 2.49 |
| Repeat the last calculation with the driver's measured pace after the race | 2.28 |

Adding predicted pace improved the average error by about 0.04 places over the direct finish model. For the last row I used the lap times the drivers actually set. I could only try that calculation after the race. [Model results](results/tables/finish_model_comparison.csv)

## What would I try next?

I would pick the inputs using earlier races, then predict the next race before looking at the result. In this first check, later rounds could help predict earlier ones. The finish model also learned from pace estimates made using some of the rounds I was checking.

I would also count how many of the three podium drivers I picked and try predicting retirements. The finish-position score only tells me how close I got for drivers with a classified result and a pace estimate.

