# Can practice and qualifying predict an F1 race?

George Russell won in [Australia](results/figures/targets/pace_vs_finish.png), but Kimi Antonelli had the quicker median lap. He took 83.02 seconds to Russell's 83.09.

Was Australia unusual? In **16 of the first 21 races of 2026**, the driver with the quickest median lap won. So I tried predicting lap pace first. Could I beat a simple guess that everyone finishes where they started?

## What exactly am I predicting?

Before the start, I guess how far each driver's typical lap will be above or below the median lap time for the whole field. That's my **predicted race pace gap**. A guess of −1% means 1% quicker than that reference. After the race I can measure it.

```text
measured race pace gap (%) = 100 × (driver's median lap time / race reference time − 1)
```

For the reference, I pool everyone's timed laps and leave out lap one, pit entry and exit laps, and laps with a caution message. For each driver's median, I also [filter out unusually slow laps and runs](data/README.md).

## Why turn seconds into percentages?

Lance Stroll's last-place qualifying lap in Austria (70.363 seconds) was almost 34 seconds quicker than Antonelli's pole lap at Spa (104.361). Sorting by seconds would put Stroll way ahead.

So I *normalized* each driver's best lap by comparing it with the median of everyone's best laps that weekend. Stroll was **4.62% slower** than the Austrian median. Antonelli was **1.76% quicker** than the Spa median.

Did that help? For 438 driver entries I compared the qualifying times with measured race pace gaps using [Spearman's rank correlation](results/tables/feature_target_correlations.csv). A score of 1 means the orders match exactly. I got **0.08 using seconds and 0.87 using percentages**. Within one weekend the order stays the same. The difference shows up when I mix tracks.

Each practice session gets its own reference too. That helps if rain slows everyone down. It can't fix one driver getting a dry lap while another gets a wet one.

## My first model

For Monaco, round 6, I used linear regression on rounds 1–5 to [fit these four weights](results/walk_forward/results.json).

```text
predicted race pace gap (%) = 0.280
                            + 0.421 × practice gap (%)
                            + 0.744 × qualifying gap (%)
                            + 0.121 × gap to teammate (seconds per lap)
                            + 0.013 × average finish (places)
```

I gave longer practice runs and second practice (FP2) more weight. The last two inputs use the previous five races, with recent ones counting more. Missing inputs get the median from earlier races.

![Monaco pace gaps for 16 classified drivers. I predicted 11 would beat the reference time. Eight did.](results/walk_forward/race_pace_distribution.png)

Of the 16 classified drivers, I correctly picked Antonelli and Lewis Hamilton as the two more than 2% quicker than the reference. For Antonelli I guessed −2.42%. His median of 76.6335 seconds against 78.818 gave **−2.77%**, a miss of 0.35 percentage points. I was too optimistic about the rest of the field. I expected 11 drivers to beat the reference. Eight did.

I refitted before each race through round 16, always using earlier races. I scored 199 entries with both a measured pace and a classified finish. Rounds 17–21 only go into the season comparisons.

Guessing the starting grid missed the finish by **2.90 places** on average. A second regression using the grid and the team's past retirement rate missed by **2.70**. Adding predicted pace cut that to **2.50**.

For [podium picks](results/walk_forward/report.md#what-about-the-whole-grid), the grid still won. The first three starters took 21 of 33 podium spots. My picks got 20.

## Is anyone sandbagging?

There's a joke online that Ferrari goes “gogogo” on Friday and “nonono” on Sunday. Does Ferrari usually fade, or could other teams be hiding their speed in practice?

I calculated the change for each driver, then took the median across teammates. I used anyone with both times, even if they later retired.

```text
weekend change (percentage points) = practice gap (%) − measured race gap (%)
```

At Monaco, Ferrari went from −2.72% in practice to −2.27% in the race. That's **−0.45 points**, just what the joke predicts. A positive change means a team looked quicker on race day.

I only know that change **after** the race. My pre-race input, `practice_race_gap`, averages the team's changes from the [previous five rounds](results/figures/features/ferrari_practice_race_gap.png). I needed at least two earlier results and weighted recent ones more.

### Who actually moved up?

Ferrari looked quicker in practice 10 times and quicker in the race 11 times. Then I spotted something odd. **All 11 teams had a negative change at Monaco.** How could everyone lose ground?

Practice and the race have different reference times. My practice formula also pulls short runs closer to the median. So I ranked teams by pace twice each weekend, using the same drivers both times. Ferrari was **first in both lists** at Monaco.

![Practice-to-race changes and pace ranks for all 11 teams. Mercedes moved up 11 times and down twice. Aston Martin moved up zero times and down 17.](results/walk_forward/team_pace.png)

The chart uses all practice sessions. McLaren has 20 weekends because neither car started in China.

Since the joke says *Friday*, I tried just Friday practice on the 19 weekends with a Sunday race. Ferrari moved up five times, stayed put eight times and dropped six times. **Red Bull moved up 11 times and down three. Mercedes moved up nine times and down once.**

The biggest jump was McLaren at Spa, from 11th in practice to fourth in race pace. I checked the timestamps. [Three timed laps](data/csv/tables/fact_laps.csv#L28412) in Lando Norris's last FP2 run all started **after the [chequered flag](data/csv/tables/fact_race_control.csv#L3932)**. Leaving out runs like that changed McLaren's practice rank to fifth. A seven-place jump shrank to one.

I'd look at Mercedes and Red Bull again, but [these comparisons](results/walk_forward/team_weekends.csv) can't tell me whether anyone held back on purpose. Fuel loads and tyre choices could change the order too.

### Did knowing a team's history help?

I added `practice_race_gap` as a fifth input and refitted all the weights, keeping the original practice data and the same 199 entries. To check **calibration**, I fitted a line through measured gaps versus predictions. A slope of 1 means drivers I put a point apart really were a point apart on average.

| Rounds 6–16 | Four inputs | With team history |
|---|---:|---:|
| Average size of a pace miss (percentage points) | 0.413 | 0.415 |
| Average prediction minus measured gap (percentage points) | +0.072 | +0.099 |
| Calibration slope | 0.912 | 0.900 |
| Average finish miss (places) | 2.499 | 2.497 |

Take the [42 entries](results/walk_forward/report.md#where-did-the-predictions-change) I thought would be more than 1% slow. I guessed +1.88% on average. They averaged +1.55% on track. Team history pushed my guess to +1.93%, even farther away.

Why didn't it help? The team gap lined up closely with my original predictions (rank correlation −0.88) but barely at all with [how far off I was in either direction](results/walk_forward/report.md#where-did-the-predictions-change) (−0.05). It mostly told me which cars I already thought were quick.

**I'd keep the four inputs.** Both models guessed a bit too slow, and the fifth input made that worse. I even [reran both models without the late practice runs](results/walk_forward/report.md#what-if-i-leave-out-late-practice-runs). That changed my opinion of McLaren's weekend at Spa a lot more than it changed my predictions.

## What I'd try next

I chose the four-input model after seeing this season's results. I'd freeze it and write down my picks before each race next season. Can I still beat the grid by 0.40 places on average?

- **Could tyres explain the Friday pattern?** I'd match Friday runs by length, tyre compound and tyre age. Would Mercedes and Red Bull still move up more often than Ferrari? Fuel loads would remain a guess.
- **When should I pick fourth over third?** In 9 of 11 races my podium picks matched the grid. At Monaco I picked Leclerc over Hamilton. Hamilton finished second and Leclerc retired. I'd try predicting each head-to-head result and ranking drivers by wins against their rivals.
- **How sure am I about the podium?** I'd use past pace errors to try out different finishing orders. If a driver makes the top three in 60% of my tries, do similar picks come through six times out of ten?
- **Where do quick cars get stuck?** I'd check past races at each track. When a faster car starts behind, how often does it pass on track, get ahead in the pits or stay stuck? I'd check safety car laps separately.
- **Can I see a breakdown coming?** My [retirement rule](results/walk_forward/report.md#what-about-the-whole-grid) caught just 3 of 50 retirements. A crash tells me little about the engine. I'd use race reports to separate crashes from breakdowns and see which problems repeat within a team.
- **How much difference does the car make?** Liam Lawson went from RB to [Red Bull for three races](data/csv/tables/fact_session_results.csv#L731) and back. I'd compare his pace with both teammates, then look for more switches since three races is a tiny sample.

---

I used [61,996 laps from 105 sessions](data/README.md) through Las Vegas. Results came from Jolpica through FastF1, and practice times, tyre data and race-control messages came from OpenF1. Run `make report` to rebuild the model comparison and team chart.
