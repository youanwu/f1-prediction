# Can practice and qualifying predict an F1 race?

To me, one of the most interesting things about Formula 1 is how much you can tell about a race just by looking at the starting grid. We seldom see a driver start near the back and make it to the podium. (I know, except for Max Verstappen.) I checked the first 21 races of 2026. Only **3 of the 63 podium spots** went to drivers who started 12th or lower. Sure enough, Verstappen was one of them. He started 21st in São Paulo and finished second.

The starting order depends largely on qualifying, where the drivers go all out to get every bit of speed they can out of their cars for a lap or two. That's quite different from keeping up a good pace over a long run on the same set of tires. Even if a driver qualifies on the front row, how long can he stay there if he can't keep up with the cars behind him?

So there are two things I'd like to predict. How well will each driver do in qualifying? And how quick will he be over a long run?

I decided to work on the second question first. Although the drivers practice both their qualifying pace and their long runs, I had a lot more data to work with for the races. I counted 24,524 timed race laps, compared with 6,435 in qualifying.

I still had to be careful about using race pace to predict the finishing order. The driver with the quickest median lap won **16 of the 21 races**. In Australia, though, Kimi Antonelli's median lap was 83.02 seconds and George Russell's was 83.09. Russell won. I'll come back to what happened between the two of them.

## Which laps did I count?

In Australia, Russell took 92.69 seconds to finish his first lap and 85.01 to finish his second. That's almost eight seconds quicker! Then again, he started the first lap from a standstill.

So I left out the first lap for everyone. I also skipped laps going into or coming out of the pits and laps with a caution message. That last check can miss later laps if the caution stays in effect.

For each race, I put everyone's remaining laps together and took the median as my reference time. For each driver's own median, I also dropped unusually slow laps, including any that took over 7% longer than his best lap on that set of tires.

In the end, I used **19,757 of the 24,524 timed race laps**. Almost one in five didn't count.

## What exactly am I predicting?

I use a driver's median lap time to represent a typical lap. Before the race starts, I try to predict by what percentage each driver's typical lap will be quicker or slower than the reference. I call that my **predicted race pace gap**. A prediction of −1% means 1% quicker, or 79.2 seconds if the reference turns out to be 80 seconds. After the race I can measure the gap and see how close I came.

```text
measured race pace gap (%) = 100 × (driver's median lap time / race reference time − 1)
```

## Why I used percentages

When I put all 21 races together and sorted the drivers by their median lap times, I noticed something funny. Lance Stroll had the slowest median lap I could measure in Austria (75.35 seconds). He still came out more than 34 seconds a lap quicker than Antonelli, who had the quickest median lap at Spa (109.89 seconds)!

Now suppose I wanted to compare Antonelli with himself. Relative to the rest of the field, was he quicker in Austria or at Spa?

| Race | Antonelli's median lap | Race reference time | Race pace gap |
|---|---:|---:|---:|
| Austria | 71.71 s | 72.88 s | −1.61% |
| Spa | 109.89 s | 111.82 s | −1.73% |

I could have just subtracted the two times in each row. But a second is **1.37%** of the reference lap in Austria and only **0.89%** at Spa. So I divided the difference by each race's reference time and expressed it as a percentage. That's what I mean by *normalizing* the lap times.

It took Antonelli about 38 seconds longer to get around Spa, but relative to the field he was actually a little quicker there. I was surprised at how close his two percentages were.

![The same drivers' median race laps in seconds and as percentage gaps at four tracks. Antonelli's laps in Austria and at Spa are 38 seconds apart, but his gaps are only 0.12 percentage points apart.](results/walk_forward/normalized_gaps.png)

On the left I could tell which of the four tracks a driver was on just from his lap time. On the right the drivers are still in exactly the same order within each race, but now I can compare how closely they were grouped. The middle half of the field was spread over **2.58 percentage points in Austria** and only **1.16 at Monza**.

I did wonder why the dark line in each box on the right didn't always fall at zero. That line marks the median of the drivers' gaps, so each driver counts once. For the race reference, each lap counts once. A driver with 60 laps has three times as much say in it as one with 20.

I used the same idea for practice and qualifying, each with its own reference time. For instance, I compared each practice run with the median lap time for that particular session. That helps when I compare long runs from a dry Friday morning with ones from a wet afternoon. It doesn't help much if one driver goes out just before it rains and his teammate goes out just after.

## What I knew before the race

If two drivers were equally quick in practice, I'd still want to know how they qualified, how they'd been doing lately and how each compared with his teammate in a similar car. I started with four inputs, or *features*. With one row for each driver at each race, I had 462 rows.

| Input | How I calculated it | When I knew it |
|---|---|---|
| Practice gap (`fp_longrun_pace`) | Combined runs from all available practice sessions, each measured against its session median (%) | After practice |
| Qualifying gap (`quali_gap_pct`) | Compared the driver's best lap with the median of everyone's best laps (%) | After qualifying |
| Gap to teammate (`teammate_race_pace_gap`) | Averaged the driver's median race lap time minus his teammate's for races with this team (seconds per lap) | Before the weekend |
| Recent finishes (`driver_form`) | Averaged the driver's classified finishing positions | Before the weekend |

For the last two, I looked back five rounds and needed at least two results. A result from four races ago counted half as much as one from the last race. I filled in missing values with the median for that input from the training races.

### How much should one practice run count?

I'd be more convinced a driver could keep up a certain pace if he did it for ten laps than if he did it for two. I still wanted to use the shorter runs, especially on weekends with only one practice session.

For a run with `n` clean laps, I used `w = n / (n + 5)`. That's 0.29 for two laps and 0.67 for ten. I used it twice, first to pull the gaps for shorter runs closer to zero and then to give longer runs more weight in the average.

```text
adjusted gap = w × run's median gap
weight in the average = w × session weight
```

I expected more race preparation in the second practice session (FP2), so I chose a weight of 1 for FP2 and 0.5 each for FP1 and FP3. That way five laps in FP2 counted twice as much as five laps in FP1.

### How much could one fast lap tell me about a long run?

I had 438 entries with both a qualifying time and a measured race pace gap. I ranked them twice, once by qualifying time and once by race pace gap. When I compared the two lists, Spearman's rank correlation was only **0.08**. When I used qualifying gaps in percentages instead of lap times in seconds, it went up to **0.87**.

I also had practice data for 437 of those entries. I thought practice would have an advantage since I actually got to see the drivers do long runs. But for those same 437 entries, the rank correlation with race pace was **0.64 for practice and 0.87 for qualifying**. That made me curious how much each would help when I put them in the same model.

> I calculated [Spearman's rank correlation](https://www.itl.nist.gov/div898/software/dataplot/refman2/ch2/rankcorr.pdf) by taking the ordinary correlation between the two lists of ranks. If two drivers tied for second, I gave each a rank of 2.5, halfway between second and third. A correlation of +1 means the orders match exactly, and −1 means they're reversed.

## My first model

I used linear regression to put the four inputs together. The linear regression gives me a fitted coefficient for each input. 

Before I looked at the weights, I wanted to see how well each input lined up with the race pace I actually measured.

![Actual race pace gaps measured from lap times at 21 races. Qualifying and recent finishes show the clearest trends. Colapinto's race gap in Hungary was +1.18% despite his unusually quick practice runs.](results/walk_forward/actual_race_pace_by_input.png)

Each blue dot is one driver at one race. Its height is the gap I measured from his race laps. I could do that for 446 of the 462 entries across all 21 races. If I was missing an input, I left that dot out of that graph. That's why the number of dots (*n*) varies. The Greek letter ρ stands for Spearman's rank correlation.

I had both practice and race gaps for 445 entries. I sorted them from quickest to slowest in practice and split them into five groups of 89. Each orange diamond in the first graph shows one group's median practice gap and median race pace gap. The quickest fifth in practice had a median race gap of **−1.16%**. For the slowest fifth it was **+1.74%**. I did the same thing for the other three inputs. The upward trend was even clearer for qualifying and recent finishes.

The dot way off to the left in the practice graph made me check my numbers. Franco Colapinto's practice gap in Hungary was **−4.52%**. In the race, his median over 60 clean laps was 87.25 seconds, compared with the race reference of 86.23. That's why the dot farthest to the left ended up above zero, at **+1.18%**.

I could hardly see a pattern for the gap to a teammate. Look at the two dots I marked for Spa. Lando Norris and Fernando Alonso had both been about 0.12 seconds a lap quicker than their teammates, so one dot is almost directly above the other. In the race, Norris was **0.96% quicker** than the reference and Alonso was **3.56% slower**. Knowing how Alonso compared with the other Aston Martin told me very little about how he'd compare with a McLaren.

### My first prediction at Monaco

Monaco was round 6. To make my predictions I went back to what I knew before the race. I had 103 rows from rounds 1–5, one for each driver at each race where I could measure his pace. Fitting the model to all 103 gave me this equation.

```text
predicted race pace gap (%) = 0.280
                            + 0.421 × practice gap (%)
                            + 0.744 × qualifying gap (%)
                            + 0.121 × gap to teammate (seconds per lap)
                            + 0.013 × average finish (places)
```

What does 0.744 mean? If two drivers were a percentage point apart in qualifying and matched on the other three inputs, I'd expect them to be about three quarters of a point apart in race pace.

When I put Antonelli's numbers into this equation, I got −2.42%. His median lap turned out to be 76.6335 seconds against a reference of 78.818 seconds. That gave him an actual gap of **−2.77%**, so I was off by 0.35 percentage points.

![Predicted and measured race pace gaps for 21 drivers at Monaco. I expected 13 to beat the reference time, and 10 did.](results/walk_forward/monaco_pace.png)

I expected 13 of the 21 drivers to beat the reference time, and only 10 did. I did manage to pick all three who were more than 2% quicker, including Charles Leclerc. He retired, but he'd already driven enough laps for me to measure his pace.

For round 7, I added the 21 rows from Monaco to the 103 I already had and worked out the weights again. I kept **every earlier race** each time I did this. The five-race limit only applied to calculating recent finishes and the gap to a teammate.

From Monaco through Las Vegas, I could check **343 predictions** against actual race pace. My average miss was **0.558 percentage points**.

### Did the weights settle down?

I figured the more races I had, the less the weights in my equation would change. So I plotted the four coefficients I used to predict each race, starting with Monaco.

Take Spa, round 10. I used 189 rows from rounds 1–9 to work out the equation for Spa. Adding the 21 rows from Spa gave me 210 for round 11. The weight for qualifying went up just a little, from 0.718 to 0.736.

![Weights used before each race from rounds 6 to 21. After São Paulo the qualifying weight fell from 0.70 to 0.44, the practice weight rose from 0.17 to 0.40 and the weight for recent finishes nearly doubled.](results/walk_forward/pre_race_coefficients.png)

From Monaco all the way to São Paulo, the weight for qualifying stayed between about **0.70 and 0.75**. Over the same stretch, the weight for practice fell from 0.42 to 0.17. The weight for the gap to a teammate bounced around a bit. The one for recent finishes settled around 0.05 to 0.06 from rounds 12 through 20.

By then I had 404 rows. How much difference could another 21 make?

Quite a bit, it turned out. When I added São Paulo, **three of the four weights changed more than they had after any other race**. Going into São Paulo, a one-point gap in qualifying counted about four times as much as a one-point gap in practice. By Las Vegas they counted almost the same! The weight for recent finishes nearly doubled, too.

Remember the two dots way off to the right in the qualifying graph? One was Gabriel Bortoleto in São Paulo. He was 12.62% slower than the qualifying median, but only 0.87% slower than the race reference. I left out just his São Paulo result and worked out the equation for Las Vegas again. The weight for qualifying went from **0.44 to 0.58**.

The other dot was Oliver Bearman in Las Vegas. His best qualifying lap was 13.51% slower than the median. I wondered if it had rained both times. Bortoleto had been on wet tires in São Paulo, but the weather records showed no rain during qualifying in Las Vegas.

Would leaving out Bortoleto's result have helped me predict Bearman's race pace? My original prediction was 6.72% slower than the race reference. Without Bortoleto's result, I'd have said 8.47%. Bearman was only **0.50% slower**! I was way off both times, but my original prediction was closer. For the other 20 drivers, leaving out that one result changed my average miss by less than 0.01 percentage points.

### Which of the four inputs helped the most?

The practice scatterplot convinced me that quick drivers in practice tended to be quick in the race. But if I already knew how they'd qualified and how they'd been finishing lately, how much more could practice tell me? I left out one input at a time and predicted the 16 races in order again.

| Input left out | None | Practice | Qualifying | Teammate gap | Recent finishes |
|---|---:|---:|---:|---:|---:|
| Average miss (percentage points) | 0.558 | 0.552 | 0.724 | 0.561 | 0.595 |

Leaving out qualifying hurt the most. Leaving out the gap to a teammate barely made a difference. And even though I'd seen the drivers do long runs in practice, my predictions actually got a little closer when I left practice out!

Come to think of it, maybe I shouldn't have been so surprised about qualifying. It largely decides who starts up front, and in **19 of the 21 races** the winner started on the front row. How often did the driver with the quickest median lap start there? **17 times.** Starting up front might help a driver stay out of traffic. Then again, maybe the same speed that got him onto the front row showed up again in the race. A quick lap in practice doesn't earn you a better spot on the grid, so I was impressed that the rank correlation between practice and race pace was still **0.64**. Practice just told me very little extra once I knew the other three inputs.

## Is anyone sandbagging?

After seeing how little practice helped my predictions, I thought of a joke I saw online about Ferrari going “gogogo” on Friday and “nonono” on Sunday.

If Ferrari is quicker than Mercedes in practice and Mercedes is quicker in the race, it's easy to say Ferrari had a bad Sunday. But what if Mercedes had that speed all along and just didn't show it on Friday? Hiding your pace on purpose is called *sandbagging*. I wondered how often the order changed and whether the same teams kept moving up.

I started with the weighted practice gap from my first model. I subtracted each driver's race pace gap from his practice gap and took the median for each team. A positive number meant the team looked quicker relative to the field in the race.

At Monaco, Ferrari went from −2.72% in practice to −2.27% in the race. That came out to −0.45 percentage points, just what I'd expect from the joke. Then I noticed that **all 11 teams had a negative number**. How could everybody have fallen behind everybody else?

I'd used different reference times for practice and the race, and I'd pulled the gaps for short practice runs closer to zero. When I checked the rankings instead, Ferrari was first both times!

### Comparing long runs in Madrid

Since I was comparing cars at the same track, I could go back to seconds and see how much quicker each team got as well as how many places it gained or lost.

I used **all available practice sessions**, even when they weren't on Friday. This time I required at least five clean laps on one set of tires. I left out pit laps, laps affected by cautions and laps starting at or after the recorded checkered flag.

I took each driver's median lap time and then the median across teammates. I ranked the teams twice, using only drivers I could time in both practice and the race. Sometimes that left me with just one driver on a team or fewer than 11 teams to compare.

| Madrid, round 14 | Practice lap | Race lap | Seconds gained per lap | Pace rank |
|---|---:|---:|---:|---:|
| Ferrari | 99.665 s | 99.577 s | 0.088 | 3rd → 5th |
| Mercedes | 99.978 s | 98.187 s | 1.791 | 5th → 1st |
| Red Bull | 101.008 s | 98.673 s | 2.335 | 9th → 3rd |

Ferrari actually got quicker on Sunday, by 0.088 seconds a lap. The trouble was that Mercedes found almost 1.8 seconds and Red Bull found more than two. Ferrari dropped from third to fifth, while Red Bull went all the way from ninth to third.

In Las Vegas, Ferrari and Mercedes both got quicker again, only this time Ferrari went from sixth to second and Mercedes slipped from first to third. Which weekend was more typical?

### How often did each team move up?

![Places gained from practice to race pace for all 11 teams. Red Bull moved up on 13 of 18 weekends, Mercedes on 11 of 20 and Ferrari on 5 of 19.](results/walk_forward/team_pace.png)

Red Bull moved up on 13 of 18 weekends, Mercedes on 11 of 20 and Ferrari on only 5 of 19. But Mercedes' eight-place jump at Monaco, for example, came from Antonelli alone. Russell didn't have a practice run that met my five-lap rule.

To make the comparison fairer, I counted again using the same weekends for all three teams, then required times for all six drivers.

| Weekends when the team moved up | Ferrari | Mercedes | Red Bull |
|---|---:|---:|---:|
| Same 16 weekends with times for all three teams | 4 | 11 | 11 |
| Same 11 weekends with times for all six drivers | 3 | 7 | 8 |

Then it occurred to me that you can't move up if you're already first. Ferrari was quickest in practice on five of those 16 weekends, and Mercedes and Red Bull on two each. That left Ferrari with **4 gains in 11 chances**, compared with **11 in 14** for each of the other two.

There was one part of the joke I still wasn't convinced about. Ferrari moved up only 5 times in 19 weekends, but they also dropped back only 6 times. The other eight times they stayed right where they were.

When I included shorter runs and used the model's practice weights, I could compare all 21 weekends. Ferrari moved up eight times and down five, Mercedes up 11 and down two, and Red Bull up ten and down three.

McLaren at Spa almost fooled me. They seemed to have jumped from 11th in practice to fourth in the race, until I saw that three timed laps in Lando Norris's last FP2 run started **after the checkered flag**. Leaving out runs like that put McLaren fifth in practice. A seven-place improvement was down to one. I left those runs out of the pace models here too.

So I'd say Mercedes and Red Bull often moved up, but I wouldn't say Ferrari usually fell back. As for sandbagging, lap times alone can't tell me what a team intended to do. Fuel loads, tires, traffic and weather could all change the order too.

### Did knowing a team's history help?

If Mercedes and Ferrari were equally quick in practice, should I give Mercedes a little more credit based on what I'd seen in earlier races?

I could only measure a team's improvement **after the race**. Before the next race, though, I could look back at the team's changes in percentage points, like Ferrari's −0.45 at Monaco. I averaged those changes over the previous five rounds. I needed at least two results and used the same weights as for recent finishes. I kept this weekend's practice gap in the model and added the team's average as a fifth input, `practice_race_gap`.

Over the 19 rounds with enough history, Mercedes was the only team with a positive average for this input, **+0.13 percentage points**. Ferrari averaged **−0.06**.

I tried the same idea two more ways. In place of the percentage gap I used either **seconds gained per lap** or **places gained** from the long runs. Going from third to first counted as a gain of two places.

I tested all four versions on the same 343 entries. Before each race, I fitted each model using all the earlier races. Besides checking how far off I was, I kept track of whether I tended to predict the drivers would be too quick or too slow. A positive *bias* means I expected them to be slower than they were.

To check **calibration**, I looked at how far apart I put the drivers. A slope of 1 would mean I got the differences right on average. With a slope of 0.761, a difference of one percentage point in my predictions corresponded to only about 0.76 points in the race.

| Fifth input | Average miss (points) | Bias (points) | Calibration slope |
|---|---:|---:|---:|
| None | 0.558 | +0.068 | 0.761 |
| Earlier gap changes (`practice_race_gap`) | 0.545 | +0.074 | 0.788 |
| Earlier seconds gained | 0.566 | +0.020 | 0.756 |
| Earlier places gained | 0.568 | +0.068 | 0.759 |

Of the three ideas, the one I had the most confidence in was counting places gained. It gave me the largest average error. Using seconds gained reduced the bias the most, while `practice_race_gap` gave me the smallest average error and brought the slope a little closer to 1. I was still putting the drivers too far apart.

With `practice_race_gap`, my average miss got smaller for **7 of the 11 teams** and in **9 of the 16 races**. But what if I'd finished this project two races earlier? Through round 19, my average error was 0.462 points with four inputs and 0.463 with `practice_race_gap`. **The entire lead came in the last two races.** I'd like to see a few more races before I say the extra input really helps.

### Did I give Mercedes enough credit?

The weight on `practice_race_gap` came out negative all 16 times. So if two drivers were even on the other four inputs, I always predicted a quicker race pace for the one whose team usually gained more from practice to the race.

Take Antonelli in Madrid. His practice gap was −1.20%. Over the previous five races (rounds 9–13), Mercedes' average gain from practice to the race was **0.33 percentage points**. How much credit did my model give Mercedes for that? The weight was −0.19, so that part of the equation made my prediction about 0.06 points quicker.

My first model predicted Antonelli would be 1.43% quicker than the race reference. With Mercedes' history, I got 1.49%. He was actually **1.53% quicker**.

So did that work for Mercedes in general? Across 31 predictions, I went from guessing Mercedes would be 0.047 points too slow on average to just 0.007. But a guess that's too slow one week can cancel out one that's too quick the next. When I counted how far off I was either way, my average miss actually went up a little, from **0.383 to 0.391** points.

## Where did Russell gain time in Australia?

I still wanted to know how Russell beat Antonelli when Antonelli had the quicker median lap. When I added up their lap times, the lap that caught my eye was one I'd left out of my pace calculation.

At the end of lap 11, Russell was 1.909 seconds ahead. Both drivers pitted under a virtual safety car on lap 12. By the time they finished that lap, Russell's lead had grown to 5.651 seconds.

Russell's recorded stop took 17.794 seconds and Antonelli's took 20.985. The **3.191-second difference** was bigger than Russell's **2.974-second winning margin**. I was tempted to say Antonelli lost the race getting his tires changed, but my data doesn't tell me how much of either stop was actually spent changing tires.

There's also the question of *when* to stop. If you're stuck behind another car, you might pit a lap earlier and use your fresh tires to get ahead by the time the other driver comes out of the pits. That's an **undercut**. If the new tires take a while to warm up, staying out an extra lap might work better. That's an **overcut**. And sometimes you're just lucky. If a safety car comes out right before you were going to pit anyway, you lose less time because everybody else has to slow down.

So even if I could predict both drivers' typical laps exactly, I'd still be missing some of the laps that mattered most to the result.

## What I'd try next

I'd like to keep the four-input model and the one with `practice_race_gap` just as they are and write down their predictions before each race next season. I'm curious to see whether that fifth input keeps helping.

- **Tires in practice.** If I compared runs of similar length on tires of the same compound and age, would Mercedes and Red Bull still move up more often than Ferrari?
- **Long-distance pace in different tires.** If we include tires in both the features and the dependent variable, can we improve the model?
- **Third or fourth?** In a separate study of rounds 6–16, my podium picks matched the first three on the grid nine times. At Monaco I picked Leclerc, who started fourth, over Hamilton, who started third. Hamilton finished second and Leclerc retired. I'd like to try predicting who beats whom, then use those comparisons to rank the field.
- **Chances of making the podium.** I'd use my past errors in predicting pace to try out different finishing orders. If I give a driver a 60% chance of making the podium, do picks like that work out about six times out of ten?
- **Getting stuck behind a slower car.** I'd look at past races at each track to see how often a quicker car got by on the track, got ahead in the pits or stayed behind. I'd check safety car laps separately.
- **Predicting retirements.** Flagging cars whose teams had a recent retirement rate of at least 50% caught only 3 of 50 retirements. A crash last week tells me very little about whether an engine will fail this week. I'd use race reports to separate crashes from breakdowns and see which problems repeat within a team.
- **How much difference does the car make?** Liam Lawson went from RB to Red Bull for three races and then back to RB. I'd compare his pace with his teammate's in each car. Three races is a pretty small sample, so I'd look for other drivers who switched teams too.

---

I used 61,996 lap records from 105 sessions through Las Vegas. I got the results and pit stop times from Jolpica through FastF1, and the practice times, tire data and race control messages from OpenF1.
