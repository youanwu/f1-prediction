# Data snapshot

The notebooks and scripts use the CSV files in this folder. Each row in the model input table represents one driver in one race.

```text
csv/tables/          races, drivers, teams, laps, and pit stops
csv/lap_summaries/   practice runs and race pace used by make features
csv/targets/r01/     laps and results used for the Australian GP plots
features/            model inputs and the settings used to build them
```

## Coverage

- 2026 season, Rounds 1–21
- 105 complete sessions
- 61,996 lap rows
- 1,183 result rows
- 860 pit-stop rows
- 8,476 stint rows
- 10,443 weather rows
- 9,723 race-control rows

The feature matrix has 462 driver-race rows.

## Files used in the report

The model reads [race_model_frame.csv](features/race_model_frame.csv). The table includes both pre-race inputs and results known after the race, so the model names the input columns it uses. The [feature list](features/feature_catalog.csv) describes each input and when it becomes available.

Run `make features` from the repository root to rebuild the model table. It combines the two saved lap summaries below with qualifying results, race results, and pit stops. You can change the number of past races to include or the practice session weights in [features.yaml](../configs/features.yaml).

| Saved summary | What one row means | When it is available |
|---|---|---|
| [Practice stints](csv/lap_summaries/practice_stints.csv) | One run on a set of tyres, with the number of laps kept and the median lap gap compared with that practice session. | Before the race |
| [Race pace](csv/lap_summaries/race_pace.csv) | One driver in one race, with the number of laps kept, the median lap in seconds, and the median gap compared with the race. | After the race. Only earlier races supply the teammate input. |

The gaps in these two files are fractions. A gap of `0.01` means 1% slower than the session median. To prepare the summaries I removed lap one, pit-in and pit-out laps, and laps affected by the flag check. For practice I used the time from a warning to the next clear signal for that sector or track. For races I used the time of the warning itself. I took the session median at this point, then dropped laps more than 7% slower than the driver's best in that stint. In practice I also dropped a one- or two-lap stint if its median was over 10% slower than the session median. In the race I applied this last check only when a single lap remained in the stint.

`make data` downloads extra race and qualifying files to `data/raw/`. The data used in the report came from FastF1, Jolpica, and OpenF1. [FastF1 documentation](https://docs.fastf1.dev/) · [Jolpica](https://github.com/jolpica/jolpica-f1) · [OpenF1 documentation](https://openf1.org/)
