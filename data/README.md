# Data snapshot

This folder is a CSV-only snapshot for the notebooks and analysis scripts.

```text
csv/tables/          processed race tables
csv/targets/r01/     R1 targets, clean race laps, pit summary
features/            driver-race feature matrix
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

## Files

`csv/tables/` contains the main star-schema tables as CSV. `csv/targets/r01/`
contains the R1 race-target table and the clean laps used for the target
figures. `features/race_model_frame.csv` is the table read by the notebooks and
models.

Raw HTTP caches and raw FastF1 downloads are not included. `make data`
downloads raw FastF1 race/qualifying CSV files into `data/raw/`; the processed
snapshot here is already included.
