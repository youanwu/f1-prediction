# Data snapshot

This directory contains a static, reproducible snapshot used by the notebooks
and models.

```text
processed/          19 star-schema tables in Parquet
catalog/f1.duckdb   DuckDB catalog and views
features/           driver-race feature matrix (Parquet + CSV)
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

Raw HTTP caches are deliberately not included. The fetch scripts rebuild the
raw/interim/processed layers from the public sources:

- FastF1 Ergast client / Jolpica
- OpenF1

## Regenerate

```bash
make data
make enrich
make features
```

`data/raw/` is created by the fetch scripts and is not part of the committed
snapshot.
