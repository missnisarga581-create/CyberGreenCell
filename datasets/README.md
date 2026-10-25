# GreenCell test datasets (SYNTHETIC)

**These files are simulated, not real operator measurements.** Do not present them as field data. Use them to test the app and demonstrate behaviour; use real public datasets (Telecom Italia, ITU 5G energy challenge) for evidence.

Format: `time, cell, load` (hourly or finer, load = % of cell capacity). Regenerate with `python make_datasets.py` (fixed seeds, so output is reproducible).

| File | Purpose | Expected |
|---|---|---|
| synthetic_normal_28d.csv | Baseline realistic network: 9 site types, weekday/weekend pattern, a Monday holiday (26 Jan) and an evening crowd event (30 Jan). | runs |
| synthetic_daytime_heavy.csv | Office + campus sites: busy by day, quiet at night. Savings can only come from the night hours. | runs |
| synthetic_always_busy.csv | Heavily loaded, nearly flat traffic all day. Expect almost nothing to sleep: the optimizer must NOT force savings. | runs |
| synthetic_bursty_noisy.csv | High noise and random traffic bursts. Stresses the forecaster and the safety guardrail. | runs |
| synthetic_dirty_data.csv | Missing rows, empty values, duplicates, negatives, values above 100, shuffled order. Expect warnings but a successful run. | runs |
| synthetic_15min_resolution.csv | 15-minute data. Expect automatic resampling to hourly. | runs |
| synthetic_starts_midweek_35d.csv | 35 days starting on a Wednesday. Expect the loader to skip ahead to the first Monday and still find 28 days. | runs |
| synthetic_15_cells.csv | 15 sites in the file (6 are very quiet rural sites). Expect the 9 busiest to be used. | runs |
| invalid_too_short_10d.csv | Only 10 days. Expect a clear error asking for 28 days starting on a Monday. | clear error: 28 days |
| invalid_midweek_28d.csv | Exactly 28 days but starting on a Tuesday. Expect a clear error (no full 28 days from a Monday). | clear error: 28 days |
| invalid_only_5_cells.csv | Only 5 sites. Expect a clear error that at least 9 are needed. | clear error: at least 9 |
| invalid_wrong_columns.csv | Columns are timestamp, site, value instead of time, cell, load. Expect a clear error naming the missing columns. | clear error: missing column |

Run all checks: `python run_tests.py`
