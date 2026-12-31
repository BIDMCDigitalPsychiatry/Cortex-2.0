# GPS: clinical weeks and daily survey dates

Two workflows use GPS in production. They share one implementation and keep two policies.

| Workflow | Asks for | Command | Profile |
|---|---|---|---|
| Weekly clinical | the assessment date and the six UTC dates before it | `workflows/run_gps_clinical_weekly_features_checkpointed.py` or `build_gps_clinical_weekly_features.py` | `configs/gps/clinical_weekly_v1.yaml` |
| Daily survey (EMA) | the UTC date of each survey | `workflows/build_daily_ema_gps_features.py` | `configs/gps/daily_ema_v1.yaml` |

| Page | Contents |
|---|---|
| [methods.md](methods.md) | Rules from source rows to weekly figures, time, support, quality, memory |
| [field_dictionary.md](field_dictionary.md) | Every table and field, with unit and null rule |
| [configuration.md](configuration.md) | Every setting of both profiles |
| [migration.md](migration.md) | Changes, restart, reuse and rollback |
| [../shared_processing.md](../shared_processing.md) | The code that all three sensors share |

## The two policies

Taken from the builders at commit `555bce2`. Differences are intended and are kept.

| | Weekly clinical | Daily survey |
|---|---|---|
| Days | UTC dates, offsets −6 to 0, `[00:00, 24:00)` in UTC ms | UTC date of the survey, `[00:00, 24:00)` in UTC ms |
| Different fixes at one time | the first in source order counts | the first after the sort of the earlier daily cache, exact repeats removed. See [migration.md](migration.md#different-fixes-at-one-time) |
| Invalid fixes | left out: missing field, coordinates out of range, accuracy ≤ 0, repeated time, in this precedence | only missing coordinates and repeated times are left out. **Out-of-range fixes stay in** and are counted |
| `n_raw_rows` | every row of the day | rows after exact repeats |
| Supported interval | two consecutive fixes of one day at most 60,000 ms apart | the same |
| Too fast | above 1,000 km/h: the time counts, the distance does not | the same |
| Denominator of support | the whole UTC day, 86,400,000 ms | the same |
| Places | of the whole window, multiplier **1.0** | of the single day, multiplier **2.0** |
| Trips | from one stay of 10 minutes to the next; smoothed at observed times | none |
| Trip dates | New York calendar (`trips.allocation_timezone`) | – |
| Reference places and home | the person's retrospective reference, multiplier 1.0 | the same |
| Eligible entropy | 6 h supported time in the day and a place | the same |
| Repeated request for a date | each window keeps its own row | the first survey row of a date counts |
| File that cannot be read | the person has no result | left out and counted |
| Aggregation | mean and median over days with a value, each day once; pooled figures from pooled time; trip sums need one value | none |

The accelerometer and ambient light keep their days from 04:00 local time. GPS does not use them.

## Run it

Without arguments the commands use the folders they always had. Every path can be given:

```bash
PYTHONPATH=src python workflows/build_gps_clinical_weekly_features.py \
  --requested-days days.parquet --assessments assessments.csv \
  --inventory gps_files.parquet --references references/ --output-dir out/
```

| Option | Effect |
|---|---|
| `--inventory`, `--source-folder`, `--raw-points` | where fixes come from: a list of export files, a folder, or an existing cache of points. No new cache is written |
| `--participant` | one person, also by `CORTEX2_PARTICIPANT_ID`. The study always stays as published; the tables get the person in their name |
| `--reuse-only` | opens no GPS file, and refuses what is not saved |
| `--check` | only checks that the published study is whole, answers these inputs and is what the former file names show. See [migration.md](migration.md#what---check-compares) |
| `--periods`, `--episode-links`, `--source-intervals`, `--aliases` | the study tables described in [study_inputs.md](../accelerometer/study_inputs.md) and [migration.md](migration.md) |
| `--workers`, `--chunk-rows`, `--memory-fraction` | how the work is done. They change no value |

Exit code 0: done. 1: refused before or without a result. 2: a person failed, or `--check` did not pass. Messages name no person.

From Python: `run_gps_study(GPSStudy(...), load_gps_profile(path))` in `cortex2_engine.quality.gps_study`. It leaves the former file names alone unless `older_links=True` is given or they already lead to the study.

## Results

`<output-dir>/gps_observed/<profile>/` has `run.json`, `tables/`, `links/` and `older/`. They always belong to one complete run. `run.json` is the one manifest of the study. The former file names in `<output-dir>` are links to `older/`, and change with the study in one step.

## Try it

```bash
PYTHONPATH=src python examples/gps/run_demo.py --folder outputs/gps_demo
```
