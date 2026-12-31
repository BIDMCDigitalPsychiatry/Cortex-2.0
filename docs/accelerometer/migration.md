# Observed readings only: what changed and how to migrate

The accelerometer package no longer interpolates, resamples, filters or fills any reading. Every value now rests on delivered readings. A missing reading stays missing in every table, summary, cache and export. There is no option to turn reconstruction back on.

## The earlier implementation

Commit `555bce28ffee6b1d0be34097ac03e965da46e7a7` of `feature/accelerometer-stable` is the last one with the 5 Hz grid. `0d3d158` holds the same accelerometer code. To repeat an earlier result, check out that commit in a separate folder and use its version 1 profiles:

```bash
git worktree add ../cortex-grid-reference 555bce28ffee6b1d0be34097ac03e965da46e7a7
```

No code of that implementation is kept or imported here.

## Removed

| Removed | Use instead |
|---|---|
| `grid_5hz`, the `acc_grid_5hz` table, both grid paths, the anti-alias filter | nothing |
| `feature_tables` and its ten labels (`mad_mg`, `vm_mean_g`, ...) | `acc_intensity_features` with a selector |
| `mad_uniform_5hz` | no equivalent. `mad_native_5hz` is another measure; ask for it by name |
| `enmo_uniform_5hz` | no equivalent. `enmo_native_5hz` is another measure |
| `hpfvm_uniform_5hz`, `sma_dynamic_uniform_5hz`, `sma_demeaned_uniform_5hz` | nothing |
| `include_gap_filled`, `gap_carry` | nothing |
| `min_slot_coverage`, `slot_coverage_scope` in a profile | `min_occupied_slots`, a candidate rule |
| `four_measure_v1.yaml`, `digital_clinic_historical_v1.yaml` | the `_v2` files |

A request for a removed selector or setting raises an error that names it. A removed measure is never mapped to a native one.

## Changed signatures

```python
q = quality_tables(pre, epoch_ms=10_000)          # was quality_tables(pre, grid, ...)
f = acc_intensity_features(pre, q.report, features="mad_native_5hz")
pre = read_preprocess_outputs(paths)              # three files; returns only the result
```

## Versions

| Item | Before | Now |
|---|---|---|
| `pipeline.CODE_VERSION`, `QUALITY_CODE_VERSION` | `acc-1.5`, `accq-1.0` | `acc-2.0`, `accq-2.0` |
| `FEATURE_CODE_VERSION`, definitions | `accf-2.0`, 2.0 | `accf-3.0`, 3.0 |
| `acc_segments`, `acc_quality_epoch`, `_day`, `_record` schemas | 1.1, 1.1, 1.1, 1.2 | 2.0 |
| `acc_feature_epoch` schema | 2.0 | 3.0 |
| Study tables, study code | 1.1, `accs-2.0` | 2.2, `accs-3.2` |
| Profiles `four_measure`, `digital_clinic_historical` | 1 | 2 |
| Study output folder | `<output_dir>/accelerometer/` | `<output_dir>/accelerometer_observed/` |

Measure ids whose equation did not change keep their name. Run ids and configuration hashes change even where values do not, because the code version is part of them.

Earlier files are refused, not converted: preprocess and feature files by schema and code version, study tables by schema version, saved stages by their key, and version 1 profiles by name. The workflow never reads, replaces or deletes anything under `accelerometer/`.

The move of common steps to shared modules changed no value, table or schema version. It added four tables and makes saved stages compute once more ([shared_processing.md](../shared_processing.md#moving-from-the-last-version)).

## Results that differ on purpose

| Result | Difference |
|---|---|
| Original jerk, native jerk (three forms), Vector Magnitude, native ENMO | none for one device |
| Reported MAD | now the mean absolute deviation of every eligible reading, not of grid slots |
| Native MAD above or below 4.5-5.5 Hz | unavailable, `rate_not_supported`. Lower rates carry too few readings per epoch and higher rates would need downsampling, which is deferred |
| Coverage | `slot_occupancy`: whole 200 ms bins with a reading over whole bins. A reading is not moved to a neighbouring bin, so timestamps near a bin edge can leave bins empty (see [quality.md](quality.md#5-occupancy-and-supported-pairs)) |
| Expected bins of a partial epoch | only bins fully inside it |
| Missingness states | six, from readings and bins; `outside_grid`, `unsupported` and `valid_without_grid` are gone |
| Empty onsets | the first epoch without an eligible reading after one with |
| `other_rate` | from segment bounds. An epoch that only a rounded slot used to touch is no longer flagged |
| Common mask | the 0.9 coverage rule is gone. The study rule covers three measures (`three_measure_common_v1`). The four-measure mask is a candidate |
| Files without a device id | never joined; each is a separate source (below) |
| Device ids | the exact text of the cell. `001` and `1` were one device `1` |

## Files without a device id

Earlier runs treated every row without a device id as one device `unknown`. Now each such file is a source of its own, whatever its timing or readings ([study_pipeline.md](study_pipeline.md#files-without-a-device-id)). An episode with one such file gives the same values as before.

With several files, compared with one assumed device:

* the pair across each file edge is gone. `integrity.n_joins_withheld` counts the edges near enough for an original jerk pair; a native pair needs 150-250 ms;
* the epoch at a file edge is in both sources, each with part of its readings. It can fail a count rule that the joined epoch passed;
* each source has its own row per window, and its own empty epochs where the other files lie. Occupancy is therefore lower per source;
* a unit or rate that one file could only borrow from another is missing, with a reason;
* repeated exports are not merged. Overlapping time is in both sources, and no export is preferred over another.

Write a verified device id in the export when all files are known to come from one phone. Then the files give the results of the unsplit recording.

Study tables have schema 2.2 and study code `accs-3.2`. Products saved under schema 2.0 are not reused, because they may hold joined phones or changed ids, nor those of 2.1, whose `n_rows_without_device` left out files without an id column and whose `n_unknown_duplicates` ignored units and rates. The next run reads the source files again; an eligibility-only run refuses instead.

## Results that cannot be repeated here

The all-twelve-field masks of the Digital Clinic intensity study need retired fields. `digital_clinic_historical_v2.yaml` keeps the study's day blocks for the seven remaining fields and sets no mask. Use the commit above for the masked results. It also ignores the device id, as the study did, so every file is a separate source. Days with several files then differ from the study at the file edges.

## Study inputs are checked before processing

[Study inputs](study_inputs.md) describes the rules. Valid inputs give the same episode ids and the same results as before. These inputs behave differently:

| Input | Before | Now | What to do |
|---|---|---|---|
| Parquet source intervals or windows | failed | read | |
| Source intervals that match no episode | every boundary silently unknown | error before any file is opened | write them for this run's episodes, or supply `episode_links` |
| `run_episode` with a filtered or self-made reader, and rows without `episode_id` | applied to the one episode there | error | add `episode_id`, or pass `all_episodes` |
| A row with an `enrollment_id` for an episode whose enrollment is not known | applied | error | remove it, or add `enrollment_id` to the study periods |
| `study_episodes` with a part of the periods | counted as the whole study; a new enrollment could be derived | known as a part; enrollments of the configured file | pass the whole plan as `all_episodes`, or add `episode_id` |
| `study_episodes` when the configured file does not exist | counted as the whole study | completeness unknown, no derived enrollment | keep the file, add `enrollment_id`, or pass `all_episodes` |
| `all_episodes` that is not the plan of the reader's episodes | accepted if the rows fit | error | give the unchanged result of `study_episodes` |
| An episode with `start_utc` or `end_utc` and a missing millisecond cell | `TypeError` | used | |
| Episodes whose `start_utc` or `end_utc` differs from the milliseconds, or has no offset | the milliseconds were used | error | correct or remove one of the two |
| A source interval without any bound | `boundary_known: true` | `false` | |
| Source intervals or windows of other studies or platforms only | ignored or error | counted, no error | |
| An unknown id in `episodes=` | `KeyError` after the inventory was built | `UnknownEpisodeError`, also a `KeyError`, before it | |
| Windows of a participant with several episodes, without `episode_id` | applied to every episode | error | add `episode_id`, or `enrollment_id` in both tables |
| `start_utc`, `end_utc` without an offset | read as UTC | error | add `Z`, or set `time.naive_timestamps: utc` |
| `study_dates: utc` with an end *instant* and `end_date_inclusive: true` | extended by 24 hours | used as it is, so the episode and its id differ | write a date to keep the whole day |
| `study_dates: utc` with a time without an offset, midnight included | midnight was a date, other times UTC | error | see below |
| `study_dates: local_days` with midnight timestamps | read as dates | error | see below |
| Dates in another form, such as `3/8/2025` | guessed | error | write `YYYY-MM-DD` |
| `NA` as an id in a CSV file | read as missing | the id `NA` | |
| Numeric ids with a missing cell in a DataFrame | `1.0` | error | give ids as text |
| A `study_id` or `source_platform` column of another study in the study periods | ignored | error | keep this study's rows |
| Bounds with fractions, inclusive ends, repeated keys, CSV rows of another length | cut, ignored or filled | error | correct the row |

**Dates that a program exported as midnight.** `2025-03-09 00:00:00` is a time, and the file cannot show that a day was meant. If you know that the column holds calendar days, write it as dates once:

```python
table["clinical_end"] = pd.to_datetime(table["clinical_end"]).dt.strftime("%Y-%m-%d")
```

The episodes then have the ids that they had before. Do not set `naive_timestamps: utc` for such a column. It reads each value as an instant, so an inclusive end day is lost. pandas writes a column of midnights to CSV as plain dates, so many existing CSV files need no change; Parquet keeps timestamps.

`utc_dates` is accepted for `utc`. The study schema (2.2) and study code (`accs-3.2`) are unchanged. Stored ingest, quality and feature stages are reused. Window and eligibility stages are computed again once, without reading a recording. A profile with `context` reads its recordings once more, because the context stage depends on the changed episode module.
