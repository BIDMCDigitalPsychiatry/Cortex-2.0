# Study inputs: periods, source intervals and analysis windows

The accelerometer workflow reads four small tables beside the recordings. All are read, checked and linked before the inventory is built or any accelerometer or screen file is opened. `run_accelerometer_study` and `run_episode` use the same code. The helpers know no sensor: they are in `cortex2_engine/io/` and `cortex2_engine/windows/`.

| Table | Study file key | `run_episode` argument | Needed |
|---|---|---|---|
| Study periods | `windows.path` | the reader's `episodes` | yes |
| Source intervals: when a source could deliver | `source_intervals` | `source_intervals` | no |
| Analysis windows | `analysis_windows` | `supplied_windows` | no |
| Episode links: verified pairs of episode ids | `episode_links` | `episode_links` | no |
| Every episode of the study | known from `windows.path` | `all_episodes` | see [below](#running-single-episodes) |

Each is a `.csv` or a `.parquet` file; `run_episode` also takes a DataFrame. The extension decides how a file is read, and no other parser is tried. Paths in a study file are relative to that file.

## Example

```csv
participant_id,window_id,start_utc,end_utc,min_eligible_days
001,week_1,2025-03-08T09:00:00Z,2025-03-15T08:00:00Z,4
1,week_1,2025-03-08T04:00:00-05:00,2025-03-15T04:00:00-04:00,
```

`001` and `1` are two people here. The same table as Parquet, with ids as text:

```python
import pandas as pd

pd.DataFrame(
    {
        "participant_id": ["001", "1"],
        "window_id": ["week_1", "week_1"],
        "start_ms": [1741424400000, 1741424400000],
        "end_ms": [1742025600000, 1742025600000],
        "min_eligible_days": [4, None],
    }
).to_parquet("analysis_windows.parquet", index=False)
```

```yaml
analysis_windows: analysis_windows.parquet    # or the .csv: the results are the same
source_intervals: source_intervals.csv
accelerometer:
  time: {resolutions: [hour, day, window]}    # "window" is what uses the table
```

## Ids

A CSV cell in an identity column is its exact text. `001`, `1`, `NA`, `aB` and long digit strings stay as they are, and only an empty cell is missing. In Parquet and DataFrames an id is text or a whole number. A floating point id, or text and numbers in one column, is refused, because the original id cannot be known. Outside identity columns, the usual words (`NA`, `NaN`, `null`, ...) mean missing.

## Three keys

| Key | Identifies | Unique within | From |
|---|---|---|---|
| `enrollment_id` | one person's enrollment, across sensors and clocks | the study; one participant each | the `enrollment_id` column of the study periods, else derived |
| `episode_id` | one bounded episode | the study | `make_episode_id`: study, participant, source and both bounds |
| `window_id` | one requested window | one episode | always supplied |

One enrollment can have several episodes, and one episode many windows. The UTC days and the local days of one enrollment are two episodes with two ids. An equal `enrollment_id` says whose data it is, never that two time ranges are the same. Measurements are aligned only if both effective bounds are equal.

An `enrollment_id` is derived only for a participant with one study period in the configured file, from the study, platform, participant, source and the start date as written. It starts with `enr_`. A participant with several periods may have enrolled again or not, and the table cannot tell. Their id stays empty (`insufficient_evidence`). The periods are processed, but nothing can be linked to them by enrollment or by participant alone. Add an `enrollment_id` column to settle it.

Within a study, one `enrollment_id` belongs to one participant, on both routes and for episodes made elsewhere. The same text in another study is another enrollment.

## Clocks and bounds

Every interval is half-open in whole UTC milliseconds: `[start_ms, end_ms)`.

| `time.study_dates` | A date means | Also accepted |
|---|---|---|
| `local_days` (default) | the local study day from `day_start` in `timezone` | nothing: plain dates only |
| `utc`, or `utc_dates` | midnight to midnight UTC | an instant with an offset or `Z` |

* Dates are written `YYYY-MM-DD`, or have a date type (`datetime.date`, Parquet `date32`). `03/04/2025` is refused, since it can be read in two ways.
* A time is never taken for a date, midnight included. `2025-03-09T00:00:00` and a pandas timestamp are times without an offset.
* With `end_date_inclusive: true` an end *date* belongs to the period, which ends where the next day starts. This is applied once. An end *instant* is used as it is.

  | `clinical_end`, UTC days, `end_date_inclusive: true` | The period ends |
  |---|---|
  | `2025-03-09` | 10 March 00:00 UTC |
  | `2025-03-09T00:00:00Z` | 9 March 00:00 UTC |
  | `2025-03-09T00:00:00` | refused; with `naive_timestamps: utc`, 9 March 00:00 UTC |

* No common start of the day exists. In New York, 04:00 on 8 March 2025 to the next 04:00 is 23 hours, and from 1 November 25 hours. UTC days have 24. The week of 3 to 9 March has 167 local hours and 168 UTC hours, and the two share 159.
* A `day_start` that spring skips is the first moment after the skip. One that comes twice in autumn is the first of the two.
* `start_ms` and `start_utc` may both be given and must then agree to the millisecond, also in the episodes of a reader. A fraction of a millisecond is refused, not cut.
* `start_inclusive: false` or `end_inclusive: true` is refused for a bound that is given. Neither is converted.
* A time without an offset is refused. For historical files whose `*_utc` columns are known to be UTC, set `time.naive_timestamps: utc`. Such times are counted and a warning is given. The time zone of the computer is never used.

## Source intervals

Columns: `schema_specs/source_intervals.yaml`. The shortest usable table has `episode_id` and one of `source_start_ms`, `source_end_ms` (or `_utc`).

For an episode the record of its own stream is used, else the one without a stream, else the boundary is unknown. The chosen record is used whole: its missing bound is not taken from the other. A missing bound is unknown. It is never read from observations and never means full or zero coverage. A row with neither bound is kept with its source, but the boundary is not known: `boundary_known` is false, the status is `boundary_unknown` and the available time is empty. `boundary_evidence` in the link table says why: `no_table`, `no_row`, `row_without_bounds`, `start_only`, `end_only` or `complete`. Two rows for one episode and stream are refused, also when they are equal.

## Which rows apply

1. A row with an `episode_id` applies to that episode only.
2. A row whose `episode_id` is in `episode_links` applies to the linked episode.
3. A row without an `episode_id` applies if its enrollment, participant and source leave exactly one episode of the whole study.

Everything else in the row (`study_id`, `source_platform`, `participant_id`, `source_participant_id`, `enrollment_id`) must agree. An `enrollment_id` in a row must be the known one of the episode; if the episode has none, the claim cannot be verified and the row is refused. Overlap and similar dates are never used. A participant never replaces an `episode_id` that does not match.

| Outcome | Effect |
|---|---|
| matched | used |
| unmatched, but other rows match | not used and counted. Episodes without a row keep an unknown boundary. A warning is given if the row names a person of this run |
| rows of another stream, or of another study or platform | counted as out of scope, and no error, also when the table has no other row. They excuse nothing: the rows that remain are judged alone |
| contradicts its episode | error |
| fits several episodes | error |
| names an enrollment that the episodes do not confirm | error |
| names only an owner, and the other episodes of the study are not known | error |
| rows of this study, platform and stream, and none matches | error. A reader with a part of the study allows it only if every such row names other people or enrollments |
| empty table | recorded as `empty` |

Errors are `StudyInputError` and give row numbers, never an id or a path. The counts are in `run.json` under `study_inputs`.

## Running single episodes

Only the study period file of the study (`windows.path`) shows which periods a study has. `study_episodes` compares whatever it is given with that file. It opens no sensor file.

| Given to `study_episodes` | `study_plan` | `enrollment_id` |
|---|---|---|
| the configured file, or a table with the same periods in any order | fingerprint of the configured periods | from the configured file |
| some of its periods, filtered before or after planning | the same fingerprint, so the part is known to be a part | from the configured file; filtering never makes a new one |
| other periods | the same fingerprint, which they do not fit | only as given |
| an `enrollment_id` that contradicts the configured file | error | |
| any table, when the configured file does not exist | empty: completeness is unknown | only as given, never derived |

A reader with the whole plan gives the same links and results as the study run:

```python
episodes = study_episodes("windows.csv", study)   # the configured file
run_episode(EpisodeReader(adapter, episodes), episode_id, profile, out,
            supplied_windows="analysis_windows.csv")
```

In a part of it, one episode of a participant does not show that there is no other. A row that names only a participant, source or enrollment is then refused. Give the row an `episode_id`, use a verified `episode_links` pair, or add the whole plan:

```python
part = EpisodeReader(adapter, episodes[episodes["episode_id"] == episode_id])
run_episode(part, episode_id, profile, out, all_episodes=episodes,
            supplied_windows="analysis_windows.csv")
```

Episodes that come from a plan accept only that plan as `all_episodes`. A smaller or changed plan is refused before any file is read, also when each of its rows fits, and whether or not it has a fingerprint of its own. Do not remove or replace `study_plan` to get past this error; plan again from the configured file.

For episodes that were made elsewhere and have no `study_plan`, passing `all_episodes` is your statement that the table is complete. Nothing in the data can show it. Rows with an `episode_id` never need it.

### Episode bounds

Each bound of an episode is read once, to whole UTC milliseconds, from `start_ms` or `start_utc` (`end_ms` or `end_utc`):

| `start_ms` | `start_utc` | Result |
|---|---|---|
| given | absent or missing | `start_ms` |
| missing | `2025-03-08T04:00:00-05:00` | that instant |
| given | the same instant | used |
| given | differs, also by 1 ms | error |
| missing | missing | error |
| any | without an offset | error; with `naive_timestamps: utc`, read as UTC and counted |

The run selects, reads, saves and reports with these values. It works on a copy: your reader and table are not changed. The columns `start_ms` and `end_ms` must exist, but single cells may be missing. A `ScreenSource` that you build yourself has its own episode table; give that one complete milliseconds.

### Times that were read as UTC

`result.study_inputs`, and `study_inputs` in `run.json`, count the cells without an offset that were read as UTC. There is one warning per table that has any.

```python
result.study_inputs["times_without_offset_read_as_utc"]   # all tables
result.study_inputs["episodes"]["read_as_utc_by_table"]
# {"study_periods": 0, "episodes": 2, "all_episodes": 0}
```

`episode_links`, `source_intervals` and `analysis_windows` have their own count. A cell counts once, also when the milliseconds beside it agree. A bound that is in the reader and in `all_episodes` counts for the reader only.

## A UTC inventory with local study days

An inventory of UTC days has other episode ids than a run with local study days, because an id includes the bounds. Its intervals then match nothing, and the run stops. Do not rename ids or match by date. Use one of these:

1. **Write the intervals for the episodes of this run** (preferred). Take each `episode_id` from `study_episodes(...)` and its bounds from the original source record, such as the pull metadata, after checking the participant and source ids.
2. **Supply `episode_links`** with pairs that you have verified:

   ```csv
   episode_id,linked_episode_id,linked_start_utc,linked_end_utc,evidence
   <id in this run>,<id in the inventory>,2025-03-08T00:00:00Z,2025-03-09T00:00:00Z,same row of the study window file
   ```

   The linked id is computed again from the owner of `episode_id` and the linked bounds. A pair for another person or study fails, as does one whose episodes share no time. `evidence` is required.

Both give the same results. The interval's absolute times are used as they are, and the episode keeps its own bounds.

## Analysis windows

| Field | Meaning |
|---|---|
| `window_id` | required |
| `start_ms`, `end_ms` or `start_utc`, `end_utc` | required |
| `episode_id`, `enrollment_id`, `participant_id`, `source_participant_id` | at least one |
| `min_eligible_days` | number of 0 or more; empty: the window asks for no minimum. **Kept, not applied by accelerometer**; a warning says so |
| any other column | kept as text in `metadata` of the link table, one JSON object; no effect |

`load_supplied_windows` returns the checked table with the other columns still as columns. It can be given to `run_episode` or be loaded again: the metadata are the same, nothing is wrapped twice, and every bound and owner is checked again. A column of your own named `metadata` is one of the other columns.

A window that passes an edge of its episode is clipped, and one outside has length zero and the state `outside_episode`. Epochs that straddle an edge are counted and never prorated. A window without observations stays, with the state `no_observation`.

## What is recorded

`links/episodes.parquet` and `links/windows.parquet` lie beside `tables/`; `run_episode` returns the same in `result.links`. They hold the owner, the three keys, requested and effective bounds, clock policy, partial flags, the boundary with its provenance, how each row was linked and the original `episode_id`. They contain ids, so treat them as participant data. They have a version of their own (`link_table_version`). No feature or eligibility table has a new column.

| Change | Recomputed, without reading a recording |
|---|---|
| a bound, stream, boundary source or provenance of an episode's interval | its window and eligibility stages |
| the id or bounds of an analysis window | the same |
| `min_eligible_days`, other columns, `enrollment_id` | nothing; the link tables are written anew |

A change of participant, source or episode bounds makes another episode, which is read.

## For GPS and ambient light

Neither uses these helpers yet. The places to adopt them later are:

* ambient light, `quality/ambient_light_study.py`: `study_episodes`, `load_supplied_windows`, and the `read_parquet` of `source_intervals`. It applies `min_eligible_days` itself.
* GPS and general quality, `workflows/build_digital_clinic_episodes.py`, `workflows/build_digital_clinic_source_intervals.py` and the cohort quality workflows that read `source_intervals.parquet`.
