# Unified 5 Hz accelerometer workflow for a study

`cortex2_engine.accelerometer.study` runs the existing accelerometer package over a study: it reads export files with full row accounting, calls the package in its supported order, and saves ten-second summaries, window tables and eligibility in stages that are reused until something they depend on changes.

The signal calculations are the package's own and rest on delivered readings only. No reading is interpolated, repeated or filled at any stage, export included. GPS and ambient-light code is not touched. Users of version 1 profiles or outputs: see [migration](migration.md).

## Run it

```bash
PYTHONPATH=src python -m cortex2_engine.accelerometer.study --config study.yaml
PYTHONPATH=src python -m cortex2_engine.accelerometer.study --config study.yaml --measures mad_native_5hz
PYTHONPATH=src python -m cortex2_engine.accelerometer.study --config study.yaml --eligibility-only
PYTHONPATH=src python examples/accelerometer/run_demo.py        # synthetic data, end to end
```

```python
from cortex2_engine.accelerometer.study import (
    AccelerometerExportAdapter,
    run_accelerometer_study,
    run_episode,
)
from cortex2_engine.canonical.reader import EpisodeReader

summary = run_accelerometer_study("study.yaml")                       # the profile's measures
summary = run_accelerometer_study("study.yaml", measures=["mad_native_5hz", "enmo_native_5hz"])
summary = run_accelerometer_study("study.yaml", eligibility_only=True)  # opens no source file

# one episode: the adapter reads files as the profile says
adapter = AccelerometerExportAdapter(study_id=..., records=manifest, settings=profile.ingestion)
result = run_episode(EpisodeReader(adapter, episodes), episode_id, profile, store_folder)
result.tables["quality_hour"]                                         # quality without any measure
```

One measure with its coverage and rule results, from a finished study and without reading a source file:

```python
from cortex2_engine.accelerometer.study import read_measure_evidence

evidence = read_measure_evidence(summary["study_root"], "mad_native_5hz")
evidence[["epoch_start_ms", "value", "n_used", "n_slots_occupied", "n_slots_expected",
          "supported_pair_ms", "is_computable", "rule_status", "rule_result", "is_eligible", "reason"]]
```

`PYTHONPATH=src` matters when another checkout is installed in the environment. A study file is the shared `StudyConfig` file plus one key:

```yaml
name: my_study
timezone: America/New_York
output_dir: output
windows: {path: windows.csv}            # participant_id, mindlamp_uid, clinical_start, clinical_end
streams:
  accelerometer: {path: raw/acc, filename_pattern: "acc_*.csv"}
  screen: {path: raw/screen, filename_pattern: "screen_*.csv"}   # optional
accelerometer: ../configs/accelerometer/four_measure_v2.yaml     # or the settings inline
analysis_windows: windows_of_interest.csv   # optional, .csv or .parquet: participant_id, window_id, start_utc, end_utc
source_intervals: source_intervals.parquet  # optional, .csv or .parquet: declared source boundaries
episode_links: episode_links.csv            # optional: verified pairs of episode ids
```

These tables, the clock policies, and how rows are linked to episodes are described in [study inputs](study_inputs.md). They are checked before any recording is opened.

A study with more than one export of the same stream lists the folders in order of preference. The list then replaces `streams.accelerometer`:

```yaml
accelerometer_sources:
  - {path: raw/current}                       # preferred: its rows win
  - path: raw/older
    filename_pattern: "*/acc_*.csv"
    exports_without_axes: [100]               # known derived export, left out if it has no axes
```

Files are read folder by folder in that order, by export number inside a folder, and by row inside a file. Where two exports of one declared device give one timestamp different values, the original jerk keeps the first row read, and the native measures leave that timestamp out. Without a device id, exports are never merged ([below](#files-without-a-device-id)). The order is part of the saved input, so changing it recomputes the signal stages.

The shared loader ignores the extra keys. Two profiles are provided:

| Profile | Use |
|---|---|
| `configs/accelerometer/four_measure_v2.yaml` | Default. The four reporting measures, one call per episode. |
| `configs/accelerometer/digital_clinic_historical_v2.yaml` | The intensity study's per-UTC-day blocks for the seven of its fields that rest on delivered readings. No mask; its all-twelve-field masks need the earlier commit ([migration](migration.md)). |

## Measures

| Report name | Measure id | Unit | Input |
|---|---|---|---|
| Original Jerk | `original_jerk` | g/s | delivered rows (historical replay) |
| Vector Magnitude | `vector_magnitude_native_5hz` | g | eligible native rows |
| ENMO | `enmo_native_5hz` | mg | eligible native rows |
| MAD | `mad_native_5hz` | mg | eligible native rows |

These four are the default. The other package measures are available by id (`--list-measures`): `jerk_lamp_native_5hz`, `jerk_native_5hz`, `jerk_all_pairs_native_5hz`. Retired selectors are refused by name. The registry extension is `feature_registry/accelerometer_measures.yaml`.

Three jerks stay separate and are never substituted for one another:

* `original_jerk` is the study extractor's replay of LAMP `acc_jerk`, in `study/replay.py`. Stable keep-first row per timestamp in delivered order; each row scaled to g with the factor `preprocess` resolved for its UTC day; adjacent pairs kept when the step is finite, the scale is the same and `0 < Δt < 500 ms`; value `1000·‖Δa‖/Δt`; every pair weighs the same; a pair belongs to the epoch of its later timestamp. `n_used` is the pair count, `n_short_pairs` counts pairs under 150 ms, `pair_ms` is the summed interval. It runs on delivered rows, before any validity mask.
* `jerk_lamp_native_5hz` is the same pair rule on processed pairs inside segments (package).
* `jerk_native_5hz` is the duration-weighted jerk on 150–250 ms pairs (package). It is outside the four-measure default.

## What happens to an episode

Listing, reading, intervals, windows, saved stages, memory and publication are done by [shared modules](../shared_processing.md). The rules below are the accelerometer's.

1. **Select rows.** `AccelerometerExportAdapter` selects by source identity and the half-open interval `[start_ms, end_ms)` in UTC milliseconds. The shared `EpisodeReader` attaches participant and episode afterwards, and every chunk is checked to carry exactly that identity. Rows read = rows without a time + rows outside the interval + rows delivered; the run stops if that does not hold. Rows with an unusable axis are kept and counted, so `preprocess` marks them.
2. **Partition.** Rows are split by device. Every file without a device id is [a source of its own](#files-without-a-device-id). Pairs, segments, units and bouts never cross devices, sources or episodes. File order, overlapping file pairs and backward steps are recorded per device before anything is sorted. Exact replays and rows sharing a timestamp are counted.
3. **Process each block** with the package functions, then the replay on the same rows. A block is never a file or a read chunk (see block policies).
4. **Pool into windows**, then **apply eligibility** from the saved summaries.

Number parsing is correctly rounded in every supported pandas version, so the same text gives the same doubles.

### Device ids

An id is the exact text of the cell in the configured `device_column`. It is never read as a number, so `001`, `1` and `1.0` are three devices, as are `a` and `A`, and `x` with and without a space before it. An export that writes one phone in two ways gives two devices.

These cells hold no id: an absent column, an empty or blank cell, a line that ends before the column, and the words `unknown`, `nan`, `none`, `null` and `<NA>` in any case. Every other text is an id, `NA`, `N/A` and `0` included.

### Files without a device id

Only a shared device id joins two files. Every file without one is a source of its own. No pair, segment, unit, rate, replay, supported time or inactivity bout crosses from it to another file, or to rows with an id in the same file. Two phones can agree in timing, vector size, orientation, unit, rate, file name and readings, so none of these joins files. No verified mapping of files to phones exists in Cortex. To join files that are known to come from one phone, write its id in the `device_column` of the export.

| Sources without an id in the episode | `device_id` | `device_state` |
|---|---|---|
| one, and no other device | `unknown` | `unknown` |
| one, beside declared devices | `unknown` | `unknown_isolated` |
| several | `<unidentified>-1`, `<unidentified>-2`, ... in time order | `unknown_isolated` |

These names cannot be real ids: `unknown` is a missing-id word, and an id that starts with `<unidentified>-` stops the episode with an error that does not show it. The numbers hold within one episode only.

`sampling` gives the files of each source. `integrity` counts what was not joined:

| Column | Counts |
|---|---|
| `n_rows_without_device` | delivered rows without a usable id: an empty cell or missing-id word, or no id column. It equals the rows of all sources without an id |
| `n_unknown_sources` | sources without an id |
| `n_joins_withheld` | pairs of them where one starts less than 500 ms after the other ends, so a join would have formed an original jerk pair |
| `n_unknown_overlaps` | pairs of them that overlap in time, equal ends included |
| `n_unknown_duplicates` | pairs of them with identical delivered content |

Each unordered pair counts once per metric, so three copies are three duplicate pairs.

`device_column_present` is a separate fact: whether an id column was read in any delivering file. When the profile ignores ids (`use_declared_columns: false`, or `device_column` null), it is false and every delivered row counts as without a device. The run's stored settings show that this was a choice.

**What a duplicate is.** Two sources match when their rows without an id inside the episode have, in delivered order, the same timestamps, x, y, z, declared units and declared rates. How a unit or rate was found is compared too: a value, an empty cell, text that is no number (rates), or a column that is absent or ignored. An empty unit, the word `unknown` and no unit column are therefore three different things. Axis cells that are no number are equal to each other. File names, file order and read chunks play no part. A match covers these rows and columns only. It does not show that two files are the same byte for byte, and it says nothing about the device: copies stay separate sources.

Separate sources can cover the same time, and an exact copy counts twice. Do not add them up as one person's time without a decision. With `use_declared_columns: false` the id is not read, so every file is separate. To pass the unit as unknown and still use the id, keep it true and set `unit_column` and `sampling_hz_column` to null.

### Block policies (`signal.block_policy`)

| Policy | What one `preprocess` call sees | Notes |
|---|---|---|
| `episode` (default) | All rows of the device, explicit episode window | Exact. Context is available. Bounded by `max_rows_per_block`. |
| `utc_day` | One UTC day, explicit window clipped to the episode | For long episodes. Missingness is formed once over all epochs, so a block edge is never an interruption. Pairs do not cross midnight UTC, and unit and rate evidence is per day. |
| `historical_utc_day` | The study's blocks | Per UTC day: exact replays dropped, rows stably sorted, sub-day blocks of whole hours when a day exceeds 520,000 rows, window inferred from the block's rows, unit passed as `unknown`, blocks with fewer than two distinct timestamps skipped and counted, missingness per block. |

Unit detection needs still time inside the block. A short episode that holds only movement has an unknown unit unless the export declares one; its values are then missing with reason `unit_unknown`, not guessed.

## Stages and reuse

| Stage | Recomputed when this changes |
|---|---|
| `ingest` | source files that can hold episode rows, their versions and read order; episode bounds; ingestion settings |
| `quality` | `ingest`; signal settings; any module of the accelerometer package |
| `features.<measure>` | `quality`; the replay or feature code version |
| `context` | `quality`; context settings; clock; the screen files |
| `windows.quality`, `windows.<measure>` | their epoch stage; the source evidence; time zone, day start, resolutions, supplied windows |
| `eligibility.<rule set>` | the quality and feature stages it names; the rule set; the window settings |

Every stage also depends on its own source files (content hash), on the table schemas and on the full identity of the episode: study, participant, source participant, episode and UTC bounds. A saved table is reused only if its rows carry that identity and, for device tables, the devices of the saved quality stage. Reusing an episode id for another person never returns the first person's rows. Entries of earlier versions, and of earlier code of the shared modules, are not reused, and tables of another schema version are refused on reading.

**Source evidence** is what the inventory says now: how many files are listed, which are empty or unreadable, and the declared source interval. It is separate from the signal stages. An empty file, an unreadable file or a file wholly outside the episode therefore refreshes `integrity`, the window states and eligibility, and leaves epoch values alone.

`ingestion.unreadable_files` is applied to that same current list in every run, before any saved stage is accepted. With `fail`, one unreadable file of the source fails the episode with `OSError`, whether its rows are stored, would be read now, or no file could hold any; the study is then not published. Empty files, files outside the episode and known derived exports without axes are not unreadable. With `skip_and_report` the file is counted and stored signal stages are reused. An eligibility-only run applies the setting to its saved inventory and opens nothing.

`run_episode` takes a reader that was built elsewhere. If the reader's ingestion settings contradict the profile's, in either direction, the call stops with `ValueError` before it looks up, reads or saves anything; the message names the settings and the fix, `settings=profile.ingestion`. Neither side is changed or preferred. `chunk_rows` may differ, and so may the names of declared columns when neither side uses them.

* A changed eligibility rule recomputes eligibility only. Quality and feature files are not rewritten. `--eligibility-only` opens no source file at all: no scan, no row read, no screen read. It uses the saved inventory, checks it by file size and modification time, and never rewrites it. An episode fails with `InventoryError` when the inventory is missing or stale, and with `RawReadNotAllowed` when a stage would need rows.
* A new resolution or supplied window recomputes the window stages from saved epochs.
* **A measure that was never stored needs the rows again**, because raw samples and native arrays are never saved. `status.raw_read_reason` then says `measure_not_stored`; stored measures are kept. To avoid a second read, request every measure that may be needed in the first run.
* Context needs the native pairs of one uncut call, so a missing context stage also rereads (`context_not_stored`).

Stage folders are filled under a temporary name and moved into place when complete. Every table is checked against its schema and carries the `cortex2.acc` footer with the run id, stage, stage key and schema version. With one device and one block the run id is the package's own `preprocess` run id.

## Output

```
<output_dir>/accelerometer_observed/<profile>/
  inventory/source_files.parquet     file bounds, state and read order (local)
  products/<stage>/<unit>/           saved stages; unit folders are hashed
  attempts/<id>.json                 what each run did and why it stopped: no identifiers, no paths
  attempts/<id>/                     output of a run that was not published
  generations/<id>/                  a complete study: tables/, epochs/, links/, run.json
  published -> generations/<id>      the last complete study
  tables -> published/tables
  links -> published/links           whose each episode and window is (contains ids)
  run.json -> published/run.json
```

Outputs of version 1 lie in `<output_dir>/accelerometer/`. They are never read, replaced or removed.

**Direct calls.** `run_episode` refuses a manifest that does not hold with `InventoryError`, before anything is read, looked up or saved: see [a manifest without its file list](../shared_processing.md#failure-rules). A file that changed after it was listed is refused in the same way, also when its stages are stored. Build the manifest again with `build_accelerometer_manifest`.

**Publication.** Each run builds its output under `attempts/`. It is published only when it covers every episode of the study, includes the profile's measures, every episode is complete, and every table and referenced epoch file passes a hash and content check. One rename of the `published` link then switches tables, index, run summary and epoch files together. Everything else is prepared before that rename and undone if it fails; removing old generations comes after it, and a problem there is listed in `housekeeping_problems` and changes nothing. A failed, interrupted, partial or subset run leaves the published study as it was; its own tables are in the folder that `summary["root"]` names, and `summary["published"]` and `not_published_because` say why. `summary["study_root"]` is always the study folder. The published epoch files are hard links to the stage files, or copies where links are not available, so later runs cannot change them. The current and the previous generation are kept. Tables of the earlier layout are moved to `legacy/` at the first publication, not deleted. Folders of unpublished attempts are kept until someone removes them.

| Table | Keys | Content |
|---|---|---|
| `status` | episode | processing state, source state, raw read and reason, source files opened (also on failure), stage reuse, run id, stop reason, error type |
| `integrity` | episode | file counts, rows read / without time / outside / delivered / axis unusable, devices, sources without an id, declared source interval |
| `sampling` | episode, device | device state, evidence and files, block policy, row reconciliation, duplicates, native validity by reason, resolved units and their source, nominal rates, segments, file order audit |
| `blocks` | episode, device, block | window and its source, rows, the package run id, input and configuration hashes |
| `quality_epoch` | episode, device, `epoch_start_ms` | every `acc_quality_epoch` column, `window_ms`, `other_rate`, and the missingness state, `n_slots_empty`, `slot_occupancy` and `empty_onset` |
| `features_epoch` | + `measure_id` | value, unit, availability, reason, `n_used`, `pair_ms`, `n_short_pairs` |
| `quality_<resolution>` | episode, device, window | pooled counts, the six state counts, onsets, `slot_occupancy`, supported pairs, observation state, declared-source evidence |
| `features_<resolution>` | + `measure_id` | equal-epoch mean, epochs available, pooled `n_used` and `pair_ms`, reason when missing |
| `eligibility_epoch` | episode, device, epoch, rule set, target | `is_computable`, `rule_result`, `is_eligible`, the first rule that failed, rule status and version |
| `eligibility_<resolution>` | window, rule set, target, measure | passing epochs, epoch coverage, mean over passing epochs, rule result, eligibility and reason |
| `context_day`, `context_state` | episode, device, local day | low-motion and screen-off durations; state of each optional stream |
| `timing`, `timing_class` | episode, device; + interval class | interval, cadence, jitter, gap and bout figures of the whole recording ([shared_processing.md](../shared_processing.md#timing)) |
| `common_window` | episode, device, window | quality fields that mean the same for every sensor |
| `common_accounting` | episode, device, population | included and excluded rows, times, epochs and windows, with common and own reasons |
| `products` | episode, table, member | path in the generation, rows, SHA-256, identity digest and episode bounds of each epoch table |

All bounds are UTC milliseconds, half-open. Epoch tables stay one file per episode so a cohort never has to be held in memory; `read_epoch_table(root, "features_epoch", member="mad_native_5hz")` reads them and checks each file's hash and identity. Schemas are in `study/tables.py` (`study_schema`, `list_study_schemas`).

### Kinds of evidence, kept apart

| Evidence | Where |
|---|---|
| Source availability | `integrity.source_state`, file counts, `boundary_status`, `source_available_ms` |
| Observed timestamps | `integrity` row counts, `n_native_rows` |
| Native validity | `sampling.n_invalid_<reason>`, `n_native_valid`, `n_native_invalid` |
| Occupancy | `n_slots_expected / occupied / empty`, `n_slot_collisions`, `slot_occupancy`, the six states |
| Supported time | `n_supported_pairs`, `supported_pair_ms` |
| Computability | `features_epoch.availability` and `reason`, `n_epochs_available` |
| Study eligibility | the `eligibility_*` tables only |

The six missingness states (`no_whole_slot`, `complete`, `partial`, `no_samples`, `invalid_only`, `valid_not_eligible`) and interruption onsets come from `acc_missingness` and are counted per window. Counts are pooled first and divided once: `slot_occupancy = Σ occupied / Σ expected`.

| Situation | How it appears |
|---|---|
| Missing input: no file, unreadable file, empty file | one placeholder device `none`; counts are missing; `observation_state` is `no_source_file`, `source_unreadable` or `source_empty`; passing epochs are missing, not zero |
| Known empty window: readable source, no row in the window | epochs exist with state `no_samples`; `n_slots_occupied = 0`, `slot_occupancy = 0`; `observation_state = no_observation` |
| Unsupported estimate | rows exist but the value is NaN with the package's reason; `valid_not_eligible` or `only_unusable_observations` |
| Valid zero | a measured 0 stays 0 with `availability = available` |
| Undefined ratio | no whole bin or no whole epoch: the ratio is NaN, never 0 |
| Outside the declared source interval | `outside_declared_source`; nothing is inferred from observed samples |

Occupancy is occupied 200 ms bins over whole bins ([quality.md](quality.md#5-occupancy-and-supported-pairs)). Supported pair time, GPS support and ambient-light credit are different quantities and are never used in its place.

## Windows

`time.resolutions` chooses among `minute`, `five_minute`, `hour`, `day`, `elapsed_day`, `study` and `window`.

* `day` is the local study day from `day_start` (04:00) in the study time zone, from the shared `windows.local_time.LocalClock`. In New York the days starting 2025-03-08 and 2025-11-01 last 23 and 25 hours.
* `elapsed_day` is 24 elapsed hours from the episode start. It is not a study day and never shares a window id with one.
* `hour` is the local clock hour, cut at offset changes and day starts. The repeated autumn hour is two windows.
* `minute` and `five_minute` are UTC multiples of 60 s and 300 s.
* `window` is a supplied window, clipped to the episode and kept to the millisecond. Nothing is rounded.

Each window keeps its nominal bounds beside the clipped ones (`is_clipped`). With `study_dates: local_days` the study window dates are local study days: the episode runs from 04:00 on the start date to 04:00 after the end date.

Window values are equal-epoch means over the whole ten-second epochs inside the clipped window. An epoch that straddles an edge is counted in `n_epochs_straddling` and left out. No value, MAD included, is prorated or weighted by its input count; `n_used` and `pair_ms` are pooled alongside for other weightings.

## Eligibility

Eligibility is a study decision applied to saved summaries. It never changes a value, a count or an occupancy figure. A native MAD that can be computed is reported whatever a rule says about it. Three fields keep the questions apart:

| Field | Values |
|---|---|
| `is_computable` | the value exists; an observed zero is a value |
| `rule_result` | `passed`, `failed`, `unavailable` (no value to judge), `unassessed` (no rule applies) |
| `is_eligible` | follows `rule_result` for `rule_status: study_rule`; always missing for `rule_status: candidate` |

An epoch passes for a measure when every rule that applies holds; `reason` is the first that fails, in this order, or `rule_passed`.

| Rule | Setting | Fails with |
|---|---|---|
| The whole epoch lies in the processed window | `require_full_epoch` | `partial_epoch` |
| The whole epoch lies in a run with a binned rate | `require_binned_rate` | `rate_not_binned` |
| No segment of another nominal rate touches it | `exclude_other_rate` | `other_rate` |
| The measure has a value | always | `value_unavailable` |
| Occupied 200 ms bins | `min_occupied_slots` | `low_occupancy` |
| Inputs of the measure | `min_n_used` | `low_input_count` |
| Summed pair time | `min_pair_ms` | `low_pair_time` |

`kind: per_feature` gives one mask per measure. `kind: common` gives one mask, all its measures passing in the same epoch; it is formed only when all of them were produced, never from a subset. A rule set named `four_measure…` must hold exactly the four reporting measures. A rule set with native MAD must be a `candidate`. `min_window_epoch_coverage` adds a window rule (passing epochs / expected epochs); without it a window is `unassessed` with reason `no_rule`.

The candidate's bin count depends on the phase of the timestamps: a complete recording with timestamps on bin edges fills only about 37 of 50 bins and fails, with full supported time ([quality.md](quality.md#5-occupancy-and-supported-pairs)). `supported_pair_ms` is stored beside it, so another rule can be tried without raw data.

### Thresholds

| Rule set | Threshold | Source | Status |
|---|---|---|---|
| all below | full epoch, binned rate, no other rate | the intensity study's epoch rule | carried over |
| `per_feature_v2`, `three_measure_common_v1` (study rules) | `min_n_used` 45 for Original Jerk, Vector Magnitude, ENMO | 90% of the 50 inputs expected in 10 s at 5 Hz | **provisional, needs validation** |
| `mad_candidate_v1` (candidate) | native MAD: 45 readings and 45 of 50 occupied bins | proposed for evaluation | **not validated; decides no eligibility** |
| `four_measure_common_candidate_v2` (candidate) | the three rules above and the candidate MAD rule in the same epoch | as above | **not validated; decides no eligibility** |
| signal | `max_gap_ms` 1000, `support_period_factor` 1.5, `range_fallback_g` 16 | package defaults (`docs/accelerometer/preprocessing.md`) | unchanged |
| replay | pair interval under 500 ms; short pair under 150 ms | LAMP `acc_jerk`; the study's short-pair count | unchanged |
| context | `threshold_g_s` 0.5 | `inactive_duration` default (`inactivity.md`) | unchanged |
| computation | `memory_fraction` ≤ 0.5; 850 bytes per row, 1,300 per epoch and 250 per epoch and measure | this workflow, measured on synthetic blocks | provisional estimate |

## Optional context

With a `context` section, `inactive_duration` runs on the native pairs of each device while they exist. Low motion and screen qualification are separate columns. The screen policy is `explicit_screen_off`: an interval opens only at a `screen_off` event, so a lock followed by an unlock gives no screen-off time. The ambient-light study treats a lock as off; the two policies are not interchangeable.

A missing, unreadable or malformed screen stream is recorded in `context_state` and leaves the screen-off columns empty. It never changes or suppresses an accelerometer result. Context is available under the `episode` block policy only.

## Memory and raw data

Delivered rows are held in memory only, compressed per device and block, and released block by block. They are never written to a cache, a log or a temporary file; saved tables hold counts and ten-second or longer summaries.

One budget, `memory_fraction` (at most half) of physical memory, covers the parent, every worker and their streaming children together. Resident memory of the whole process tree is measured before each expansion: read chunks, joined rows, a block's rows and epochs, table loads and joins, and publication. The step is refused with `MemoryBudgetError` or `BlockTooLargeError` before it starts if it does not fit. A block is judged by its rows and by its length in time, so a year with two rows is not small. Read chunks shrink when memory is short; results do not change. A block is never split or spilled to make it fit; choose another block policy for that.

With `workers` above 1 each episode runs in its own process with a grant from the budget. An episode waits until its grant fits, and runs alone if its estimate is larger than what is free. Workers save derived tables and return a small summary, so no result waits in memory. A worker that is refused a step, or is measured above its own grant while everything together still fits the budget, runs once more alone.

**A measured overrun ends the run.** The process tree is read about every 0.1 s and at each step. The first reading above the budget is kept for the rest of the attempt, whatever is read later. The next check raises `MemoryBreachError` (a `MemoryBudgetError`): no further episode starts, workers are stopped, open sources are closed, the attempt is `failed` and nothing is published. This holds while blocks run, while study tables are written and while they are checked; the last check and the switch of `published` are one step for the sampler. The attempt record has the reading, the limit and the step under `memory.breach`. A process tree that cannot be measured ends the run in the same way, with `MemoryMeasurementError` and the record under `memory.failure`; no other figure stands in for it. A step that was refused before it began is no overrun: it fails its episode, and the other episodes go on. Stages that were saved before the stop are complete and are reused by the next attempt, which starts with a clean guard.

A direct `run_episode` call is watched in the same way for its whole length, with the default guard or a supplied one. If the guard already has an active sampler, as inside the study runner and its workers, that one is used; otherwise the call starts one and stops it on every way out. There is never more than one sampling thread per guard. The sampler's last reading counts too. The call does not reset a supplied guard, so a guard with a breach refuses further work: pass a new one to try again.

`run.json` and the attempt record hold the budget, the measured aggregate peak and the stop reason. The peak is sampled, and memory can rise and fall again between two readings, so it is a measurement and not a hard ceiling enforced by the operating system. An overrun shorter than the sampling interval can go unseen, and one that is seen is stopped at the next step, not at once.

## Reused and brought over

Used as they are from this checkout: `EpisodeReader`, `BaseAdapter`, `mindlamp_manifest` (file listing, source id, time bounds), `StudyConfig`, `build_episodes_from_windows`, `quality.source_availability`, the shared `MindLAMPAdapter` for screen events, and the accelerometer package's `tables` (schema check, footer, run stamp).

Three sensor-neutral helpers were copied unchanged, byte for byte, from the ambient-light checkout (branch `ambient-light-preprocessing-pipeline`, revision `e273a28f6d0bd8adc4d06d712e214f9772b4d335`; last changed there in `79339eaf`). They are new files here, so a later merge of that branch meets identical content.

| File | SHA-256 |
|---|---|
| `src/cortex2_engine/windows/local_time.py` | `c9d57332c4b60e201c1eaa879d53223097acf6620f04e2779c4afa018452c816` |
| `src/cortex2_engine/io/products.py` | `181bcedfe73b1fc47ec7a7b1d9d171357098b25fa722838341e0974c0a8bec72` |
| `src/cortex2_engine/io/read_audit.py` | `da89e2f7bde23841fe3ff43de86192a76d23bda83cf5a3204f20234f23450f05` |

Nothing is imported from another checkout at run time, and no path outside the study file is assumed.

## Checks

`tests/test_accelerometer_observed_only.py` holds the hand-checkable cases of the observed-only rules. `tests/test_accelerometer_study.py` (synthetic data) compares the runner with the package functions called directly and with equations restated from the study scripts. On identical rows the differences are zero for every epoch value, count, state and reason. Two tolerances exist, both for summation order only: window means against a plain mean (relative 1e-13), and a recording in g against the same recording in m/s² (relative 1e-11, from the division by 9.80665).

The review regressions watch source files from outside the workflow (an audit hook and files without read permission), hash the published study around each failure, and use simulated memory limits. They show the behaviour on the cases built. The repository holds synthetic checks only; they are not a cohort rerun and do not establish cohort parity.

## Limitations

* The row-level duplicate and replay counts in `sampling` are per block, so a replay that crosses a UTC midnight under a per-day policy is counted in neither day.
* `utc_day` differs from `episode` wherever a pair would cross midnight UTC, and where a day alone cannot resolve a unit or rate that the whole episode could.
* Staleness is judged by size, modification time and order. A file rewritten with the same size and time is not noticed.
* The memory estimates come from synthetic blocks on one machine. The guard measures before each step and samples during it. It cannot stop an allocation inside a package call that exceeds its estimate; if a sample sees it, the run fails afterwards. A spike between two samples is not seen.
* An unreadable file inside an otherwise observed episode is counted, not fatal, unless `unreadable_files: fail`. That setting fails every episode of the source, because an unreadable file has no known time bounds.
* Sources without an id can cover the same time. Window tables have one row per source, and nothing merges them. An episode with many such files has many full sets of epochs, so its tables and memory need grow with the number of files.
* A short file without an id has only its own rows to show its unit and rate, and can lack both.
* One file without an id is taken as one source. Two phones mixed inside it are not separated.
* Publication replaces a symbolic link, so the output folder must be on a file system that has them. Two runs of one study at the same time are not coordinated: each publishes a whole study, and the last one stands.

## Shared changes proposed, not applied

These would touch files shared with GPS or ambient light and were left out.

1. `canonical/schemas.py`: register the `acc_study_*` schemas in `SCHEMA_NAMES` as YAML files. They live in `study/tables.py` for now.
2. `canonical/reader.py`: accept the `audit` argument the ambient-light branch added, so both sensors share one reader signature. The adapter already keeps its own audit.
3. `cli.py`: add a `cortex2 accelerometer-study` command that calls `study.__main__.main`.
4. `feature_registry/features.yaml`: merge `accelerometer_measures.yaml` into it.
5. `README.md` and `docs/accelerometer/intensity.md`: link to this page.
