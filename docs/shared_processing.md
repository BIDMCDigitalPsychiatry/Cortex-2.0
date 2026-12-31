# Shared processing: ingestion, intervals, quality, storage and execution

These modules hold what every sensor workflow needs and no sensor should write again. They import no sensor package, branch on no sensor name, and assume no sampling rate, axes, day start or covered time. Three sensors use them in production: the accelerometer study, [ambient light](ambient_light/README.md) and [GPS](gps/README.md) with its weekly clinical and daily survey workflows.

## Where the work happens

```
+===================================================================================+
| SHARED  io.study_inputs: person, enrollment, source, period, window               |
+===================================================================================+
| ACCELEROMETER            | AMBIENT LIGHT            | GPS, weekly and daily       |
| days from 04:00 local    | days from 04:00 local    | UTC dates                   |
|                          |                          | weekly trips: New York date |
+===================================================================================+
| SHARED  io.source_files: list, scan, read once, count every row                   |
+===================================================================================+
| x, y, z to g; devices    | lux and color text       | weekly: quality control     |
| duplicates, segments     | repeats, conflicts       | daily: repeats only         |
+===================================================================================+
| SHARED  windows.intervals: pairs, gaps, classes of support                        |
+===================================================================================+
| pair of 150-250 ms at    | a reading covers         | two fixes of one day at     |
| 5 Hz is supported        | no time                  | most 60,000 ms apart        |
| magnitude, ENMO, MAD,    | counts, fractions,       | distance, places, home,     |
| jerk, inactivity         | color, screen state      | entropy, trips              |
+===================================================================================+
| SHARED  windows.pooling: from bins or days to windows                             |
|         quality.common_fields: comparable quality and accounting                  |
|         io.checkpoints: saved stages, reused only if all inputs are the same      |
|         execution.memory, execution.workers: one limit for all processes          |
|         io.publication: one complete result, one switch                           |
+===================================================================================+
```

Read it from top to bottom. The three columns are each sensor's own rules.

A study with several sensors goes through the same three columns and is joined below them ([multimodal/README.md](multimodal/README.md)):

```
+===================================================================================+
| ONE PLAN  multimodal.plan: persons, enrollments, verified source links,           |
|           exact windows. Made from study tables, before any sensor file is listed |
+===================================================================================+
          |                          |                          |
          v                          v                          v
+--------------------------+--------------------------+-----------------------------+
| GPS                      | ACCELEROMETER            | AMBIENT LIGHT               |
| own rules and stages     | own rules and stages     | own rules and stages        |
| (gps_pipeline)           | (accelerometer.study)    | (ambient_light_pipeline)    |
|   |            |         |   |            |         |   |            |            |
|   v            v         |   v            v         |   v            v            |
| measures    supported    | measures    supported    | measures    readings        |
| and rule    time, fixes  | and rule    time, count  | and rule    per bin;        |
| results     per bin      | results     per bin      | results     no duration     |
+--------------------------+--------------------------+-----------------------------+
          |                          |                          |
          v                          v                          v
+===================================================================================+
| JOINT  windows.interval_sets, multimodal.joint: the same exact time for all       |
|        1 bins in which every sensor has a reading                                 |
|        2 rules that every sensor passes                                           |
|        3 milliseconds that GPS and the accelerometer support at once,             |
|          also in a window between two readings                                    |
|        whether they recorded at one moment: from 3 and light readings in it       |
+===================================================================================+
| REPORT multimodal.cohort: all requested windows, eligible ones beside them        |
|        io.publication: one complete result, one switch                            |
+===================================================================================+
```

Before, the accelerometer study held all of it:

```
CLI / run_accelerometer_study / worker / run_episode
  └─ accelerometer/study: list files → read rows → pairs and gaps → epochs → windows
                          → quality states → saved stages → memory, workers → publish
```

Now the same calls keep their signatures, and the common steps are done by shared code:

```
CLI / run_accelerometer_study ──► execution.workers ──► worker ─┐
  │                                                             ▼
  │                                                       run_episode
  │   shared                          accelerometer rules       │
  │   io.study_inputs      ◄── stream, clock, profile names ────┤ periods, owners, windows
  │   io.source_files      ◄── columns, units, device ids ──────┤ list, read, account
  │   windows.intervals    ◄── segments, supported pair ────────┤ pairs, gaps, support
  │                            native measures, replay ─────────┤ values (not shared)
  │   windows.pooling      ◄── ten-second epochs ───────────────┤ windows
  │   quality.common_fields◄── states, reasons, categories ─────┤ comparable quality
  │   io.checkpoints       ◄── schemas, versions ───────────────┘ saved stages
  │   execution.memory         one limit for the whole process tree
  └──► io.publication          complete result, one switch
```

Ambient light goes the same way, with rules of its own:

```
CLI / run_ambient_light_study ──► execution.workers ──► worker ─┐
  │                                                             ▼
  │   shared                          light rules          EpisodeRunner
  │   io.study_inputs      ◄── stream, clock, wording ──────────┤ periods, owners, windows
  │   io.source_files      ◄── lux and color text, units ───────┤ list, read, account
  │                            repeats, conflicts, order ───────┤ readings (not shared)
  │   windows.intervals    ◄── a point covers no time ──────────┤ timing, gaps, clipping
  │   windows.pooling      ◄── sums of counts by segment ───────┤ fractions
  │   quality.common_fields◄── states, reasons, categories ─────┤ comparable quality
  │   io.checkpoints       ◄── schemas, versions ───────────────┘ saved stages
  │   execution.memory         one limit for the whole process tree
  └──► io.publication          complete result, one switch
```

Both GPS workflows go the same way too:

```
weekly or daily command / run_gps_study ──► execution.workers ──► worker ─┐
  │   shared                          GPS rules                           ▼
  │   io.study_inputs      ◄── UTC days, aliases, periods ──────┤ owners, windows
  │   io.source_files      ◄── export or cached points ─────────┤ list, read, account
  │                            valid and repeated fixes ────────┤ fixes (not shared)
  │   windows.intervals    ◄── at most 60,000 ms apart ─────────┤ timing, gaps, support
  │                            places, home, trips, reference ──┤ values (not shared)
  │   windows.pooling      ◄── days of a window ────────────────┤ counts and support
  │   quality.common_fields◄── states, reasons, categories ─────┤ comparable quality
  │   io.checkpoints       ◄── reference, settings, versions ───┘ saved stages
  │   execution.memory         one limit for the whole process tree
  └──► io.publication          complete result, one switch
```

## The modules

| Module | Gives | The sensor supplies |
|---|---|---|
| `io.study_inputs` | `plan_episodes`, `link_inputs`, `clock_policy`, `StudyInputs` | its stream, platform and the name of its workflow in messages |
| `adapters.mindlamp_screen` | `ScreenSource`: screen events of an episode, optional for every sensor | what it does with a screen state |
| `io.source_files` | `SourceLayout`, `build_source_manifest`, `stale_sources`, `RawAccess`, `read_source_rows`, `dated_rows`, `owned_chunks`, `SourceAudit`, `reconcile` | how a file is scanned and parsed, how a chunk becomes rows, facts of its own |
| `windows.intervals` | `consecutive_pairs`, `IntervalPolicy`, `classify`, `IntervalTally`, `point_policy`, `shared_over_bins`, `longest_in_bins`, `bins_touched`, `clip_bounds`, `overlap_ms`, `count_overlapping` | the policy: which time is supported, what interrupts, and an expected period if one is justified |
| `windows.pooling` | `whole_bins`, `pooled`, `range_sums`, `equal_bin_means`, `ratio` | the width of a bin |
| `quality.common_fields` | `declared_availability`, `common_windows`, `account`, `count_words`, `account_words` | its states and reasons with a common category for each |
| `io.checkpoints` | `StageKeys`, `stage_code_digest`, `CheckedProductStore` | table schema, reader, writer, versions |
| `io.publication` | `Attempt`, `check_files`, `check_references`, `link_or_copy` | what makes a result complete |
| `execution.memory` | `MemoryGuard`, `PeakSampler`, `memory_limit_bytes` | the size of its own steps |
| `execution.workers` | `run_in_workers` | the task, its need, its failure answer |

## Old call sites

| Was in `accelerometer/` | Is now |
|---|---|
| `study/ingest.py`: listing, scan reuse, stale check, file order, raw access, row counts | `io.source_files`. `build_accelerometer_manifest` and `stale_sources` are thin wrappers |
| `study/ingest.py`: loop over file pairs that overlap; `study/continuity.py`: the same count | `windows.intervals.count_overlapping` |
| `quality.py`: `_by_epoch`, `_longest`, pair forming | `windows.intervals.shared_over_bins`, `longest_in_bins`, `consecutive_pairs` |
| `study/blocks.py`: epochs that a segment touches | `windows.intervals.bins_touched` |
| `study/windows.py`: `epoch_ranges`, `pooled`, clipping | `windows.pooling.whole_bins`, `pooled`; `windows.intervals.clip_bounds`. `epoch_ranges` is a thin wrapper |
| `study/eligibility.py`: `range_sums`; `study/episode.py`: three copies of the mean and two of the ratio | `windows.pooling.range_sums`, `equal_bin_means`, `ratio` |
| `study/episode.py`: `boundary_columns` | `quality.common_fields.declared_availability`, through a thin wrapper |
| `study/episode.py`: stage records; `study/tables.py`: saved stages | `io.checkpoints` |
| `study/study.py`: attempts, checks, publication | `io.publication` |
| `study/study.py`: worker scheduling | `execution.workers.run_in_workers` |
| `study/memory.py`: limit, guard, sampler | `execution.memory`. The estimates per row and epoch stay |

`tests/test_accelerometer_shared_adoption.py` watches these functions while `run_episode` and `run_accelerometer_study` run, and fails if one is not called.

## Used by all three sensors

| Shared function | Accelerometer | Ambient light | GPS, weekly and daily |
|---|---|---|---|
| `study_inputs.plan_episodes`, `link_inputs`, `clock_policy` | `study/inputs.py`, `study/study.py` | `ambient_light_study.py`, `ambient_light_pipeline.py` | `gps_requests.py`, `gps_study.py` |
| `source_files.build_source_manifest`, `checked_records`, `check_listed`, `read_source_rows`, `dated_rows`, `owned_chunks`, `input_files`, `reconcile` | `study/ingest.py`, `study/episode.py` | `adapters/mindlamp_ambient_light.py`, `ambient_light_ingest.py`, `ambient_light_pipeline.py` | `adapters/mindlamp_gps.py`, `gps_pipeline.py` |
| `intervals.IntervalTally` | with the policy of the supported pair | with `point_policy`: no interval is supported time | with `gps_quality.interval_policy`: at most 60,000 ms |
| `pooling` | epochs into windows, ratios | fractions of counts | weekly: `whole_bins`, `range_sums` over days. Daily: a window is one day |
| `common_fields.declared_availability`, `common_windows`, `account`, `count_words` | `study/common.py` | `ambient_light_quality.py`, `ambient_light_eligibility.py` | `gps_quality.py` |
| `checkpoints.StageKeys`, `stage_code_digest`, `CheckedProductStore` | `AccProductStore` | `LightProductStore` | `GPSProductStore` |
| `publication.Attempt`, `check_files`, `file_facts` | yes | yes | yes |
| `memory.MemoryGuard`, `PeakSampler`; `workers.run_in_workers` | yes | yes | yes |
| `ScreenSource` | screen-off qualification | readings by screen state | – |

`shared_over_bins`, `longest_in_bins`, `pooled` and `equal_bin_means` serve ten-second epochs. Light readings and GPS fixes have none. The names of files without a device id follow one rule, in `accelerometer/study/continuity.py`; light imports it from there, so that saved accelerometer stages stay valid. GPS files have no device id.

`tests/test_ambient_light_study.py` and `tests/test_gps_study.py` watch the shared functions in study runs, commands and the worker pool.

## What stays with GPS

Which fixes count, in each workflow; the 60,000 ms limit; the speed limit; stays, places, home and the retrospective reference; entropy; trips, smoothing at observed times, the calendar and proxies of their allocation; daily and weekly aggregation. UTC dates, while the other two begin a day at 04:00 local time. Expected fixes, occupied bins and estimated time are null. See [gps/methods.md](gps/methods.md) and, for the difference between the two workflows, [gps/README.md](gps/README.md).

| GPS quality question | Field |
|---|---|
| Was the source declared for this time? | `common_window.source_available_ms`, `source_status` |
| Could its files be read? | `status.source_state`, `integrity.n_files_*` |
| Where did each row go? | `source_days.n_*`, `common_accounting` |
| How much time is supported? | `common_window.supported_ms`, `day_intervals` |
| Which parts of trips are outside the window? | `trip_allocation` |

## What stays with ambient light

Text of lux and color, the unit check, the color rule, the candidate limit of 150,000 lux; repeats, conflicts and the order of rows; the ten-second gap; counts and fractions of readings; occupied bins without an expected number; states and reasons; the count of readings an hour needs, which is not decided; readings by screen state. See [ambient_light/methods.md](ambient_light/methods.md).

## What stays with the accelerometer

Column names, units and the one conversion to g; device ids and files without one; duplicate masks; segments and rates; the supported pair; every measure and its replay; the six missingness states; eligibility rules; block policies; screen-off context. They are decisions about this sensor. A light reading and a GPS fix have others, so a shared default would be a wrong claim for one of them.

## Failure rules

These hold for every sensor. The caller gets them from the shared functions and need not repeat them.

**Reuse of a scan.** A manifest has a `scan_contract` column: a digest of the manifest version, the stream, the platform, the extra scan columns and the `scan_contract` that the layout declares (version, timestamp column, unit and whatever else decides a scan's result). A saved scan is used again only if stream, platform, source, size, modification time, sensor facts and this digest are all what they were. What is missing, null or listed twice is not verified, and a layout without a contract never reuses a scan. In a normal run such a file is scanned again. In an eligibility-only run the source is refused before any scan, sensor read or screen read. The place in the read order is taken anew each time and needs no new scan. A change to how files are scanned must change the declared contract; the code cannot see that by itself.

**A manifest without its file list.** A direct `run_episode()` call gets a manifest and no list of files to compare it with. `checked_records` holds it against everything that is known before a time bound is trusted, a saved stage or the screen source is looked up, or a file is opened. It is asked again at every use, so a contract that changed or a manifest that was replaced after the reader was made is noticed. For each file of the source it checks stream, platform, owner (by the row and by the file's name), scan contract, place in the read order, that it is listed once, and that counts, bounds and state fit together. Size and modification time are compared with the file as it is now; for a file elsewhere they are what the caller stated. A row that fails raises `InventoryError`. Nothing is repaired or scanned again: build the manifest anew with the sensor's builder.

What a file list can establish:

| Statement | Known? |
|---|---|
| Each listed file is the one that was scanned, in the way that is used now | yes, for local files |
| The list has every file of the source | no. `no_source_file` means that none was listed. A study run lists the folders itself and does notice added and removed files |
| Bounds that fit the contract, size and time were really found by a scan | no. Only a new scan shows that |

**Unreadable files.** `skip_and_report` leaves out whole files only. If an error comes before any row was handed on, the file is counted as `unreadable` and left out. If it comes later, the rows already handed on cannot be taken back, so `SourceReadError` ends the request under both policies and nothing of it is saved. With the same bad file, the size of the read chunks can therefore decide between "left out" and "failed", never what is in a result. The reader is closed on every way out.

**Row counts.** What was read and delivered is decided by the rows, not by what the adapter says. Before a chunk is handed on, its reported counts must equal the rows given and given back, add up, and be whole numbers of zero or more; none may be missing or unknown. A sensor's own flags may overlap and are only held against the rows given back. A difference raises `RowAccountingError` under both policies, because it is a fault of the adapter and not of the file. The file ends as `accounting_failed` in the audit, and no total has the chunk.

**Ownership.** Every row of every chunk and of every saved table must carry the owner it was asked for. One null, foreign or missing value refuses the chunk, or makes the saved stage be computed again. Ids are compared as text and kept as they are: `NA` and `001` are ids. Errors name the column, never the value or a path.

**Publication** has three parts:

| Part | What happens | On an error or interruption |
|---|---|---|
| preparation | the attempt moves to `generations/`, links are made or repaired, results of a version without generations are set aside in `legacy/` | all of it is undone; readers see what they saw before |
| switch | the last memory check, then one rename of `published` | as above |
| housekeeping | generations no longer kept are removed | the result stays published; the problem is listed in `housekeeping_problems` |

The memory sampler runs during preparation and housekeeping. Only the last check and the rename are one step for it. The generation published before is the last to be removed. A process that is killed outright runs no undoing: `published` still names a complete result, or, during a migration, to a stand-in that shows the earlier results, and the next publication repairs the links.

*Results of an earlier layout.* If `tables/` or another published name is a real folder or file, it is set aside in `legacy/` and its name becomes a link. Meanwhile `published` leads to a stand-in folder of links to the earlier content, so every public path can be read at every moment, also while a failure is undone. If a step of the undoing fails, the stand-in stays and the earlier results remain readable through it. A folder and a link change places in one step: `renamex_np` on macOS, `renameat2` on Linux. This depends on the system and the file system, so it is tried on two empty entries first. Where it is not possible, `UnsafeMigrationError` refuses the migration before any public path is touched and says how to go on by hand. Publication without such folders needs no exchange.

*Mixed layout.* A published result may exist beside a real folder of the same name, for example when someone replaced the link `tables` with a copy. Then `tables/…` and `published/tables/…` can hold different things, and both must stay readable. The stand-in gives `published/tables` the content it had, and the real folder a name of its own, `published/.public/tables`. The link that takes the folder's place leads there until the switch. So each path keeps its own content at every step, also while a failure is undone, and the switch changes both at once. Neither is ever pointed at a place that is not filled yet. After the switch the links get their usual short form; if that fails, the result stays published and readable, `housekeeping_problems` names `link`, and the next publication repairs it. Without an atomic exchange the migration is refused before any public path is touched.

*Names outside the results folder.* `Attempt(outside=Outside(links, aside))` lets names above the root lead to files of the result. GPS uses it for its former file names; the accelerometer and the ambient light do not, and nothing changes for them. These names are part of the same preparation, undoing and switch. A file, folder or foreign link that stood there is kept in `aside` and read through `published/.outside/<name>` until the switch. `leads_to_result` says whether a name follows the published result; a link straight into one generation does not.

**Memory.** There are three outcomes, and they stay apart:

| Outcome | Error | Meaning |
|---|---|---|
| refused | `MemoryBudgetError` | a step was not begun because it would not fit |
| breach | `MemoryBreachError` | the process tree was measured above the limit |
| not measured | `MemoryMeasurementError` | the process tree could not be measured in full |

If the system's counters fail, `ps` is asked for the whole tree. If that fails too, no other number stands in: not the parent alone, not an earlier reading, not zero. A child counts as nothing only when the system says that it has ended; a child that is hidden, or a list that is cut, is a failure. The guard keeps the first failure as it keeps a breach. A later good reading does not clear it, whether it came from the sampler, a step or a worker, and the attempt is not published. The attempt record has it under `memory.failure`.

**Overlapping windows.** `range_sums` keeps no list of the bins in each window, so its scratch space grows with bins plus windows and not with their product (`pooling.scratch_bytes`). Before the first window is built, the accelerometer adds up all window work of the episode: devices, windows, measures, eligibility rules, joined epoch tables and scratch space (`study/memory.py::window_bytes`). It refuses if that does not fit beside what is loaded.

Ambient light has the same rule for its own tables: medians of runs and gaps are made in batches, and gap time comes from running totals. It asks for the layout, the worker, each screen chunk and all window work before they are begun (`docs/ambient_light/methods.md`, section 10).

**Screen files.** `ScreenSource.select` lists the files of one source by folder, pattern and exact source id. `ScreenSource.read` opens those files and no others, and refuses if they changed meanwhile. Ambient light uses these two for the key, the reads and the count. The accelerometer still uses `fingerprint` and `events`, where the key follows the configured pattern but the reader takes every `screen_<source>_*.csv` of the folder. The two agree as long as the pattern selects all of these files.

**Common quality values.** `common_windows` refuses values that contradict each other: negative or fractional counts and times, null where a value is required or only half given, occupied above expected bins, computable above requested measures, available or estimated time above the requested time, and an estimate above the declared available time. It also refuses observed times without assessed time, more expected bins than fit into the assessed time, more occupied bins than observed times, and a source status that does not fit the available time: none outside the declared boundary, null only for an unknown boundary. Supported time needs no observation inside the window, since a pair can lie across it; such a window is `supported`. Observations outside the declared interval are kept, because the declaration may be wrong.

## Intervals

An observation is a point. By itself it covers no time. Two of them only say that nothing was observed in between. Whether that time counts is the policy's decision, and a policy may leave it undecided: `not_identifiable` is not zero. Pairs exist in memory only. A gap of a month is one pair, never one record per reading that might have been expected.

An interval record (`Intervals.records`) has the owner's keys, `start_ms`, `end_ms`, `elapsed_ms`, `n_pairs`, `expected_period_ms`, `interval_class`, `support_status`, `reason` and `rule_version`.

Policy `acc-pairs-1.0` of the accelerometer (`study/common.py`) repeats decisions the package already made:

| Class | Time between two eligible readings | Support | Reason |
|---|---|---|---|
| `regular` | 150-250 ms inside a segment with an established 5 Hz rate | `supported` | - |
| `irregular` | inside such a segment, shorter, or longer but too short to miss a reading | `unsupported` | `outside_pair_tolerance` |
| `missing_expected` | inside such a segment, long enough to miss at least one reading, up to `max_gap_ms` | `unsupported` | `reading_missing` |
| `other_rate` | inside a segment with another established rate | `unsupported` | `rate_is_not_5hz` |
| `rate_unknown` | inside a segment without an established rate | `not_identifiable` | `rate_not_established` |
| `segment_boundary` | across a change of segment or block, up to `max_gap_ms` | `unsupported` | `rate_unit_source_or_block_changes` |
| `recording_gap` | longer than `max_gap_ms`, whatever is on its two sides | `unsupported` | `gap_above_max_gap` |

The supported time of these classes is compared with the sum of `supported_pair_ms` over all epochs in every run, and the run stops if they differ. A reading chunk makes no gap and no pair: the last time and key are carried over, and keys of any type are compared as they are, so `001` and `1` differ. A block edge ends the pair, as it does for the measures.

## Tables

Four tables are written beside the existing ones. No existing table, column, value or schema version changed. Each row carries the version of its definitions.

* `timing`: one row per episode and device with a processed block, in the saved quality stage.
* `timing_class`: the same, per interval class. Zeros are kept.
* `common_window`: one row for each row of the `quality_<resolution>` tables, in all resolutions.
* `common_accounting`: how many members of each population were included, and why the others were not.

The last two are derived in every run from the finished tables, open no source file and are saved in no stage.

### `timing`

The keys are study, participant, episode and device. Timing is given per recording, not per window: a median or a quartile of windows cannot be combined into that of a day, and a gap belongs to two windows at once. The three counts `n_exact_repeats`, `n_conflicts` and `n_time_reversals` repeat `sampling`.

| Field | Type | Unit | Definition, and when it is null |
|---|---|---|---|
| `timing_version` | category | - | Version of these definitions. |
| `interval_rule_version` | category | - | Version of the sensor's policy. |
| `n_observations` | int64 | observations | Admitted observations. |
| `n_intervals` | int64 | pairs | Pairs, gaps and boundaries included. |
| `interval_median_ms` | float64 | ms | Median of all pairs. Null: no pair. |
| `interval_iqr_ms` | float64 | ms | Interquartile range of all pairs. Null: no pair. |
| `n_cadence_intervals` | int64 | pairs | Pairs without a gap or boundary; the base of the cadence figures. |
| `cadence_rate_hz` | float64 | Hz | 1000 / median of the cadence pairs. Null: no such pair. |
| `bout_rate_hz` | float64 | Hz | Pairs that interrupt nothing / their summed time. Null: no such pair. |
| `expected_period_ms` | float64 | ms | Period a protocol justifies. Null: none is justified. |
| `jitter_ms` | float64 | ms | Interquartile range of cadence pair - expected period. Null: no expected period or no pair. Timing variability, never clock drift. |
| `rate_deviation` | float64 | ratio | (cadence rate - expected rate) / expected rate. Null: as jitter_ms. |
| `longest_gap_ms` | int64 | ms | Longest time without an admitted observation, period edges included. |
| `longest_gap_at_edge` | bool | - | That time touches the period's edge. |
| `n_bouts` | int64 | bouts | Recordings without an interruption. |
| `bout_ms` | int64 | ms | Summed time from first to last reading of the bouts. |
| `n_interruptions` | int64 | pairs | Pairs that end a bout. |
| `interruption_ms` | int64 | ms | Their summed time. |
| `n_supported_intervals` | Int64 | pairs | Pairs whose time the policy supports. Null: it supports none by design. |
| `supported_ms` | Int64 | ms | Their summed time. Null: as the count. |
| `not_identifiable_ms` | int64 | ms | Time that is neither known to be covered nor known not to be. |

`jitter_ms` and `rate_deviation` compare observed times with a nominal period. They say nothing about the phone's clock: drift needs an independent clock, and there is none. The accelerometer expects 200 ms because this workflow is for the 5 Hz export. In a recording that also holds another rate, the deviation reports that.

### `timing_class`

| Field | Type | Unit | Definition, and when it is null |
|---|---|---|---|
| `interval_class` | category | - | Class of the sensor's policy. |
| `support_status` | category | - | supported, unsupported, not_identifiable. |
| `reason` | category | - | Why the time is not supported. Null: it is. |
| `rule_version` | category | - | Version of the policy. |
| `n_intervals` | int64 | pairs | Pairs of the class; a true zero is kept. |
| `elapsed_ms` | int64 | ms | Their summed time. |
| `longest_ms` | Int64 | ms | The longest one. Null: no pair. |

### `common_window`

Keys as in the window tables.

| Field | Type | Unit | Definition, and when it is null |
|---|---|---|---|
| `common_version` | category | - | Version of these definitions. |
| `requested_ms` | int64 | ms | Length of the window inside the request. |
| `is_partial` | bool | - | The window was cut by the request. |
| `source_status` | category | - | Relation to the declared source interval. |
| `source_available_ms` | Int64 | ms | Requested time inside the declared interval. Null: nothing is declared, or neither end is. Never taken from the readings. |
| `processing_status` | category | - | processed; not_processed: a device without a processed bin here; not_applicable: there is no source to process. |
| `assessed_ms` | Int64 | ms | Time of the processed whole bins. Null: no source to process. |
| `n_observed` | Int64 | timestamps | Distinct observed times in the assessed time. Null: as assessed_ms. |
| `n_valid` | Int64 | timestamps | Of these, valid. Null: as assessed_ms. |
| `n_invalid` | Int64 | timestamps | Of these, not valid. Null: as assessed_ms. |
| `valid_per_s` | float64 | 1/s | Valid times per assessed second. Null: no assessed time. |
| `bin_ms` | Int64 | ms | Width of an occupancy bin. Null: no bins are justified. |
| `n_bins_expected` | Int64 | bins | Whole bins in the assessed time. Null: no source, or no cadence that justifies an expectation. |
| `n_bins_occupied` | Int64 | bins | Bins with an admitted observation. Null: as n_bins_expected. |
| `bin_occupancy` | float64 | ratio | Occupied / expected. Null: none expected. |
| `support_status` | category | - | supported, unsupported (observed, no time supported), not_identifiable (the sensor's observations support no time by design), not_assessed. |
| `supported_ms` | Int64 | ms | Observed time the sensor's policy supports, divided at bin edges. Null: not identifiable, or no source. |
| `estimated_ms` | Int64 | ms | Time credited by an estimate. Null: the sensor estimates none. |
| `n_measures` | int64 | measures | Measures asked for. |
| `n_measures_computable` | int64 | measures | Of these, with a value here. |
| `category` | category | - | Common word for the state of the window. |
| `sensor_state` | category | - | The sensor's own word for it. |

There is no composite score and no threshold that would hold for every sensor.

### `common_accounting`

| Field | Type | Unit | Definition, and when it is null |
|---|---|---|---|
| `common_version` | category | - | Version of these definitions. |
| `population` | category | - | What is counted. |
| `count_unit` | category | - | Unit of the counts. |
| `resolution` | category | - | Kind of window. Null: not about windows. |
| `measure_id` | category | - | Measure. Null: not about one. |
| `rule` | category | - | Rule set and target. Null: not about a rule. |
| `is_included` | bool | - | The members count in. |
| `category` | category | - | Common word for the outcome. |
| `reason` | category | - | The sensor's own word. |
| `n` | int64 | count_unit | Members with this outcome. |
| `n_population` | int64 | count_unit | Members in all; the denominator. |

| Population | Members |
|---|---|
| `source_rows` | rows read for the episode, all devices (`device_id = none`) |
| `delivered_rows` | rows of the device inside the episode |
| `processed_rows`, `rows_in_window` | the included part of the population before |
| `observed_times` | distinct times of the device |
| `epochs` | processed ten-second epochs: once per measure, once per rule set and target |
| `windows` | windows of one resolution: by state, per measure, and per rule set, target and measure |

### Common categories

| Category | Meaning |
|---|---|
| `included` | Observed, computed or passed: counted in. |
| `no_source` | The inventory lists no file of the source. |
| `failed_read` | A file exists and could not be read. |
| `outside_source` | Outside the interval the source is declared to cover. |
| `outside_request` | Outside the requested period. |
| `unusable_time` | A row without a time that can be placed. |
| `duplicate` | A repeat of what is already counted. |
| `no_observation` | The source was read and has nothing here. |
| `invalid_observation` | Observations exist and none is valid. |
| `unsupported_time` | Too little, or no, observed time to rest a value on. |
| `not_computable` | Observations exist and the measure is not defined on them. |
| `ineligible` | A value or observation exists and a rule leaves it out. |
| `unassessed` | Nothing was decided: not processed, or no rule applies. |

`reason` keeps the accelerometer's own word. An epoch or window without one delivered reading is `no_observation` even when a rule reports it by the first test it fails, as `rate_not_binned` does. **Missing motion is never inactivity.**

## Reading the results

* **Asynchronous sampling.** Sensors report at their own times. These modules keep each observed time and move none. Two sensors meet only through windows with the same bounds.
* **Schema normalization.** The common fields give one name, unit and null rule to what sensors share. The detailed tables stay as they are.
* **Informative missingness.** A phone that is off, still or uncharged can be silent for reasons tied to behaviour. The categories show where data are missing. They do not say that it is missing at random, and nothing is filled in.
* **Temporal alignment.** Windows use UTC milliseconds, half-open, with local days resolved through the time zone. Joining sensors is done in `multimodal`, by exact intervals and never reading by reading.
* **Reproducibility.** A saved stage is reused only if its inputs, settings, schemas, identity and the content of its code files are the same.

## Moving from the last version

With alignment between sensors (Phase 6), no shared, accelerometer, light or GPS file changed. `windows/interval_sets.py` and the package `multimodal` are new. Saved stages and published studies of single sensors stay valid and are not used by a multimodal run, which keeps its own. Version 2 of its tables corrects support between readings, the word for co-observation and the count of clock hours: [multimodal/README.md](multimodal/README.md#versions).

The package `validation` stands behind all of this. It reads published multimodal studies, puts a filter that only removes rows before the sensors' readers, and lets the same workflows run again: [validation/README.md](validation/README.md). No sensor or multimodal file imports it, and no sensor file changed for it. `multimodal` got two openings that change no result: the check of a study accepts a limit of memory, and the request for evidence is a method of its own, so that validation can count readings by quarter.

With GPS (Phase 5), no shared, accelerometer or light file changed. Their saved stages stay valid. GPS had no saved stages before: its first run reads every file of the requested persons once. Compatibility of its files, restart and rollback: [gps/migration.md](gps/migration.md). An example that needs no data: `examples/gps/run_demo.py`.

With ambient light (Phase 4), the accelerometer's readings, quality and features stay reusable. Its context, window and eligibility stages are computed once more from saved tables, because the study inputs moved to `io/study_inputs.py` and `study/episode.py` lists that file. Without screen context this opens no source file. With it, one normal run opens the accelerometer and screen files again to form the context; an eligibility-only run before that is refused, and the published study stays as it is.

From a version before the shared modules:

* **Every file is scanned once more.** An inventory without `scan_contract` cannot be verified. The first normal run scans the listed files again. An eligibility-only run before that is refused and opens nothing.
* **Saved stages are computed once more.** Their keys cover the code files, and those changed. The first normal run needs the source rows. After that, eligibility-only runs open no source file again. Before that, an eligibility-only run over an old store publishes nothing and leaves the published study as it is.
* **Published results stay readable.** The table schemas are the same. An older publication has no `timing` or `common_*` table.
* **Rolling back** means restoring the earlier accelerometer files and removing the new modules. The earlier code reads studies published by this version, except the four added tables, which it does not know. Its own saved stages are computed once more.

## Adopting it for another sensor

1. Describe the files with a `SourceLayout`, including its `scan_contract`, and read them through `read_source_rows`.
2. Write an `IntervalPolicy`. Without a documented cadence use `point_policy`: supported time and expected counts then stay null.
3. Keep the sensor's own tables. Map each state and reason to a category; an unmapped word is refused.
4. Prove equal results on the old route before removing it.

Ambient light uses `point_policy`: `supported_ms` and `estimated_ms` are null. GPS has a rule for support and no cadence: `supported_ms` has a value, and expected counts and `estimated_ms` are null.

Deferred: reliability, degradation and validation of any threshold (Phase 7).
