# Accelerometer preprocessing

This reference describes signal processing, observation handling, assumptions
and provenance for `preprocess` and `grid_5hz`. Column meanings: the schema YAMLs in
`src/cortex2_engine/schema_specs/` (`acc_native`, `acc_grid_5hz`, `acc_runs`,
`acc_segments`); measurements: [evidence.md](evidence.md); decisions (ids
such as D3): [decisions.md](decisions.md).

## API

```python
from cortex2_engine.accelerometer import preprocess, grid_5hz
from cortex2_engine.accelerometer.tables import write_table

res = preprocess(df, config=None, window=None, device_metadata=None, record_unit=None)
grid = grid_5hz(res.native, res.segments)
write_table(grid, path, "acc_grid_5hz", res.report)  # likewise native, runs, segments
```

- `preprocess` returns `native`, `runs`, `segments` and a JSON-ready `report`.
  The report holds a copy of every constant (`constants`) and
  `config_hash`, the hash of the configuration and the constants (B1).
- `grid_5hz` is a separate step (B10). It reads the path, `q` and `edge_ms` of
  each segment from `segments` and never changes its inputs. It rejects a
  native and a segments table that are not from one `preprocess` call: first
  by run id (below), then by an O(n) check of segment ids, boundaries and row
  counts.
- `write_table` writes any of the four tables to Parquet with the schema
  checked and the caller's metadata (normally the report) in the footer. It
  never overwrites a file. `tables.read_table` reads such a file back.
- **Report diagnostics.** Lists that grow with the record are capped; their
  counts stay exact. `report["multi_source"]` keeps `n_tests`,
  `n_tests_flagged`, `n_stretches_excluded` and the earliest
  `MS_REPORT_MAX_FLAGGED` flagged timing tests (`flagged_tests`, with
  `flagged_tests_truncated`); the full list is `Annotation.timing_tests`, in
  memory only. Each `file_order` entry counts `n_clock_backsteps` and
  `n_overlapping_files`, and the events list at most `FILE_EVENTS_MAX` of
  each per file (the largest back-steps, the earliest-starting partners).
  The `multi_source_window` events, which quality reads, are never cut.
- **Run identity (L25).** The report holds `input_sha256`, `code_version` and
  `run_id`:
  - `input_sha256` (`tables.input_sha256`) is SHA-256 (first 16 hex) of the
    raw columns `annotate` reads (`sampling.INPUT_*_COLUMNS`), in input row
    order, as `annotate` reads them: `timestamp_ms`, `x`, `y`, `z` and
    `sampling_hz` as numbers (int64 for an integer column, else float64
    after `pd.to_numeric(errors="coerce")`), `unit` as codes and words, and
    `source_file` as codes only, so no file name is stored. Most loader
    dtype differences do not matter (int64 or Int64, str or category, a text
    axis of the same numbers), but an integer and a float `sampling_hz` of
    the same values give different digests (a conservative identity check).
    Participant and device ids are only checked to hold one value and are
    never hashed. A test fails when `annotate` reads a column the digest
    does not.
  - `code_version` is `pipeline.CODE_VERSION`. It is incremented manually whenever
    outputs change for the same input and configuration.
  - `run_id` (`pipeline.run_identity`) hashes `config_hash`, `input_sha256`,
    the window and its source, the device metadata, the supplied record unit
    and `code_version`. It is deterministic: the same input, arguments and
    code give the same id.

  `preprocess` stamps `run_id` on its three tables in
  `DataFrame.attrs["cortex2.acc.run_id"]`, and `grid_5hz` stamps its grid
  with the id of its inputs. In files the id is the footer's `run_id`, and
  `read_table` restores the stamp from it. Identity checks reject missing or inconsistent metadata:
  - `grid_5hz` and `quality_tables` reject in-memory tables that are not
    all stamped with one id (`tables.check_same_stamp`);
  - `write_table` rejects a stamped table with metadata of another `run_id`
    or none, and metadata with a `run_id` for an unstamped table, and writes
    no file;
  - `tables.check_same_run` compares footers (table name, current schema
    version, and equal `run_id`, `config_hash`, `input_sha256` and window;
    this is the shared footer validation routine).
    `pipeline.read_preprocess_outputs` calls it before reading any row, and
    `quality_tables` and `acc_intensity_features` reuse the same checks
    (`pipeline.check_preprocess_outputs`).

  Equal row counts never make two runs' tables acceptable.
- **Scope of the run identity.** It is a label, not a check of the content.
  - pandas keeps `attrs` through `copy`, `reset_index`, `assign`, column
    selection, row filters and `concat` of frames with equal stamps.
    `tests/test_accelerometer_provenance.py` covers this behaviour.
  - A table edited in place keeps its label: another run's values assigned
    into it pass. Only a `preprocess` run vouches for content.
  - pyarrow also stores `attrs` in a file's pandas metadata, so
    `pd.read_parquet` brings the stamp back.
- **Missing metadata.** Absent identity is rejected, never assumed to match.
  - In memory, a table that lost its stamp is rejected. `pd.DataFrame(...)`,
    `merge`, and `concat` with a differently stamped or unstamped frame all
    drop it. A report without `run_id`, or whose `run_id` no longer matches
    its own fields, is rejected too.
  - On disk, a file without a `cortex2.acc` footer, without run identity, or
    with another table name or schema version is rejected.
  - The remedy is to re-run `preprocess`. There is no override.
- **Known limits.** A code change without a `CODE_VERSION` bump goes
  unnoticed. A reordered copy of the same input gets another `run_id`, which
  errs toward rejection (identical content in another order is treated as
  another run), so runners read files in a fixed, sorted order. The
  digest runs after annotation and reads each column in blocks of
  `tables.HASH_ROWS` (2^20) rows, so its transient is bounded whatever the
  dtype ([evidence.md](evidence.md), Cost).
- **Memory (B13).** `preprocess` is O(n) in the in-window rows, besides the
  input frame, which the caller holds during the call; measured costs are in
  [evidence.md](evidence.md) (Cost). Split long records with `window=` and
  `record_unit`. `grid_5hz` works in bounded blocks. Pass only the columns
  used, and drop the input before `grid_5hz`. When the input comes from
  Parquet through pyarrow, pyarrow's default memory pool (mimalloc on some
  platforms) can keep freed Arrow buffers in the process after the
  conversion to pandas, so the process footprint can exceed what the package
  itself uses. The same holds for the package's own Parquet readers
  (`tables.read_table`, and `read_preprocess_outputs` in quality and feature
  file mode). Frames converted from Arrow, including those these readers
  return, are themselves allocated from the pool, so its `bytes_allocated()`
  counts live data and only the cached, unused part can be released. The
  caller can call `pyarrow.default_memory_pool().release_unused()` after
  loading (after `read_preprocess_outputs` returns, in file mode), or run
  with `ARROW_DEFAULT_MEMORY_POOL=system`; neither is guaranteed to return
  all freed memory to the operating system. The package reads and writes
  Parquet through pyarrow's default pool but never changes the allocator or
  releases the pool; that is the caller's choice.

Time is integer UTC milliseconds throughout. Timestamps that look like seconds
or microseconds raise `TimestampUnitError`; they are never rescaled.

## Configuration and constants

Five fields (`AccPreprocessConfig`); every other threshold is a module
constant (B1). Values are in the code (one place each) and in every report's
`constants`; they are not repeated here. None has been validated against
labelled data.

Classes: **physical** (a physical or definitional constant), **tolerance**
(a numerical tolerance or sanity convention), **engineering** (an estimator,
filter or memory design parameter), **heuristic** (an unvalidated rule with
consequences for which rows count). Basis: **project rule** (set for this
project), **design** (chosen in the design and checked on synthetic
signals), **convention** (a plain choice with no data behind it).

| Field | Default | Rule | Class | Basis and open risk |
|---|---|---|---|---|
| `max_gap_ms` | 1000 | A gap longer than this splits; exactly this is bridged (D3). Also the quality hole/silence line (quality.md 3): a non-default value is reported in the quality footer (`max_gap_ms_is_default`), not rejected. | heuristic | Project rule. Open: what bridging 1,000 ms means at different native rates. |
| `support_period_factor` | 1.5 | The `bridges_missing` factor (B6). | heuristic | Project rule (D2). Exact only while jitter is at most P/4 (section 7). |
| `range_fallback_g` | 16.0 | Range limit when the device gives none (D8). | engineering | Project rule; a common phone sensor range. Devices with a smaller range: pass `declared_range_g`. |
| `exclude_batch` | True | Batch-stamped rows are `batch_timing` (A4). | convention | A sensitivity switch. |
| `exclude_ambiguous_zero` | True | Valid ambiguous zeros are not feature-eligible (section 5, L24). False is the labelled inclusion sensitivity. | convention | Not a threshold: no constant, duration or magnitude threshold applies to zeros. Whether the apps write placeholder zeros is [UNVERIFIED - NEEDS SOURCE CHECK]. |

The three numeric fields, and every constant in the next five tables except
`PLATFORM_UNITS` (a fact, unverified), are [PROVISIONAL - NEEDS VALIDATION]
in the code.

**Batch rule and value test**

| Constant | Class | Basis |
|---|---|---|
| `RATE_MIN_DT_MS` | engineering | Design (B2): kept apart from the batch rule. |
| `BATCH_MAX_DT_MS`, `BATCH_MIN_ROWS` | heuristic | Design: a diagnostic (D4). Fires on jitter above ±P/2 at 100 Hz. |
| `MS_VALUE_RATIO_MIN`, `MS_VALUE_ADJ_MIN_G` | heuristic | Design: a review flag on the run only (`value_pattern_unexplained`); it decides no same-ms conflict. |

**Rate estimator**

| Constant | Class | Basis |
|---|---|---|
| `RATE_BINS_HZ` | heuristic | Convention: the rates phone apps and research devices offer. |
| `RATE_TOL_REL` | heuristic | Design: a ±10 % bin; slightly off-nominal synthetic streams (4.95 and 5.05 Hz) snap to 5 Hz; not validated. Shared rate-agreement tolerance: snapping a regular run to a bin (an irregular run never snaps), joining runs, the declared-rate match, the periodic-loss period and the slot band. |
| `RATE_CORE_QUANTILE`, `RATE_CORE_FACTOR` | engineering | Design: synthetic loss tests; the core lands on 2P when fewer than a quarter of the intervals are single periods. |
| `JITTER_TOL_REL` | heuristic | Design: below 0.5 so the normal and one-missing timing classes cannot overlap. Also the lag-L regularity window of the multi-source test and the jerk normal band 0.75-1.25 P (features.md, Jerk). |
| `MIN_RATE_INTERVALS`, `RATE_WINDOW_INTERVALS` | engineering | Design: synthetic rate-change, loss and fragment tests. |
| `GRID_CONSISTENCY_MIN`, `MIN_RATE_RUN_MS`, `RATE_BORROW_MAX_MS` | heuristic | Design: synthetic rate-change, loss and fragment tests. Below `GRID_CONSISTENCY_MIN` a run is irregular: no bin, and its nominal rate is its measured (centred-period) rate, whose error carries into P and the shortfall. Uniform timestamp jitter beyond about ±0.23 P crosses it (sections 3 and 7). |

**Multi-source detection**

| Constant | Class | Basis |
|---|---|---|
| `MS_WINDOW_MS`, `MS_SPAN_MIN_INTERVALS`, `MS_LOSS_PHASE_BIAS_Z` | engineering | Design: window and sample-size choices; a 3-SE convention. |
| `MS_LAG_REGULAR_MIN`, `MS_LAG1_TOL_REL`, `MS_LAG1_IRREGULAR_MAX` | heuristic | Design: synthetic interleaved devices with and without loss; a jittered single device must pass (the lag-1 tolerance widens to the `MS_LAG_REGULAR_MIN` quantile of the lag-L deviations). Fails to separate two devices when one loses more than about 20 %, or when their offset lies within that tolerance of half a period (section 2). |
| `MS_LOSS_MIN_KEPT_SHARE`, `MS_LOSS_FIT_MIN`, `MS_LOSS_PHASE_BIAS_TOL_REL` | heuristic | Design: periodic loss on one device must not read as two devices. |

**Unit detection**

| Constant | Class | Basis |
|---|---|---|
| `UNIT_BLOCK_MS` | engineering | Design: still blocks give gravity alone; synthetic g, m/s² and mg records. |
| `UNIT_STILL_REL_SD`, `UNIT_MIN_STILL_BLOCKS`, `UNIT_STILL_MIN_EXPECTED_FRAC` | heuristic | Design: as above. A block of a run with no rate is never full. |
| `UNIT_G_BAND` | heuristic | Design: gravity plus device calibration error, with margin. |
| `UNIT_GRAVITY_REMOVED_VM_MAX` | heuristic | Design: gravity-removed data rest near 0 g. Does not fire on gravity-removed mg data. |
| `PLATFORM_UNITS` | (fact) | [UNVERIFIED - NEEDS SOURCE CHECK]: current app source only ([evidence.md](evidence.md), Units); used to confirm, never to set. |

**Grid**

| Constant | Class | Basis |
|---|---|---|
| `AA_PASS_HZ`, `AA_ATTEN_DB` | engineering | Design (A1): measured response in [evidence.md](evidence.md). |

**Conventions and derived values (not provisional).** Recorded in every
report like the thresholds above (all but `G_STANDARD`), but not tuned:
changing one is a correction, not a calibration.

| Name | Class | Basis |
|---|---|---|
| `G_STANDARD` | physical | 9.80665 m/s² per g, exact by definition. |
| `SLOT_MS` | physical | The canonical 5 Hz grid (200 ms). |
| `AA_STOP_HZ` | physical | Derived: the grid's Nyquist rate, `1000 / SLOT_MS / 2`. |
| `SLOT_PATH_MIN_HZ`, `SLOT_PATH_MAX_HZ` | heuristic, derived | The 5 Hz bin's snap window, `5 x (1 ∓ RATE_TOL_REL)` (A2, A3): at <= 6 Hz an anti-alias filter protects nothing in 0-2 Hz; slower sources would be mostly interpolated. |
| `MS_MAX_LAG` | tolerance | Fixed by the `acc_runs` schema (`reg_lag1` .. `reg_lag4`); another value needs a schema version. |
| `PLAUSIBLE_MIN_MS`, `PLAUSIBLE_MAX_MS` | tolerance | Sanity convention: 2010-2100 UTC. |
| `TS_SECONDS_MEDIAN_MAX`, `TS_SUBMS_MEDIAN_MIN` | tolerance | Orders of magnitude of seconds, ms and µs since 1970; detection only, never rescaled. |
| `MAX_INFERRED_WINDOW_MS` | tolerance | Guard: one stray timestamp must not stretch the window. |
| `CLOCK_BACKSTEP_MS`, `FILE_DESCENDING_MIN_FRAC` | tolerance | Report-only diagnostics: they change the file-order report and its events, no table. |
| `FILE_EVENTS_MAX`, `MS_REPORT_MAX_FLAGGED` | tolerance | Report size: caps on lists that grow with the record; the counts stay exact (API, Report diagnostics). |

## 1. Rows sharing a millisecond (D4, L29)

Rows are grouped by timestamp and compared by value, never by input
position, so the result does not depend on row order.

- Exact copies collapse: `value_source = observed`, `n_merged = 1`. No
  value is chosen or averaged, so this needs no claim about the source.
- Non-finite members are dropped and counted.
- Two or more distinct finite values are never averaged: the row is
  `unresolved` (axes NaN) and invalid, `source_ambiguous` unless
  `multi_source` applies. Nothing in the input shows that they come from one
  device: `source_record_id` is the export's row index, `source_file` holds
  every device's rows, and `device_id` is one label for the whole call. A
  zero member and an out-of-range member make no exception, whatever
  `exclude_ambiguous_zero` is.
- The diagnostics stay on the row: `n_merged` (distinct values) and
  `merge_spread_g`; the raw rows are recovered by timestamp. The report
  counts zero members in `zero.n_conflicts_with_zero_member`. A conflict row
  is never an ambiguous zero.
- `source_ambiguous` is a source reason, so the row ends the signal segment
  (D3, `split_reason = source_boundary`): no interpolation, jerk pair or
  filter crosses it, and its grid slot is missing. The value-timing tests and
  unit detection still see the mean of every member, so rate runs, the
  multi-source tests and units are as before.
- The cost holds on a single-device record too: each isolated conflict
  restarts both feature filters, so HPFVM loses another 14.6 s and dynamic
  SMA another 6.0 s of settling (`filter_settling`, features.md "Filters").
  Sporadic platform conflicts therefore show as `source_boundary` splits
  and settling NA, not as a gap or another invalid reason.

## 2. Source checks (D4)

- **Batch-stamped delivery (`is_batch`).** Both apps stamp rows when they
  are delivered, not when they were acquired. A run of consecutive distinct
  milliseconds, every step <= `BATCH_MAX_DT_MS`, holding >= `BATCH_MIN_ROWS`
  values, is `is_batch` under either setting. `is_batch` is a timing
  diagnostic: delayed delivery does not make a value wrong, and the values
  are kept, but their acquisition times are unknown.

  | Use | Batch values suitable? |
  |---|---|
  | Recorded observation | Yes: each is a delivered sensor value, stamped at delivery. |
  | Magnitude features (VM, ENMO, MAD over an epoch) | Values yes; epoch timing uncertain (acquisition precedes the stamp by at least (k - 1) P for a batch of k). |
  | Resampling or filtering (the grid) | No: k acquisitions are compressed into <= 2 (k - 1) ms, then a delivery gap. |
  | Jerk and other time-dependent features | No: the intervals are <= 2 ms (the jerk pair rule rejects them under both settings; features.md, Jerk). |

  `exclude_batch = True` (default) marks them `batch_timing` and leaves them
  out of the timing set (rate runs and the multi-source test), the signal
  segments (a source boundary) and the grid. `exclude_batch = False` keeps
  them in all three; use it only as a sensitivity run. Because
  `batch_timing` precedes the value reasons, an excluded batch row's own
  value faults do not show in `invalid_reason`: the report key
  `batch.n_ms_value_ok` counts the batch milliseconds whose values pass every
  value check, and `acc_native` derived `batch_value_ok` marks them. The rate
  estimator's interval floor is its own constant, `RATE_MIN_DT_MS`, so the
  batch thresholds do not move it. How much the switch matters depends on how
  often a device delivers in batches, which varies by device and app version,
  so report both settings.
- **Several devices.** In windows of `MS_WINDOW_MS`, a stretch whose lag-L
  spacings are regular (L = 2 .. `MS_MAX_LAG`) while fewer than
  `MS_LAG1_IRREGULAR_MAX` of its single intervals fit the implied clock is
  `multi_source`, unless periodic loss of one device explains it. A single
  interval fits within `MS_LAG1_TOL_REL` of the implied period, or within the
  `MS_LAG_REGULAR_MIN` quantile of the lag-L deviations if larger: one
  device's jitter moves its spacings at every lag alike, so a single device
  with jitter SD up to 15 % of the period is not flagged. Passes repeat
  on the rows not yet flagged until no stretch is flagged; every pass flags new
  rows, so this ends. The value test (adjacent change >= `MS_VALUE_RATIO_MIN`
  times the two-apart change) raises a review flag
  (`runs.value_pattern_unexplained`); it excludes no row.

Known limits of these checks (synthetic sizes: [evidence.md](evidence.md),
Second devices):

- Heavy loss: with more than about 20 % loss on one of two interleaved
  devices the timing test cannot separate them; every run then carries the
  review flag.
- Offset near half a period: two devices of one rate whose offset lies
  within the lag-1 tolerance of half a period read as one device at twice
  the rate. Because that tolerance follows the jitter, the band widens with
  it, and under jitter its edge is probabilistic (test
  `test_two_devices_near_half_a_period_band`).
- Second-device edges: rows between the flagged rate-unstable span at a
  second device's start (or end) and its flagged rate run can be too few to
  test. They stay valid, as a short segment of their own; at 50 Hz the first
  ~0.3 s of a detected second device stays valid in the first device's
  segment (test `test_second_device_leftover_rows` pins one record, not a
  bound).
- Jittered periodic loss: the single-device check requires
  |median lag-L spacing - m x core interval| <= `RATE_TOL_REL` x core
  interval, so the core interval's error counts m times. A single device
  losing 2 of every 5 samples, not adjacent, with timestamp SD 5 % of P can
  fail it at 5 and 10 Hz and is then flagged `multi_source` (rarely; test
  `test_single_device_periodic_loss_not_multi_source`).

**Second devices: a provisional limitation.** The checks above flag some
mixes of two devices, not all, and nothing here identifies devices. Measured
on small synthetic records (`tests/test_accelerometer_second_device.py`, 30
of 30 seeds each):

| Mix | Flagged? | What the outputs show |
|---|---|---|
| Same rate, offset away from 0 and P/2 (tested at 0.1, 0.25 and 0.4 P, 5 and 50 Hz) | yes, `multi_source` | its time leaves the native denominator and canonical coverage; about 3 s of the first device after the second ends is also flagged (mechanism inferred) |
| Same rate, offset near P/2 | no | one device at twice the rate: completeness about 1, the value review flag set, magnitude features mixed, native jerk inflated; the anti-alias grid averages the two devices' axes (two devices at 90 deg read grid VM about 0.71 g, ENMO 0) |
| Same rate, same phase (timestamp SD ≤ 0.5 ms) | no | the shared milliseconds (about a third of native rows) are `source_ambiguous`, so `same_ms_conflict_share` is about 0.32-0.37 and the record splits into hundreds of `source_boundary` segments; completeness reads 0.92-1.02; canonical HPFVM and dynamic SMA are NA (`filter_settling`); the unshared rows of both devices stay valid, so native VM, ENMO, MAD-native and jerk still mix them |
| Rate ratio 2 (5 + 10 Hz) | yes, except at the exact midpoint offset and under large jitter | as the first row; unflagged at the midpoint, completeness reads about 0.75 |
| Rate ratio ≥ 4 (5 + 20 or 50 Hz) | no | the repeat is longer than `MS_MAX_LAG` = 4 (mechanism inferred): 5 + 20 Hz is one irregular run, 5 + 50 Hz one 50 Hz run with completeness about 1.1 |
| A second device shorter than a rate run (a 5 s burst at 5 Hz, 60 s at 50 Hz) | no | its rows stay valid (at 50 Hz, shared milliseconds are left `source_ambiguous`); the absorbing run becomes `rate_unstable`, so the whole record leaves the rate-known measure |

Consequences: completeness reads above 1, about 1 or NA depending on the
mix, and is never clipped; canonical coverage counts mixed slots as
supported; jerk pairs never touch a same-ms conflict row (section 1) but do
join interleaved rows; VM, ENMO, MAD, spectral features and any metabolic
estimate built on them inherit the mixing. A value above 1 is a symptom,
not a detector.

**Remaining limitation, same phase (L29).** Leaving the shared milliseconds
unresolved removes only those rows. The interleaved, unshared rows of an
undetected same-phase second device stay valid, so native VM, ENMO,
MAD-native and jerk can still mix two devices, and nothing identifies the
devices. Completeness then reads about 1 (synthetic, timestamp SD 0.5 ms or
less), so it is no sign. The visible signs are a high
`same_ms_conflict_share` in the quality footer (quality.md), many
`n_invalid_source_ambiguous` rows, dense `source_boundary` splits and NA
canonical HPFVM and SMA (`filter_settling`). Read a high
`same_ms_conflict_share` as a likely second device on the same phase.

## 3. Rate runs

- The core interval is the median of the intervals <= `RATE_CORE_FACTOR` times
  their `RATE_CORE_QUANTILE` quantile. A run is `irregular` when fewer than
  `GRID_CONSISTENCY_MIN` of its intervals lie on the period grid (jitter
  `JITTER_TOL_REL`). The period of a regular run is the core interval; that of
  an irregular run is the centred period: the mean of the intervals within
  +-p/2 of p, iterated from the core interval until a step moves it by at
  most 1e-9 p. Each whole-ms interval counts as spread over +-0.5 ms, so the
  mean moves smoothly with p. In expectation, symmetric jitter up to +-P/2
  without loss leaves P a fixed point, while the core interval runs fast
  (100 Hz with +-5 ms jitter read as 125 Hz). Measured, it is close but not
  exact ([evidence.md](evidence.md), Rate of irregular runs).
- A regular run whose measured rate is within `RATE_TOL_REL` of a bin in
  `RATE_BINS_HZ` snaps to it (`binned`); otherwise its rate is the measured
  one (`off_bin`). An irregular run never gets a bin: `rate_bin_hz` is NaN
  and its nominal rate is its measured rate (B17). The nominal rate sets P,
  the filter, `edge_ms`, the 1.5 P rule and the sample shortfall, so an
  irregular run's rate error carries into all of them (section 7).
- A moving window of `RATE_WINDOW_INTERVALS` labels rate changes; runs shorter
  than `MIN_RATE_RUN_MS` merge into a neighbour. Each boundary then moves,
  within half a window, to where the most intervals are within
  `JITTER_TOL_REL` of the core interval of the run that owns them. It is the
  core interval even for an irregular run: for two interleaved clocks the
  centred period lies between their two interval modes, and a boundary placed
  with it can slide past the rate-unstable span at a second device's start,
  leaving rows between the two flagged stretches too few to test (a
  regression test covers this). Adjacent unbinned runs whose
  rates agree within `RATE_TOL_REL` are one run, so a steady rate halfway
  between two bins does not split.
- A run that absorbed a shorter stretch (`rate_unstable`) takes its rate from
  the intervals of its majority moving label, by duration, when they are
  regular (`binned` or `off_bin`), so a short faster stretch does not set the
  rate of a slower run (B18). Otherwise the whole run's estimate stands:
  heavy jitter splits one rate between two moving labels, and the
  majority's intervals are then a biased sample. When jitter makes the
  majority irregular, the faster stretch pulls the measured rate up
  ([evidence.md](evidence.md), Rate of irregular runs).
- A run with fewer than `MIN_RATE_INTERVALS` intervals is `too_short`. It
  takes the rate of the nearest run with a rate in the same recording
  segment (`rate_source = run`); else of the nearest binned run within
  `RATE_BORROW_MAX_MS` (`neighbour_segment`); else the declared rate
  (`declared`); else none.
- Known limit, heavy loss: the core interval can land on 2P, so the run is
  irregular, and the centred window then mixes the 1P and 2P intervals: the
  measured rate is too low (a 10 Hz run with 70 % loss measures about 6.4 Hz). At 5 Hz
  the 1,000 ms rule also cuts such streams into short (`too_short`)
  segments. No run carries a wrong bin ([evidence.md](evidence.md)).
- Known limit, measured rate of jittered irregular runs. Near +-P/2 the
  windowed mean pulls only weakly towards P, so single runs scatter, and
  with loss the intervals over a lost sample inside the window lengthen the
  period (rate low). From 20 Hz up the bias is within 2 % under +-P/2
  without loss and under +-0.35 P with 30 % loss (test
  `test_irregular_run_rate_unbiased_under_jitter`, median and mean over 100
  seeds); single runs are not. At 5 and 10 Hz, and at +-P/2 with 30 % loss
  (about 6 % low), period and loss cannot be separated; this is documented,
  not asserted. The table by rate, jitter and loss is in
  [evidence.md](evidence.md).
- Known limit, aperiodic streams: a flat interval density has no single
  centred period, so the measured rate varies by draw, with no bin, and can
  fall inside or outside the slot band ([evidence.md](evidence.md)).
- The `n_timing_*` counts in `acc_runs` (`normal`, `one_missing`, ...) are
  timing diagnostics with +-25 % windows; they count intervals, never samples
  (section 7).

## 4. Units (D7)

Order of evidence, per UTC day:

1. declared unit (`unit` column or `device_metadata["declared_unit"]`):
   `declared_confirmed` when detection agrees, `declared_unconfirmed` when
   detection is undetermined, `conflict` when it disagrees or when it differs
   from the platform unit;
2. platform convention (`PLATFORM_UNITS`), confirm only: it never sets a unit
   that detection did not find;
3. detected unit (`detected`): median magnitude of still blocks of
   `UNIT_BLOCK_MS` (block SD < `UNIT_STILL_REL_SD` x the median of all
   full-block means, >= `UNIT_MIN_STILL_BLOCKS` blocks) inside `UNIT_G_BAND`
   scaled to g, m/s² or mg; exact zeros are left out;
4. the record-level unit (`record_level`, also via `record_unit` for slice
   runs; `full_record_unit` reads it from a full-record report), only for a
   day whose detection is undetermined, so a day detected `unknown` or
   gravity-removed never takes it; a conflict if it contradicts the
   platform;
5. otherwise unknown.

More than one known declared unit in a day is a conflict, not a majority
vote. A median magnitude below `UNIT_GRAVITY_REMOVED_VM_MAX` is
`gravity_removed_suspected` (B4). Values are converted once:
`X_g = X_raw * scale` with 1 g = 9.80665 m/s² = 1000 mg. Axes keep the device
frame, with no sign flips.

## 5. Validity and feature eligibility (D8, L24)

A row takes the first reason that applies, in this order: `multi_source`,
`source_ambiguous`, `batch_timing`, `non_finite`, `unit_conflict`,
`unit_unknown`, `out_of_range`. Invalid rows keep their values. `acc_native`
derived `invalid_class` groups the reasons: source, unavailable (no unit)
and confirmed invalid (`non_finite`, `out_of_range`).

- **Range.** Any axis beyond `declared_range_g`, else `range_fallback_g`, is
  `out_of_range`; the raw value is kept.
- **Three kinds of value.**

  | Kind | Example | Stored | Valid | Feature-eligible (default) |
  |---|---|---|---|---|
  | confirmed invalid | non-finite; beyond the range | `invalid_reason` | no | no |
  | ambiguous exact zero | (0, 0, 0), also -0.0 | `is_ambiguous_zero` | yes, unless another reason applies | no |
  | low magnitude | (0, 0, 0.001), (0, 0, 1e-12), (0, 0.5, 0) | nothing | yes | yes |

- **Ambiguous zero.** `is_ambiguous_zero` marks one delivered value
  (`n_merged = 1`, exact copies collapsed) that is exactly (0, 0, 0) in raw
  units. It is set on the raw values, before reason precedence, so zeros on
  days with no unit are flagged too (their rows are invalid by unit); zeros
  are left out of unit detection (a zero inside a same-ms group is not:
  section 1) and stay on the timing timeline. A same-ms conflict row is
  never flagged. An exact (0, 0, 0) with gravity included needs free
  fall and an exact zero on three quantised axes, so it is not a plausible
  measurement; but nothing verifies that the apps write it as a placeholder,
  so it is not a confirmed acquisition error. Every zero keeps its native
  row and value. A day detected as gravity-removed never resolves a unit
  (both apps record gravity; B4); its zeros are also counted as
  `n_on_gravity_removed_day`.
- **No duration rule.** Each row is judged alone. Nothing looks at how long
  zeros, low magnitudes or a constant last: there is no stuck, flatline,
  stillness or non-wear rule. A constant signal, zero or not, is valid row
  by row, and a constant non-zero signal is eligible.
- **Confirmed-invalid zeros.** No rule marks a zero confirmed invalid,
  because no placeholder convention is verified. Such a rule would come only
  from documented acquisition evidence (a declared placeholder value of a
  device or app version): a new reason, set from that metadata, never from
  how long zeros last, and tested on its own.

**Feature eligibility (shared).** Eligibility is not validity. One rule
decides which rows features use:

    is_feature_eligible = is_valid and not (is_ambiguous_zero and exclude_ambiguous_zero)

It is computed once, in `preprocess`, and stored as `segment_id >= 0`:
segments, the grid, the quality intervals and calibration blocks, and every
feature read that one test. No feature has zero-specific code. The
switch `exclude_ambiguous_zero` (default True) is the only setting; it enters
`config_hash` and `run_id`. Excluded, a zero is a missing sample: bridged
within `max_gap_ms` (gap-filled) or left missing, never zero acceleration or
inactivity. An epoch whose rows are all excluded zeros has no feature value
(NA, reason `ambiguous_zero_only`; features.md), never 0. Report
counts: `native.n_valid` (zeros included), `native.n_feature_eligible`,
`zero.n_ms` (= Σ `is_ambiguous_zero`), `zero.n_valid` and
`zero.n_conflicts_with_zero_member`; the setting is
`config.exclude_ambiguous_zero`. The synthetic effects of each setting on
features and denominators are in [evidence.md](evidence.md) (Exact zeros).

**Limitations.** One valid low-magnitude sample (for example (0, 0, 0.001)
in a still record) distorts features exactly as a zero would (MAD 39.2 mg
at 5 Hz), and no rule removes it, by design. A whole day at a low magnitude
is detected as gravity-removed and is invalid by unit (section 4), not by
value. Whether the apps write placeholder zeros is unverified
(Configuration and constants).

## 6. Segments (D3)

Over the feature-eligible native rows (section 5) a segment starts where,
in this order of precedence, the gap exceeds `max_gap_ms` (`gap_gt_max`),
the rate run changes (`rate_change`), the resolved unit changes
(`unit_change`, for example at UTC midnight) or a row excluded for its
source lies between (`source_boundary`).
An excluded stretch longer than `max_gap_ms` therefore gives `gap_gt_max`.
Value-invalid rows and excluded ambiguous zeros alone are not boundaries:
they are bridged. No interpolation, filter or native jerk pair crosses a
segment boundary (jerk pairs: features.md, Jerk).

`grid_path` by nominal rate: `slot` for 4.5-5.5 Hz (`SLOT_PATH_MIN_HZ`,
`SLOT_PATH_MAX_HZ`, the 5 Hz bin's `RATE_TOL_REL` window), `aa` above, `none`
below or when the rate is unknown (A3). A segment with no grid rows
states why in `grid_unavailable_reason`: `rate_unknown`,
`rate_below_slot_band` or `empty_span` (a grid path whose span holds no
slot). Its native rows are kept and counted in the report
(`n_native_<reason>`). An unavailable grid is never inactivity or zero.

## 7. Missing samples and grid provenance (B6)

Three quantities, named apart. Nothing else is a missing-sample count.

**Missing-sample interval.** One expression decides whether an interval
between consecutive feature-eligible native samples of one segment hides a
missing sample:

    bridges_missing(dt_ms, period_ms, factor) = dt_ms > factor * period_ms

with P = 1000 / `nominal_hz` and `factor` = `support_period_factor` (1.5).
1.5 P is not missing; 1.5 P + 1 ms is. It says where data are missing. With
timestamp jitter of at most +-J around the nominal clock, an interval with
nothing lost is at most P + 2J and one around a lost sample at least
2P - 2J. So the rule gives no false label while J <= P/4 (50, 25, 10, 5 and
2.5 ms at 5, 10, 25, 50 and 100 Hz) and finds every lost sample while
J < P/4. Beyond that no per-interval threshold can separate jitter from loss,
and the rule also labels timing. A sample delivered more than 0.5 P late, or
a stall followed by catch-up, is labelled too: on the slot path such a
sample loses its slot to the next one, leaving one gap-filled slot and one
unassigned native sample while nothing is lost. These bounds hold at the
true period, which is the nominal one for a binned run. Uniform jitter
beyond about +-0.23 P makes a run irregular, and its measured P differs
slightly, so near J = P/4 a few intervals of about 1.5 P bridge with nothing
lost ([evidence.md](evidence.md), Missing-sample rule under jitter).

**Sample shortfall.** The native missing count. Over a span of known nominal
rate f:

    expected = covered_ms * f / 1000,    shortfall = expected - n_valid

For a segment, covered_ms = `end_ms - start_ms` + P: the length of the
run support. The stored shortfall per epoch and day, its parts and the
support rule are in `acc_quality_epoch` and [quality.md](quality.md),
sections 2-4. Expected counts come from time and rate, never from stored
rows; the shortfall is signed (a surplus is
negative). Jitter moves only the span ends, late samples and stalls cancel,
and a clock slower than a bin shows as shortfall. With J < P/4 the
per-interval count `max(ceil(dt / P - 1.5), 0)` (at least 1 exactly where
`bridges_missing` holds) sums to the samples lost, and so does the rounded
shortfall at the true rate. Under jitter up to +-P/2, late delivery and
stalls, the shortfall at the true rate stays within 2 samples of the
samples lost over 60 s while the per-interval count inflates (tests in
`test_accelerometer_pipeline.py`, among them
`test_shortfall_is_jitter_invariant`). The true rate is the stored nominal
rate of a binned run, and late delivery and stalls leave a run binned.

Known limit: an irregular run's nominal rate is its measured rate (section
3), and its error enters the shortfall in full, `covered_ms x error / 1000`;
a slow clock then shows as a lower rate, not as shortfall. Small at
J = P/4, large at J = P/2 ([evidence.md](evidence.md), Missing-sample rule
under jitter).

**Timing classes.** The `acc_runs` `n_timing_*` columns count intervals by
+-25 % windows of P (ties inclusive). They are timing diagnostics: they count
intervals, never samples, and are never added into a missing count.

**Grid provenance.** A filled slot at tau is `is_gap_filled` when its
bracket of feature-eligible samples, `t_left <= tau <= t_right`, bridges a
missing sample, on both paths and on filter edges. A slot on a native sample
has a zero-width bracket and is never gap-filled; a bracket of exactly 1.5 P
is not gap-filled. `is_observation_supported = is_valid and not
is_gap_filled` is derived, not stored. On the anti-alias path a slot's value
also draws on working samples up to `edge_ms` away: `filter_gap_weight` is
the share of the filter's absolute tap weight on working samples strictly
inside a bridged interval (the reflected extension mirrors them), from the
same taps and blocks. No threshold applies to it (A6). With J <= P/4 its
mean over slots is close to the gap-filled share, so the epoch gap-filled
fraction also estimates the filter's mean exposure to bridged data; per slot
it can differ (a slot near a long hole is not gap-filled but has a large
weight).

**Partition.** Over [a, b] ms the expected slot count is
`floor(b / 200) - ceil(a / 200) + 1`. Each expected slot is in exactly one
class: supported (`is_valid and not is_gap_filled`: a native sample or an
interpolated value), gap-filled (`is_valid and is_gap_filled`), filter edge
(`not is_valid`) or missing (expected minus rows; the reason is in the
`acc_grid_5hz` derived provenance). The shares sum to 1 without a
stored-row denominator.

## 8. The 5 Hz grid (A1, A2)

Slots are UTC multiples of 200 ms.

**Slot path (4.5-5.5 Hz), no filter.** Each native sample goes, unchanged, to
its nearest slot `k = floor((t + 100) / 200)`; a sample 100 ms after a slot
belongs to the next one. When several samples share a slot the nearest wins,
the earlier on a tie; the others are unassigned and counted
(`n_native_unassigned`). A slot both neighbouring segments reach stays with
the earlier segment. Empty slots between eligible samples of one segment are
filled linearly (`interpolated`); segments never bridge more than
`max_gap_ms`. The span runs from the slot of the first sample to the slot of
the last.

**Anti-alias path (above 5.5 Hz).** With `q = max(2, ceil(f / 5))` (f the
nominal rate), raw samples are interpolated linearly onto a UTC-aligned
working grid of `200 / q` ms, filtered with a Kaiser-window FIR (pass 2.0 Hz,
stop 2.5 Hz, 60 dB design target; `AA_PASS_HZ`, `AA_STOP_HZ`, `AA_ATTEN_DB`)
applied once with its delay removed, and every q-th point is kept. The FIR
has n = 2m + 1 taps from Kaiser's length formula (75 at q = 2, 111 at q = 3,
727 at q = 20), cut-off 2.25 Hz, beta = 0.1102 (A - 8.7) with A = 60 dB, and
unit gain at 0 Hz. Segment ends are extended by odd reflection; the slots
those extended samples reach are the invalid edge slots below. The span is
`ceil(t_first / 200)` to `floor(t_last / 200)`: no extrapolation is performed (B7).
Slots closer than `edge_ms` (the filter half-length, 3.6-3.7 s) to a segment
end are invalid; their values are kept. Linear interpolation keeps working
values within their bracketing samples (cubic would overshoot on batched
timestamps). A slot that is not gap-filled can still draw on bridged working
samples up to `edge_ms` away; `filter_gap_weight` measures this (section 7).
Rows that are not feature-eligible never enter the working grid: it
interpolates between eligible samples only. Measured response:
[evidence.md](evidence.md).

Off-bin rates are never upsampled: `5 q >= f` holds for the nominal rate
f. A binned run's true rate can lie up to 10 % above its bin (for example
10.87 Hz in the 10 Hz bin gets q = 2, a 10 Hz working grid); the content
this folds lies above 4.5 Hz, in the stop band. Where the true rate is not
the working rate, the linear interpolant's images also fold into the pass
band (Limitations).

## Limitations

- Content above 2.5 Hz survives native 5 Hz sampling (folded) but is removed on
  the anti-alias path, so grid features differ by source rate for fast
  movement. No filter can fix this.
- Pass-band loss from linear working interpolation is large at 10 Hz and
  small at >= 25 Hz. Timestamp jitter limits the stop band, and so do the
  images of the linear interpolant whenever the true rate is not the working
  rate 5q (off-bin rates, and binned runs off their bin): with clean stamps
  the stop band is then about -20 to -35 dB ([evidence.md](evidence.md)).
  The 60 dB is the FIR's design attenuation, which the taps meet from q = 3
  (59.3 dB at q = 2); it is not the attenuation of the whole resampling pipeline, whose effective
  response depends on the true rate and the timestamps, and so differs
  between source rates. A finer working grid (future work) would reduce
  the interpolation images.
- The 1.5 P rule labels timing as missing once jitter exceeds P/4 (2.5 ms at
  100 Hz) and for samples more than 0.5 P late (section 7); the shortfall is
  the count to use. Jitter that makes a run irregular puts its measured-rate
  error into both (sections 3 and 7).
- Nearest-slot assignment keeps values but moves each sample's time by up to
  +-100 ms (`native_dt_ms`): a component's SD is kept, but at off-nominal
  rates phase-locked and spectral features are smeared.
- Jitter above +-P/2 is outside what the rate estimator handles. At 100 Hz
  with uniform +-10 ms, stamps 2 ms or less apart match the batch rule, so
  with `exclude_batch` a synthetic 60 s stream splits into 14-32 segments
  (one without it). Under either setting every run is irregular, with
  nominal rates of 154-205 Hz (median 181 Hz; 10 seeds).
- Second devices are a provisional limitation (section 2).
- Unit conventions were checked only for the current app versions.
