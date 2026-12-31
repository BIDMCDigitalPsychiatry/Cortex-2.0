# Accelerometer decisions

This document records the design decisions, rationale and alternatives for the
accelerometer package. Implementation details are documented in [preprocessing.md](preprocessing.md), [quality.md](quality.md)
and [features.md](features.md); measurements are in
[evidence.md](evidence.md). Decision IDs are stable references cited by the code.

## Observed readings only

| ID | Decision | Reason | Where |
|---|---|---|---|
| O1 | No accelerometer value is interpolated, resampled, filtered, repeated or filled anywhere, and there is no switch for it. | Project rule. An estimate must be traceable to delivered readings. | all modules; [migration](migration.md) |
| O2 | The 5 Hz grid and every measure that needed it are retired: uniform MAD and ENMO, HPFVM and both SMAs. A request for one is refused by name, never mapped to a native measure. | They are different quantities. | `features.refuse_retired` |
| O3 | Native MAD over every eligible reading is the reported MAD, for nominal 4.5-5.5 Hz. Other known rates give `rate_not_supported`. | It weighs readings equally, so its value depends on their density. Downsampling is deferred. | features.md (MAD) |
| O4 | Occupancy counts whole UTC 200 ms bins with a reading. It is a diagnostic and never changes a value. | Bins need no assumption about lost readings. They depend on phase, which is documented. | quality.md 5 |
| O5 | Supported time is the time in 150-250 ms pairs of one segment, separate from occupancy. | A complete recording on bin edges has empty bins and full supported time. | quality.md 5 |
| O6 | Computability, rule result and eligibility are three fields. The 45 / 45 MAD rule is a candidate and gives no eligibility. [PROVISIONAL - NEEDS VALIDATION] | An unvalidated rule must not remove or admit data silently. | `study/eligibility.py`; study_pipeline.md |
| O7 | Only a device id joins files. Every file without one is its own source; agreement in timing, size or readings is counted, never used. | Two phones can agree in all of them, and one false pair passes the masks. | `study/continuity.py`; study_pipeline.md |
| O8 | A device id is the exact text of its cell. | Read as a number, `001` and `1` are one device. | `study/ingest.py`; study_pipeline.md |

Decisions that only concerned the grid and its filters (A1, A2, A3, A6, B7, B10, F3, F5, F13, F16, F17, L1, L7, L8) are in this file at commit `555bce2`.

## Preprocessing

| ID | Decision | Reason | Where |
|---|---|---|---|
| D2 | One output of rows: the native table, with provenance (`value_source`, `n_merged`, `is_valid`, `invalid_reason`). | Every value is an observation. | `pipeline.py`; schema YAMLs |
| D3 | A gap longer than `max_gap_ms` (1,000 ms) splits a segment; exactly 1,000 ms does not. No pair crosses a long gap, a source boundary or a unit change, and missing data never become zero. [PROVISIONAL - NEEDS VALIDATION] | Project rule. | `max_gap_ms`; preprocessing.md 6 |
| D4 | Rows sharing a millisecond are grouped by value (L29). Batch-stamped rows are a timing diagnostic (`is_batch`), excluded by default (A4). | Both apps stamp rows at delivery, so closely spaced rows may be batching, not sampling. | `sampling.py`; preprocessing.md 1-2 |
| A4 | `exclude_batch = True` by default; it is the only batch switch, and `False` is a sensitivity run. | The acquisition times of batch rows are unknown, and how often devices and app versions deliver in batches varies, so report both settings. | preprocessing.md 2 |
| L29 | A millisecond with two or more distinct finite values is `unresolved` (axes NaN) and `source_ambiguous` (unless `multi_source`), whatever `exclude_ambiguous_zero` is and whether a member is out of range. The row ends its segment (`source_boundary`), so it enters no feature or jerk pair. Exact copies collapse; a non-finite member is dropped. `n_merged`, `merge_spread_g` and `zero.n_conflicts_with_zero_member` are kept. Timing tests and unit detection see the mean of every member (one representative per conflict millisecond). Alternative considered: averaging distinct values. | No input column gives a same-source basis: `source_record_id` is the export's row index, `source_file` holds every device's rows and `device_id` is one label per call. Averaging distinct values would claim one source without evidence; exact copies need no such claim. | `sampling.py`; preprocessing.md 1 |
| D7 | Unit order per UTC day: declared, then platform (confirm only), then detected, then record level; disagreements are conflicts, and more than one known declared unit in a day is a conflict, not a majority vote. Values are converted to g once. | No silent choice; never convert twice. | `_resolve_unit`, `_detect_units`; preprocessing.md 4 |
| B4 | No unit rule for gravity-removed data: a day detected as gravity-removed resolves no unit, and exact zeros are left out of unit detection. | Both apps record gravity-included acceleration; gravity-removed data are out of scope until such data exist. | `sampling.py`; preprocessing.md 4-5 |
| D8 | Values beyond `declared_range_g`, else `range_fallback_g` (16 g), are `out_of_range` and kept. No stuck-sensor detection, record-maximum clipping, extreme-VM rule or duration rule. | Stillness is not malfunction or non-wear. | preprocessing.md 5 |
| L24 | An exact (0, 0, 0) is valid and flagged `is_ambiguous_zero`; its value is kept. One shared rule, `is_feature_eligible = is_valid and not (is_ambiguous_zero and exclude_ambiguous_zero)`, stored as `segment_id >= 0`, feeds segments, occupancy, quality intervals, calibration and every feature. `exclude_ambiguous_zero` (default True) is the only switch. Quality counts zeros as delivered and shows eligible variants beside each measure. | An exact zero is not a confirmed acquisition error, and eligibility must stay distinct from validity. No duration rule. | `pipeline.py`; preprocessing.md 5; quality.md 4 |
| B1 | Five configuration fields; every other threshold is a module constant recorded once by name (`SAMPLING_CONSTANTS`, `PREPROCESS_CONSTANTS`, read-only), copied into every report and hashed into `config_hash`. | A changed threshold must change the hash; one place per value. | `sampling.py`, `pipeline.py`; preprocessing.md (Configuration and constants) |
| B2 | `RATE_MIN_DT_MS`, the rate estimator's interval floor, is separate from the batch rule. | Batch thresholds must not affect rate estimation. | `timing.py` |
| B17 | An irregular run never gets a rate bin: `rate_bin_hz` is NaN and its nominal rate is its measured (centred-period) rate. Adjacent unbinned runs whose rates agree within `RATE_TOL_REL` are one run. | Snapping irregular runs caused every wrong bin seen under heavy jitter or loss (a 25 Hz run read as 20 Hz); retaining the measured rate avoids assigning an unsupported nominal bin. The rate error then enters P, the 1.5 P rule and the shortfall. Without joining, a steady 6.7 Hz stream would split into three segments as the moving bin label flips. | `timing.py`; preprocessing.md 3 |
| B18 | A `rate_unstable` run takes the rate of its majority moving label only when those intervals are regular (`binned` or `off_bin`); otherwise the whole run's estimate stands. | A short faster stretch must not set a slower run's rate; when jitter makes the majority irregular, its intervals are a biased sample. | `timing.py`; preprocessing.md 3 |
| B6 | One rule, `bridges_missing(dt, P, factor)`, locates missing-sample intervals for quality; the sample shortfall is the native missing-sample count; the `acc_runs` timing classes count intervals, never samples.  An interval of exactly 1.5 P is not missing. | Consistent missing-sample interval definitions across modules. | `pipeline.py`; preprocessing.md 7 |
| B13 | `preprocess` memory is O(n) in the in-window rows, guarded by `test_memory_per_row`. | Long records need a predictable footprint ([evidence.md](evidence.md), Cost). | `pipeline.py`, `timing.py` |
| L25 | Run identity: `preprocess` stamps a deterministic `run_id` on its tables and footers; every consumer rejects a missing or differing identity before any other check, with no override. | Equal row counts alone would accept another run's tables. The id is a label, not a content check. | `tables.py`, `pipeline.py`; preprocessing.md (API) |

## Quality

| ID | Decision | Reason | Where |
|---|---|---|---|
| L22 | Rate policy. No rate is carried: every silence is `gap_rate_unknown`. Five rate levels; an external rate enters only as `expected_rate_hz` with `expected_rate_provenance` (and `expected_rate_reference` when verified); device metadata never sets the denominator of headline measures 1-3 or the rate-known share (a declared rate can still give a `too_short` run its nominal rate; quality.md, Limitations). `max_gap_ms` is the hole/silence line. Seven headline measures, kept apart. | Gap time enters a denominator only through a verified rate. Carrying a neighbour's rate let one stray sample halve the share and double the completeness. A declaration is not a verification. | `quality.py`; quality.md 3 |
| L23 | The rate-known completeness uses each run's observed rate, `Vb / Xm`; `Vb / Xr` (the snapped bin) is a level-4 diagnostic with the clock part `Xr - Xm` beside it. | Level 3 is a stable observed rate within an identified run; a bin is nominal. | quality.md 4 |
| R2 | Local days follow rule A: the first instant of the boundary wall time, or the transition instant when it is skipped. | Defined in every zone; it differs from fold 0 only when the boundary is skipped. | `day_starts_utc_ms`; quality.md 1 |
| L26 | Every day start strictly inside the window must be a multiple of `epoch_ms`, else `quality_tables` raises an error naming the day start, zone, boundary and remedy. | No epoch then straddles a day, so nothing is misassigned. Day sums equal epoch sums even when misassigned, so sums cannot show it; an up-front "divides 60,000" rule would reject valid cases (Lord Howe 02:15 at 30 min). | quality.md 1 |
| R3 | 10 s UTC epochs by default, configurable. | Established default; edge noise cancels in sums. | quality.md 1 |
| R4 | Run support `[start - P/2, end + P/2)`, cut at the midpoint within a recording segment. | Same length as `[start, end + P)`; symmetric, zero-mean edge error. | quality.md 2 |
| R5 | Multi-source time is a state taken from the `multi_source_window` events. | Uses the authoritative events. | quality.md 3 |
| L2 | Run classes: binned (binned and not `rate_unstable`), rate unknown, uncertain (everything else, `too_short` runs with a borrowed or declared rate included). | The bin of an unstable, irregular or borrowed rate is not reliable. | `quality.run_class`; quality.md 2 |
| L3 | Native rows are counted by the time state of their timestamp; recording completeness counts rows valid or not. | Rows delivered off the rate timeline become visible. | quality.md 3-4 |
| L4 | The invalid part of the shortfall splits by `invalid_class`; batch rows whose values pass sit in the source class. | Timing exclusions are not invalid values. | quality.md 4 |
| L5 | Intervals bridging missing samples are pairs of consecutive feature-eligible rows of one segment with `bridges_missing`, counted whole at the epoch of the later row. | Bounded edge error. | quality.md 4 |
| L9 | Days cover `[ws, we - 1]`. | A window ending on a day start adds no empty day. | quality.md 1 |
| L18 | `valid_interval_ms` has one bin per ms up to `max_gap_ms`; log edges are used for gaps only. | Every 1.5 P is a bin edge. | quality.md 6 |
| L19 | `longest_no_valid_ms` spans feature-eligible rows and the window ends, clipped to days, aggregated by max. | Defined, and additive by max. | quality.md 6 |
| L20 | The pooled observed rate is weighted by run time. | A labelled pooling rule. | quality.md 4 |
| L27 | Calibration is a record-level diagnostic, never applied. It reuses unit detection's 5 s blocks (`sampling.block_stats`); `CAL_SPHERE_AXIS_G` is a published value in adapted use; the slow-rotation bias is documented and pinned by a test, with no constant changed. Not used: the published per-axis 13 mg still test (a second block definition). | One block definition, and a clear statement of what is and is not the GGIR method. | `quality.py`; quality.md 7; evidence.md |
| L10 | Compare historical jerk on eligible rows within segments. | Keeps source and unit exclusions consistent. | [Jerk](features.md#jerk) |

## Features

| ID | Decision | Reason | Where |
|---|---|---|---|
| F1 | `acc_intensity_features` accepts one name, a sequence or all features. | Reuse quality epochs and avoid unnecessary computations. | [Workflow](intensity.md) |
| F14 | Historical comparator `jerk_lamp_native_5hz`; primary `jerk_native_5hz`, `vector_magnitude_native_5hz`, `enmo_native_5hz`, `mad_native_5hz`; sensitivity `jerk_all_pairs_native_5hz`. | Project rule. A role is not a validation status. | `FEATURES`; features.md (Roles) |
| F2 | Every feature reads the native eligible rows. VM is computed once per chunk. | Observed readings only (O1). | features.md (Inputs) |
| F7 | Epoch jerk is time-weighted, Σ‖Δa‖ / ΣΔt over normal pairs (0.75-1.25 P), each pair at the epoch of its later row; `pair_ms` is stored. Alternatives considered: pair mean and median; pro-rata splitting of pairs across epochs. | Equal to the pair mean on uniform stamps; interior timestamp errors cancel; robust to batching (2.395 vs 43.1 g/s for the pair mean); additive, so day sums are exact. Pro-rata splitting would move values at 5 Hz by up to 0.9 % (10 s) and 3.4 % (5 s epochs) on synthetic checks and needs more code. | `features.py`; features.md (Jerk) |
| F8 | `jerk_all_pairs_native_5hz`: every adjacent pair of eligible rows of one segment, with no rate and no limitation. | Shows the cost of the normal band under jitter, and gives a jerk where no rate exists. | features.md (Jerk) |
| F9 | Each value is `available`, `limited` (one reason) or `unavailable` (NaN, the first cause). Minimum inputs are mathematical only; no coverage or count threshold; native `available` means computable, never covered. | Computability is not reliability; users decide eligibility from the counts and the joined quality columns. | `features.py`; features.md (Availability and reasons) |
| F10 | `JOIN_KEYS` = `IDENTITY_KEYS` + `epoch_ms` + `quality_config_hash`. Epochs and window come from the quality report, whose hash is recomputed from its settings; inputs pass `pipeline.check_preprocess_outputs`. | A feature table never joins quality at another epoch length or configuration. | `features.py`; features.md (Relation to the quality tables) |
| F12 | Names are defined here, by `feature_definitions_version`. Features of the same name in other pipelines are mapped by definition, never by name. | Same names for different quantities would otherwise pass silently. | features.md (The features) |

**Evaluated and not shipped (features).**

| Alternative | Reason |
|---|---|
| SMA and HPFVM, in any form | They need a uniform series, so interpolated input (O1). Earlier comparisons: this file and evidence.md at `555bce2`. |
| ENMOa, \|VM − 1\| | No published definition found [UNVERIFIED - NEEDS SOURCE CHECK]. |
| Pair-median jerk | No historical definition. The historical pair mean is available for comparison. |
| VM SD, count of VM below 1 g | Outputs beyond these features; MAD already gives the spread. |
