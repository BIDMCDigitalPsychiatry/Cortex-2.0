# Ambient light: measures and fields

Made by `workflows/render_ambient_light_docs.py`. Do not edit by hand.

Every measure describes recording or measurement quality of observed
readings. A count or fraction is one of readings, never of time.

## Measures

| Measure | Meaning | Tables | Settings | Limits |
|---|---|---|---|---|
| Source state (`ambient_light_source_state`) | What the source holds for the episode, with file counts and its declared interval. | `integrity` | `ingestion.unreadable_files` | A file that was never exported looks like one that never existed. |
| Devices (`ambient_light_devices`) | Which phone rows come from, and what makes them one phone. | `integrity`, `devices` | `ingestion.unidentified_files` | Without an id in the export the phone is unknown. |
| Row accounting (`ambient_light_row_accounting`) | Where every row went. Delivered rows are valid, invalid, repeats or conflicts. | `integrity`, `devices`, `common_accounting` | – | Only files that reach the episode are read. |
| Observation state (`ambient_light_observation_state`) | Why a window does or does not hold readings. | `quality` | – | It cannot say why a phone did not record. |
| Window (`ambient_light_window`) | Requested and used bounds of a window and what a week is counted from. | `quality` | `time.day_start`, `time.week_start`, `time.timezone`, `time.resolutions` | One time zone per study. |
| Valid readings (`ambient_light_valid_readings`) | Distinct observed times and admitted, rejected and disputed readings. | `quality` | – | A count says nothing about covered time. |
| Zero readings (`ambient_light_zero_readings`) | Admitted readings of exactly zero lux and runs of them. zero_fraction is zero_n / n_valid. | `quality` | `observation_time.bout_gap_s` | A share of readings, not of time. A zero is a point, not a dark period, and does not tell darkness from a covered sensor. |
| Color validity (`ambient_light_color_validity`) | Admitted readings by state of their color point. color_valid_fraction is color_valid_n / n_valid. | `quality` | – | Valid means possible (x > 0, y > 0, x + y < 1), not accurate. |
| Sampling intervals (`ambient_light_intervals`) | Time between consecutive admitted readings. | `quality`, `sampling`, `intervals`, `timing`, `timing_class` | `observation_time.bout_gap_s`, `observation_time.interval_edges_s` | Describes what was seen. No cadence is expected. |
| Occupied bins (`ambient_light_occupancy`) | Bins of a fixed UTC grid that hold an admitted reading. | `quality` | `time.segment_minutes` | Descriptive. An occupied bin is not a covered one. |
| Bouts and gaps (`ambient_light_bouts_and_gaps`) | Readings that follow each other within the bout gap, and the silences between and around them. | `quality`, `durations` | `observation_time.bout_gap_s`, `observation_time.duration_edges_s` | The length of a bout is a span between readings, not measured time. The cause of a gap is unknown. |
| Repeated values (`ambient_light_repeated_values`) | Readings with the lux of the one before, and how concentrated values are. | `quality`, `sampling` | `observation_time.bout_gap_s` | Steady light repeats values as well. |
| Readings at a candidate limit (`ambient_light_boundary_readings`) | Admitted readings at 150,000 lux or another stated value. They stay valid. | `quality`, `boundaries` | `measurement.candidate_boundary_lux` | The limit of the sensor is not documented. |
| Eligibility (`ambient_light_eligibility`) | Whether a study's own rules allow the use of a window, apart from whether it can be computed. | `eligibility`, `usable_hours` | `eligibility.min_hour_readings`, `eligibility.min_hour_color_fraction`, `eligibility.min_usable_hours`, `eligibility.min_week_eligible_days`, `eligibility.min_window_eligible_days`, `eligibility.min_rolling_eligible_days` | No count of readings per hour is validated. The study profile leaves it undecided. |
| Comparable quality (`ambient_light_comparable_quality`) | The fields that every sensor of the shared workflow reports for a window. | `common_window` | – | supported_ms and estimated_ms are null, because a reading covers no time. |
| Readings by screen state (optional) (`ambient_light_screen_context`) | Admitted readings by the known screen state at their own time. | `context`, `context_state` | `context.max_screen_on_s`, `context.max_screen_off_s` | Shares of readings, not of time. Without an event the state is unknown, never off. |
| Processing status (`ambient_light_processing_status`) | Whether an episode was completed, from what, and why not. | `status` | – | A failed episode has a status row and nothing else. |

## Tables

`quality`, `intervals`, `eligibility` and `context` are one table per kind
of window, as `quality_hour`. The minute table has no fields that need
hours or days.

### `status`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `processing_state` | category | - | complete or failed. |
| `source_state` | category | - | What the source holds. Null: failed. |
| `n_devices` | Int64 | count | Devices with rows. Null: failed. |
| `raw_read` | bool | - | Whether a light file was opened for its rows. |
| `raw_read_reason` | category | - | Why. Null: no read was needed. |
| `n_files_opened` | int64 | count | Light files opened for their rows. |
| `n_screen_files_opened` | int64 | count | Screen files opened. |
| `stage_readings` | category | - | computed, reused, ... Null: failed. |
| `stage_context` | category | - | computed, reused, ... Null: failed. |
| `stage_windows` | category | - | computed, reused, ... Null: failed. |
| `stage_eligibility` | category | - | computed, reused, ... Null: failed. |
| `run_id` | category | - | Identity of inputs and settings. Null: failed. |
| `stop_reason` | category | - | Step a memory rule stopped. Null: none did. |
| `error_type` | category | - | Null: complete. |
| `error` | category | - | Text without paths or identifiers. Null: none. |

### `integrity`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `source_state` | category | - | What the source holds for the episode. |
| `episode_start_ms` | int64 | ms | Start, included. |
| `episode_end_ms` | int64 | ms | End, not included. |
| `n_files_source` | int64 | count | Listed files of the source. |
| `n_files_readable` | int64 | count | Of these, with a dated row. |
| `n_files_empty` | int64 | count | Of these, without a dated row. |
| `n_files_unreadable` | int64 | count | Of these, that could not be scanned. |
| `n_files_in_episode` | int64 | count | Files read for the episode. |
| `n_files_failed_on_read` | int64 | count | Files that failed while read. |
| `rows_read` | int64 | rows | Rows of the files that were read. |
| `rows_without_time` | int64 | rows | Of these, without a usable time. |
| `rows_outside_episode` | int64 | rows | Of these, outside the episode. |
| `rows_delivered` | int64 | rows | Of these, inside it. |
| `n_devices` | int64 | count | Devices with rows in the episode. |
| `n_rows_without_device` | int64 | rows | Delivered rows without a device id. |
| `boundary_known` | bool | - | A source interval is declared. |
| `boundary_status` | category | - | Relation of the episode to it. |
| `source_start_ms` | Int64 | ms | Its start. Null: not declared. |
| `source_end_ms` | Int64 | ms | Its end. Null: not declared. |

### `devices`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `device_state` | category | - | What makes the rows one device. |
| `n_files_delivering` | int64 | count | Files with rows of the device. |
| `sensor_placements` | category | - | Placement codes as the source writes them. Null: none is given. |
| `rows_in_episode` | int64 | rows | Delivered rows. |
| `lux_missing` | int64 | rows | Rows without usable lux: missing. |
| `lux_malformed` | int64 | rows | Rows without usable lux: malformed. |
| `lux_non_finite` | int64 | rows | Rows without usable lux: non_finite. |
| `lux_other_unit` | int64 | rows | Rows without usable lux: other_unit. |
| `lux_negative` | int64 | rows | Rows without usable lux: negative. |
| `n_invalid` | int64 | rows | Rows without usable lux, in all. |
| `n_repeats` | int64 | rows | Rows that repeat a reading exactly. |
| `n_conflicts` | int64 | rows | Rows that share a time and differ. None of them is used. |
| `n_valid` | int64 | count | Admitted readings: valid, distinct and undisputed. |
| `n_times_conflict` | int64 | count | Distinct times of these. |
| `n_times_invalid` | int64 | count | Distinct times with invalid rows only. |
| `rows_color_valid` | int64 | rows | Rows with valid lux and a possible color point. |
| `rows_color_missing` | int64 | rows | Rows with valid lux and no color point. |
| `rows_color_malformed` | int64 | rows | Rows with valid lux and an unreadable color point. |
| `rows_color_invalid` | int64 | rows | Rows with valid lux and an impossible color point. |
| `first_reading_ms` | Int64 | ms | First admitted reading. Null: none. |
| `last_reading_ms` | Int64 | ms | Last admitted reading. Null: none. |

### `sampling`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `interval_p05_ms` | float64 | ms | 5th percentile of intervals that interrupt nothing. Null: none. |
| `interval_p25_ms` | float64 | ms | 25th percentile of intervals that interrupt nothing. Null: none. |
| `interval_p50_ms` | float64 | ms | 50th percentile of intervals that interrupt nothing. Null: none. |
| `interval_p75_ms` | float64 | ms | 75th percentile of intervals that interrupt nothing. Null: none. |
| `interval_p95_ms` | float64 | ms | 95th percentile of intervals that interrupt nothing. Null: none. |
| `repeat_runs_n` | int64 | count | Runs of one value above zero. |
| `repeat_run_median_n` | float64 | readings | Their median length. Null: none. |
| `positive_n` | int64 | count | Admitted readings above zero. |
| `distinct_positive_n` | int64 | count | Distinct values above zero. |
| `most_common_positive_fraction` | float64 | proportion | Share of the commonest value above zero. Null: none. |
| `at_own_maximum_n` | int64 | count | Readings at the device's highest value. |
| `own_maximum_is_boundary` | bool | - | That value is a candidate boundary. |

### `timing`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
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
| `n_exact_repeats` | int64 | rows | Rows that repeat a reading exactly. |
| `n_conflicts` | int64 | rows | Rows that share a time and differ. None of them is used. |

### `timing_class`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `interval_class` | category | - | Class of the sensor's policy. |
| `support_status` | category | - | supported, unsupported, not_identifiable. |
| `reason` | category | - | Why the time is not supported. Null: it is. |
| `rule_version` | category | - | Version of the policy. |
| `n_intervals` | int64 | pairs | Pairs of the class; a true zero is kept. |
| `elapsed_ms` | int64 | ms | Their summed time. |
| `longest_ms` | Int64 | ms | The longest one. Null: no pair. |

### `durations`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `kind` | category | - | bout or gap. |
| `from_ms` | float64 | ms | Lower end of the class, included. |
| `to_ms` | float64 | ms | Upper end, not included. Infinite: the class is open. |
| `n` | int64 | count | Bouts or gaps of this length. |
| `elapsed_ms` | int64 | ms | Their summed length from reading to reading. |

### `boundaries`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `boundary_lux` | float64 | lux | Candidate boundary value of the settings. |
| `n` | int64 | count | Admitted readings at it. |

### `quality`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `resolution` | category | - | Kind of window. |
| `window_id` | category | - | Name of the window within its kind and episode. |
| `start_ms` | int64 | ms | Start, inside the episode; belongs to the window. |
| `end_ms` | int64 | ms | End, inside the episode; does not belong to it. |
| `nominal_start_ms` | int64 | ms | Start before the window was cut at the episode. |
| `nominal_end_ms` | int64 | ms | End before the window was cut at the episode. |
| `is_clipped` | bool | - | The episode cut the window. |
| `local_date` | category | - | Local day the window belongs to. Null: not one day. |
| `time_of_day` | category | - | Name of the clock window. Null: not one. |
| `anchor` | category | - | What weeks are counted from. Null: not a week. |
| `anchor_state` | category | - | fixed: does not depend on data; established: the first valid reading of the episode; not_established: there is none, and the first local day is used. Null: not a week. |
| `window_ms` | int64 | ms | Length inside the episode. |
| `observation_state` | category | - | Why the window does or does not hold readings. |
| `source_status` | category | - | Relation to the declared source interval. |
| `source_available_ms` | Int64 | ms | Time inside the declared interval. Null: none is declared. |
| `n_valid_outside_declared` | Int64 | count | Admitted readings outside the declared source interval. They contradict the declaration and are kept. Null: nothing is declared, or nothing is known. |
| `n_observed` | Int64 | count | Distinct observed times. Null: no source, an unreadable one, or outside the episode. |
| `n_valid` | Int64 | count | Admitted readings: valid, distinct and undisputed. Null: no source, an unreadable one, or outside the episode. |
| `zero_n` | Int64 | count | Of these, with a lux of exactly zero. Null: no source, an unreadable one, or outside the episode. |
| `n_invalid` | Int64 | count | Rows without a usable lux. Null: no source, an unreadable one, or outside the episode. |
| `n_repeats` | Int64 | count | Rows that repeat a reading exactly. Null: no source, an unreadable one, or outside the episode. |
| `n_conflicts` | Int64 | count | Rows that share a time and differ. None of them is used. Null: no source, an unreadable one, or outside the episode. |
| `n_times_conflict` | Int64 | count | Distinct times of these. Null: no source, an unreadable one, or outside the episode. |
| `n_times_invalid` | Int64 | count | Distinct times with invalid rows only. Null: no source, an unreadable one, or outside the episode. |
| `first_reading_ms` | Int64 | ms | Time of the first admitted reading. Null: none. |
| `last_reading_ms` | Int64 | ms | Time of the last admitted reading. Null: none. |
| `zero_fraction` | float64 | proportion | zero_n / n_valid. A share of readings, not of time. Null: n_valid is zero or unknown. |
| `color_valid_n` | Int64 | count | Admitted readings with x > 0, y > 0 and x + y < 1. Null: no source, an unreadable one, or outside the episode. |
| `color_missing_n` | Int64 | count | Admitted readings without a color point. Null: no source, an unreadable one, or outside the episode. |
| `color_malformed_n` | Int64 | count | Admitted readings with a color point that cannot be read. Null: no source, an unreadable one, or outside the episode. |
| `color_invalid_n` | Int64 | count | Admitted readings with an impossible color point. Null: no source, an unreadable one, or outside the episode. |
| `color_valid_fraction` | float64 | proportion | color_valid_n / n_valid. A share of readings, not of time. Null: n_valid is zero or unknown. |
| `interval_n` | Int64 | count | Intervals to the next reading that interrupt nothing. Null: no source, an unreadable one, or outside the episode. |
| `interval_mean_ms` | float64 | ms | Mean of these intervals. Null: none. |
| `interval_sd_ms` | float64 | ms | Their standard deviation. Null: fewer than two. |
| `bout_rate_hz` | float64 | Hz | interval_n / their summed time: the pace while readings follow each other. It expects nothing of the time without readings. Null: none. |
| `occupancy_bin_ms` | int64 | ms | Width of the UTC bins that occupancy counts. |
| `n_occupancy_bins` | Int64 | bins | Bins that the window touches, cut ones included. Null: no source, an unreadable one, or outside the episode. |
| `n_occupancy_bins_cut` | Int64 | bins | Of these, only partly inside the window. Null: no source, an unreadable one, or outside the episode. |
| `n_occupancy_bins_occupied` | Int64 | bins | Bins with an admitted reading inside the window. Null: no source, an unreadable one, or outside the episode. |
| `occupancy_fraction` | float64 | proportion | Occupied / touched bins. Descriptive: no cadence is expected and an occupied bin is not a covered one. Null: no bin, or nothing is known. |
| `n_empty_bin_runs` | Int64 | count | Runs of bins without a reading. Null: no source, an unreadable one, or outside the episode. |
| `longest_empty_bin_run` | Int64 | bins | Longest such run. Null: no source, an unreadable one, or outside the episode. |
| `n_bouts_started` | Int64 | count | Bouts whose first reading is here. Null: no source, an unreadable one, or outside the episode. |
| `bout_median_ms` | float64 | ms | Median time from first to last reading of these. Null: none starts here, or nothing is known. |
| `bout_longest_ms` | float64 | ms | Longest time from first to last reading of these. Null: none starts here, or nothing is known. |
| `n_gaps_started` | Int64 | count | Intervals above the bout gap that start here. Null: no source, an unreadable one, or outside the episode. |
| `gap_median_ms` | float64 | ms | Median of these. Null: none starts here, or nothing is known. |
| `gap_longest_ms` | float64 | ms | Longest of these. Null: none starts here, or nothing is known. |
| `gap_ms` | Int64 | ms | Time inside the window that lies in such gaps. Null: no source, an unreadable one, or outside the episode. |
| `edge_silence_ms` | Int64 | ms | Time inside the window before the first or after the last reading of the episode. Null: no source, an unreadable one, or outside the episode. |
| `n_zero_runs_started` | Int64 | count | Runs of consecutive zero readings that start here. A longer interval than the bout gap ends a run. Null: no source, an unreadable one, or outside the episode. |
| `zero_run_median_readings` | float64 | readings | Median number of readings of these. Null: none starts here, or nothing is known. |
| `zero_run_longest_readings` | float64 | readings | Longest number of readings of these. Null: none starts here, or nothing is known. |
| `adjacent_n` | Int64 | count | Readings with an earlier one in the same bout. Null: no source, an unreadable one, or outside the episode. |
| `repeat_n` | Int64 | count | Of these, with the same lux as the earlier one. Null: no source, an unreadable one, or outside the episode. |
| `repeat_nonzero_n` | Int64 | count | Of these, above zero. Null: no source, an unreadable one, or outside the episode. |
| `repeat_fraction` | float64 | proportion | repeat_n / adjacent_n. Null: none. |
| `repeat_run_longest_n` | Int64 | count | Most readings in a run of one value above zero that starts here. Null: no source, an unreadable one, or outside the episode. |
| `boundary_n` | Int64 | count | Readings at a candidate boundary value. Kept as valid. Null: no source, an unreadable one, or outside the episode. |
| `boundary_fraction` | float64 | proportion | boundary_n / n_valid. Null: n_valid is 0. |
| `n_hours` | Int64 | count | Clock hours, or parts of them. Null: no source, an unreadable one, or outside the episode. |
| `n_hours_with_reading` | Int64 | count | Of these, with a reading. Null: no source, an unreadable one, or outside the episode. |
| `n_days` | Int64 | count | Local days, or parts of them. Null: no source, an unreadable one, or outside the episode. |
| `n_days_with_reading` | Int64 | count | Of these, with a reading. Null: no source, an unreadable one, or outside the episode. |
| `reading_dispersion` | float64 | proportion | Evenness of the readings over the hours: entropy of the hours' shares of readings over its maximum. 1: all hours have as many. Null: fewer than two hours or no reading. |

### `intervals`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `resolution` | category | - | Kind of window. |
| `window_id` | category | - | Name of the window within its kind and episode. |
| `start_ms` | int64 | ms | Start, inside the episode; belongs to the window. |
| `end_ms` | int64 | ms | End, inside the episode; does not belong to it. |
| `from_ms` | float64 | ms | Lower end of the class, included. |
| `to_ms` | float64 | ms | Upper end, not included. Infinite: the class is open. |
| `n` | Int64 | count | Intervals, gaps included, that start here. Null: no source, an unreadable one, or outside the episode. |
| `fraction` | float64 | proportion | Share of all that start here. Null: none. |

### `common_window`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `resolution` | category | - | Kind of window. |
| `window_id` | category | - | Name of the window within its kind and episode. |
| `start_ms` | int64 | ms | Start, inside the episode; belongs to the window. |
| `end_ms` | int64 | ms | End, inside the episode; does not belong to it. |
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

### `common_accounting`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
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

### `eligibility`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `resolution` | category | - | Kind of window. |
| `window_id` | category | - | Name of the window within its kind and episode. |
| `start_ms` | int64 | ms | Start, inside the episode; belongs to the window. |
| `end_ms` | int64 | ms | End, inside the episode; does not belong to it. |
| `rule_version` | category | - | Label of the rule set. |
| `rule_status` | category | - | study_rule or candidate. |
| `is_computable` | bool | - | Holds a reading, so the fractions are defined. |
| `n_usable_hours` | Int64 | hours | Hours, or parts, that pass the hour rule. Null: it is not decided. |
| `n_eligible_days` | Int64 | days | Days that pass the day rule. Null: not decided, or the window is a part of a day. |
| `rule_result` | category | - | passed; failed; unavailable: nothing was observed to judge; unassessed: no rule applies or it is not decided. |
| `is_eligible` | boolean | - | The study may use the window. Null: a candidate rule, or unassessed. |
| `reasons` | category | - | Rules that fail, joined by ';', or the state. Null: it passed. |

### `usable_hours`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `resolution` | category | - | Kind of window. |
| `window_id` | category | - | Name of the window within its kind and episode. |
| `start_ms` | int64 | ms | Start, inside the episode; belongs to the window. |
| `end_ms` | int64 | ms | End, inside the episode; does not belong to it. |
| `time_of_day` | category | - | Clock window of the rule. |
| `n_usable_hours` | Int64 | hours | Usable hours in it. Null: not decided. |
| `n_needed` | Int64 | hours | Hours an eligible day needs. Null: no rule. |

### `context`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `device_id` | category | - | Device id as the export writes it; unknown, or <unidentified>-n for several files without one; none: there is no source. |
| `resolution` | category | - | Kind of window. |
| `window_id` | category | - | Name of the window within its kind and episode. |
| `start_ms` | int64 | ms | Start, inside the episode; belongs to the window. |
| `end_ms` | int64 | ms | End, inside the episode; does not belong to it. |
| `screen_state` | category | - | What is known about the screen stream. |
| `n_valid` | Int64 | count | Admitted readings: valid, distinct and undisputed. Null: no source, an unreadable one, or outside the episode. |
| `n_valid_screen_on` | Int64 | count | Readings while the screen was on. Null: no usable screen stream. |
| `n_valid_screen_off` | Int64 | count | Readings while the screen was off. Null: no usable screen stream. |
| `n_valid_screen_unknown` | Int64 | count | Readings while the screen was unknown. Null: no usable screen stream. |
| `screen_on_fraction` | float64 | proportion | On / (on + off) readings. A share of readings. Null: none of them. |
| `screen_known_fraction` | float64 | proportion | (on + off) / n_valid. Null: no reading or no usable screen stream. |
| `screen_on_ms` | Int64 | ms | Time the screen is known on. Null: as above. |
| `screen_off_ms` | Int64 | ms | Time the screen is known off. Null: as above. |

### `context_state`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person. |
| `stream` | category | - | screen. |
| `stream_state` | category | - | available, no_events, no_source_file, ... |
| `stream_error` | category | - | Type of the error. Null: none. |
