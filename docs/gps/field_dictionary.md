# GPS: tables and fields

Made by `workflows/render_gps_docs.py`. Do not edit by hand.

A null is never a zero. No table holds a coordinate. The older files under
`older/` have a part of these fields, with their former names, order and
types: see [migration.md](migration.md).

## Which workflow has which table

| Table | `clinical_weekly` | `daily_ema` |
|---|---|---|
| `status` | yes | yes |
| `integrity` | yes | yes |
| `source_days` | yes | yes |
| `day_timing` | yes | yes |
| `day_intervals` | yes | yes |
| `trip_allocation` | yes | – |
| `common_window` | yes | yes |
| `common_accounting` | yes | yes |
| `window_days` | yes | – |
| `windows` | yes | – |
| `ema_days` | – | yes |

## `status`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person and source. |
| `processing_state` | category | - | complete or failed. |
| `source_state` | category | - | What the source holds. Null: not known. |
| `raw_read` | bool | - | A source file was opened for its rows. |
| `raw_read_reason` | category | - | Why. Null: it was not needed. |
| `n_files_opened` | int64 | files | Opened for their rows. |
| `stage_evidence` | category | - | computed or reused. Null: failed. |
| `stage_shared` | category | - | Likewise. Null: failed. |
| `stage_features` | category | - | Likewise. Null: failed. |
| `run_id` | category | - | Digest of all dependencies. Null: failed. |
| `stop_reason` | category | - | Of a memory stop. Null: none. |
| `error_type` | category | - | Null: none. |
| `error` | category | - | Text without a path or name. Null: none. |

## `integrity`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person and source. |
| `source_state` | category | - | observed, no_fix_on_requested_days, ... |
| `episode_start_ms` | int64 | ms | Start of the period that was read. |
| `episode_end_ms` | int64 | ms | Its end, not included. |
| `n_files_source` | int64 | files | Files listed for the source. |
| `n_files_readable` | int64 | files | Readable, with a time. |
| `n_files_empty` | int64 | files | Readable, without a time. |
| `n_files_unreadable` | int64 | files | Not readable when listed. |
| `n_files_missing` | int64 | files | Named by the inventory and gone. |
| `n_files_failed_on_read` | int64 | files | Not readable when read. |
| `rows_read` | int64 | rows | Of the files that can hold rows of the period. |
| `rows_without_time` | int64 | rows | Without a time that can be placed. |
| `rows_outside_episode` | int64 | rows | Outside the period. |
| `rows_outside_requested_days` | int64 | rows | In it, on no requested date. |
| `rows_on_requested_days` | int64 | rows | The rows that days are made from. |
| `n_requested_days` | int64 | days | Distinct UTC dates. |
| `n_windows` | int64 | windows | Windows asked for. |
| `boundary_status` | category | - | Relation to the declared source interval. |
| `reference_digest` | category | - | Content of the reference that was used. |
| `reference_integrity` | category | - | verified: its files have the content they were saved with. not_recorded: it was saved before that was written down. |

## `source_days`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person and source. |
| `date` | category | - | UTC date. |
| `start_ms` | int64 | ms | UTC midnight. |
| `end_ms` | int64 | ms | The next one, not included. |
| `n_windows` | int64 | windows | Windows that hold the day. |
| `day_state` | category | - | What is known of the day. |
| `n_rows` | int64 | rows | Rows of the day. The next counts add up to it. |
| `n_kept` | int64 | rows | Fixes that intervals are made from. |
| `n_kept_out_of_range` | int64 | rows | Of a workflow without quality control: also used, with coordinates out of range or an accuracy not above zero. |
| `n_exact_repeat` | int64 | rows | Repeats of time, coordinates and accuracy. |
| `n_missing_field` | int64 | rows | Left out: missing_field. |
| `n_invalid_lat_lon` | int64 | rows | Left out: invalid_lat_lon. |
| `n_nonpositive_accuracy` | int64 | rows | Left out: nonpositive_accuracy. |
| `n_accuracy_above_max` | int64 | rows | Left out: accuracy_above_max. |
| `n_duplicate_timestamp` | int64 | rows | Left out: duplicate_timestamp. |
| `n_observed_times` | Int64 | timestamps | Distinct times. Null: no source. |
| `n_valid_times` | Int64 | timestamps | Used for intervals. Null: no source. |
| `n_raw_rows` | int64 | rows | Rows the features count as raw. |
| `n_unique_timestamps` | int64 | timestamps | Times that intervals rest on. |
| `n_intervals` | int64 | pairs | Pairs of consecutive fixes. |
| `n_supported_edges` | int64 | pairs | At most max_gap_ms apart. |
| `supported_duration_ms` | float64 | ms | Their time. |
| `supported_fraction_of_day` | float64 | ratio | Of the whole UTC day. |
| `supported_displacement_distance_m` | float64 | m | Displacement beyond the accuracies, over supported pairs. Null: none. |
| `supported_radius_of_gyration_m` | float64 | m | Weighted by time. Null: none. |
| `displacement_edge_count` | Int64 | pairs | Pairs behind it. Null: no support. |
| `implausible_transition_count` | Int64 | pairs | Faster than the limit. Null: so. |
| `implausible_transition_fraction` | float64 | ratio | Of the pairs. Null: none. |
| `spatially_supported_duration_ms` | float64 | ms | With coordinates. Null: none. |
| `spatial_counts` | category | - | Supported pairs by spatial status. Null: none. |
| `n_stays` | Int64 | stays | Anchor compatible stays. Null: no supported pair. |

## `day_timing`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person and source. |
| `date` | category | - | UTC date. |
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

## `day_intervals`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person and source. |
| `date` | category | - | UTC date. |
| `interval_class` | category | - | Class of the sensor's policy. |
| `support_status` | category | - | supported, unsupported, not_identifiable. |
| `reason` | category | - | Why the time is not supported. Null: it is. |
| `rule_version` | category | - | Version of the policy. |
| `n_intervals` | int64 | pairs | Pairs of the class; a true zero is kept. |
| `elapsed_ms` | int64 | ms | Their summed time. |
| `longest_ms` | Int64 | ms | The longest one. Null: no pair. |

## `trip_allocation`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person and source. |
| `window_id` | category | - | Clinical window. |
| `allocation_timezone` | category | - | Calendar the trips are divided on. |
| `n_trips` | int64 | trips | Trips found in the window. |
| `n_trips_in_window` | int64 | trips | Depart on a date of the window. |
| `n_trips_outside_window` | int64 | trips | Depart on another allocation date. |
| `n_dates_outside_window` | int64 | days | Allocation dates of no window day. |
| `n_dates_without_support` | int64 | days | Window dates that get a trip value and have no supported time. |
| `path_length_m` | float64 | m | Smoothed length of all trips. Null: none. |
| `path_length_in_window_m` | float64 | m | Given to dates of the window. Null: none. |
| `path_length_outside_window_m` | float64 | m | Given to others: lost. Null: none. |

## `common_window`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person and source. |
| `resolution` | category | - | utc_day or clinical_window. |
| `window_id` | category | - | The date, or the clinical window. |
| `start_ms` | int64 | ms | Requested start. |
| `end_ms` | int64 | ms | Requested end, not included. |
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

## `common_accounting`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `episode_id` | category | - | Study period of the person and source. |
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

## `window_days`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `location_entropy_nats` | float64 | nats | Entropy of time over places. Null: none. |
| `location_entropy_status` | category | - | observed_value, observed_zero or why not. |
| `effective_number_places` | float64 | places | exp(entropy). Null: as the entropy. |
| `dominant_place_id` | Int64 | - | Place with most time. Null: no place. |
| `dominant_place_time_ms` | float64 | ms | Its time. Null: no place. |
| `dominant_place_fraction` | float64 | ratio | Of the time at places. Null: none. |
| `dominant_place_status` | category | - | observed_value, or why there is none. |
| `n_observed_places` | int64 | places | Places with time. |
| `assigned_place_time_ms` | float64 | ms | Time at places. |
| `supported_duration_ms` | float64 | ms | Time between supported pairs of fixes. |
| `place_time_fraction_of_supported` | float64 | ratio | Time at places / supported time. Null: no supported time. |
| `unassigned_supported_duration_ms` | float64 | ms | Supported time at no place. |
| `shared_location_entropy_nats` | float64 | nats | Entropy over the reference's places. Null: none. |
| `away_location_entropy_nats` | float64 | nats | Entropy over places but home. Null: home is not known, or no time away. |
| `away_effective_number_places` | float64 | places | exp of it. Null: as it. |
| `away_place_count` | Int64 | places | Places but home. Null: home is not known. |
| `home_stationary_fraction` | float64 | ratio | Time at home / at places. Null: so. |
| `home_away_binary_entropy_nats` | float64 | nats | Entropy of home or not. Null: so. |
| `entropy_decomposition_residual` | float64 | nats | Total less its parts. Null: so. |
| `away_location_entropy_status` | category | - | Why it is null, or observed_*. |
| `shared_place_time_fraction` | float64 | ratio | At them / supported. Null: none. |
| `shared_home_status` | category | - | State of the reference's home. |
| `shared_home_place_candidate_id` | Int64 | - | Its place. Null: none was found. |
| `shared_home_confidence` | float64 | ratio | Share of nights at it. Null: none. |
| `shared_place_reference_scope` | category | - | What the reference was made from. |
| `shared_entropy_day_eligible` | bool | - | Enough supported time and a place. |
| `shared_entropy_coverage_status` | category | - | eligible, or why not. |
| `shared_eligible_location_entropy_nats` | float64 | nats | Null: not eligible. |
| `shared_eligible_away_entropy_nats` | float64 | nats | Null: not eligible, or away. |
| `clinical_window_id` | category | - | Clinical window. |
| `participant_id` | category | - | Person. |
| `mindlamp_uid` | category | - | Source. |
| `cohort` | category | - | As requested. |
| `assessment_date` | datetime64[us] | - | UTC date of the assessment. |
| `date` | category | - | UTC date. |
| `window_day` | int64 | days | -6 to 0, from the assessment date. |
| `compatibility_multiplier` | float64 | - | Of the window's own places. |
| `n_window_place_candidates` | int64 | places | Places of the window. |
| `has_raw_gps` | bool | - | The day has a row. |
| `supported_fraction_of_day` | float64 | ratio | Of the whole UTC day. |
| `n_raw_rows` | int64 | rows | Rows of the day. |
| `n_unique_timestamps` | int64 | timestamps | Times that intervals rest on. |
| `n_intervals` | int64 | pairs | Pairs of consecutive fixes. |
| `n_supported_edges` | int64 | pairs | At most max_gap_ms apart. |
| `supported_displacement_distance_m` | float64 | m | Displacement beyond the accuracies, over supported pairs. Null: none. |
| `supported_radius_of_gyration_m` | float64 | m | Weighted by time. Null: none. |
| `displacement_edge_count` | Int64 | pairs | Pairs behind it. Null: no support. |
| `implausible_transition_count` | Int64 | pairs | Faster than the limit. Null: so. |
| `implausible_transition_fraction` | float64 | ratio | Of the pairs. Null: none. |
| `spatially_supported_duration_ms` | float64 | ms | With coordinates. Null: none. |
| `trip_count_obs` | Int64 | trips | Trips that depart on the allocation date of this name. Null: unavailable. Zero needs supported time and places. |
| `trip_path_length_obs_m` | float64 | m | Smoothed length, divided over dates by a proxy. Null: unavailable. |
| `trip_path_raw_obs_m` | float64 | m | Unsmoothed, likewise. Null: unavailable. |
| `trip_displacement_obs_m` | float64 | m | Place to place, on departure. Null: so. |
| `trip_endpoint_displacement_obs_m` | float64 | m | Fix to fix, likewise. Null: so. |
| `trip_smoothing_coverage` | float64 | ratio | Share smoothed. Null: no trip. |
| `cross_midnight_trip` | bool | - | A trip passes midnight of the allocation zone. |
| `trip_allocation_proxy_method` | category | - | whole_trip, a named proxy, no_trips. |
| `feature_day_usable` | bool | - | The day has the three place figures. |
| `study_id` | category | - | Study. |
| `episode_id` | category | - | Study period of the person and source. |

## `windows`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `clinical_window_id` | category | - | Clinical window. |
| `participant_id` | category | - | Person. |
| `mindlamp_uid` | category | - | Source. |
| `cohort` | category | - | As requested. |
| `assessment_date` | datetime64[us] | - | UTC date of the assessment. |
| `requested_days` | int64 | days | Dates of the window. |
| `days_with_raw` | int64 | days | Of these, with a row. |
| `usable_feature_days` | int64 | days | Of these, with the place figures. |
| `mean_supported_fraction` | float64 | ratio | mean over the dates. |
| `median_supported_fraction` | float64 | ratio | median over the dates. |
| `location_entropy_mean` | float64 | nats | mean of the days with a value, each once. Null: none. |
| `location_entropy_median` | float64 | nats | median of the days with a value, each once. Null: none. |
| `effective_places_mean` | float64 | places | mean of the days with a value, each once. Null: none. |
| `effective_places_median` | float64 | places | median of the days with a value, each once. Null: none. |
| `dominant_place_fraction_mean` | float64 | ratio | mean of the days with a value, each once. Null: none. |
| `dominant_place_fraction_median` | float64 | ratio | median of the days with a value, each once. Null: none. |
| `observed_places_mean` | float64 | places | mean of the days with a value, each once. Null: none. |
| `observed_places_median` | float64 | places | median of the days with a value, each once. Null: none. |
| `displacement_distance_mean_m` | float64 | m | mean of the days with a value, each once. Null: none. |
| `displacement_distance_median_m` | float64 | m | median of the days with a value, each once. Null: none. |
| `radius_of_gyration_mean_m` | float64 | m | mean of the days with a value, each once. Null: none. |
| `radius_of_gyration_median_m` | float64 | m | median of the days with a value, each once. Null: none. |
| `pooled_location_entropy_nats` | float64 | nats | Of the pooled time. Null: none. |
| `pooled_away_location_entropy_nats` | float64 | nats | But home. Null: home or away. |
| `pooled_home_stationary_fraction` | float64 | ratio | At home. Null: no home. |
| `pooled_geographic_diameter_m` | float64 | m | Of its places. Null: no place. |
| `pooled_max_distance_from_home_m` | float64 | m | Of a place. Null: no home. |
| `pooled_n_significant_places` | Int64 | places | Long stays. Null: no stay. |
| `pooled_n_significant_transitions` | Int64 | moves | Between. Null: no stay. |
| `pooled_away_place_count` | Int64 | places | But home. Null: no home. |
| `pooled_away_effective_number_places` | float64 | places | But home. Null: no home. |
| `pooled_entropy_decomposition_residual` | float64 | nats | Check. Null: no home. |
| `pooled_away_location_entropy_status` | category | - | State. Null: never. |
| `pooled_place_time_fraction` | float64 | ratio | At places. Null: no support. |
| `shared_home_status` | category | - | State of the reference's home. |
| `shared_home_place_candidate_id` | Int64 | - | Its place. Null: none was found. |
| `shared_home_confidence` | float64 | ratio | Share of nights at it. Null: none. |
| `shared_place_reference_scope` | category | - | What the reference was made from. |
| `pooled_eligible_days` | int64 | days | Eligible days. Null: never. |
| `pooled_eligible_supported_duration_ms` | float64 | ms | Their time. Null: never. |
| `pooled_eligible_location_entropy_nats` | float64 | nats | Of these days. Null: none. |
| `pooled_eligible_place_count` | int64 | places | Of these days. Null: never. |
| `pooled_eligible_effective_number_places` | float64 | places | So. Null: none. |
| `pooled_eligible_away_place_count` | Int64 | places | But home. Null: no home. |
| `pooled_eligible_away_effective_number_places` | float64 | places | So. Null: no home. |
| `pooled_eligible_entropy_decomposition_residual` | float64 | nats | Check. Null: no home. |
| `pooled_eligible_away_location_entropy_nats` | float64 | nats | But home. Null: no home. |
| `pooled_eligible_home_stationary_fraction` | float64 | ratio | At home. Null: no home. |
| `pooled_eligible_away_entropy_status` | category | - | State. Null: never. |
| `pooled_eligible_place_time_fraction` | float64 | ratio | At places. Null: no support. |
| `trip_count_obs_weekly` | Int64 | trips | Sum over dates. Null: no value. |
| `trip_path_length_obs_weekly_m` | float64 | m | Sum over dates. Null: no value. |
| `trip_path_raw_obs_weekly_m` | float64 | m | Sum over dates. Null: no value. |
| `trip_displacement_obs_weekly_m` | float64 | m | Sum over dates. Null: no value. |
| `trip_days_with_estimates` | int64 | days | Dates with a length. |
| `trip_smoothing_coverage_mean` | float64 | ratio | Of dates with a trip. Null: no. |
| `depression_score` | float64 | points | As requested. Null: incomplete, or none. |
| `anxiety_score` | float64 | points | As requested. Null: incomplete, or none. |
| `study_id` | category | - | Study. |
| `episode_id` | category | - | Study period of the person and source. |

## `ema_days`

| Field | Type | Unit | Meaning |
|---|---|---|---|
| `participant_id` | category | - | Person. |
| `date` | category | - | UTC date. |
| `anxiety` | number | points | Daily survey, as given. Null: not given. |
| `mood` | number | points | Daily survey, as given. Null: not given. |
| `daily_function` | number | points | Daily survey, as given. Null: not given. |
| `n_raw_gps_points` | int64 | rows | Rows of the day after exact repeats. |
| `has_raw_gps` | bool | - | There is one. |
| `gps_observability_status` | category | - | State of the day's times. Null: no row. |
| `gps_observability_window_start_ms` | Int64 | ms | Start of the day. Null: no row. |
| `gps_observability_window_end_ms` | Int64 | ms | End of the day. Null: no row. |
| `gps_observability_window_duration_ms` | Int64 | ms | Its length. Null: no row. |
| `gps_observability_max_gap_ms` | Int64 | ms | The gap limit. Null: no row. |
| `gps_observability_n_input_timestamps` | Int64 | rows | Rows after exact repeats. Null: no row. |
| `gps_observability_n_invalid_timestamps` | Int64 | rows | Without a time. Null: no row. |
| `gps_observability_n_outside_window` | Int64 | rows | Outside the day. Null: no row. |
| `gps_observability_n_duplicate_timestamps` | Int64 | rows | At a time already seen. Null: no row. |
| `gps_observability_n_observations` | Int64 | timestamps | Distinct times. Null: no row. |
| `gps_observability_n_supported_edges` | Int64 | pairs | Within the limit. Null: no row. |
| `gps_observability_n_observable_segments` | Int64 | segments | Between longer gaps. Null: no row. |
| `gps_observability_observed_duration_ms` | Int64 | ms | Time of these pairs. Null: no row. |
| `gps_observability_unobserved_duration_ms` | Int64 | ms | The rest of the day. Null: no row. |
| `gps_observability_observability` | float64 | ratio | Observed / day. Null: no row. |
| `gps_observability_longest_unobserved_gap_ms` | Int64 | ms | Longest gap, edges of the day included. Null: no row. |
| `gps_observability_leading_gap_ms` | Int64 | ms | Before the first time. Null: no row. |
| `gps_observability_trailing_gap_ms` | Int64 | ms | After the last time. Null: no row. |
| `gps_observability_first_observation_ms` | Int64 | ms | First time. Null: no row. |
| `gps_observability_last_observation_ms` | Int64 | ms | Last time. Null: no row. |
| `gps_observability_observation_span_ms` | Int64 | ms | Between them. Null: no row. |
| `gps_observability_median_sampling_interval_ms` | number | ms | Of all pairs. Null: no pair. |
| `n_gps_intervals` | Int64 | pairs | Pairs. Null: no row. |
| `n_supported_intervals` | Int64 | pairs | Within the limit. Null: no pair. |
| `supported_duration_ms` | float64 | ms | Their time. Null: no pair. |
| `supported_fraction_of_day` | float64 | ratio | Of the UTC day. Null: no pair. |
| `n_spatial_accuracy_overlap` | Int64 | pairs | Pairs where the accuracy circles overlap. Null: none. |
| `n_spatial_displacement_exceeds_accuracy` | Int64 | pairs | Pairs where the distance is longer than both accuracies. Null: none. |
| `n_spatial_accuracy_unavailable` | Int64 | pairs | Pairs where an accuracy is missing. Null: none. |
| `supported_displacement_distance_m` | float64 | m | Displacement beyond the accuracies, over supported pairs. Null: none. |
| `supported_radius_of_gyration_m` | float64 | m | Weighted by time. Null: none. |
| `displacement_edge_count` | Int64 | pairs | Pairs behind it. Null: no support. |
| `implausible_transition_count` | Int64 | pairs | Faster than the limit. Null: so. |
| `implausible_transition_fraction` | float64 | ratio | Of the pairs. Null: none. |
| `spatially_supported_duration_ms` | float64 | ms | With coordinates. Null: none. |
| `n_anchor_location_episodes` | Int64 | stays | Stays. Null: no support. |
| `n_place_candidates_model` | Int64 | places | Places of the day. Null: so. |
| `location_entropy_nats` | float64 | nats | Entropy of time over places. Null: none. |
| `location_entropy_status` | category | - | observed_value, observed_zero or why not. Null: so. |
| `effective_number_places` | float64 | places | exp(entropy). Null: as the entropy. |
| `dominant_place_id` | Int64 | - | Place with most time. Null: no place. |
| `dominant_place_time_ms` | float64 | ms | Its time. Null: no place. |
| `dominant_place_fraction` | float64 | ratio | Of the time at places. Null: none. |
| `dominant_place_status` | category | - | observed_value, or why there is none. Null: so. |
| `n_observed_places` | Int64 | places | Places with time. Null: so. |
| `assigned_place_time_ms` | float64 | ms | Time at places. Null: so. |
| `place_time_fraction_of_supported` | float64 | ratio | Time at places / supported time. Null: no supported time. |
| `unassigned_supported_duration_ms` | float64 | ms | Supported time at no place. Null: so. |
| `gps_feature_status` | category | - | ok, or the first step that had nothing. |
| `shared_location_entropy_nats` | float64 | nats | Entropy over the reference's places. Null: none. |
| `shared_effective_number_places` | float64 | places | exp of it. Null: none. |
| `shared_n_observed_places` | int64 | places | Places with time. |
| `shared_assigned_place_time_ms` | float64 | ms | Time at them. |
| `shared_place_time_fraction` | float64 | ratio | At them / supported. Null: none. |
| `shared_home_status` | category | - | State of the reference's home. |
| `shared_home_place_candidate_id` | Int64 | - | Its place. Null: none was found. |
| `shared_home_confidence` | float64 | ratio | Share of nights at it. Null: none. |
| `shared_place_reference_scope` | category | - | What the reference was made from. |
| `shared_entropy_day_eligible` | bool | - | Enough supported time and a place. |
| `shared_entropy_coverage_status` | category | - | eligible, or why not. |
| `shared_eligible_location_entropy_nats` | float64 | nats | Null: not eligible. |
| `shared_eligible_away_entropy_nats` | float64 | nats | Null: not eligible, or away. |
| `away_location_entropy_nats` | float64 | nats | Entropy over places but home. Null: home is not known, or no time away. |
| `away_effective_number_places` | float64 | places | exp of it. Null: as it. |
| `away_place_count` | Int64 | places | Places but home. Null: home is not known. |
| `home_stationary_fraction` | float64 | ratio | Time at home / at places. Null: so. |
| `home_away_binary_entropy_nats` | float64 | nats | Entropy of home or not. Null: so. |
| `entropy_decomposition_residual` | float64 | nats | Total less its parts. Null: so. |
| `away_location_entropy_status` | category | - | Why it is null, or observed_*. |
| `mindlamp_uid` | category | - | Source. |
| `study_id` | category | - | Study. |
| `episode_id` | category | - | Study period of the person and source. |
