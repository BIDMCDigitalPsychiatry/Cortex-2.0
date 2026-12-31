# Fields of the validation tables

Schema 2.0. Written from `validation/tables.py`. Times are UTC milliseconds, intervals half-open. A column is never null unless its text says when.

## references

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `reference_id` | category | - | Names the exact content of the study's tables. |
| `gps_workflow` | category | - | clinical_weekly or daily_ema. Null: no GPS. |
| `window_kind` | category | - | daily, weekly or supplied. |
| `is_hourly` | bool | - | It can be used by the hour. |
| `hourly_problem` | category | - | Why it cannot. Null: it can. |
| `n_whole_hours` | int64 | clock hours | Whole local clock hours of its windows, each once. Only these are used by the hour. |
| `n_other_windows` | int64 | windows | In the analysis and not a whole hour. |
| `n_repeated_hours` | int64 | windows | Further windows of an hour that is counted already. |
| `settings_hash` | category | - | Settings of the study. |
| `plan_fingerprint` | category | - | Its requested population and windows. |
| `n_participants` | int64 | persons | Requested persons. |
| `n_enrollments` | int64 | enrollments | Requested enrollments. |
| `n_windows` | int64 | windows | Requested windows. |

## availability

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `question` | category | - | reliability, sampling, missingness, thresholds or resolution. |
| `analysis` | category | - | Part of the question. |
| `study_label` | category | - | Reference study. Null: none is needed. |
| `needs` | category | - | published: saved evidence is enough. observations: rows are read again. made_up: a generated recording. |
| `state` | category | - | available, unavailable or not_requested. |
| `reason` | category | - | Why it is not available. Null: it is. |

## experiments

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `experiment_id` | category | - | Experiment, a row of experiments. |
| `experiment_group` | category | - | The same for all repeats of one experiment. |
| `family` | category | - | control, loss, placement, thinning, mechanism, synchrony or bins. |
| `pattern` | category | - | none, distributed, contiguous, repeated, complete or thinned. |
| `retained_target` | float64 | ratio | Share of an affected day's slots that is kept. |
| `n_outages` | int64 | outages | Outages in an affected day; 0: single slots. |
| `placement` | category | - | random, active or quiet hours, or the local clock time at which the outage starts. |
| `mechanism` | category | - | What decides which days are affected: random, calendar or activity. all_days: all are. |
| `synchronized` | bool | - | All sensors lose the same slots. |
| `low_share` | float64 | ratio | Share of the days that a mechanism affects. |
| `slot_ms` | int64 | ms | Width of a slot; 0: no slots. |
| `replicate` | int64 | - | Number of the random mask. |
| `is_random` | bool | - | A random number has a part in it. |
| `bin_anchor` | category | - | Anchor of the bins. Null: that of the study. |
| `partial_bins` | category | - | Treatment of cut bins. Null: that of the study. |

## reference_windows

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `stream` | category | - | Sensor. |
| `member_ms` | int64 | ms | Time the window asks for. |
| `n_observations` | Int64 | observations | Admitted. Null: nothing was read. |
| `supported_ms` | Int64 | ms | Time the sensor's rule supports. Null: the sensor supports no duration, or nothing was read. |
| `longest_gap_ms` | Int64 | ms | Longest stretch without support where the source was read. Null: as supported_ms, or no time is known. |
| `n_hours_observed` | Int64 | clock hours | Clock hours with an observation. Null: nothing was read, or several devices are not joined. |
| `n_quarters_observed` | Int64 | quarters | Quarters of the time from start to end of the window that hold the time of an observation. Null: as n_hours_observed. |
| `n_quarters_requested` | int64 | quarters | Quarters of which any time is requested: 4, or fewer for a window that was cut or has gaps. |
| `n_days_observed` | Int64 | days | Days from the window's start with one. Null: as n_hours_observed. |
| `n_days_supported` | Int64 | days | Of these days, with at least day_support_fraction of supported time. Null: as supported_ms. |
| `is_reference` | bool | - | The window meets every criterion of the study file. They were fixed before any error was known. |
| `failed_criteria` | category | - | Those it does not meet, joined by \|. Null: none. |
| `unavailable_criteria` | category | - | Those that cannot be told, because the value is not known, or why the sensor as a whole is not known. Null: none. |
| `weekday` | category | - | Local weekday on which the window starts. |
| `study_day` | int64 | days | Study day on which it starts, from 1. |
| `phone_platform` | category | - | As the study wrote it, mixed or not_given. |
| `cadence` | category | - | As the study wrote it, mixed or not_given. |

## reference_measures

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `stream` | category | - | Sensor. |
| `source_participant_id` | category | - | Source. Null: none, or several. |
| `device_id` | category | - | Device. Null: not told apart, or none recorded. |
| `measure_id` | category | - | Measure as its sensor names it. |
| `unit` | category | - | Unit. Null: no such measure. |
| `n_base` | Int64 | - | What the value rests on: epochs, pairs or readings. Null: not given. |
| `epoch_rule_set` | category | - | The one rule for epochs that min_epoch_coverage is about. Null: none, or no epochs. |
| `n_epochs_passed` | Int64 | epochs | That pass it. Null: it does not cover this. |
| `n_epochs_expected` | Int64 | epochs | Of the whole window. Denominator. Null: as before. |
| `epoch_coverage` | float64 | ratio | n_epochs_passed / n_epochs_expected. Null: as before. |
| `is_reference` | bool | - | A reference window whose value meets min_n_base and min_epoch_coverage too, where the study file has them. |
| `failed_criteria` | category | - | Of the window and the value, joined by \|. Null: none. |
| `unavailable_criteria` | category | - | Of both, that cannot be told. Null: none. |

## outage_placements

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `experiment_id` | category | - | Experiment, a row of experiments. |
| `study_date` | category | - | Local date on which the study day begins. |
| `requested` | category | - | active, quiet, or a local clock time. |
| `requested_local` | category | - | That time with its date, which is the next one for a time before the day begins. Null: active or quiet. |
| `start_ms` | Int64 | ms | Start of the outage. Null: see reason. |
| `end_ms` | Int64 | ms | Its end. Null: see reason. |
| `start_local` | category | - | Start by the local clock. Null: see reason. |
| `note` | category | - | rounded_up_to_a_slot: begins later, with the next slot. clock_time_skipped: the clock never shows the time, so it begins after the skip. first_of_two: the clock shows it twice. Null: none of these. |
| `reason` | category | - | Why the experiment is not made for the enrollment. Null: it is. |

## realized_loss

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `experiment_id` | category | - | Experiment, a row of experiments. |
| `window_id` | category | - | Window, as the study names it. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `stream` | category | - | Sensor. |
| `evidence_state` | category | - | State of the sensor after the loss. |
| `removed_ms` | int64 | ms | Time of the window that was taken away. |
| `retained_time_fraction` | float64 | ratio | 1 - removed_ms / member_ms. |
| `n_reference` | Int64 | observations | Before the loss. Null: nothing was read. |
| `member_ms` | int64 | ms | Time the window asks for. |
| `n_observations` | Int64 | observations | Admitted. Null: nothing was read. |
| `supported_ms` | Int64 | ms | Time the sensor's rule supports. Null: the sensor supports no duration, or nothing was read. |
| `longest_gap_ms` | Int64 | ms | Longest stretch without support where the source was read. Null: as supported_ms, or no time is known. |
| `n_hours_observed` | Int64 | clock hours | Clock hours with an observation. Null: nothing was read, or several devices are not joined. |
| `n_quarters_observed` | Int64 | quarters | Quarters of the time from start to end of the window that hold the time of an observation. Null: as n_hours_observed. |
| `n_quarters_requested` | int64 | quarters | Quarters of which any time is requested: 4, or fewer for a window that was cut or has gaps. |
| `n_days_observed` | Int64 | days | Days from the window's start with one. Null: as n_hours_observed. |
| `n_days_supported` | Int64 | days | Of these days, with at least day_support_fraction of supported time. Null: as supported_ms. |
| `observations_retained` | float64 | ratio | n_observations / n_reference. Null: none before. |
| `support_retained` | float64 | ratio | supported_ms over that before the loss. Null: none before, or no duration. |

## paired

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `experiment_id` | category | - | Experiment, a row of experiments. |
| `window_id` | category | - | Window, as the study names it. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `stream` | category | - | Sensor. |
| `source_participant_id` | category | - | Source. Null: none, or several. |
| `device_id` | category | - | Device. Null: not told apart, or none recorded. |
| `measure_id` | category | - | Measure as its sensor names it. |
| `unit` | category | - | Unit of the values and the error. |
| `is_reference_window` | bool | - | The value is a reference value by reference_measures. Summaries of error use these only. |
| `reference_value` | float64 | unit | Before the loss. Null: see reference_reason. |
| `reference_reason` | category | - | Why there was none. Null: there was. |
| `value` | float64 | unit | After it. Null: see reason. |
| `reason` | category | - | Why there is none. Null: there is. |
| `error` | float64 | unit | value - reference_value. Null: one of them is. |
| `relative_error` | float64 | ratio | error / reference_value. Null: no error, or the unit or a reference of zero gives it no meaning. |
| `computability` | category | - | kept, lost, gained or never. |
| `reference_decision` | category | - | Shipped rule before the loss. |
| `decision` | category | - | The same rule after it. |

## loss_summary

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `experiment_group` | category | - | As in experiments. |
| `family` | category | - | control, loss, placement, thinning, mechanism, synchrony or bins. |
| `pattern` | category | - | none, distributed, contiguous, repeated, complete or thinned. |
| `retained_target` | float64 | ratio | Share of an affected day's slots that is kept. |
| `n_outages` | int64 | outages | Outages in an affected day; 0: single slots. |
| `placement` | category | - | random, active or quiet hours, or the local clock time at which the outage starts. |
| `mechanism` | category | - | What decides which days are affected: random, calendar or activity. all_days: all are. |
| `synchronized` | bool | - | All sensors lose the same slots. |
| `stream` | category | - | Sensor. |
| `measure_id` | category | - | Measure. |
| `grouping` | category | - | all, phone_platform, cadence or jitter_stratum. |
| `level` | category | - | Value of it. |
| `statistic` | category | - | What is estimated; see the guide. |
| `weighting` | category | - | participant: every person counts once. pooled: every value counts once. none: the statistic has no such choice. |
| `unit` | category | - | Unit of estimate and interval. |
| `estimate` | float64 | unit | Null: see reason. |
| `ci_low` | float64 | unit | Lower end of the interval from drawing whole persons. Null: see reason. |
| `ci_high` | float64 | unit | Its upper end. Null: as ci_low. |
| `n_participants` | int64 | persons | Persons with a value in it. |
| `n_windows` | int64 | windows | Different windows in it; repeats count once. |
| `n_values` | int64 | values | Values in it, repeats included. |
| `reason` | category | - | Why the estimate or its interval is null. Null: neither is. |

## stability_pairs

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `stream` | category | - | Sensor. |
| `device_id` | category | - | Device whose values are compared. Null: not told apart. Two devices are never joined. |
| `measure_id` | category | - | Measure. |
| `unit` | category | - | Unit of the values. |
| `method` | category | - | unadjusted: mean of all windows with a value. matched: only weekdays, or local hours and weekdays, that both periods have, each with the same weight. |
| `period_a` | int64 | - | Earlier period, from 1. |
| `period_b` | int64 | - | Later period. |
| `n_requested_a` | int64 | windows | Requested windows of the earlier period. |
| `n_requested_b` | int64 | windows | Of the later one. |
| `n_a` | int64 | windows | Used of the earlier one. |
| `n_b` | int64 | windows | Used of the later one. |
| `n_cells` | Int64 | cells | Weekdays, or hours and weekdays, in both. Null: unadjusted. |
| `value_a` | float64 | unit | Earlier period. Null: see reason. |
| `value_b` | float64 | unit | Later period. Null: see reason. |
| `change` | float64 | unit | value_b - value_a. Null: see reason. |
| `ci_low` | float64 | unit | Interval of the change from drawing blocks of consecutive days. Null: see reason. |
| `ci_high` | float64 | unit | Null: as ci_low. |
| `rank_a` | float64 | - | Rank among persons, 1 lowest. Null: not ranked. |
| `rank_b` | float64 | - | The same later. Null: not ranked. |
| `is_ranked` | bool | - | Used for ranks and agreement: the first pair of a person that has both values. |
| `reason` | category | - | Why a value or interval is null. Null: none is. |

## stability_summary

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `stream` | category | - | Sensor. |
| `measure_id` | category | - | Measure. |
| `method` | category | - | unadjusted or matched. |
| `period_a` | int64 | - | Earlier period. |
| `period_b` | int64 | - | Later period. |
| `statistic` | category | - | What is estimated; see the guide. |
| `weighting` | category | - | participant: every person counts once. pooled: every value counts once. none: the statistic has no such choice. |
| `unit` | category | - | Unit of estimate and interval. |
| `estimate` | float64 | unit | Null: see reason. |
| `ci_low` | float64 | unit | Lower end of the interval from drawing whole persons. Null: see reason. |
| `ci_high` | float64 | unit | Its upper end. Null: as ci_low. |
| `n_participants` | int64 | persons | Persons with a value in it. |
| `n_windows` | int64 | windows | Different windows in it; repeats count once. |
| `n_values` | int64 | values | Values in it, repeats included. |
| `reason` | category | - | Why the estimate or its interval is null. Null: neither is. |

## cadence

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `stream` | category | - | Sensor. |
| `device_id` | category | - | Device. |
| `phone_platform` | category | - | As the study wrote it, mixed or not_given. |
| `dimension` | category | - | all, local_hour or study_day. |
| `level` | category | - | Value of it, for the later of two readings. |
| `n_observations` | int64 | observations | Admitted readings. |
| `n_intervals` | int64 | intervals | Between consecutive readings, none across a boundary of the sensor's workflow. |
| `p01_ms` | float64 | ms | 1 of 100 intervals are at most so long, to 1 in 100. Null: no interval. |
| `p05_ms` | float64 | ms | 5 of 100 intervals are at most so long, to 1 in 100. Null: no interval. |
| `p25_ms` | float64 | ms | 25 of 100 intervals are at most so long, to 1 in 100. Null: no interval. |
| `p50_ms` | float64 | ms | 50 of 100 intervals are at most so long, to 1 in 100. Null: no interval. |
| `p75_ms` | float64 | ms | 75 of 100 intervals are at most so long, to 1 in 100. Null: no interval. |
| `p95_ms` | float64 | ms | 95 of 100 intervals are at most so long, to 1 in 100. Null: no interval. |
| `p99_ms` | float64 | ms | 99 of 100 intervals are at most so long, to 1 in 100. Null: no interval. |
| `max_ms` | Int64 | ms | Longest. Null: no interval. |
| `jitter` | float64 | ratio | (p75 - p25) / p50. Null: no interval. |
| `jitter_stratum` | category | - | Stratum by the limits of the study file. Null: no interval. |
| `n_bursts` | int64 | intervals | Shorter than burst_ms. |
| `n_gaps` | int64 | intervals | Longer than gap_ms. |
| `nominal_ms` | Int64 | ms | Declared time between readings. Null: none is declared, so nothing can be missing from a schedule. |
| `nominal_departure` | float64 | ratio | p50 / nominal_ms - 1. A departure from the schedule, not a drift of the clock. Null: no nominal_ms, or no interval. |
| `n_repeated_times` | Int64 | observations | Exact repeats that the sensor's workflow found. Null: it counts none, or not by this dimension. |
| `n_conflicting_times` | Int64 | observations | Times with different readings. Null: as before. |
| `clock_drift` | category | - | Always not_identifiable: without an outside clock, a drift cannot be told from another schedule. |

## known_motion

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `schedule` | category | - | How the one known motion was sampled. |
| `description` | category | - | In words. |
| `measure_id` | category | - | Measure. |
| `unit` | category | - | Its unit. |
| `n_readings` | int64 | observations | Generated readings. |
| `coverage` | float64 | ratio | Supported time over the length of the motion. |
| `n_epochs` | int64 | epochs | Whole epochs of the motion. |
| `n_epochs_available` | int64 | epochs | With a value, and at a rate that the measure is defined for. |
| `rate_admitted` | bool | - | The sensor's workflow takes the readings for 5 Hz. Only Original Jerk, which divides by the time that passed, is shown where it does not. |
| `value` | float64 | unit | Mean over them. Null: none. |
| `even_value` | float64 | unit | The same epochs sampled evenly at 5 Hz. Null: none. |
| `difference` | float64 | unit | value - even_value. Null: one is. |
| `reason` | category | - | Why there is no value. Null: there is. |

## missingness_profile

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `stream` | category | - | Sensor. |
| `dimension` | category | - | hour_and_weekday, study_day, phone_platform or cadence. |
| `local_hour` | Int64 | h | Local clock hour. Null: another dimension. |
| `level` | category | - | Weekday, or value of the dimension. |
| `n_participants` | int64 | persons | Persons with such an hour. |
| `n_hours` | int64 | clock hours | Requested. Denominator. |
| `n_unknown` | int64 | clock hours | Of these, in which it is not known whether anything was recorded. |
| `n_empty` | int64 | clock hours | Known to have no reading. |
| `n_observed` | int64 | clock hours | With a reading. The three add up. |
| `empty_fraction_of_known` | float64 | ratio | n_empty / (n_hours - n_unknown). Null: none is known. |
| `participant_mean` | float64 | ratio | Mean of that over persons. Null: nobody has a known hour. |
| `n_in_participant_mean` | int64 | persons | Persons in it. |

## outages

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `stream` | category | - | Sensor. |
| `n_hours_known` | int64 | clock hours | Requested hours that are known. |
| `n_hours_unknown` | int64 | clock hours | The others. They break a run. |
| `n_hours_empty` | int64 | clock hours | Known to have no reading. |
| `n_outages` | int64 | outages | Runs of empty hours without a break. |
| `n_outages_cut` | int64 | outages | Of these, that touch an unknown or unrequested hour, so that they may be longer. |
| `outages_per_known_day` | float64 | 1/d | Null: no hour is known. |
| `mean_length_h` | float64 | h | Null: no outage. |
| `longest_h` | Int64 | h | Null: no outage. |
| `p_stop` | float64 | ratio | Observed hours followed by an empty one, of observed hours with a known next one. Null: none. |
| `p_resume` | float64 | ratio | Empty hours followed by an observed one, of empty hours with a known next one. Null: none. |
| `clustering` | float64 | ratio | (1 - p_resume) / share of empty hours. 1: empty hours follow each other as often as by chance. Null: none. |

## co_missingness

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `stream_a` | category | - | One sensor. |
| `stream_b` | category | - | Another one. |
| `n_participants` | int64 | persons | Persons with an hour known for both. |
| `n_hours` | int64 | clock hours | Hours known for both. Denominator. |
| `n_only_a` | int64 | clock hours | Only the first has no reading. |
| `n_only_b` | int64 | clock hours | Only the second. |
| `n_both` | int64 | clock hours | Neither has one. |
| `expected_both` | float64 | clock hours | If the two were unrelated within each person. |
| `ratio` | float64 | ratio | n_both / expected_both. Null: none is expected. |

## accounting

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `scope` | category | - | requested: is it in the analysis. evidence: what is known of the sensor. measure: is there a value. eligibility: what the shipped rule says. joint: what it says of all sensors. |
| `stream` | category | - | Sensor. Null: the scope has none. |
| `item` | category | - | Measure, or measure:rule, or set. Null: as stream. |
| `category` | category | - | Answer, in the words of the study. |
| `reason` | category | - | Why. Null: none is needed. |
| `n_windows` | int64 | windows | Windows with this answer, of several devices the best one. Within a scope and item they add up to n_requested. |
| `n_requested` | int64 | windows | Requested windows. Denominator. |
| `n_participants` | int64 | persons | Persons with such a window. |

## populations

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `stream` | category | - | Sensor, or joint. |
| `item` | category | - | Measure, or eligibility set. |
| `population` | category | - | requested, observed, computable, eligible or jointly_eligible. Each is a part of the requested one. |
| `n_windows` | int64 | windows | Windows in it. |
| `n_participants` | int64 | persons | Persons with one. |
| `n_enrollments` | int64 | enrollments | Enrollments with one. |
| `n_participants_without` | int64 | persons | Requested persons without any. |
| `window_fraction` | float64 | ratio | Of the requested windows. Null: none. |

## population_differences

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `stream` | category | - | Sensor, or joint. |
| `item` | category | - | Measure, or eligibility set. |
| `population` | category | - | Compared with all requested windows. |
| `characteristic` | category | - | weekend, study_day, ios or supported_fraction of the sensor. |
| `requested_mean` | float64 | unit | Mean in all requested windows. Null: none. |
| `population_mean` | float64 | unit | Mean in the population. Null: none. |
| `statistic` | category | - | What is estimated; see the guide. |
| `weighting` | category | - | participant: every person counts once. pooled: every value counts once. none: the statistic has no such choice. |
| `unit` | category | - | Unit of estimate and interval. |
| `estimate` | float64 | unit | Null: see reason. |
| `ci_low` | float64 | unit | Lower end of the interval from drawing whole persons. Null: see reason. |
| `ci_high` | float64 | unit | Its upper end. Null: as ci_low. |
| `n_participants` | int64 | persons | Persons with a value in it. |
| `n_windows` | int64 | windows | Different windows in it; repeats count once. |
| `n_values` | int64 | values | Values in it, repeats included. |
| `reason` | category | - | Why the estimate or its interval is null. Null: neither is. |

## associations

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `stream` | category | - | Sensor. |
| `predictor` | category | - | Earlier information, from an observed hour. |
| `outcome` | category | - | Later observability of the sensor. |
| `level` | category | - | within: between hours of one person at the same clock hour and kind of day. between: between persons. |
| `adjusted_for` | category | - | Null: nothing else. |
| `n_pairs` | int64 | hours | Hours with a known outcome and an earlier value. |
| `n_excluded_unknown` | int64 | hours | Left out: outcome not known. |
| `n_excluded_no_value` | int64 | hours | Left out: no earlier value. What is seen holds only after observed hours. |
| `n_without_contrast` | int64 | hours | In the pairs, but the only one of their person, clock hour and kind of day, or without any difference there. |
| `statistic` | category | - | What is estimated; see the guide. |
| `weighting` | category | - | participant: every person counts once. pooled: every value counts once. none: the statistic has no such choice. |
| `unit` | category | - | Unit of estimate and interval. |
| `estimate` | float64 | unit | Null: see reason. |
| `ci_low` | float64 | unit | Lower end of the interval from drawing whole persons. Null: see reason. |
| `ci_high` | float64 | unit | Its upper end. Null: as ci_low. |
| `n_participants` | int64 | persons | Persons with a value in it. |
| `n_windows` | int64 | windows | Different windows in it; repeats count once. |
| `n_values` | int64 | values | Values in it, repeats included. |
| `reason` | category | - | Why the estimate or its interval is null. Null: neither is. |

## selection_effects

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `experiment_group` | category | - | As in experiments. |
| `mechanism` | category | - | Simulated: random, calendar or activity. It is known here because it was made, and not seen in any recording. |
| `stream` | category | - | Sensor. |
| `measure_id` | category | - | Measure. |
| `rule` | category | - | Windows that are left: computable, or those that pass a rule. |
| `part` | category | - | participant_selection: retained_persons_mean - complete_mean. window_selection: retained_windows_mean - retained_persons_mean. selection: both. measurement: left_mean - retained_windows_mean. total: all three. |
| `complete_mean` | float64 | unit | A: mean of all persons with a value before the loss. In every mean a person counts once. Null: nobody has one. |
| `retained_persons_mean` | float64 | unit | B: the same windows, only of persons who keep one. Null: nobody keeps one. |
| `retained_windows_mean` | float64 | unit | C: before the loss, only the windows these persons keep. Null: as B. |
| `left_mean` | float64 | unit | D: after the loss, the same windows. Null: as B. |
| `n_participants_complete` | int64 | persons | In complete_mean. |
| `n_participants_never_left` | int64 | persons | Of these, that keep no window in any repeat. |
| `n_replicates` | int64 | repeats | Repeats of the loss. |
| `n_replicates_without_anybody` | int64 | repeats | Of these, in which nobody keeps a window. They are in no mean. |
| `statistic` | category | - | What is estimated; see the guide. |
| `weighting` | category | - | participant: every person counts once. pooled: every value counts once. none: the statistic has no such choice. |
| `unit` | category | - | Unit of estimate and interval. |
| `estimate` | float64 | unit | Null: see reason. |
| `ci_low` | float64 | unit | Lower end of the interval from drawing whole persons. Null: see reason. |
| `ci_high` | float64 | unit | Its upper end. Null: as ci_low. |
| `n_participants` | int64 | persons | Persons with a value in it. |
| `n_windows` | int64 | windows | Different windows in it; repeats count once. |
| `n_values` | int64 | values | Values in it, repeats included. |
| `reason` | category | - | Why the estimate or its interval is null. Null: neither is. |

## selection_replicates

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `experiment_group` | category | - | As in experiments. |
| `mechanism` | category | - | Simulated: random, calendar or activity. |
| `stream` | category | - | Sensor. |
| `measure_id` | category | - | Measure. |
| `rule` | category | - | As in selection_effects. |
| `replicate` | int64 | - | Number of the random mask. |
| `unit` | category | - | Unit of the means and differences. |
| `complete_mean` | float64 | unit | A: mean of all persons with a value before the loss. In every mean a person counts once. Null: nobody has one. |
| `retained_persons_mean` | float64 | unit | B: the same windows, only of persons who keep one. Null: nobody keeps one. |
| `retained_windows_mean` | float64 | unit | C: before the loss, only the windows these persons keep. Null: as B. |
| `left_mean` | float64 | unit | D: after the loss, the same windows. Null: as B. |
| `participant_selection` | float64 | unit | As in selection_effects. Null: see reason. |
| `window_selection` | float64 | unit | As in selection_effects. Null: see reason. |
| `selection` | float64 | unit | As in selection_effects. Null: see reason. |
| `measurement` | float64 | unit | As in selection_effects. Null: see reason. |
| `total` | float64 | unit | As in selection_effects. Null: see reason. |
| `n_participants` | int64 | persons | Asked for. |
| `n_participants_complete` | int64 | persons | With a value before the loss. |
| `n_participants_without_reference` | int64 | persons | Without any. |
| `n_participants_left` | int64 | persons | That keep a window. |
| `n_participants_dropped` | int64 | persons | With a value before and no window after. |
| `n_values` | int64 | values | Windows, sources and devices asked for. |
| `n_values_without_reference` | int64 | values | Without a value before. |
| `n_values_left` | int64 | values | Kept, with a value before and after. |
| `n_values_excluded` | int64 | values | With a value before, and not kept. |
| `reason` | category | - | no_window_left or no_value: why means are null. Null: none is. |

## threshold_rules

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `rule` | category | - | shipped:<set>: a rule in use, unchanged. Any other name: a candidate of the study file. |
| `version` | category | - | Version of the rule. |
| `grid_version` | category | - | Version of the grid. Null: shipped. |
| `status` | category | - | shipped_study_rule, shipped_candidate or experimental_candidate. |
| `stream` | category | - | Sensor. |
| `measures` | category | - | Measures joined by \|. |
| `definition` | category | - | Every requirement as JSON. |

## threshold_splits

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `participant_id` | category | - | Person, as that study names them. |
| `person` | category | - | One name for a person in all studies. All their enrollments and windows are in one part. |
| `part` | category | - | development or evaluation. |

## threshold_results

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `rule` | category | - | shipped:<set>: a rule in use, unchanged. Any other name: a candidate of the study file. |
| `stream` | category | - | Sensor. |
| `measure_id` | category | - | Measure. |
| `part` | category | - | development or evaluation. |
| `pattern` | category | - | Pattern of loss, or all. |
| `subset` | category | - | own: windows that this rule keeps. common: windows that every rule for the measure keeps, so that errors compare. discarded: windows with a value that it leaves out. |
| `n_kept` | int64 | values | Windows and repeats that pass. |
| `n_failed` | int64 | values | That do not. |
| `n_unassessed` | int64 | values | On which the rule says nothing. |
| `n_unavailable` | int64 | values | Without a value to judge. |
| `n_reference` | int64 | values | All with a reference value. The four add up to it. Denominator of retention. |
| `statistic` | category | - | What is estimated; see the guide. |
| `weighting` | category | - | participant: every person counts once. pooled: every value counts once. none: the statistic has no such choice. |
| `unit` | category | - | Unit of estimate and interval. |
| `estimate` | float64 | unit | Null: see reason. |
| `ci_low` | float64 | unit | Lower end of the interval from drawing whole persons. Null: see reason. |
| `ci_high` | float64 | unit | Its upper end. Null: as ci_low. |
| `n_participants` | int64 | persons | Persons with a value in it. |
| `n_windows` | int64 | windows | Different windows in it; repeats count once. |
| `n_values` | int64 | values | Values in it, repeats included. |
| `reason` | category | - | Why the estimate or its interval is null. Null: neither is. |

## threshold_exclusions

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `rule` | category | - | shipped:<set>: a rule in use, unchanged. Any other name: a candidate of the study file. |
| `stream` | category | - | Sensor. |
| `measure_id` | category | - | Measure. |
| `grouping` | category | - | phone_platform, weekend, pattern or part. |
| `level` | category | - | Value of it. |
| `n_reference` | int64 | values | With a reference value. Denominator. |
| `n_excluded` | int64 | values | Not kept by the rule. |
| `excluded_fraction` | float64 | ratio | Null: none to judge. |
| `n_participants` | int64 | persons | Persons in the group. |
| `n_participants_lost` | int64 | persons | Of these, with no window kept. |

## threshold_choices

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `stream` | category | - | Sensor. |
| `measure_id` | category | - | Measure. |
| `max_error` | float64 | unit | Largest mean absolute error accepted, fixed in the study file. Null: none. |
| `chosen_in_development` | category | - | Rule that keeps most within it. Null: none. |
| `development_error` | float64 | unit | Its error there. Null: none. |
| `evaluation_error` | float64 | unit | Its error in the persons held out. Null: none. |
| `meets_max_error` | boolean | - | Also there. Null: no choice. |
| `min_participants` | int64 | persons | Persons with an error that each part needs, from the study file. |
| `n_development` | int64 | persons | Persons with a reference value there. Denominator of retention. |
| `n_development_with_error` | int64 | persons | Of these, with an error under the chosen rule; without a choice, the most under any candidate. |
| `n_evaluation` | int64 | persons | With a reference value in the other part. |
| `n_evaluation_with_error` | int64 | persons | Of these, with an error, as in development. |
| `numerical_result` | category | - | passed, or what the figures fail at, whatever the recordings are. |
| `recommendation` | category | - | withheld: see reason. for_review: a researcher may consider it. Nothing is adopted by itself. |
| `reason` | category | - | Null: for_review. |

## resolution

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `window_kind` | category | - | Exact length of the windows: 1_minute, 5_minutes, 1_hour, 1_day, 1_week or whole_enrollment, on the study's clock. other: cut, with gaps, or of another length. |
| `experiment_group` | category | - | As in experiments. Null: published bins. |
| `variant` | category | - | published, bins, control, independent_loss or synchronized_loss. |
| `pattern` | category | - | Pattern of loss, or none. |
| `retained_target` | float64 | ratio | 1: nothing was taken away. |
| `bin_ms` | int64 | ms | Width of a bin. |
| `bin_anchor` | category | - | Where bin 0 starts: window_start or utc_epoch. |
| `partial_bins` | category | - | exclude: only bins wholly asked for. clip: cut bins count with the part inside. |
| `combination` | category | - | Sensors joined by +. One sensor is one too. |
| `n_participants` | int64 | persons | Persons with a window. |
| `n_windows` | int64 | windows | Windows, repeats included. |
| `n_bins` | int64 | bins | Bins asked for. Denominator. |
| `n_occupied` | int64 | bins | Every sensor has a reading in it. |
| `n_unknown` | int64 | bins | That may be so. |
| `occupied_fraction` | float64 | ratio | n_occupied / (n_bins - n_unknown). Null: none is known. |
| `participant_mean` | float64 | ratio | Mean of that over persons. Null: nobody. |
| `member_ms` | int64 | ms | Time asked for. |
| `supported_ms` | Int64 | ms | Every sensor supports it at once. It does not depend on bins. Null: a sensor supports no duration. |
| `support_unknown_ms` | Int64 | ms | That may be so. Null: no duration. |
| `n_light_in_support` | Int64 | observations | Light readings at a moment that the other sensors support. Null: no light with another sensor. |
| `n_observed_together` | int64 | windows | With evidence that they recorded at one moment. A shared bin is none. |
| `n_shared_bins_only` | int64 | windows | All recorded in one bin and no more. |
| `n_different_times` | int64 | windows | Never at one moment. |
| `reason` | category | - | Why there is no bin to count. Null: there is. |

## joint_retention

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `window_kind` | category | - | As in resolution. |
| `experiment_group` | category | - | As in experiments. Null: published. |
| `variant` | category | - | As in resolution. |
| `combination` | category | - | Sensors joined by +. One sensor is one too. |
| `eligibility_set` | category | - | Choice of a measure and a rule for each sensor. |
| `decision` | category | - | eligible, ineligible, unassessed, unavailable, failed. |
| `n_windows` | int64 | windows | Windows, repeats included. |
| `n_total` | int64 | windows | Denominator. |
| `n_participants` | int64 | persons | Persons with one. |

## bin_changes

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `bin_ms` | int64 | ms | Width of a bin. |
| `bin_anchor` | category | - | Anchor compared with the study's own. |
| `partial_bins` | category | - | Treatment of cut bins compared with it. |
| `combination` | category | - | Sensors joined by +. One sensor is one too. |
| `statistic` | category | - | What is estimated; see the guide. |
| `weighting` | category | - | participant: every person counts once. pooled: every value counts once. none: the statistic has no such choice. |
| `unit` | category | - | Unit of estimate and interval. |
| `estimate` | float64 | unit | Null: see reason. |
| `ci_low` | float64 | unit | Lower end of the interval from drawing whole persons. Null: see reason. |
| `ci_high` | float64 | unit | Its upper end. Null: as ci_low. |
| `n_participants` | int64 | persons | Persons with a value in it. |
| `n_windows` | int64 | windows | Different windows in it; repeats count once. |
| `n_values` | int64 | values | Values in it, repeats included. |
| `reason` | category | - | Why the estimate or its interval is null. Null: neither is. |

## scales

Schema 3.1.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `scale` | category | - | Exact length of the windows: 1_minute, 5_minutes, 1_hour, 1_day, 1_week or whole_enrollment. No width of a bin. |
| `population` | category | - | own: all windows of this length. same_persons: of persons with windows of every length that is there; their times, enrollments and sources can differ. same_time: windows of one comparison, which cover the same time at every length in it, of the same verified enrollments and sources. |
| `comparison` | category | - | Which comparison, a row of scale_comparisons. Null: own and same_persons, which compare nothing. |
| `source` | category | - | published: windows of a reference study. computed: made of its recordings for this comparison. missing: see reason. |
| `study_label` | category | - | That study. Null: missing. |
| `gps_workflow` | category | - | As in references. Null: no GPS, or missing. |
| `n_participants` | int64 | persons | With a window. |
| `n_participants_requested` | int64 | persons | Of the study. Denominator. |
| `n_enrollments` | int64 | enrollments | With a window. |
| `n_enrollments_requested` | int64 | enrollments | Of the study. Denominator. |
| `n_windows` | int64 | windows | Different windows without common time. In same_time: those compared for one sensor at least. |
| `n_other_windows` | int64 | windows | Of the study, left out: cut, with gaps, not in the analysis, or of another length. |
| `n_overlapping_windows` | int64 | windows | Of this length, left out: they share time with a window that is counted. |
| `elapsed_ms` | int64 | ms | Time of the windows. Every moment counts once. |
| `requested_ms` | int64 | ms | Time of all enrollments. Denominator. |
| `n_clock_hours` | int64 | clock hours | Local clock hours in which any of this time lies, each once for a person. |
| `reason` | category | - | Why there is no window. Null: there is. |
| `required_input` | category | - | What would give one. Null: as reason. |

## scale_comparisons

Schema 3.1.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `comparison` | category | - | Lengths that are compared at once. all_six_lengths, minutes_to_day and hour_day_week have several, the others are pairs with 1_day. None stands for another. |
| `members` | category | - | Its lengths, joined by +. |
| `scale` | category | - | One of them. |
| `combination` | category | - | Sensors joined by +. One sensor is one too. |
| `study_label` | category | - | Study of its windows. Null: there is none. |
| `state` | category | - | available: every length has windows over the same time. unavailable: see reason. |
| `reason` | category | - | Why nothing is compared, of several reasons the most common among enrollments. Null: something is. |
| `n_participants_requested` | int64 | persons | Of that study. Denominator. |
| `n_participants` | int64 | persons | Compared. |
| `n_enrollments_requested` | int64 | enrollments | Of that study. Denominator. |
| `n_enrollments` | int64 | enrollments | Compared. |
| `n_windows_requested` | int64 | windows | Of this length. Denominator. |
| `n_windows` | int64 | windows | Compared. |
| `requested_ms` | int64 | ms | Time of the windows of this length. |
| `elapsed_ms` | int64 | ms | Time of the windows compared, whether observed or not. It is the same at every length of the comparison. |
| `n_observations` | Int64 | observations | Admitted in that time. Null: several sensors, or nothing is compared. |
| `supported_ms` | Int64 | ms | Of that time, supported by the sensor's rule. Null: as n_observations, or the sensor supports no duration. |
| `enrollments_left_out` | category | - | reason:enrollments, joined by \|. Null: none is. |
| `windows_left_out` | category | - | reason:windows, joined by \|. Null: none is. |

## scale_recordings

Schema 3.1.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `comparison` | category | - | Comparison, a row of scale_comparisons. |
| `stream` | category | - | Sensor. |
| `scale` | category | - | Length. |
| `study_label` | category | - | Study of its windows. |
| `compared_with` | category | - | Study of the windows of 1 day, whose recordings the others are held against. |
| `state` | category | - | same_recording: every enrollment has a proof, and the same rows. different_versions: at least one has other rows that count in that time. not_proven: the study does not say for at least one what it read. nothing_to_compare: no enrollment has common time. |
| `n_enrollments` | int64 | enrollments | With common time. Denominator. |
| `n_other_version` | int64 | enrollments | Of these, with time in it that holds an hour of which the two studies read different rows, or that such an hour may reach. |
| `n_without_proof` | int64 | enrollments | Of these, without a usable fingerprint. |
| `problem` | category | - | Why the whole study has none. Null: it has. |

## scale_features

Schema 3.1.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `scale` | category | - | Exact length of the windows: 1_minute, 5_minutes, 1_hour, 1_day, 1_week or whole_enrollment. No width of a bin. |
| `population` | category | - | own: all windows of this length. same_persons: of persons with windows of every length that is there; their times, enrollments and sources can differ. same_time: windows of one comparison, which cover the same time at every length in it, of the same verified enrollments and sources. |
| `comparison` | category | - | Which comparison, a row of scale_comparisons. Null: own and same_persons, which compare nothing. |
| `study_label` | category | - | Study of the windows. |
| `stream` | category | - | Sensor. |
| `measure_id` | category | - | Measure as its sensor defines it at this length. |
| `n_windows_asked` | int64 | windows | Windows of the population; in same_time, those compared for this sensor. Denominator. |
| `n_windows_with_value` | int64 | windows | Of these, with a value. |
| `why_without_value` | category | - | Most common reason among the others. Null: every window has a value. |
| `n_enrollments` | int64 | enrollments | With a value in the estimate. |
| `compared_ms` | Int64 | ms | Time of the windows that the estimate rests on. It is the same at every length. Null: not same_time. |
| `not_compared_ms` | category | - | Other time of the comparison, as reason:ms joined by \|. It is left out at every length at once. Null: none, or not same_time. |
| `statistic` | category | - | What is estimated; see the guide. |
| `weighting` | category | - | participant: every person counts once. pooled: every value counts once. none: the statistic has no such choice. |
| `unit` | category | - | Unit of estimate and interval. |
| `estimate` | float64 | unit | Null: see reason. |
| `ci_low` | float64 | unit | Lower end of the interval from drawing whole persons. Null: see reason. |
| `ci_high` | float64 | unit | Its upper end. Null: as ci_low. |
| `n_participants` | int64 | persons | Persons with a value in it. |
| `n_windows` | int64 | windows | Different windows in it; repeats count once. |
| `n_values` | int64 | values | Values in it, repeats included. |
| `reason` | category | - | Why the estimate or its interval is null. Null: neither is. |

## scale_occupancy

Schema 3.1.

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `scale` | category | - | Exact length of the windows: 1_minute, 5_minutes, 1_hour, 1_day, 1_week or whole_enrollment. No width of a bin. |
| `population` | category | - | own: all windows of this length. same_persons: of persons with windows of every length that is there; their times, enrollments and sources can differ. same_time: windows of one comparison, which cover the same time at every length in it, of the same verified enrollments and sources. |
| `comparison` | category | - | Which comparison, a row of scale_comparisons. Null: own and same_persons, which compare nothing. |
| `study_label` | category | - | Study of the windows. |
| `bin_ms` | int64 | ms | Width of a bin. |
| `bin_anchor` | category | - | Where bin 0 starts: window_start or utc_epoch. |
| `partial_bins` | category | - | exclude: only bins wholly asked for. clip: cut bins count with the part inside. |
| `combination` | category | - | Sensors joined by +. One sensor is one too. |
| `n_participants` | int64 | persons | Persons with a window. |
| `n_windows` | int64 | windows | Windows without common time. |
| `n_bins` | int64 | bins | Bins asked for. Denominator. |
| `n_occupied` | int64 | bins | Every sensor has a reading in it. |
| `n_unknown` | int64 | bins | That may be so. |
| `occupied_fraction` | float64 | ratio | n_occupied / (n_bins - n_unknown). Null: none is known. |
| `participant_mean` | float64 | ratio | Mean of that over persons. Null: nobody. |
| `member_ms` | int64 | ms | Time asked for. Every moment counts once. |
| `supported_ms` | Int64 | ms | Every sensor supports it at once. Null: a sensor supports no duration. |
| `support_unknown_ms` | Int64 | ms | That may be so. Null: no duration. |
| `n_light_in_support` | Int64 | observations | As in resolution. Null: as there. |
| `n_observed_together` | int64 | windows | As in resolution. |
| `n_shared_bins_only` | int64 | windows | As in resolution. |
| `n_different_times` | int64 | windows | As in resolution. |
| `reason` | category | - | Why there is no bin to count. Null: there is. |

## measure_availability

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `window_kind` | category | - | As in resolution. |
| `stream` | category | - | Sensor. |
| `measure_id` | category | - | Measure. |
| `status` | category | - | available, unavailable or failed. |
| `reason` | category | - | Why, in the study's words. Null: available. |
| `n_windows` | int64 | windows | Windows with this answer. |
| `n_participants` | int64 | persons | Persons with one. |

## status

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_label` | category | - | Reference study, as the study file calls it. |
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `processing_state` | category | - | complete or failed. |
| `n_experiments` | int64 | experiments | Asked for in this enrollment. |
| `n_reused` | int64 | experiments | Saved before. |
| `n_computed` | int64 | experiments | Computed now. |
| `n_not_identifiable` | int64 | experiments | That the recordings give no basis for, such as an active hour where none is known. |
| `reasons` | category | - | Why these are not. Null: none. |
| `control` | category | - | same: computing without loss gave the published tables. not_run: no experiment was asked for. |
| `n_files_opened` | int64 | files | Source files opened. |
| `stop_reason` | category | - | Step that did not fit in memory. Null: none. |
| `error_type` | category | - | What failed. Null: nothing did. |
| `error` | category | - | Its text, when that names nobody. Null: as error_type. |
