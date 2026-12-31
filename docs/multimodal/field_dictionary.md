# Fields of the multimodal tables

Schema 2.0, `time_profile` 2.1, `cohort_summary` 2.1, `recordings` 1.0. Written from `multimodal/tables.py`. Times are UTC milliseconds, intervals half-open. A column is never null unless its text says when.

## enrollments

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `start_ms` | int64 | ms | Start in UTC, included. |
| `end_ms` | int64 | ms | End in UTC, excluded. |

## source_links

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `stream` | category | - | Sensor. |
| `source_platform` | category | - | Platform of the source. |
| `source_participant_id` | category | - | Source. |
| `start_ms` | int64 | ms | Start of the link inside the enrollment, UTC. |
| `end_ms` | int64 | ms | Its end, excluded. |
| `covers_enrollment` | bool | - | The link holds for the whole enrollment. |
| `evidence` | category | - | How the link was verified, as the study wrote it. |
| `phone_platform` | category | - | As the study wrote it. Null: not given. |
| `cadence` | category | - | As the study wrote it. Null: not given. |
| `episode_id` | category | - | The time this source is read for. |
| `source_state` | category | - | readable, partly_readable, source_unreadable, source_empty, no_source_file or failed. |
| `error_type` | category | - | What failed. Null: nothing did. |
| `declared_start_ms` | Int64 | ms | Declared start. Null: none. |
| `declared_end_ms` | Int64 | ms | Declared end. Null: none. |
| `n_devices` | Int64 | devices | Devices with a row. Null: not read. |
| `n_observations` | Int64 | observations | Admitted observations of the link's time. Null: not read. |
| `supported_ms` | Int64 | ms | Supported time of all devices, each on its own. Null: not read, or the sensor supports no duration. |

## windows

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `window_kind` | category | - | daily, weekly or supplied. |
| `timezone` | category | - | Zone of the days. |
| `day_start` | category | - | Local time at which a day starts. |
| `local_date` | category | - | Day, or day of the assessment. Null: supplied. |
| `start_ms` | int64 | ms | Outer start in UTC, included. |
| `end_ms` | int64 | ms | Outer end in UTC, excluded. |
| `nominal_ms` | int64 | ms | Time between the outer bounds. |
| `member_ms` | int64 | ms | Time the window asks for: the sum of its members. Denominator of every duration. |
| `n_parts` | int64 | intervals | Members of the window. |
| `is_partial` | bool | - | The members are less than the outer bounds. |
| `is_included` | bool | - | Joint figures are made for it. |
| `exclusion_reason` | category | - | Why none are. Null: they are. |

## window_parts

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `window_key` | category | - | Window. |
| `part` | int64 | - | Number of the interval, from 0. |
| `start_ms` | int64 | ms | Start in UTC, included. |
| `end_ms` | int64 | ms | End in UTC, excluded. |

## sensor_windows

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `stream` | category | - | Sensor. |
| `source_participant_id` | category | - | Source. Null: several, or none. |
| `device_id` | category | - | Device in the source. Null: not told apart, or several. |
| `scope` | category | - | device: one device of one source. combined: the sensor under the device policy, one row for every included window and sensor. |
| `evidence_state` | category | - | observed: there is an observation. supported_only: there is none, and observations around the window support time in it. absent: known to have neither. insufficient_evidence, unavailable or failed: not known. |
| `reason` | category | - | Why there is no full evidence. Null: there is. |
| `n_sources` | int64 | sources | Sources with a link that meets the window. |
| `n_devices` | int64 | devices | Devices with an observation or supported time in the window. |
| `member_ms` | int64 | ms | Time asked for. |
| `linked_ms` | int64 | ms | Of it, inside a verified link. |
| `known_ms` | int64 | ms | Of it, where the source was read and is not declared absent, so that no observation means none was recorded. |
| `n_observations` | Int64 | observations | Admitted observations. Null: nothing was read. |
| `n_outside_declared` | Int64 | observations | Of these, at times at which the source is declared absent. Null: as above. |
| `contradicts_declaration` | bool | - | There are such observations. They are kept and counted. |
| `supported_ms` | Int64 | ms | Time the sensor's own rule supports, also between observations that lie outside the window. Null: the sensor supports no duration, or nothing was read. |
| `support_unknown_ms` | Int64 | ms | Time that may have been supported. Null: the sensor supports no duration. |
| `supported_fraction` | float64 | ratio | supported_ms / member_ms. Null: supported_ms is null, or some time is unknown. |

## sensor_features

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `stream` | category | - | Sensor. |
| `source_participant_id` | category | - | Source. Null: several, or none. |
| `device_id` | category | - | Device in the source. Null: not told apart, or several. |
| `measure_id` | category | - | Measure as its sensor names it. |
| `unit` | category | - | Unit of the value. Null: the sensor has no such measure. |
| `value` | float64 | unit | Value over exactly the members. Null: see reason. |
| `n_base` | Int64 | - | What the value rests on: epochs for the accelerometer, readings for light. Null: the sensor gives none. |
| `feature_status` | category | - | available, unavailable or failed. |
| `reason` | category | - | Why there is no value. Null: there is one. |
| `definition` | category | - | Profile and version that define the measure. |
| `n_parts_joined` | int64 | intervals | Members whose counts were added. |

## sensor_eligibility

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `stream` | category | - | Sensor. |
| `source_participant_id` | category | - | Source. Null: several, or none. |
| `device_id` | category | - | Device in the source. Null: not told apart, or several. |
| `measure_id` | category | - | Measure. |
| `rule_set` | category | - | Existing rule set. Null: no rule covers the measure. |
| `rule_version` | category | - | Its version. Null: as rule_set. |
| `rule_status` | category | - | study_rule or candidate. Null: as rule_set. |
| `decision` | category | - | eligible, ineligible, unassessed, unavailable, failed. |
| `reason` | category | - | Why, in the sensor's own words. |

## joint_occupancy

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `combination` | category | - | Sensors joined by +, in the order gps, accelerometer, ambient_light. A single sensor is a combination too. |
| `n_sensors` | int64 | sensors | Sensors in it. |
| `bin_ms` | int64 | ms | Width of a bin. |
| `bin_anchor` | category | - | Where bin 0 starts: window_start or utc_epoch. |
| `partial_bins` | category | - | exclude: only bins wholly asked for. clip: cut bins count with the part inside. |
| `n_bins` | int64 | bins | Bins asked for. Denominator. |
| `n_occupied` | int64 | bins | Bins in which every sensor of the combination has an admitted observation. Numerator. |
| `n_not_occupied` | int64 | bins | Bins that at least one sensor is known not to have an observation in. |
| `n_unknown` | int64 | bins | The other bins. |
| `occupied_fraction` | float64 | ratio | n_occupied / n_bins. Null: a bin is unknown, or there is none. |
| `occupied_fraction_of_known` | float64 | ratio | n_occupied / (n_bins - n_unknown). Null: no bin is known. |
| `reason` | category | - | Why nothing was counted. Null: it was. |

## bin_patterns

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `bin_ms` | int64 | ms | Width of a bin. |
| `gps` | category | - | occupied, empty or unknown. |
| `accelerometer` | category | - | occupied, empty or unknown. |
| `ambient_light` | category | - | occupied, empty or unknown. |
| `n_bins` | int64 | bins | Bins with this pattern. They add up to n_bins of joint_occupancy. |

## joint_support

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `combination` | category | - | Sensors joined by +, in the order gps, accelerometer, ambient_light. A single sensor is a combination too. |
| `n_sensors` | int64 | sensors | Sensors in it. |
| `member_ms` | int64 | ms | Time asked for. Denominator. |
| `supported_ms` | Int64 | ms | Time that every sensor of the combination supports at once. Null: see reason. |
| `unknown_ms` | Int64 | ms | Time that may be so: no sensor is known to be without. Null: see reason. |
| `not_supported_ms` | Int64 | ms | The rest: a sensor is known to be without. Null: see reason. |
| `supported_fraction` | float64 | ratio | supported_ms / member_ms. Null: some time is unknown, or see reason. |
| `supported_fraction_of_known` | float64 | ratio | supported_ms / (member_ms - unknown_ms). Null: none is known. |
| `union_ms` | Int64 | ms | Time that at least one of them supports. Null: see reason. |
| `shared_fraction_of_union` | float64 | ratio | supported_ms / union_ms. Null: no sensor supports any time, or see reason. |
| `reason` | category | - | Why there is no duration. Null: there is one. |

## light_in_support

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `gps_accelerometer_supported_ms` | Int64 | ms | Time that both support. Null: see reason. |
| `n_light_observations` | Int64 | observations | Light readings in the window. Null: see reason. |
| `n_light_in_support` | Int64 | observations | Of these, at a moment that both support. A count and never a duration. Null: see reason. |
| `is_lower_bound` | bool | - | Some time of a sensor is unknown, so there may be more. |
| `reason` | category | - | Why nothing was counted. Null: it was. |

## joint_eligibility

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `eligibility_set` | category | - | Named choice of a measure and a rule for each sensor. |
| `combination` | category | - | Sensors joined by +, in the order gps, accelerometer, ambient_light. A single sensor is a combination too. |
| `n_sensors` | int64 | sensors | Sensors in it. |
| `decision` | category | - | eligible: every sensor is. Else the first that applies of ineligible, failed, unavailable, unassessed. |
| `reasons` | category | - | sensor:decision:reason of every sensor, joined by \|. |

## co_observation

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `window_id` | category | - | Window, as the study names it. Unique in an enrollment. |
| `window_key` | category | - | Names owner, bounds and members of the window. |
| `combination` | category | - | Sensors joined by +, in the order gps, accelerometer, ambient_light. A single sensor is a combination too. |
| `n_sensors` | int64 | sensors | Sensors in it. |
| `pattern` | category | - | sensor:evidence_state of every sensor, joined by \|. |
| `state` | category | - | One word for the window: observed_together, different_times, some_absent, all_absent, insufficient_evidence, source_unavailable or processing_failed. A single sensor has observed or supported_only instead of observed_together, and absent instead of all_absent. |
| `basis` | category | - | What the word rests on. shared_support: a moment that all support. light_in_support: a light reading at a moment that all others support. separate_times: the times in which each can have recorded have no moment in common. shared_bins_only: all recorded in one bin, which does not say when. no_decisive_evidence: nor that. Null: pattern says why. |
| `shared_supported_ms` | Int64 | ms | supported_ms of joint_support. Null: the combination has light, which has no duration. |
| `n_light_in_support` | Int64 | observations | Light readings at a moment that all other sensors of the combination support. Null: no light with another sensor in it, a sensor without evidence, or not asked for. |
| `narrowest_shared_bin_ms` | Int64 | ms | Narrowest bin that all of them occupy. Null: no assessed bin is. |
| `n_observed` | int64 | sensors | Sensors with an observation. |
| `n_supported_only` | int64 | sensors | Sensors without one that support time in the window. |
| `n_absent` | int64 | sensors | Sensors known to have neither in the window. |
| `n_unknown` | int64 | sensors | The other sensors. These four add up to n_sensors. |
| `n_unavailable` | int64 | sensors | Of these, without a source to read. |
| `n_failed` | int64 | sensors | Of these, whose processing failed. |
| `n_ineligible_sets` | int64 | sets | Eligibility sets that this combination fails. Failing a rule is no missingness. |

## time_profile

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `population` | category | - | requested, or eligible:<set>. |
| `dimension` | category | - | all, study_day, local_hour or weekday. |
| `level` | category | - | Value of it. |
| `combination` | category | - | Sensors joined by +, in the order gps, accelerometer, ambient_light. A single sensor is a combination too. |
| `n_sensors` | int64 | sensors | Sensors in it. |
| `n_hours` | int64 | clock hours | Local clock hours of which the population asks for any time. Each counts once, however many windows cut or hold it. The hour repeated in autumn is two. Denominator. |
| `n_hours_occupied` | int64 | clock hours | Of these, with an observation of every sensor somewhere in the time asked for. |
| `n_hours_unknown` | int64 | clock hours | Of these, that may be so. |
| `requested_ms` | int64 | ms | Time asked for, each moment once. |
| `supported_ms` | Int64 | ms | Every sensor supports it. Null: no duration. |
| `unknown_ms` | Int64 | ms | That may be so, also where only windows with several devices cover it, under devices: single. Null: no duration. |

## cohort_summary

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `population` | category | - | requested, or eligible:<set>. |
| `grouping` | category | - | all, participant, study_day, local_hour, weekday, phone_platform or cadence. |
| `level` | category | - | Value of it. |
| `combination` | category | - | Sensors joined by +, in the order gps, accelerometer, ambient_light. A single sensor is a combination too. |
| `n_sensors` | int64 | sensors | Sensors in it. |
| `measure` | category | - | occupied_hours or supported_time. |
| `unit` | category | - | Unit of numerator, denominator and unknown. |
| `n_participants` | int64 | persons | Persons with time in the group. |
| `n_enrollments` | int64 | enrollments | Their enrollments. |
| `numerator` | Int64 | unit | Shared, over all of them. Null: no duration. |
| `denominator` | int64 | unit | Asked for, each hour or moment once. |
| `unknown` | Int64 | unit | That may be shared. Null: no duration. |
| `pooled_fraction` | float64 | ratio | numerator / (denominator - unknown). A person counts by known time. Null: none is known. |
| `participant_mean` | float64 | ratio | Mean over persons of that fraction. Every person counts once. Null: nobody has known time. |
| `n_in_participant_mean` | int64 | persons | Persons in it. |

## cohort_accounting

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `unit` | category | - | participants, enrollments, windows or bins. |
| `scope` | category | - | What is asked of the unit. |
| `category` | category | - | Answer. |
| `reason` | category | - | Why. Null: none is needed. |
| `n` | int64 | unit | Units with the answer. |
| `n_total` | int64 | unit | Units asked. The n of a scope add up to it. |

## status

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `processing_state` | category | - | complete or failed. |
| `failed_sensors` | category | - | Sensors that failed, joined by +. Null: none. |
| `n_windows` | int64 | windows | Requested windows. |
| `n_files_opened` | int64 | files | Source files opened, a file read twice counted twice. |
| `stages` | category | - | stage:computed or reused, joined by \|. |
| `stop_reason` | category | - | Step that did not fit in memory. Null: none. |
| `error_type` | category | - | What failed. Null: nothing did. |
| `error` | category | - | Its text, when that names nobody. Null: as error_type. |

## recordings

| Column | Type | Unit | Meaning |
|---|---|---|---|
| `study_id` | category | - | Study. |
| `participant_id` | category | - | Person. |
| `enrollment_id` | category | - | Enrollment of the person. |
| `stream` | category | - | Sensor. |
| `source_participant_id` | category | - | Source. |
| `scope` | category | - | source: all that was read of the source for this link. hour: a UTC hour of it. An hour without a row is not in the table: the study was given none. |
| `start_ms` | int64 | ms | Start of the link or hour in UTC, included. |
| `end_ms` | int64 | ms | Its end, excluded. An hour that the link cuts has the part inside. |
| `n_rows` | int64 | rows | Rows that the study was given, before any was refused or left out. |
| `fingerprint` | category | - | SHA-256 of these rows: times, values, device and order. Of a source: of its hours. It has no name, place or time of a file. |
| `unit` | category | - | Accelerometer, scope source: the unit in which all of its days were read. Null: several, one is not known, or no measure was asked for. Null for other rows and sensors. |
