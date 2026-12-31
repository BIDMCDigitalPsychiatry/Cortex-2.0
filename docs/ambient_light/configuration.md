# Ambient light settings, version 2

Made by `workflows/render_ambient_light_docs.py`. Do not edit by hand.

`settings_version: 2` is required. Settings of version 1 are refused with
the name of what replaces them: see [migration.md](migration.md).

## `observation_time`

When recording is interrupted, and how intervals are counted.

| Setting | Purpose | Type | Units | Allowed | Default | Digital Clinic | Why | After a change |
|---|---|---|---|---|---|---|---|---|
| `bout_gap_s` | A silence longer than this ends a recording bout. An interval of exactly this length does not. | number | seconds | > 0, ≤ 3600 | must be stated | `10.0` | Separates normal spacing from interruptions. It does not say that shorter silences were covered. Digital Clinic: intervals were rarest at 5 to 15 seconds | Raw data must be read again |
| `interval_edges_s` | Lower edges of the sampling interval classes. The last class is open. | list | seconds | at least 2 entries | must be stated | `[0.0, 0.5, 0.9, 1.1, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0, 7200.0, 14400.0, 28800.0, 86400.0]` | Fixed classes can be added over any windows and people | Raw data must be read again |
| `duration_edges_s` | Lower edges of the classes for the lengths of bouts and gaps. The last class is open. | list | seconds | at least 2 entries | must be stated | `[0.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0, 1800.0, 3600.0, 7200.0, 14400.0]` | As above | Reuses saved bouts |

## `measurement`

What to report about the measured values.

| Setting | Purpose | Type | Units | Allowed | Default | Digital Clinic | Why | After a change |
|---|---|---|---|---|---|---|---|---|
| `candidate_boundary_lux` | Values at which readings are counted, because they may be a limit of the source. Readings are never removed or changed. | list | lux | – | `[]` | `[150000.0]` | Reports concentration only. It does not show that the sensor was saturated | Raw data must be read again |

## `time`

How time is grouped.

| Setting | Purpose | Type | Units | Allowed | Default | Digital Clinic | Why | After a change |
|---|---|---|---|---|---|---|---|---|
| `timezone` | IANA time zone for grouping. Left out, the study's zone is used. | text | IANA name | – | `null` | `America/New_York` | Stored times stay in UTC; only grouping is local | Reuses saved segments; raw data only if a new edge is off the grid |
| `day_start` | Clock time at which a study day starts. | text | HH:MM | – | must be stated | `04:00` | A start in the early morning keeps one night in one day | Reuses saved segments; raw data only if a new edge is off the grid |
| `study_dates` | How dates in the study window file become times. utc (or utc_dates): midnight UTC, or instants with an offset. local_days: the local study day that starts on that date. | `utc` or `local_days` | – | – | `utc` | `local_days` | Local days avoid a cut first and last day | Raw data must be read again |
| `naive_timestamps` | A time without an offset in a study table. reject refuses it, utc reads it as UTC and counts it. | `reject` or `utc` | – | – | `reject` | `reject` | Same rule as for every other sensor | Raw data must be read again |
| `end_date_inclusive` | Whether the end date itself belongs to the study period. | true or false | – | – | `true` | `true` | Existing Cortex convention is true | Raw data must be read again |
| `resolutions` | Windows to summarize. Windows supplied in a file are always added. | list | – | at least 1 entries | `[hour, day, week, episode]` | `[hour, time_of_day, day, week, episode]` | Fewer resolutions make smaller output | Reuses saved segments; raw data only if a new edge is off the grid |
| `time_of_day` | Named daily clock windows, used to describe recording only. They may pass midnight. | mapping | HH:MM | – | `{}` | `{daytime: {end: '18:00', start: '06:00'}}` | Shows at which times of day the sensor recorded | Reuses saved segments; raw data only if a new edge is off the grid |
| `week_start` | Where weeks begin: the first study day, the day of the first valid reading, or a weekday. | `episode_start` or `first_observation` or `monday` or `tuesday` or `wednesday` or `thursday` or `friday` or `saturday` or `sunday` | – | – | `episode_start` | `first_observation` | Digital Clinic counted weeks from the first day with light | Reuses saved segments; raw data only if a new edge is off the grid |
| `rolling_days` | Length of the rolling window that ends with each study day. | whole number | days | ≥ 2, ≤ 366 | `null` | `null` | Needed only for the rolling resolution | Reuses saved segments; raw data only if a new edge is off the grid |
| `segment_minutes` | Length of the saved segments, and of the UTC bins that occupancy counts. Windows whose edges lie on this grid can be formed without reading raw data again. | `1` or `5` or `15` or `30` or `60` | minutes | – | `15` | `15` | 15 minutes fits every current time zone offset. Smaller segments take more storage | Raw data must be read again |

## `eligibility`

When a window has enough recording for later research. These are study decisions, not general standards of data quality. An hour is judged by the number of its valid readings, never by time that a reading might stand for.

| Setting | Purpose | Type | Units | Allowed | Default | Digital Clinic | Why | After a change |
|---|---|---|---|---|---|---|---|---|
| `rule_version` | Label stored with every result. | text | – | – | `'1'` | `'2'` | Tells two rule sets apart | Reuses all window tables |
| `rule_status` | study_rule: a decision of the study, applied as eligibility. candidate: under evaluation. It reports passed or failed and never eligibility. | `study_rule` or `candidate` | – | – | must be stated | `study_rule` | A number that nobody approved must not decide | Reuses all window tables |
| `min_hour_readings` | Valid readings that make a clock hour usable. Exactly this many are enough. null: not decided. Then no hour, and nothing that is built from hours, is assessed. | whole number | readings | – | must be stated | `null` | Digital Clinic: not decided. The former 300 credited seconds say nothing about a number of readings | Reuses all window tables |
| `min_hour_color_fraction` | Share of an hour's valid readings that must have a valid color point. 0 asks for none. | number | proportion | ≥ 0, ≤ 1 | `0.0` | `0.0` | For studies whose later work needs color. Zero lux usually has no color point, so a high value removes dark hours | Reuses all window tables |
| `min_usable_hours` | Usable hours that an eligible day needs inside each named time-of-day window. | mapping | hours | – | `{}` | `{daytime: 4}` | Digital Clinic reference: daytime 4 | Reuses all window tables |
| `min_day_usable_hours` | Usable hours that an eligible day needs at any time. 0 asks for none. | whole number | hours | ≥ 0, ≤ 25 | `0` | `0` | Alternative or addition to the rule by time of day | Reuses all window tables |
| `min_week_eligible_days` | Eligible days that an eligible week needs. | whole number | days | ≥ 1, ≤ 7 | must be stated | `4` | Digital Clinic reference: 4 | Reuses all window tables |
| `min_rolling_eligible_days` | Eligible days that a rolling window needs. | whole number | days | ≥ 1 | `null` | `null` | Required with the rolling resolution | Reuses all window tables |
| `min_window_eligible_days` | Eligible days that a supplied window needs, unless the window file states its own number. Left out, no such rule applies. | whole number | days | ≥ 1 | `null` | `4` | Digital Clinic reference for seven-day windows: 4 | Reuses all window tables |

## `context`

Optional screen context. It never changes a light result.

| Setting | Purpose | Type | Units | Allowed | Default | Digital Clinic | Why | After a change |
|---|---|---|---|---|---|---|---|---|
| `streams` | Streams to read beside light. Only screen is supported. | list | – | at least 1 entries | must be stated | `[screen]` | Comparison with other sensors needs a common alignment and is not part of this workflow | Raw light and screen events |
| `max_screen_on_s` | A longer screen-on state is treated as unknown. | number | seconds | > 0 | must be stated | `7200.0` | A very long state usually means a missing event. Digital Clinic: 2 hours | Raw light and screen events |
| `max_screen_off_s` | A longer screen-off state is treated as unknown. | number | seconds | > 0 | must be stated | `43200.0` | As above. Digital Clinic: 12 hours | Raw light and screen events |

## `ingestion`

How source files are taken.

| Setting | Purpose | Type | Units | Allowed | Default | Digital Clinic | Why | After a change |
|---|---|---|---|---|---|---|---|---|
| `unreadable_files` | What to do with an episode if one of its files cannot be read. | `fail` or `skip_and_report` | – | – | `fail` | `fail` | Skipping understates recording, so it must be chosen | Raw data must be read again |
| `unidentified_files` | Files whose rows have no device id. separate: every such file is a source of its own, never joined with another. one_device: the study states that all of them come from one phone. | `separate` or `one_device` | – | – | `separate` | `separate` | A missing id is no evidence of a common device. With one_device, repeats and conflicts are also found across these files | Raw data must be read again |

## `computation`

How the work is done. None of these can change a number.

| Setting | Purpose | Type | Units | Allowed | Default | Digital Clinic | Why | After a change |
|---|---|---|---|---|---|---|---|---|
| `chunk_rows` | Raw rows read at once. | whole number | rows | ≥ 1 | `250000` | `250000` | Lower values use less memory | Nothing: results do not depend on it |
| `max_buffered_rows` | Most rows that may wait for overlapping files. More stops the run with an error instead of using up the memory. | whole number | rows | ≥ 1 | `20000000` | `20000000` | About 60 bytes each | Nothing: results do not depend on it |
| `workers` | Episodes processed at the same time, each in its own process. | whole number | processes | ≥ 1, ≤ 64 | `1` | `1` | Memory use grows with it | Nothing: results do not depend on it |
| `memory_fraction` | Share of physical memory that the run may use: the parent, its workers and their children together. | number | proportion | > 0, ≤ 0.5 | `0.5` | `0.5` | At most one half. A step that would not fit is refused | Nothing: results do not depend on it |
