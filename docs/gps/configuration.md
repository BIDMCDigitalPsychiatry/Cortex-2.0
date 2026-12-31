# GPS settings

Made by `workflows/render_gps_docs.py`. Do not edit by hand.

A setting that changes a value has no default: each profile states it.
`computation` changes no value.

## `ingestion`

What a file that cannot be read means for a person.

``fail``: no result for that person. ``skip_and_report``: go on without the
file and count it. A read that breaks off after rows were used always fails.

| Setting | `clinical_weekly_v1` | `daily_ema_v1` |
|---|---|---|
| `unreadable_files` | `fail` | `skip_and_report` |

## `time`

Days are UTC dates, midnight to midnight. Nothing here can be changed.

| Setting | `clinical_weekly_v1` | `daily_ema_v1` |
|---|---|---|
| `study_dates` | `utc` | `utc` |
| `timezone` | `UTC` | `UTC` |
| `day_start` | `00:00` | `00:00` |
| `end_date_inclusive` | `True` | `True` |
| `naive_timestamps` | `reject` | `reject` |

## `fixes`

Which fixes count.

```text
quality_control: Apply ``gps_pipeline_qc`` (missing field, coordinates
    out of range, accuracy not above zero, accuracy limit, repeated
    time) before intervals are made. Without it, only a fix without
    coordinates or at a time already taken is left out.
drop_exact_repeats: Remove rows that repeat time, coordinates and
    accuracy before anything is counted.
max_accuracy_m: Largest accuracy radius; null for no limit.
```

| Setting | `clinical_weekly_v1` | `daily_ema_v1` |
|---|---|---|
| `quality_control` | `True` | `False` |
| `drop_exact_repeats` | `False` | `True` |
| `max_accuracy_m` | `None` | `None` |

## `support`

``max_gap_ms``: a pair of fixes at most this far apart supports its time.

| Setting | `clinical_weekly_v1` | `daily_ema_v1` |
|---|---|---|
| `max_gap_ms` | `60000` | `60000` |
| `max_speed_kmh` | `1000.0` | `1000.0` |

## `places`

``compatibility_multiplier`` of the places of one window or day.

| Setting | `clinical_weekly_v1` | `daily_ema_v1` |
|---|---|---|
| `compatibility_multiplier` | `1.0` | `2.0` |

## `trips`

Trips between places, and the calendar their length is divided on.

| Setting | `clinical_weekly_v1` | `daily_ema_v1` |
|---|---|---|
| `min_endpoint_dwell_ms` | `600000` | – |
| `acceleration_noise` | `1.0` | – |
| `allocation_timezone` | `America/New_York` | – |

## `reference`

The person's own places, made beforehand and never here.

```text
scope: What the reference must say it was made from.
compatibility_multiplier: The one it must have been made with.
min_daily_supported_ms: Supported time a day needs for the eligible
    entropy figures.
```

| Setting | `clinical_weekly_v1` | `daily_ema_v1` |
|---|---|---|
| `scope` | `retrospective_union_of_configured_raw_sources` | `retrospective_union_of_configured_raw_sources` |
| `compatibility_multiplier` | `1.0` | `1.0` |
| `min_daily_supported_ms` | `21600000` | `21600000` |

## `computation`

How the work is done. No result depends on it.

| Setting | `clinical_weekly_v1` | `daily_ema_v1` |
|---|---|---|
| `workers` | `1` | `1` |
| `chunk_rows` | `250000` | `250000` |
| `memory_fraction` | `0.5` | `0.5` |
