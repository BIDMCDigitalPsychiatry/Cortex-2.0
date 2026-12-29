# Daily phone inactivity at 5 Hz

`inactive_duration` measures the longest continuous period of low phone motion in each local day. It also reports a separate duration restricted to inferred screen-off time. A stationary phone may be unattended. Neither measure establishes sleep, sedentary behavior or a person's inactivity.

```python
from cortex2_engine.accelerometer import inactive_duration, preprocess

pre = preprocess(accelerometer, window=(start_ms, end_ms))
result = inactive_duration(pre, tz_name="America/New_York", screen=screen)
daily = result.days[[
    "day_start_ms", "observed_ms", "inactive_duration_ms",
    "screen_off_observed_ms", "screen_off_inactive_duration_ms",
]]
# The rows below locate the screen-qualified bouts in UTC milliseconds.
qualified = result.bouts.query("kind == 'screen_off'")
```

Omit `screen` to compute motion alone. Pass one device and participant per call. The caller must match screen and accelerometer streams. The function checks for mixed identifiers within the screen table when present. It cannot establish that two deidentified streams belong together. The [preprocessing guide](intensity.md) describes native samples and source exclusions. No uniform grid or epoch aggregation is required.

## Motion rule

1. Use consecutive rows from the ordered native table. Both must have the same nonnegative segment ID and a nominal rate of 5 Hz. A row excluded during preprocessing breaks continuity even when its neighbors are close. Unrated segments provide no supported time. Other known rates raise an error.
2. Let Δt be elapsed seconds and d the Euclidean distance between consecutive acceleration vectors in g. A pair supports the interval [earlier, later) if the axes are finite and the elapsed time is 150–250 ms inclusive. This is the existing ±25% normal-pair rule. A missing sample at 5 Hz usually produces about 400 ms and breaks the bout. Very short delivery intervals break it too.
3. A supported pair contributes low motion when d ≤ `threshold_g_s` × Δt. The default 0.5 g/s preserves the historical comparison threshold. It is a tunable research choice. Use the actual interval, including for equality at the threshold.
4. Join consecutive low pairs only. A high pair contributes observed time but ends the bout. An unsupported pair contributes neither observed nor inactive time. Never bridge, interpolate or add a final sample period. One low pair is sufficient.
5. Use `day_starts_utc_ms` in the specified IANA timezone, starting at `day_boundary_local="04:00"` by default. Clip to the half-open observation window and split measured pairs at local boundaries. This preserves elapsed time on short and long daylight-saving days. Partial days remain in the output.

## Screen qualification

Use the canonical screen columns `timestamp_ms` (integer UTC milliseconds) and `event`. Map platform-specific codes before calling. The mindLAMP adapter maps `locked` to `lock` and `unlocked` to `unlock`. Numeric values alone are ambiguous across devices.

Sort in-window events and collapse identical duplicates. An explicit `screen_off` opens an interval. A repeated off restarts it. The next `screen_on` or `unlock` closes it. A `lock` leaves state unchanged because locking need not turn off the display. Unknown, missing or simultaneous conflicting events invalidate a pending interval. Do not extrapolate before or after the event stream. A completed interval crossing the day boundary is split there.

The default accepts all completed intervals. The endpoints establish transitions, while the state between them is inferred. To test possible missing transitions, set `max_screen_gap_ms=3_600_000` to discard entire intervals longer than one hour. This can remove genuine overnight intervals and limits how long any qualified bout can be. It never changes motion-only results.

Intersect every motion bout with every overlapping screen-off interval before choosing the longest overlap. A screen-on interruption splits the result even when the phone remains still. Compute screen-qualified support by intersecting all supported motion intervals with those same screen intervals.

## Outputs

`result.days` has one row per day. `day_start_ms` is the local boundary expressed in UTC milliseconds. `window_ms` is the amount of the day inside the observation window. Each field below also has a `screen_off_` version.

| Field | Definition |
|---|---|
| `observed_ms` | Sum of supported pair durations, including movement |
| `inactive_duration_ms` | Maximum duration of a single low-motion bout |
| `total_low_ms` | Sum of low-motion durations |
| `bout_count` | Number of positive-length bouts |

Zero support gives missing durations and zero bouts. Positive support with no low pair gives zero durations. For time-normalized summaries use `60 × total_low_ms / observed_ms` when support is positive. Always report coverage and avoid adding daily maxima as if they measured total low-motion time.

`result.bouts` lists `day_start_ms`, `kind` (motion or screen_off), `start_ms`, `end_ms` and `duration_ms`. Screen-qualified rows are subsets of motion time. Never sum across kinds. `result.report` records the preprocessing run ID, screen input fingerprint, version, timing tolerance, thresholds, day rule and settings hash.

## Historical comparison

[LAMP-cortex at f44f78d](https://github.com/BIDMCDigitalPsychiatry/LAMP-cortex/blob/f44f78d98438ecff3de98c34860d79adca1c8f8e/cortex/secondary/inactive_duration.py) uses signed intervals on reversed samples, constructs spans between successive entries into low jerk and intersects separately selected maxima. It can include gaps and return missing when the two selected spans do not overlap. It infers screen inactivity from intervals ending at value 0. This implementation requires continuous motion evidence and explicit off transitions. Keep the historical value separately labeled when comparing series.
