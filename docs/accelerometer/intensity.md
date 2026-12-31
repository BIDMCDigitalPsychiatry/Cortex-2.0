# Accelerometer intensity at 5 Hz

Every value rests on readings the phone delivered. Nothing is interpolated, resampled or filled. Keep quality alongside every estimate. A silent phone provides no evidence of inactivity.

For daily motion bouts, use [`inactive_duration`](inactivity.md) directly on the native preprocessing result. For a study of many recordings, use the [study workflow](study_pipeline.md). Users of the earlier 5 Hz grid: see [migration](migration.md).

## Run once, select later

```python
from cortex2_engine.accelerometer import (
    acc_intensity_features, acc_missingness, preprocess, quality_tables,
)

# One device, integer UTC milliseconds, x/y/z including gravity.
pre = preprocess(df, window=(start_ms, end_ms))
q = quality_tables(pre, epoch_ms=10_000)
qc = acc_missingness(q.epochs)
mad = acc_intensity_features(pre, q.report, features="mad_native_5hz")
values = mad.epochs.merge(qc, on="epoch_start_ms", validate="many_to_one")
# Pool counts before dividing so partial epochs have the right weight.
expected = q.epochs.n_slots_expected.sum()
occupancy = q.epochs.n_slots_occupied.sum() / expected if expected else None
```

One selector computes one measure. Pass a list for several, or omit the keyword for all six. A result has one row per selected feature and epoch, including empty epochs. Read `report["features"]` for units and roles. [Load processed files](features.md#api) to skip preprocessing in another session. Check `JOIN_KEYS` before joining separately loaded tables. At another rate, `intensity_feature_names(pre)` gives the output labels.

## From raw rows to epochs

[Preprocessing](preprocessing.md) gives every branch, threshold provenance and failure modes. The run footer stores the exact constants and configuration.

1. **Specify the observation window.** Use one device and an explicit half-open UTC interval [start, end). Without a window, the first and last timestamps define the observed span. Outages beyond that span cannot be measured. Apparent seconds or microseconds are rejected. Unusable timestamps and out-of-window rows are counted.
2. **Resolve each millisecond.** Exact copies collapse. Distinct finite triples at the same time give an unresolved row that no feature uses. Choosing or averaging incompatible vectors could create a movement that never occurred.
3. **Check the source.** Groups of at least three timestamps at most 2 ms apart are batches, excluded by default because delivery times may differ from acquisition times. Interleaved devices are looked for in the timing pattern. See [source checks](preprocessing.md#2-source-checks-d4) for thresholds and blind spots.
4. **Estimate cadence.** Measured and nominal rates are kept separately. Runs too short for an estimate borrow a neighbour's rate, use a declared one or stay unknown. See [rate rules](preprocessing.md#3-rate-runs).
5. **Resolve units by UTC day.** Declarations are checked against platform and gravity evidence. Values are converted once, 1 g = 9.80665 m/s² = 1000 mg.
6. **Separate validity from eligibility.** Invalid rows are kept for audit with their first applicable reason. Exact zero triples stay valid, are flagged as ambiguous and are left out of features by default. A zero on one or two axes is an ordinary reading. No clipping, smoothing or calibration is applied.
7. **Split the signal.** Eligible rows have `segment_id >= 0`. Segments end at intervals over 1,000 ms, rate changes, unit changes and source exclusions. Jerk pairs and supported time stay within segments.
8. **Measure quality.** UTC-aligned epochs, 10 s by default, with counts, time states, occupancy of 200 ms bins and supported pair time.
9. **Compute and join.** Readings count at their own timestamp and jerk pairs at the later one. Insufficient inputs give NaN and a reason. `available` only establishes computability. Inspect occupancy and input counts separately.

## Missingness

`acc_missingness(q.epochs)` uses the complete ordered table for one run. The epoch states are mutually exclusive.

| State | Meaning |
|---|---|
| `no_whole_slot` | No whole 200 ms bin fits in the clipped epoch. Occupancy is undefined. |
| `complete` | Every expected bin holds an eligible reading. |
| `partial` | Some eligible reading, not every bin. |
| `no_samples` | No row at all. |
| `invalid_only` | Rows, none of them valid. |
| `valid_not_eligible` | Valid rows, none eligible: all-zero vectors. |

`empty_onset` marks the first epoch without an eligible reading after an epoch with one. A leading empty stretch has unknown onset. This follows the onset rule in the [GPS analysis](../gps_missingness_wifi_module.md). No GPS thresholds or device-cause labels transfer.

Occupancy and supported time answer different questions ([quality.md](quality.md#5-occupancy-and-supported-pairs)). A complete 5 Hz recording whose timestamps sit on bin edges can leave bins empty while its supported time is full. Neither is used in place of the other, and neither changes a value.

For known-rate runs, let R be rows received, V valid rows, M the sum of measured Hz × seconds and B the sum of nominal Hz × seconds. Then B − V = (B − M) + (M − R) + (R − V). Report cadence, delivery and invalidity separately.

## Equations and names

Let a be a three-axis vector in g, r = √(x² + y² + z²), d = ‖aᵢ − aᵢ₋₁‖₂ and Δt the interval in seconds. Means use only the eligible readings of the epoch. Each jerk pair stays within a segment.

| Name at 5 Hz | Value and purpose |
|---|---|
| `jerk_native_5hz` | Σd / ΣΔt, g/s, over 150–250 ms inclusive. Duration weighting limits sensitivity to timestamp jitter. |
| `jerk_lamp_native_5hz` | Mean(d / Δt), g/s, for 0 < Δt < 0.5 s. Historical comparator. |
| `jerk_all_pairs_native_5hz` | Σd / ΣΔt over all adjacent eligible pairs of a segment. |
| `vector_magnitude_native_5hz` | Mean(r), g. Includes gravity and helps check scale. |
| `enmo_native_5hz` | 1000 mean(max(r − 1, 0)), mg. Truncates each reading before averaging. |
| `mad_native_5hz` | 1000 mean(abs(r − r̄)), mg, r̄ the mean of the same readings. Defined for 4.5–5.5 Hz. |

The study workflow adds `original_jerk`, the historical replay on delivered rows ([study_pipeline.md](study_pipeline.md#measures)). Its duplicate handling and pair rule are its own. A valid native reading and a replayed row are different things.

LAMP-cortex `primary/acc_jerk.py` at `f44f78d` returned individual pairs. Use `iter_lamp_jerk_pairs(pre)` for batches with `start_ms`, `end_ms` and `acc_jerk` in g/s. Pool the epoch mean with `n_used`, and time-weighted jerk with `pair_ms`. Recompute MAD when changing epoch length.

Native suffixes give the record's known nominal rate. Multiple known rates yield `native_mixed`, no known rate yields `native_unknown`. Inspect `pre.segments` and `pre.runs` before interpreting a rate label.
