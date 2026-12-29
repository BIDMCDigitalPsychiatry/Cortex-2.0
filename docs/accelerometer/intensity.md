# Accelerometer intensity at 5 Hz

Use the native timestamps for changes in acceleration. Use the uniform grid when each time point should have equal weight. Keep quality alongside every estimate. A silent phone provides no evidence of inactivity.

For daily motion bouts, use [`inactive_duration`](inactivity.md) directly on the native preprocessing result.

## Run once, select later

```python
from cortex2_engine.accelerometer import (
    acc_intensity_features, acc_missingness, grid_5hz, intensity_feature_names,
    iter_lamp_jerk_pairs, preprocess, quality_tables,
)

# One device, integer UTC milliseconds, x/y/z including gravity.
pre = preprocess(df, window=(start_ms, end_ms))
grid = grid_5hz(pre.native, pre.segments)
q = quality_tables(pre, grid, epoch_ms=10_000)
qc = acc_missingness(q.epochs)
names = intensity_feature_names(pre)
mad = acc_intensity_features(pre, grid, q.report, features=names["mad_uniform_5hz"])
jerk = acc_intensity_features(pre, grid, q.report, features=[
    names["jerk_native_5hz"], names["jerk_lamp_native_5hz"],
])
values = jerk.epochs.merge(qc, on="epoch_start_ms", validate="many_to_one")
# Pool counts before dividing so partial epochs have the right weight.
coverage = qc.n_supported.sum() / qc.n_expected.sum() if qc.n_expected.sum() else None
```

For a 5 Hz record, pass `features="enmo_native_5hz"` directly. Omit the keyword for all eleven. The result contains one row per selected feature and epoch, including empty epochs. Read `report["features"]` for units and roles. [Load processed files](features.md#api) to skip preprocessing in another session. Check `JOIN_KEYS` before joining separately loaded tables.

## From raw rows to epochs

The following sequence covers the default 5 Hz workflow. [Preprocessing](preprocessing.md) gives every branch, including high-rate processing, threshold provenance and failure modes. The run footer stores the exact constants and configuration.

1. **Specify the observation window.** Use one device and an explicit half-open UTC interval [start, end). Without a window, the first and last timestamps define the observed span. Outages beyond that span cannot be measured. Check file order, backsteps and overlaps before sorting. Reject apparent seconds or microseconds. Count unusable timestamps and out-of-window rows.
2. **Resolve each millisecond.** Sort by time, discard nonfinite members and collapse exact copies. Distinct finite triples at the same time give an unresolved row. Retain counts and spread. Choosing or averaging incompatible vectors could create a movement that never occurred.
3. **Check the source.** Flag groups of at least three timestamps spaced at most 2 ms apart as batches. Exclude them by default because delivery times may differ from acquisition times. Test repeated timing patterns at lags 2–4 in 10-minute windows, allowing for periodic loss and jitter. Repeat after excluding possible interleaved sources. A large ratio of adjacent to two-step vector changes triggers review only. See [source checks](preprocessing.md#2-source-checks-d4) for tie handling, thresholds and blind spots.
4. **Estimate cadence.** Ignore intervals ≤2 ms for estimation. Start with the median interval among intervals ≤1.5 times the lower quartile. Test agreement with whole periods within ±25% of one period. Under 80% agreement, estimate a centered period iteratively and leave the run unbinned. For regular runs use 1000/period in ms and snap within 10% of a supported bin. Retain measured and nominal rates separately. Locate changes with 60-interval windows, merge short runs below 60 s, refine boundaries and flag unstable rates. Runs with fewer than 20 intervals use the nearest rated run in the recording segment, then a binned neighbor within an hour, then a declared rate, otherwise unknown. [Rate rules](preprocessing.md#3-rate-runs) describe the fallback logic.
5. **Resolve units by UTC day.** Check declarations against platform and gravity evidence. Platform conventions only confirm. Use still 5 s blocks with ≥80% expected samples and magnitude SD below 2% of the median full-block mean. Require ten still blocks and a median consistent with 0.8–1.25 g after scaling. Exclude exact zero triples from detection. Use record-level evidence only for an undetermined day. Flag conflicts and suspected gravity removal. Convert once using 1 g = 9.80665 m/s² = 1000 mg. Preserve the device axes.
6. **Separate validity from eligibility.** First applicable reason wins, in order of multiple sources, ambiguous source, batch timing, nonfinite value, unit conflict, unknown unit and out-of-range axis. Use the declared range or ±16 g fallback. Keep invalid rows for audit. Exclude valid exact zero triples from features by default. Retain small nonzero vectors. No clipping, smoothing, baseline adjustment or calibration correction is applied to native values.
7. **Split the signal.** Eligible rows have `segment_id >= 0`. Split at intervals over 1,000 ms, rate changes, unit changes or an intervening source exclusion. A short value exclusion alone may be bridged. Jerk pairs, interpolation and filter state stay within segments.
8. **Build the UTC grid.** For nominal rates 4.5–5.5 Hz, assign each sample to slot `floor((t + 100)/200)`. Keep the nearest vector unchanged. Earlier samples win distance ties, earlier segments win boundary ties. Count unused samples. Interpolate empty interior slots linearly by axis. An interval over 1.5 periods (>300 ms at 5 Hz) marks a missing-sample bridge. Keep its filled slots separate. Never extrapolate across interruptions. Slower and unknown rates produce no grid. The existing [higher-rate path](preprocessing.md#8-the-5-hz-grid-a1-a2) filters axes before decimation.
9. **Measure quality.** Use UTC-aligned epochs, 10 s by default. Clip denominators at window edges. Optional local days use the specified zone and boundary, default 04:00. Keep counts, time states, interval and gap histograms and the longest interruption. Check still-block magnitude error and orientation coverage. A diagnostic sphere fit estimates offset and gain only with sufficient still blocks and orientation spread. It does not change samples.
10. **Compute and join.** Count native rows by timestamp, grid values by slot and pairs by later timestamp. Include supported interpolation. Exclude gap-filled slots from means unless `include_gap_filled=True`. Preserve zero values. Insufficient inputs yield NaN and a reason. `limited` flags uncertain timing, gap filling or partial support as applicable. `available` only establishes computability. Inspect coverage and input count separately.

## Missingness

`acc_missingness(q.epochs)` uses the complete ordered table for one run. The epoch states are mutually exclusive.

| State | Meaning |
|---|---|
| `outside_grid` | The clipped window contains no scheduled slot. Coverage is undefined. |
| `complete` | Every expected slot has observational support. |
| `partial` | Some slots have support. |
| `unsupported` | Grid rows exist but all are gap fills or filter edges. |
| `no_samples` | No grid row and no native sample. |
| `invalid_only` | No grid row and every native sample is invalid. |
| `valid_without_grid` | No grid row despite a valid sample. Check zeros, rate and segment span. |

Count an empty onset once when a grid row was present in the previous epoch and none is present now. A leading empty stretch has unknown onset. Check the first and last partial epochs separately. This follows the distinction between observability and recorded points in `features/gps_observability.py` and the onset rule in the [GPS analysis](../gps_missingness_wifi_module.md). No GPS thresholds or device-cause labels transfer.

For clipped interval [a,b), expected slots G = ceil(b/200) − ceil(a/200). Supported slots S = assigned + supported interpolation + supported filtered. Missing = G − S − gap-filled − filter edges. Coverage = ΣS / ΣG. A missing slot is distinct from a missing sensor sample. A bridge counts one interval regardless of its duration.

For known-rate runs, let R be rows received, V valid rows, M the sum of measured Hz × seconds and B the sum of nominal Hz × seconds. Then B − V = (B − M) + (M − R) + (R − V). Report cadence, delivery and invalidity separately. V/M can exceed 100% when the period estimator rounds or delivery varies. Keep signed differences. Show known-rate duration divided by the whole window alongside V/M. Do not assign the neighboring rate to silent time by default. [Quality definitions](quality.md) cover all seven time states, denominators and alternative assumptions.

## Equations and names

Let a be a three-axis vector in g, r = √(x² + y² + z²), d = ‖aᵢ − aᵢ₋₁‖₂ and Δt the interval in seconds. Means use only the selected epoch inputs. Each jerk pair stays within a segment.

| Current name at 5 Hz | Earlier name | Value and purpose |
|---|---|---|
| `jerk_native_5hz` | `jerk_g_s` | Σd / ΣΔt, g/s, over 150–250 ms inclusive. Duration weighting limits sensitivity to timestamp jitter. Changes in orientation count. |
| `jerk_lamp_native_5hz` | New historical comparator | Mean(d / Δt), g/s, for 0 < Δt < 0.5 s. Equal pair weight exposes sensitivity to short intervals. |
| `jerk_all_pairs_native_5hz` | `jerk_all_pairs_g_s` | Σd / ΣΔt over all adjacent eligible pairs. Measures the effect of relaxing the interval rule. |
| `vector_magnitude_native_5hz` | `vm_mean_g` | Mean(r), g. Includes gravity and helps check scale. |
| `enmo_native_5hz` | `enmo_native_mg` | 1000 mean(max(r − 1, 0)), mg. Subtract gravity and truncate each sample before averaging. Sensitive to offset. |
| `enmo_uniform_5hz` | `enmo_mg` | Same expression on supported slots. Equal time spacing reduces uneven sample weighting. |
| `mad_uniform_5hz` | `mad_mg` | 1000 mean(absolute deviation of r from its epoch mean), mg. Measures within-epoch variation and removes a constant magnitude offset. |
| `mad_native_5hz` | `mad_native_mg` | Same deviation on eligible native samples. Shows the effect of grid assignment. |
| `hpfvm_uniform_5hz` | `hpfvm_mg` | 1000 mean(abs(high-pass(r))), mg. Suppresses slow magnitude changes. |
| `sma_dynamic_uniform_5hz` | `sma_dynamic_mg` | 1000 mean(Σ axes abs(a − low-pass(a))), mg. Estimates dynamic axis motion. |
| `sma_demeaned_uniform_5hz` | `sma_demeaned_mg` | 1000 mean(Σ axes abs(a − epoch axis mean)), mg. Alternative centering without a filter. |

LAMP-cortex `primary/acc_jerk.py` at `f44f78d` returned individual pairs. Use `iter_lamp_jerk_pairs(pre)` for batches with `start_ms`, `end_ms` and `acc_jerk` in g/s. Preprocessing already resolved duplicates and segment boundaries. A replay on unprocessed input instead keeps the first row at tied timestamps in stable newest-first order. The epoch mean is new. Pool it with `n_used`, and pool time-weighted jerk with `pair_ms`. Recompute MAD and demeaned SMA when changing epoch length. They require at least two inputs. Other means require one input, jerk one pair. [Filter designs and settling](features.md#filters-f5-f13-f16-f17) are unchanged.

Native suffixes give the record’s known nominal rate. Rate-free features can also include short unrated segments. Inspect `pre.segments` and `pre.runs` before interpreting a rate label. Multiple known rates yield `native_mixed`, no known rate yields `native_unknown`. A uniform result from a single higher-rate source uses e.g. `enmo_100to5hz`. No new higher-rate transform is included. Averaging finished ENMO or MAD epochs cannot reproduce filtering and resampling the axes first.

`feature_tables` still returns the original ten labels. The new API records the selected names and units in its footer and includes the selection in its configuration hash.
