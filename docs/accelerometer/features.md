# Accelerometer features

[5 Hz workflow](intensity.md) · [Preprocessing](preprocessing.md) · [Quality](quality.md) · [Evidence](evidence.md) · [Migration](migration.md)

Definitions version 3.0. Units and roles are stored in `report["features"]`.
Every input is a delivered reading. No feature uses an interpolated,
resampled, filtered or filled value.
Measurements in this reference use synthetic signals unless a published source is cited.
These phone features have no validated activity thresholds or energy calibration.


- **published**: the text of a peer-reviewed paper;
- **reference code**: software named by the method's authors (GGIR, pampro);
- **historical Cortex**: LAMP-cortex `primary/acc_jerk.py` at f44f78d;
- **standardised**: a choice made in this package;
- **sensitivity**: a labelled variant of this package, not a substitute
  for a primary or secondary value.

**Tags.** Citations were checked against the source at the stated
location. **[INF]** marks an inference the source does not state,
**[derived]** a property derived here, and **[UNVERIFIED - NEEDS SOURCE
CHECK]** a claim not confirmed. Statements without a citation are this
package's own rules or synthetic results.

## API

The quick start in the repository README runs the steps on 60 s of
vertical motion (0.3 g at 1.3 Hz, 5 Hz samples). Every 10 s epoch reads MAD
190.7 mg (2A/π = 191.0 mg), ENMO 95.4 mg (A/π = 95.5 mg) and jerk 1.39 g/s
(4fA·sinc(f/fs), section "Jerk").

- `acc_intensity_features(pre, quality_report, *, features=None)` takes one
  selector or a sequence. The default computes all six. Only what the
  selection needs is computed. Repeated names produce one output in registry
  order. Empty, unknown and retired selections raise `ValueError`; a retired
  selector is never mapped to another measure ([migration](migration.md)).
- **Epochs come from quality.** The epoch length and the window are taken
  from `quality_report`: the `report` of `quality_tables`, or the footer of
  its epoch file (`tables.read_table_metadata`). 5 s, 6 s and 10 s tables
  are separate calls on the same preprocess outputs.
- **File mode.**

  ```python
  from cortex2_engine.accelerometer import (
      FEATURE_NATIVE_COLUMNS,
      acc_intensity_features,
      read_preprocess_outputs,
  )
  from cortex2_engine.accelerometer.tables import read_table_metadata, write_table

  pre = read_preprocess_outputs(paths, native_columns=FEATURE_NATIVE_COLUMNS)
  f = acc_intensity_features(pre, read_table_metadata(quality_epoch_path))
  write_table(f.epochs, out_path, "acc_feature_epoch", f.report)
  ```

  The three input footers are checked before any row is read. The output
  equals memory mode.
- **Checks.** The inputs pass `pipeline.check_preprocess_outputs`
  (preprocessing.md, API, Run identity) and the report passes
  `quality.check_quality_report`.
- **Footer** (`f.report`): the run identity (`IDENTITY_KEYS`,
  `code_version`), `epoch_ms`, `quality_config_hash`,
  `exclude_ambiguous_zero`, `feature_code_version`,
  `feature_definitions_version`, `feature_constants`, `features` (per name:
  unit, input and role) and `feature_config_hash`, the hash of the settings,
  constants, versions and feature list.
- **Cost.** One chunked pass over the native rows. Only the last eligible row
  crosses a chunk boundary, so the table is bit-identical for any chunk size.
  Measured memory: [evidence.md](evidence.md).

## The features

N is the number of inputs that enter the value (`n_used`). All values are
per epoch. Names here assume a nominal 5 Hz source.

| Name | Role | Unit | Epoch value | Minimum |
|---|---|---|---|---|
| `jerk_lamp_native_5hz` | historical | g/s | mean of ‖Δa‖ / Δt for 0 < Δt < 0.5 s within segments | 1 pair |
| `jerk_native_5hz` | primary | g/s | Σ‖a_i − a_(i−1)‖ / ΣΔt_i over normal pairs | 1 pair |
| `vector_magnitude_native_5hz` | primary | g | (1/N) Σ r_i, r = √(x² + y² + z²) | 1 row |
| `jerk_all_pairs_native_5hz` | sensitivity | g/s | as `jerk_native_5hz`, over every same-segment pair | 1 pair |
| `mad_native_5hz` | primary | mg | 1000 (1/N) Σ \|r_i − r̄\| | 2 rows |
| `enmo_native_5hz` | primary | mg | 1000 (1/N) Σ max(r_i − 1, 0) | 1 row |

r̄ is the mean over the epoch's inputs and 1 in ENMO is 1 g. The minimum N is
mathematical (MAD of one value is 0 by construction), never a reliability
threshold. A role is not a validation status. Variants evaluated and not
shipped are listed in [decisions.md](decisions.md) (Features).

## Shared rules

### Inputs (F2)

- **Rows.** The feature-eligible rows of `acc_native` (`segment_id >= 0`,
  preprocessing.md 5), axes in g, time in integer UTC ms. Exact
  same-millisecond copies are one row; a millisecond with distinct values is
  `source_ambiguous` and never eligible (preprocessing.md 1).
- **Traceable.** Each input row is a delivered row with its own timestamp and
  its values multiplied once by the day's unit factor. Removing a unique
  accepted reading lowers `n_used` by one. Removing one of two exact copies
  changes nothing. Removing one of two conflicting rows can make the other
  one eligible. No removal creates a reading (test
  `test_deleting_a_row_never_creates_one`).
- **VM once.** VM is computed once per chunk for Vector Magnitude, MAD and
  ENMO, and never stored.

### Epochs

The epochs are the quality epochs: UTC epochs `[k E, (k + 1) E)` clipped to
the window W, one row per epoch overlapping W for every feature, empty
epochs included (quality.md 1). A row belongs to the epoch of its timestamp
and a jerk pair to the epoch of its later row. A row never moves to another
epoch.

**Aggregating epochs.** `value × n_used` (means, including LAMP) and
`value × pair_ms / 1000` (time-weighted jerk) are additive numerators, so the
value over a union of epochs is exact for every feature except
`mad_native_5hz`, whose epoch mean depends on the epoch. MAD is recomputed
per epoch length, never averaged. There is no feature day table and no
daily threshold.

### Availability and reasons (F9)

Every (epoch, feature) row has one `availability`: `available`, `limited`
(a value, with one documented limitation in `reason`) or `unavailable`
(NaN, with the first cause in `reason`). A computed 0 (a constant signal,
ENMO at or below 1 g, jerk on unchanged values) is an available value, never
NA and never proof of inactivity.

**Unavailable**, the reason is the first that holds:

| Reason | When | Features |
|---|---|---|
| `no_rows` | No native row of any kind in the epoch. | all |
| `ambiguous_zero_only` | At least one valid row, and every valid row is an excluded ambiguous zero. | all |
| `no_eligible_rows` | Rows exist but none is feature-eligible for another cause (invalid, source, batch timing). | all |
| `rate_not_supported` | An eligible row of the epoch lies in a segment whose known nominal rate is outside 4.5-5.5 Hz. | `mad_native_5hz` |
| `rate_unknown` | Eligible rows exist, but only in segments with no nominal rate. | `jerk_native_5hz` |
| `no_pairs` | No qualifying pair. | all jerk variants |
| `too_few_samples` | N = 1. | `mad_native_5hz` |

**Limited:** `rate_uncertain`, when a `jerk_native_5hz` pair was judged
against a level-4 nominal rate (quality.md 2-3).

- **`available` means computable, never covered.** A 10 s epoch with 5 rows
  is `available`. Judge coverage from the joined quality row (below).
- **Computability is not reliability.** No coverage, count or duration
  threshold is applied here. Users decide eligibility from `n_used`,
  `pair_ms` and the quality columns; the study workflow has explicit rule sets
  for it ([study_pipeline.md](study_pipeline.md#eligibility)).
- **Unknown rate.** Vector Magnitude, ENMO, MAD and the two jerks that need no
  period exist in a run without a known rate. No rate is invented. MAD of such
  a run is a value of unknown sampling density; the study rules exclude its
  epochs (`rate_not_binned`).

### Relation to the quality tables (F10)

The feature table holds values and their own counts; the quality tables hold
occupancy, completeness and rate classes. No quality column is copied. Join on
`epoch_start_ms` after

```python
check_same_run({"features": f_footer, "quality": q_footer},
               {"features": "acc_feature_epoch", "quality": "acc_quality_epoch"},
               JOIN_KEYS)  # IDENTITY_KEYS + ("epoch_ms", "quality_config_hash")
```

`check_same_run` rejects another epoch length, other quality settings and
missing metadata.

**Reading coverage.** This example (run by the test
`test_features_md_coverage_example`) joins it for `enmo_native_5hz`:

```python
import pandas as pd
from cortex2_engine.accelerometer import JOIN_KEYS
from cortex2_engine.accelerometer.quality import TIME_STATES
from cortex2_engine.accelerometer.tables import check_same_run

# f = acc_intensity_features(...), q = quality_tables(...) of the same run (or their file footers).
check_same_run({"features": f.report, "quality": q.report},
               {"features": None, "quality": None}, JOIN_KEYS)
qe = q.epochs
ms_in_window = qe[[f"ms_{s}" for s in TIME_STATES]].sum(axis=1)
expected = qe["native_expected_measured"]
slots = qe["n_slots_expected"]
coverage = pd.DataFrame({
    "epoch_start_ms": qe["epoch_start_ms"],
    # Read these two together, never one alone.
    "rate_known_share": qe["ms_run_binned"] / ms_in_window,
    "eligible_completeness": qe["n_native_eligible_binned"] / expected.where(expected > 0),
    # Share of the expected 200 ms bins that hold a reading.
    "slot_occupancy": qe["n_slots_occupied"] / slots.where(slots > 0),
})
enmo = f.epochs[f.epochs["feature"] == "enmo_native_5hz"].merge(coverage, on="epoch_start_ms")
# The study decides its own eligibility rule; the package applies none. NA stays NA.
```

On 60 s at 5 Hz with a 7 s dropout in the epoch 10-20 s, a 0.6 s hole in
30-40 s and a 9 s dropout in 40-50 s, every epoch reads `available`:

| Epoch | availability | n_used | rate_known_share | eligible_completeness | slot_occupancy |
|---|---|---|---|---|---|
| 10-20 s | available | 15 | 0.30 | 1.00 | 0.30 |
| 30-40 s | available | 48 | 1.00 | 0.96 | 0.96 |
| 40-50 s | available | 5 | 0.10 | 1.00 | 0.10 |

`eligible_completeness` is conditional on the rate-known time, so 5 rows in
10 s read 1.00; it is safe only beside `rate_known_share` (quality.md,
Headline measures). For jerk, `pair_ms` over the epoch length inside W is the
time the used pairs cover.

### Exact zeros

Zeros follow the shared eligibility rule (preprocessing.md 5); no feature has
zero-specific code. Under the default (`exclude_ambiguous_zero = True`) an
excluded zero is a missing reading; an epoch whose valid rows are all excluded
zeros is `ambiguous_zero_only`. With `exclude_ambiguous_zero = False`, a
separate preprocess run with its own `run_id`, zeros are ordinary eligible
values. A zero on one or two axes is always an ordinary reading. The synthetic
effects of each setting are in [evidence.md](evidence.md) (Exact zeros). There
is no duration, stuck or flatline rule.

## Jerk

`jerk_native_5hz` (primary, **standardised**) and `jerk_all_pairs_native_5hz`
(**sensitivity**).

| Item | Rule |
|---|---|
| Equation | Per pair of adjacent rows (i − 1, i): ‖a_i − a_(i−1)‖₂ / Δt_i, the Euclidean norm of the axis differences in g, Δt_i in s. Epoch value J = Σ‖Δa_i‖ / ΣΔt_i over the pairs assigned to the epoch (time-weighted; F7). |
| Pairs, primary | Both rows feature-eligible, one `segment_id`, and a normal interval 0.75 P ≤ Δt ≤ 1.25 P (ties inclusive) with P = 1000 / `nominal_hz` ms of the segment (`JITTER_TOL_REL`). This implies Δt > 0. |
| Pairs, sensitivity | Every adjacent pair of eligible rows of one segment, whatever Δt (0 < Δt ≤ `max_gap_ms` by segment construction; F8). |
| Input, output | Native eligible rows, axes in g, timestamps in ms; g/s. Mixed units are converted once in preprocessing, so jerk is g/s for every input unit. |
| Rate | `jerk_native_5hz` needs a nominal rate (P): segments without one give `rate_unknown`; pairs judged against a level-4 rate give `limited / rate_uncertain`. `jerk_all_pairs_native_5hz` needs no rate and is never limited. |
| Epoch, aggregation | Each pair counts at the epoch of its later row. `pair_ms` stores ΣΔt (ms), so `value × pair_ms / 1000` is additive and day sums are exact. On uniform stamps the time-weighted value equals the pair mean. |
| Gravity | Included; nothing is filtered. A gravity turn at constant VM is jerk: 90° in 10 s reads π/20 = 0.157 g/s at any rate. |
| Orientation | Invariant to rotation with ideal axes (the norm of a difference). An axis offset cancels in the difference; a gain error scales the value. |
| Filtering | None. Published uses band-pass first (below); this one does not. |
| Minimum | One pair (two rows). |
| Missing data | A missing sample makes a 2P interval, which is not normal, so the primary bridges nothing. Holes up to `max_gap_ms` enter only the sensitivity variant; longer gaps split segments, and no pair crosses a gap, source, unit or rate boundary (a same-ms conflict is a source boundary). Batch-stamped rows are invalid by default (`exclude_batch`). |
| Interpolation | None: no invented value or timestamp. Timestamp error is the sensitivity instead (below). |
| Zero | J = 0 is a computed value: unchanged (constant or held) values between rows, never "no data". |

**References.**

- **No published definition** of this quantity was found
  [UNVERIFIED - NEEDS SOURCE CHECK: an absence claim]. It is a project
  definition of LAMP-cortex lineage.
- **Nearest published uses** (not the same quantity): Hostler 2021, Front
  Physiol 12:748981, per-axis differences at nominal Δt = 1/100 s, then the
  magnitude, on 0.1-10 Hz band-passed 100 Hz data, g/s [volume UNVERIFIED -
  NEEDS SOURCE CHECK]; Pan 2020, J NeuroEng Rehabil 17:44, per-direction
  difference over the change in time, 0.25-2.5 Hz band-pass first
  [citation, device and rate UNVERIFIED - NEEDS SOURCE CHECK]; Anguita 2013
  (ESANN), jerk of gravity-removed low-passed 50 Hz body acceleration; Ghazi
  2024, Sensors 24:4436, derivative of a gravity-removed magnitude,
  "analogous to" Σ‖Δa‖ [implementation \|·\| and citation UNVERIFIED -
  NEEDS SOURCE CHECK].
- **Historical Cortex**: LAMP-cortex `primary/acc_jerk.py` at f44f78d:
  ‖a_newer − a_older‖ / Δt with Δt in s, strict Δt < 500 ms, keep-first
  de-duplication without comparing values, positivity only from a
  newest-first sort, no epoch aggregation. Its 500 ms rule bridges up
  to 1, 3, 11, 23 and 48 missing samples at 5, 10, 25, 50 and 100 Hz.
  `iter_lamp_jerk_pairs(pre)` yields the same equation on the eligible
  rows of each segment, sorted oldest first. The native table already resolves
  duplicate timestamps and units. The comparator never crosses source boundaries.
  `jerk_lamp_native_5hz` averages these pairs by end time. This epoch mean
  belongs to Cortex-2.0. For pooling, weight it by `n_used`. The historical
  function returned individual pairs. No nominal rate is required.

**Low-rate insensitivity.** A first difference of a component at f Hz,
sampled at fs, reads the true mean jerk times
H(f, fs) = \|sin(πf/fs)\| / (πf/fs) (phase average):

| f (Hz) \ fs (Hz) | 5 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| 0.5 | 0.984 | 0.996 | 0.999 | 1.000 | 1.000 |
| 1 | 0.935 | 0.984 | 0.997 | 0.999 | 1.000 |
| 2 | 0.757 | 0.935 | 0.990 | 0.997 | 0.999 |
| 3 | 0.505* | 0.858 | 0.976 | 0.994 | 0.999 |
| 4 | 0.234* | 0.757 | 0.958 | 0.990 | 0.997 |
| 5 | 0.000* | 0.637 | 0.935 | 0.984 | 0.996 |

\* f > fs / 2: the component is aliased and reads as its alias. At 5 Hz a
2 Hz component reads 24 % low; from 25 Hz the loss below 3 Hz is under
2.4 %. White noise of SD σ per axis adds a floor of (4/√π)·σ·fs ≈
2.257·σ·fs for a fixed per-sample SD: a still 100 Hz phone at
σ = 0.01 g reads about 2.26 g/s, comparable to 0.3 g of 2 Hz movement
(2.40 g/s). With a fixed noise density (SD growing as √fs) the floor grows
as fs^1.5: 0.11 g/s at 5 Hz and 10 g/s at 100 Hz for 0.01 g at 5 Hz. Neither effect can be removed without a
signal model, so jerk is compared only within one sampling rate (the
segment's `nominal_hz`; the joined quality rate-class times).

**Delivery timestamps.** The current app source stamps rows at delivery, not
acquisition (D4; [evidence.md](evidence.md), Units). Historical app
versions and server-side storage are [UNVERIFIED - NEEDS SOURCE CHECK].
Timing error enters Δt directly:

- independent timestamp error of SD σ_t gives each pair a relative SD of
  √2·σ_t·fs and biases a pair mean by about +2·σ_t²·fs²: 4.1 % and
  +0.17 % for 1 ms rounding at 100 Hz, 28 % and +8 % (+11 to +14 %
  simulated) for σ_t = 2 ms at 100 Hz;
- time-weighting over all pairs is robust: interior timestamp errors cancel
  in ΣΔt, so at 100 Hz with ±3 ms jitter `jerk_all_pairs_native_100hz` is within
  0.1 % of the truth, while the pair mean reads more than 5 % high. The
  primary keeps only normal pairs, which breaks that cancellation: its
  error has an SD of about 1.5 % over random jitter patterns (half of them
  beyond 1 %), without the pair mean's bias (test
  `test_jerk_under_timestamp_jitter`);
- batched delivery: true 50 Hz samples stamped in 10-row bursts 1 ms apart
  every 200 ms give a pair mean of 43.1 g/s against a true 2.395 g/s.
  Such rows are `batch_timing`, invalid by default. Kept
  (`exclude_batch = False`), the run reads 5 Hz, only the 191 ms
  inter-burst pairs are normal, and `jerk_all_pairs_native_5hz` recovers 2.395 g/s
  (test `test_jerk_with_batch_stamps`).

No correction is invented: the package keeps normal pairs, time-weights,
exposes `n_used`, `pair_ms` and `rate_uncertain`, and leaves batch rows
invalid.

**Limitations.** Strongly rate-dependent (above); needs a nominal rate;
1 ms timestamp resolution; delivery timing unverified; gravity turns count
as jerk.

## VM

`vector_magnitude_native_5hz` (primary, **published** quantity, **standardised** epoch mean).

| Item | Rule |
|---|---|
| Equation | r_i = √(x_i² + y_i² + z_i²) per row, in g; epoch value (1/N) Σ r_i. |
| Input, output | Native eligible rows, g; g. |
| Rate | None needed; available in every run class, including rate unknown. |
| Epoch, aggregation | Unweighted mean of the rows in the epoch; `value × n_used` is additive. |
| Gravity | Included and never removed. VM is not a dynamic magnitude. |
| Orientation | Invariant to rotation only with orthonormal axes, equal gains and no offset: a 0.05 g offset per axis gives 1.052 g upright and 1.072 g at 45° (Vähä-Ypyä 2015, PLoS ONE e0134813, p.10). |
| Filtering | None. |
| Minimum | One row. No limited reason. |
| Missing data | Missing rows are absent from the mean; nothing is filled. |
| Interpolation | None. |

**References.** Vähä-Ypyä 2015, PLoS ONE e0134813, Eq (1) p.4: per sample,
gravity included; van Hees 2013, PLoS ONE e61691: "EN", defined in text
only; White 2016, PLoS ONE e0167472 p.3: per sample including gravity,
after auto-calibration. Historical Cortex: none (the only norm is jerk's).

**Limitations.** VM responds to movement along gravity far more than across
it: r ≈ 1 + a²/2 for a small horizontal a [derived]. The mean is per
row, not per unit time, so under irregular sampling dense stretches weigh
more. Uncalibrated offsets and gains enter directly.

## MAD

`mad_native_5hz` (primary; **published** equation, **standardised** input).

| Item | Rule |
|---|---|
| Equation | 1000 · (1/N) Σ \|r_i − r̄\|, r̄ = (1/N) Σ r_i over the same N readings (population form). |
| Input, output | VM of every feature-eligible row of the epoch, each distinct timestamp once. g in, mg out. |
| Rate | Nominal 4.5-5.5 Hz (`MAD_RATE_MIN_HZ`, `MAD_RATE_MAX_HZ`), and runs without a known rate. An epoch with a reading from a segment of another known rate has no value (`rate_not_supported`). MAD at higher rates and downsampling are deferred. |
| Weighting | Every reading weighs the same. A burst or a loss inside the epoch shifts the weights: with half an epoch at 1.0 g and half at 1.2 g, counts of 25 / 25, 35 / 15 and 30 / 20 read 100, 84 and 96 mg. |
| Epoch, aggregation | The published epoch is 6 s; any quality epoch works. Not additive: recomputed per epoch length. |
| Gravity | Included in r; the epoch mean removes its static part. |
| Orientation | Invariant with ideal axes. With an offset, a posture change inside the epoch steps VM: half an epoch at 1.052 g and half at 1.072 g reads 10 mg [derived]. |
| Filtering, interpolation | None. |
| Minimum | N ≥ 2; N = 1 is `too_few_samples`. |
| Missing data | Missing rows are absent from both means and lower N. |

The value does not depend on any rule about its use. The study's candidate
rule (45 readings in 45 occupied bins) is applied afterwards, is not
validated and never removes a value
([study_pipeline.md](study_pipeline.md#eligibility)).

**References.** Vähä-Ypyä 2015, PLoS ONE e0134813, Eq (2)-(3) p.4: MAD in
mg, 6 s epochs, N = 600 at 100 Hz, hip; cut-points 91 mg (3 MET) and 414 mg
(6 MET), not applied here [PROVISIONAL - NEEDS VALIDATION].
Vähä-Ypyä 2015, Clin Physiol Funct Imaging 35(1):64-70: Table 1 p.66 (printed
without Σ); devices at 20-100 Hz; "epoch length had basically no effect" down
to 1 s, p.69. Aittasalo 2015, BMC Sports Sci Med Rehabil 7:18: the same
definition with Σ; 30 and 100 Hz agree up to about 700 mg. Rate: no source
tests 5 Hz; Clevenger 2022, Physiol Meas 43(10): 30 Hz equivalent to
60-100 Hz; Tsanas 2022: correlations, not MAD values, "largely unaffected" at
10 Hz [UNVERIFIED - NEEDS SOURCE CHECK]. Historical Cortex: none.

**Evidence for MAD in this setting.** The equation is verified against
Vähä-Ypyä 2015 and the implementation against independent arithmetic on
synthetic signals (test `test_matches_independent_reference`). There is no
empirical validation of MAD from 5 Hz smartphones, for intensity or for
energy expenditure. Published thresholds were derived at 20-100 Hz on research
devices and do not transfer automatically [PROVISIONAL - NEEDS VALIDATION].

## ENMO

`enmo_native_5hz` (primary, F2).

| Item | Rule |
|---|---|
| Equation | 1000 · (1/N) Σ max(r_i − 1, 0): truncated per sample, then averaged. The 1 is 1 g nominal, not local gravity. Not calibrated. |
| Input, output | VM of the native eligible rows. g in, mg out. |
| Rate | None needed; available in every run class. |
| Epoch, aggregation | GGIR's default epoch is 5 s; any quality epoch works; `value × n_used` is additive. |
| Gravity | Removes the nominal 1 g magnitude, not the gravity vector. A perfect still sensor reads 0 at any orientation. |
| Orientation | Invariant with ideal axes; with offsets it depends on orientation (below). |
| Filtering | None. |
| Minimum | One row. |
| Missing data | Missing rows are absent from the mean. Published pipelines impute missing time as ENMO = 0 (van Hees 2013; GGIR long gaps); this package never does. |
| Interpolation | None. |

**Truncation.** Per sample, not per epoch: z = 1 + 0.3 sin(2πft) reads
about A/π = 95.5 mg, while truncating the epoch mean would read 0 (test
`test_enmo_truncates_per_sample`). Whenever the epoch mean VM is exactly
1 g, ENMO = MAD/2 for any waveform.

**Uncalibrated phones.** No calibration is applied (L27); quality's record-level `cal_*` diagnostic reports the offsets and gain
without applying them (quality.md 7).

- A still device with a 0.05 g offset on each axis reads 52.4 mg flat and
  71.2 mg tilted (test `test_enmo_calibration`), up to 86.6 mg (0.05·√3 g)
  with gravity along the offset [derived]. A +1 % gain error reads 10 mg at
  rest; a −1 % one reads 0 at rest and lowers every movement value.
- Data in m/s² are converted with standard gravity (9.80665 m/s²); local
  gravity differs by about ±0.3 % (about ±3 mg at rest) [derived].
- Before calibration, errors of 17-77 mg were reported (van Hees 2014,
  Table 3).
- ENMO = 0 is a value, not proof of inactivity: any VM at or below 1 g reads
  0, so a negative offset or gain hides movement.

**References.** van Hees 2013, PLoS ONE 8(4):e61691: "the Euclidean norm
(vector magnitude) of the three raw signals minus 1, referred to as ENMO",
no unit and no max() in the definition; negative values "rounded off to
zero" for human data, granularity unstated. van Hees 2014, J Appl Physiol
117:738: "negative values rounded up to zero". White 2016, PLoS ONE
e0167472 p.3: truncated "at sample level", the only text that states the
granularity. **Reference code**: GGIR 3.4-0, per-sample truncation and an
unweighted epoch mean, 5 s default, long gaps set to ENMO = 0; pampro
v0.4.0, (VM − 1)·1000 truncated per sample. Historical Cortex: no ENMO.

**Limitations.** Offset, gain and local-gravity sensitive; ENMO = 0 is not
inactivity. It is a per-row mean of the delivered samples: phone filtering,
folding, sampling phase, noise and row weighting enter, so it is not rate
invariant (section "Rate, sampling and comparability"). Published ENMO
cut-points are comparator-only [PROVISIONAL - NEEDS VALIDATION].

## Rate, sampling and comparability

No feature is comparable across sampling rates, devices or timestamp patterns
by construction. Compare values within one rate regime (the segment's
`nominal_hz`), or show agreement before pooling. The numbers are synthetic
([evidence.md](evidence.md), "Features" and "Cross-frequency review"): they
show a mechanism and its size, not how a real phone behaves.

- **What the phone did.** Its filtering, decimation or aliasing before
  delivery is unknown and stays in the values. Content above 2.5 Hz is folded
  at 5 Hz, not lost.
- **Sampling phase.** A sampler sees a movement that repeats at a simple
  fraction of its rate at only a few points of the cycle in each epoch. At
  5 Hz the fractions include 1.0, 1.25, 1.67, 2.0 and 2.5 Hz; 100, 120 and
  150 steps per minute are 1.67, 2.0 and 2.5 Hz. The average over many epochs
  is close to the true value; a single epoch is not (with sharp step impacts,
  off by a factor of 2 or more either way).
- **Noise floor.** Sensor noise sets a floor in every feature. With a fixed
  per-sample SD the floor stays across rates; with a fixed noise density it
  grows with the rate.
- **Row weighting.** Vector Magnitude, ENMO and MAD are unweighted means over
  rows. Where rows are denser in part of an epoch, that part dominates: an
  epoch half still at 50 Hz and half moving at 5 Hz reads native ENMO at about
  a fifth of its time-weighted value (test
  `test_enmo_weighs_readings_not_time`). MAD refuses such an epoch. Within
  4.5-5.5 Hz the effect is that of losses and bursts (section "MAD"). Jerk is
  time-weighted by definition.
- Thresholds, classifiers and energy-expenditure models built at one rate, or
  published at 20-100 Hz, do not transfer automatically to another rate
  [PROVISIONAL - NEEDS VALIDATION].

## Limitations

- **Synthetic only.** Every check is on synthetic signals; nothing shows
  validity for activity, intensity or energy expenditure.
- **Delivery timestamps.** Unverified event or arrival times; jerk is
  directly affected (section "Jerk").
- **Uncalibrated phones.** Vector Magnitude, MAD and ENMO inherit offsets and
  gains; ENMO most (section "ENMO").
- **Second devices** (a provisional limitation; preprocessing.md 2).
  Same-millisecond values of two devices enter no feature, but the unshared
  rows of an undetected second device inside one input mix into every feature.
  The study workflow keeps files of unproven identity apart.
- **Carrying.** Features describe the phone's motion. Whether the phone is
  carried is not detected, so low or zero values while the phone is set down
  are indistinguishable from a still participant.
