# Accelerometer evidence

Only measurements of rules still in use are kept. Those of the retired 5 Hz grid, its anti-alias filter, HPFVM, SMA and gap filling are in this file at commit `555bce2` ([migration](migration.md)).

Synthetic experiments and source checks supporting the design decisions
([decisions.md](decisions.md)) and rules ([preprocessing.md](preprocessing.md),
[quality.md](quality.md), [features.md](features.md)). All measurements are
on synthetic signals; none is a validation against labelled data. The
feature literature is cited in [features.md](features.md).

## Units in the current apps (D7)

Checked in the current app source only. Historical app versions, the server
side and any conversion after upload were not checked:
[UNVERIFIED - NEEDS SOURCE CHECK].

- **iOS** records the raw Core Motion acceleration in g, gravity included,
  with no conversion; the app caps the rate at 5 Hz.
- **Android** records `TYPE_ACCELEROMETER` with no conversion, so values are
  in m/s², gravity included. No 5 Hz cap was found in the sensor code.
- Both apps stamp rows at delivery, not acquisition (D4).

So `PLATFORM_UNITS` may confirm a detected unit but never set one.

## Missing-sample rule under jitter (B6)

With uniform jitter of +-J, an interval with nothing lost is P +- 2J, so the
1.5 P rule labels none while J <= P/4 (tests
`test_jitter_up_to_a_quarter_period_is_never_missing`, 5-100 Hz). Above, a
share (2J - P/2)² / (8J²) of intervals exceeds 1.5 P: 12.5 % at J = P/2. On
synthetic 60 s streams with whole-ms jitter at J = P/2 (5 seeds): 50 Hz
+-10 ms labels 12-14 % of intervals and 100 Hz +-5 ms 12-13 %, at the true
period. A
sample more than 0.5 P late is labelled at every rate (2 % of samples late
gives about 2 % of intervals), and so is each stall followed by catch-up.
The sample shortfall at the true rate stays within 2 samples of the samples
lost (preprocessing.md 7).

Uniform jitter beyond about ±0.23 P makes a run irregular, so the stored
values use its measured rate (preprocessing.md 3 and 7). Near J = P/4 a few
intervals of about 1.5 P are then labelled with nothing lost. Over 60 s
with J = P/2 and no loss (100 seeds) the measured rate is off by up to
4.3 % at 50 Hz and 2.1 % at 100 Hz, and the stored shortfall by up to 128
and 125 samples. At J = P/4 the rate error is at most 0.26 % and the
shortfall error at most 5 samples.

## Rate of irregular runs (B17)

An irregular run carries no bin; its nominal rate is its centred-period
measured rate (preprocessing.md 3).

**Jittered irregular runs.** Synthetic 60 s streams with uniform timestamp
jitter and whole-ms stamps, 160 seeds; every run is irregular (or, at 5 Hz,
too_short) and none carries a bin. Median / mean error of the measured rate
(%), with the seeds that have a run more than 2 % off; the first column is
the centred period without loss:

| Rate | +-P/2, no loss | +-0.35 P, no loss | +-0.35 P, 30 % loss | +-P/2, 10 % loss | +-P/2, 30 % loss |
|---|---|---|---|---|---|
| 5 Hz | -0.4 / +0.7 (108) | -0.2 / -0.1 (23) | -0.4 / +1.0 (124) | -1.1 / -0.1 (124) | -1.4 / +2.7 (146) |
| 10 Hz | +0.1 / +0.4 (85) | +0.1 / +0.1 (10) | -1.6 / -1.5 (83) | -1.9 / -1.2 (113) | -5.3 / -5.1 (133) |
| 20 Hz | +0.1 / +0.4 (60) | +0.0 / +0.0 (1) | -1.1 / -1.0 (50) | -1.5 / -1.5 (84) | -6.0 / -5.6 (148) |
| 25 Hz | +0.1 / +0.3 (58) | -0.1 / -0.0 (0) | -1.3 / -1.3 (53) | -1.9 / -1.8 (83) | -5.9 / -6.0 (144) |
| 50 Hz | -0.0 / -0.1 (19) | +0.1 / +0.0 (0) | -1.3 / -1.2 (38) | -1.9 / -1.8 (79) | -6.1 / -6.2 (152) |
| 100 Hz | -0.1 / -0.1 (2) | +0.0 / +0.0 (0) | -1.4 / -1.3 (31) | -1.8 / -1.8 (72) | -6.3 / -6.2 (158) |

Single runs scatter: at +-P/2 without loss, 90 % of them lie within -3.0 to
+4.4 % at 20 Hz and -1.5 to +1.3 % at 100 Hz (-6.3 to +8.8 % at 5 Hz).

**Rate-unstable runs.** When jitter makes the majority moving label
irregular, the faster stretch pulls the measured rate up: 60 s at 5 Hz,
20 s at 10 Hz and 60 s at 5 Hz with uniform jitter up to +-0.3 P read
5.5-6.3 Hz, with no bin (100 seeds; up to +-0.15 P the run is binned at
5 Hz).

**Heavy loss.** On 120 s streams with 70 % loss (100 seeds, Gaussian jitter
SD 2 % and 5 % of P) the samples in binned runs are 4 % at 5 Hz (96 % are
too_short: the 1,000 ms rule cuts the record into short segments), 66 % at
10 Hz (16 % irregular), 98.9 % at 20 Hz, 99.8 % at 25 Hz and all from 50 Hz
up. The samples whose nominal rate is more than 2 % off are 0.6 %, 14.1 %,
0.5 % and 0.1 % from 5 to 25 Hz, and none from 50 Hz up. No run carries a
wrong bin.

**Aperiodic streams.** Intervals uniform in 100-400 ms (mean 4 Hz) read
3.5-6.2 Hz by draw, with no bin; 55 % of 200 draws fall in the 4.5-5.5 Hz
band, 30 % below it and 15 % above.

## Second devices

Synthetic sizes behind the known limits of the source checks
(preprocessing.md 2).

- **Offset near half a period.** On synthetic pairs (10 seeds) the band in
  which two devices of one rate read as one is +-0.05-0.075 P without
  jitter; with timestamp SD 5 % of P, +-0.075-0.1 P at 5 Hz, +-0.1-0.125 P
  at 25 Hz and +-0.15 P at 100 Hz, where whole-ms stamps add to the jitter
  (test `test_two_devices_near_half_a_period_band`). Under jitter the edge is
  probabilistic: two 25 Hz devices with timestamp SD 2 ms (5 % of P) 16 ms
  (0.40 P) apart read all valid in 2,433 of 2,500 draws (97 %) and in whole
  or part `multi_source` in the rest; 14 ms apart, all 2,500 were flagged.
- **Second-device edges.** In a sweep of 2,173 second-device joins, 40-89
  of each 536-case group left untested valid rows, and 121-127 had valid
  rows in the first 15 s of the second device. For 5 Hz plus a second clock
  (201 ms, timestamp SD 3 ms) for 300 s, 5 of 1,000 draws left such rows,
  and one later draw left 104; at SD 1 ms none did.
  `test_second_device_leftover_rows` pins one record (at most 40 valid rows
  inside the second device), not a bound. At 50 Hz the first ~0.3 s of a
  detected second device (28 rows in each of 30 draws of one record) stays
  valid in the first device's segment.
- **Jittered periodic loss.** A single device losing 2 of every 5 samples,
  not adjacent, with timestamp SD 5 % of P was flagged `multi_source` in 2
  of 300 draws at 5 Hz and 3 of 300 at 10 Hz in one sweep, 21 of 1,000 and
  3 of 1,000 in another, and in none from 25 Hz up. The test
  `test_single_device_periodic_loss_not_multi_source` asserts at least 15
  of 20 seeds unflagged at 5 and 10 Hz, and one seed per case elsewhere.

## Exact zeros: inclusion and exclusion (L24)

What including or excluding exact zeros (preprocessing.md 5) does to
features and denominators, on small synthetic signals at 5 and 50 Hz. Not
validity evidence, and silent on whether the apps write placeholder zeros
(unverified).

A 20 s record, the first 10 s as the epoch, zeros at 5 s; still is
(0, 0, 1) g, motion is 1 Hz on all axes with gravity on z. Feature values
come from independent NumPy arithmetic; "excl" drops the excluded samples.
The still cells of VM mean, MAD, ENMO and jerk pairs are reproduced by the
package at 5 Hz, except the jerk maximum (test `test_zero_inclusion_table`). Each
cell is included / excluded; the no-zero value is in brackets where it
differs from both.

| Feature | 5 Hz still, 1 zero | 5 Hz still, 1 s of zeros | 5 Hz motion, 1 zero | 50 Hz still, 1 zero | 50 Hz motion, 1 zero |
|---|---|---|---|---|---|
| VM mean (g) | 0.98 / 1 | 0.90 / 1 | 1.010 / 1.031 (1.033) | 0.998 / 1 | 1.031 / 1.033 |
| MAD (mg) | 39.2 / 0 | 180 / 0 | 203.3 / 183.1 (181.5) | 3.99 / 0 | 186.1 / 184.5 (184.4) |
| ENMO (mg) | 0 / 0 | 0 / 0 | 107.6 / 109.8 (110.8) | 0 / 0 | 109.0 / 109.2 (109.3) |
| Jerk max (g/s) | 5 / 0 | 5 / 0 | 6.64 / 2.36 | 50 / 0 | 59.65 / 2.61 |
| Jerk pairs | 49 / 47 | 49 / 43 | 49 / 47 | 499 / 497 | 499 / 497 |

Retained, a zero biases features in opposite directions: MAD and jerk read
movement in a still epoch, while VM and ENMO fall. Jerk's pair rule does
not stop it, because the intervals are normal: one zero is 1 g per
period. Excluded, the values match the no-zero signal to
within the lost samples.

Denominators per 10 s epoch, from the package with each setting
(`Vb`, `Eb` = valid and eligible rows in binned-run time, X = expected
samples; quality.md 4-5). Vb / X is 1.0 in every case, because a zero is a
delivered sample:

| Case | Eb / X incl / excl | Segments excl |
|---|---|---|
| 5 Hz, 1 zero | 1.0 / 0.98 | 1 |
| 5 Hz, 0.4 s of zeros | 1.0 / 0.96 | 1 |
| 5 Hz, 1 s of zeros | 1.0 / 0.90 | 2 (`gap_gt_max`) |
| 5 Hz, all zeros | 1.0 / 0 | none |
| 50 Hz, 1 zero | 1.0 / 0.998 | 1 |
| 50 Hz, 0.4 s of zeros | 1.0 / 0.96 | 1 |
| 50 Hz, 1 s of zeros | 1.0 / 0.90 | 2 (`gap_gt_max`) |
| 50 Hz, all zeros | 1.0 / 0 | none |

Occupancy counts eligible readings, so at 5 Hz it follows Eb / X when the
timestamps lie inside the bins. One second of excluded zeros is a gap longer
than `max_gap_ms`, so it splits the segment. MAD at 50 Hz is shown for the
equation only; the package refuses it.

## Calibration diagnostics: published method vs this package

The record-level gravity diagnostic (quality.md 7) borrows one published
criterion and adapts the rest. Sources: van Hees et al. 2014, J Appl
Physiol 117:738-744 (PMC4187052); GGIR 3.4-0 (`g.calibrate`, `load_params`,
`GGIR.Rd`, NEWS).

| Item | Published | This package | Class |
|---|---|---|---|
| Window | 10 s | 5 s blocks (`UNIT_BLOCK_MS`) | adapted |
| Still test | SD < 13 mg on each axis | SD of VM < `UNIT_STILL_REL_SD` x 1 g, and the block at least `UNIT_STILL_MIN_EXPECTED_FRAC` full | engineering choice |
| Mean range | none in the paper; GGIR code: \|axis mean\| < 2 g | none (range masked in preprocessing) | engineering choice |
| Sphere coverage | > 0.3 g and < -0.3 g on each axis | `CAL_SPHERE_AXIS_G = 0.3`, strict, per axis | published value, adapted use [PROVISIONAL - NEEDS VALIDATION] |
| Minimum still windows | none in the paper; GGIR code floor 10 (of 10 s) | `UNIT_MIN_STILL_BLOCKS = 10` (of 5 s) | engineering choice |
| Minimum duration | ≥ 24 h; first 72 h loaded; GGIR `minloadcrit` 168 h | none | engineering choice |
| Acceptance | error < 10 mg and falling (GGIR: < 0.01 g, falling) | none; reports median, IQR and RMS | engineering choice |
| Model | per-axis offset and gain (+ temperature), iterative weighted closest point, ≤ 1,000 iterations | one-step linear sphere, three offsets and one shared gain, unweighted | adapted |
| Temperature | used when available | none (phones) | adapted (forced) |
| Devices, placement | GENEActiv ADXL345 (±8 g [UNVERIFIED - NEEDS SOURCE CHECK]), non-dominant wrist, 50-100 Hz; caution for other locations | carried phones, unknown placement, often 5 Hz | not covered |
| Smartphones | not mentioned | used | [UNVERIFIED - NEEDS SOURCE CHECK] |
| Use | applied by default in GGIR | diagnostic only, never applied | engineering choice (L27) |

Still [UNVERIFIED]: print page numbers; GGIR line numbers and CRAN vs
GitHub versions; Axivity devices; the units of GGIR `rmc.noise`; phone
applicability; any effect on unit detection.

**Known bias: slow rotation.** A block that turns slowly passes the VM-SD
still test (the magnitude stays 1 g), but its mean vector is shorter than
1 g: about -5, -26 and -100 mg for 20, 45 and 90 degrees within a block.
On a perfect synthetic sensor at 5 Hz with 60 static blocks (six
orientations) and 30 such turning blocks, the RMS of `|m| - 1` reads 3, 16
and 62 mg, and the gain 1.002, 1.009 and 1.036, while the median stays
within 0.2 mg of 0 (test `test_calibration_slow_rotation_bias` pins the
45 degree case). The median is robust; RMS and gain are not. No constant
was changed for it (L27). On a synthetic record of six still orientations
(+20 mg x offset, scale 1/1.01, 1 mg noise) the fit recovers the offset
within 1 mg and the gain within 0.001 (test `test_calibration`). None of
this proves calibrated accuracy, wear or malfunction.

## Features

Rules and definitions: [features.md](features.md). The values were made by the
package at `555bce2` on synthetic signals; the native code is unchanged since,
and native values are bit-identical. The walking-like signal is
x = 0.3 sin(2π·1.93t), y = 0.1 + 0.05 cos(2π·0.71t),
z = 1 + 0.2 sin(2π·1.93t + 0.4) g, 60 s. Values are means of the 10 s epochs
from 20 to 50 s. They illustrate the rules and are not validity evidence.

**Rate and timestamp phase.**

| Rate | Stamps | ENMO (mg) | Weighted jerk (g/s) |
|---|---|---|---|
| 5 Hz | aligned | 75.99 | 2.22 |
| 10 Hz | aligned | 76.10 | 2.69 |
| 25 Hz | aligned | 76.00 | 2.83 |
| 50 Hz | aligned | 75.99 | 2.86 |
| 100 Hz | aligned | 75.98 | 2.86 |
| 5 Hz | +37 ms | 76.02 | 2.22 |
| 10 Hz | +37 ms | 75.98 | 2.69 |
| 25 Hz | +37 ms | 75.97 | 2.84 |
| 50 Hz | +37 ms | 75.98 | 2.86 |
| 100 Hz | +37 ms | 75.98 | 2.86 |
| 5 Hz | +100 ms | 76.21 | 2.22 |
| 10 Hz | +50 ms | 76.07 | 2.69 |
| 25 Hz | +20 ms | 75.97 | 2.83 |
| 50 Hz | +10 ms | 75.98 | 2.86 |
| 100 Hz | +5 ms | 75.98 | 2.86 |

Offset stamps cost the native features nothing. Jerk follows the sinc factor
of its 1.93 Hz content: 2.22 / 2.86 = 0.776 against H(1.93, 5) = 0.772
(features.md, Jerk).

**Noise floor.** A still device, white noise with a fixed per-sample SD of
0.01 g per axis, 90 s, mean of the epochs 20-70 s. At 5 Hz native MAD reads
7.58 mg (σ√(2/π) = 7.98 mg expected).

| Rate | ENMO (mg) | Weighted jerk (g/s) |
|---|---|---|
| 5 Hz | 4.27 | 0.11 |
| 10 Hz | 3.84 | 0.22 |
| 25 Hz | 4.15 | 0.57 |
| 50 Hz | 3.83 | 1.13 |
| 100 Hz | 4.09 | 2.25 |

With a fixed noise density instead (SD 0.01·√(fs/5) g):

| Rate | ENMO (mg) | Weighted jerk (g/s) |
|---|---|---|
| 5 Hz | 4.27 | 0.11 |
| 10 Hz | 5.46 | 0.31 |
| 25 Hz | 9.42 | 1.28 |
| 50 Hz | 12.44 | 3.56 |
| 100 Hz | 19.05 | 10.05 |

Which model a phone follows is unknown. The test `test_mad_noise_floor` pins the
5 Hz MAD floor.

## Cost

Synthetic records, measured outside the tests unless a test is named. The
test guards are the bounds that are asserted.

**Preprocessing (B13).**

- `preprocess` is O(n) in the in-window rows. On synthetic 5 and 50 Hz
  records (100,000 to 1,000,000 rows) its traced peak, besides the input
  frame, is about 104 B per row (about 112 B with a `sampling_hz` column).
  Below about 200,000 rows the bounded moving-window sort of the rate
  labels (about 17 MB, `timing.RATE_SORT_BLOCK`) can set the peak instead.
  For example, a 30-day 5 Hz record (about 13 M rows) needs about 1.35 GB plus the
  input frame. The test `test_memory_per_row` shrinks the sort block, fits
  the per-row cost from 100,000 and 300,000 rows and guards < 125 B per row
  and a fixed part < 16 MiB.
- The input digest (`tables.input_sha256`), at 300,000 and 3,000,000 rows:
  a traced peak of 5-44 MB with numeric, text or category columns and up to
  about 100 MB with a text axis column; about 15-35 ns per row, and about
  2.6 µs per row for a text axis (the same coercion `annotate` makes).

**Quality.** Synthetic jittered 5 Hz records with 10 s epochs (traced
peaks; pandas 2.2 and 3.1 agree within 5 %):

- *Inputs.* The projected native table takes 38 B per row in pandas. In file
  mode, with 900,000 rows in row groups of 131,072, Arrow's pool peaks at about
  51 B per native row (about 87 B per row when read whole).
- *Chunk transient.* About 165-180 B per chunk row on top of the inputs,
  whatever the record length: about 47 MB at the shipped `CHUNK_ROWS` =
  2^18, about 150 MB with one 900,000-row chunk. Runtimes were measured before the grid pass was removed
  and are not repeated here.
- *Epochs.* Memory is O(epochs) at about 480 B per epoch (at `555bce2`), with no guard: a 92-day window at E = 10 s (794,880
  epochs) takes about 0.38 GB; at E = 200 ms it is 50 times larger (about
  19 GB).
- The histograms are sparse: their memory does not depend on
  `max_gap_ms`.
- The test `test_quality_memory_per_row` (chunks of 2^14 rows, 100,000 and
  300,000 rows, a sparse 30-day record) guards < 8 B per native row, a
  fixed part < 160 MiB and < 640 B per epoch; it does not cover file mode
  or the shipped chunk size.

**Features.** The test `test_feature_memory` (chunks of 2^12 rows) guards the
traced peak inside `acc_intensity_features`: a part per native row, a fixed part
and a part per epoch besides the output table. At the default 2^18 rows the
chunk temporaries add a part that does not grow with the record.

## Cross-frequency review

Small synthetic signals (60-120 s) through the package at `555bce2`, native
measures only; true values computed at 2 kHz. They
back features.md, "Rate, sampling and comparability". Ratios are to the
true epoch value, as mean [min, max] over sampling phases.

**Sampling phase, gait-like signal** (40 ms step impacts of 0.8 g plus a
0.15 g sway, 8 sampling phases, 10 s epochs):

| Step rate | 5 Hz native MAD | 5 Hz native ENMO |
|---|---|---|
| 1.667 Hz | 0.97 [0.52, 2.36] | 1.00 [0.14, 3.45] |
| 1.8 Hz | 1.00 [0.99, 1.01] | 1.00 [0.99, 1.01] |
| 1.93 Hz | 1.00 [0.95, 1.06] | 1.00 [0.90, 1.11] |
| 2.0 Hz | 1.02 [0.59, 1.60] | 1.01 [0.27, 1.96] |
| 2.2 Hz | 1.00 | 1.00 |
| 2.4 Hz | 1.00 | 1.00 |
| 2.5 Hz | 1.01 [0.52, 2.30] | 1.01 [0.06, 3.98] |
| 2.8 Hz | 1.00 | 1.00 |

- Step-time variability narrows the spread but does not remove it: native
  5 Hz MAD at 1.667 Hz steps spans 0.53-2.35, 0.59-2.15 and 0.60-1.72 for
  step-interval CVs of 0, 2 and 4 %; native ENMO at 2.5 Hz 0.06-3.98 and
  0.16-3.17 (CV 0 and 4 %).
- Near 2.5 Hz at 5 Hz, a 2.48 Hz tone reads native MAD 0.48-1.47 per 10 s
  epoch (2.3-2.45 Hz: 1.00).

**Folding near the sampling rate** (native 5 Hz, mean [min, max]):

| Tone, epoch | Native MAD | Native ENMO |
|---|---|---|
| 4.95 Hz, 10 s | 0.73 [0.42, 1.00] | 1.01 [0.00, 2.02] |
| 4.95 Hz, 5 s | 0.39 [0.12, 0.58] | 1.01 [0.00, 2.88] |
| 4.8 Hz, 10 s | 1.00 | 1.00 |

At 100 Hz every native value read 1.00.

**Row weighting.** An epoch half still at 50 Hz and half moving at 5 Hz reads
native ENMO 8.2 mg against 44.9 mg time-weighted (test
`test_enmo_weighs_readings_not_time`); the reverse arrangement reads 80.1 mg
against 44.1 mg. Native MAD, 18.3 against 98.3 mg by the equation, is refused
for such an epoch. Within 5 Hz, states of 1.0 and 1.2 g with 25 / 25, 35 / 15
and 30 / 20 readings read MAD 100, 84 and 96 mg. MAD of broadband signals reads
about √((N − 1)/N) of its long-run value: −2.0 % at 25 rows and −1.0 % at 50.
