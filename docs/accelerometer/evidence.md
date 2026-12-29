# Accelerometer evidence

The saved experiments use the original `feature_tables` labels. See the [current feature names](intensity.md).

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

## Native 5 Hz: no filter, nearest slot (A2)

- Aliasing happens inside the phone. A filter applied afterwards cannot undo
  it; at 5 Hz a 2.0 Hz low-pass would only delete real 2.0-2.5 Hz content.
- Linear interpolation at an arbitrary phase against the UTC grid acts as a
  low-pass filter: averaged over phase it keeps 0.61-0.63 of a 2 Hz
  component's SD (0.31 at the worst phase), and 0.73-0.77 at 1.5 Hz.
- Nearest-slot assignment keeps the SD of a 2 Hz component at 0.95-1.00 of
  its true value for synthetic sources at 4.95, 5.00 and 5.05 Hz with
  +-10-30 ms jitter (60 s, 5 seeds). It moves each sample's time by up to
  +-100 ms, so the SD is kept but phase-locked amplitude is not at
  off-nominal rates (0.72-0.77 of a 2 Hz component at 4.95-5.05 Hz).

## Anti-alias filter above 5 Hz (A1)

Kaiser-window FIR, pass 2.0 Hz, stop 2.5 Hz, 60 dB target, against the
alternative considered, a Chebyshev I (order 8, 0.05 dB ripple, 2.0 Hz,
forward-backward). Ideal responses on uniform samples, stop band 2.5 Hz to fs / 2, for
q = 2 .. 20 (10-100 Hz sources):

| | Kaiser FIR | Chebyshev I |
|---|---|---|
| Stop band (>= 2.5 Hz) | 59.3 dB at q = 2, >= 60.1 dB for q >= 3 | 66 dB at 10 Hz, 45.8-50.1 dB at 20-100 Hz |
| Pass band (<= 2.0 Hz) | +-0.12 % | down to -1.1 % (-0.1 dB) |
| Edge zone | exactly 3.6-3.7 s at every rate | tail bound 6.7-9.3 s (10 s used) |
| Chunked processing | exact with a finite overlap | needs state |

Measured response of the taps per q, on uniform samples, with the gain at
exactly 2.25 Hz (test `test_fir_taps_stop_band_per_q`):

| q (source) | Taps | `edge_ms` | DC gain - 1 | Pass band (<= 2.0 Hz) | Gain at 2.25 Hz | Stop band (2.5 Hz .. fs / 2) |
|---|---|---|---|---|---|---|
| 2 (10 Hz) | 75 | 3,700 | < 1e-15 | +-0.084 % | 0.500 | 59.3 dB |
| 3 (11-15 Hz) | 111 | 3,667 | < 1e-15 | +-0.104 % | 0.500 | 60.1 dB |
| 4 (16-20 Hz) | 147 | 3,650 | < 1e-15 | +-0.113 % | 0.500 | 60.4 dB |
| 5 (21-25 Hz) | 183 | 3,640 | < 1e-15 | +-0.116 % | 0.500 | 60.4 dB |
| 10 (50 Hz) | 365 | 3,640 | < 1e-15 | +-0.118 % | 0.500 | 60.4 dB |
| 20 (100 Hz) | 727 | 3,630 | < 1e-15 | +-0.120 % | 0.500 | 60.3 dB |

Through the whole pipeline with samples on the working grid (60 s tones,
10-100 Hz; test `test_anti_alias_filter_response`): a constant passes
unchanged (error < 2e-15 g), 1.0 and 2.0 Hz keep 0.999-1.000 of their
amplitude, 2.25 Hz keeps 0.500, and 2.6-4.9 Hz leave less than -55 dB
(3.0 Hz: < 4e-4).

Butterworth orders 4 and 6 at 2.0 Hz were rejected (gain 0.50 at 2.0 Hz).
Edge zones cost 12 % of a 60 s segment and 2.4 % of a 5 min segment. Kaiser's
length formula under-delivers at q = 2, so the 60 dB target holds from q = 3
(test `test_fir_taps_stop_band_per_q`).

Whole pipeline (linear working grid, then the FIR), jittered input:

| Source rate | 2 Hz kept | Stop band, jitter-limited |
|---|---|---|
| 10 Hz | 0.877 | about -20 dB |
| 25 Hz | >= 0.979 | about -40 dB |
| 50 Hz | >= 0.979 | about -52 dB |
| 100 Hz | >= 0.979 | about -67 dB |

Whole pipeline on clean (unjittered) whole-ms stamps whose rate is not
the working rate: 60 s pure tones, worst residual over 2.6 Hz to the native
Nyquist rate, relative to the tone amplitude. The images of the linear
interpolant fold into the pass band; the FIR cannot remove them.

| Native rate (q) | Worst residual |
|---|---|
| 6.25 Hz (2) | -22.0 dB at 3.1 Hz |
| 10.87 Hz, binned to 10 Hz (2) | -19.5 dB at 2.9 Hz |
| 12.5 Hz (3) | -24.6 dB at 4.5 Hz |
| 16.13 Hz (4) | -25.6 dB at 5.8 Hz |
| 26.32 Hz, binned to 25 Hz (5) | -33.7 dB at 3.4 Hz |
| 10, 25 and 50 Hz, on the working grid | about -64 dB |

In a prototype, a working grid of at least four times the true rate lowered
the worst residual to about -48 to -70 dB (q of 5 to 22, 2.5-4.5 times the
filter cost per slot). It does not improve the stop band under timestamp
jitter and is not applied in this release (future work).

With +-P/4 jitter, 2.0 Hz keeps 0.82 at 10 Hz, 0.98 at 25 Hz and >= 0.99
from 50 Hz, and 2.25 Hz keeps 0.39, 0.49 and 0.50 (test
`test_anti_alias_end_to_end`). Cubic
working interpolation would fix the 10 Hz loss on clean timestamps but
overshoots to tens of g on batch-stamped ones, so linear is used.

## Missing data on the anti-alias path (A6)

Synthetic 30 s segments (0.3 g at 1 Hz plus 0.15 g at 2 Hz) with one hole,
against the same segment without it. Slots counted are valid and not
gap-filled; every one that changed has `filter_gap_weight` > 0 (37-38 slots,
+-`edge_ms` around the hole), and every slot with weight 0 is unchanged
(test `test_anti_alias_missing_data`).

| Source rate | Hole | Largest change | Largest `filter_gap_weight` |
|---|---|---|---|
| 25 Hz | 120 ms | 26 mg | 0.21 |
| 50 Hz | 100 ms | 11 mg | 0.20 |
| 100 Hz | 50 ms | 0.8 mg | 0.11 |
| 100 Hz | 10 ms (one sample) | 0.008 mg | 0.02 |
| 100 Hz | 990 ms | 126 mg | 0.43 |

Bracket-only support is harmless for single lost samples but not for holes
near `max_gap_ms`; the weight shows which slots are exposed.

## Missing-sample rule under jitter (B6)

With uniform jitter of +-J, an interval with nothing lost is P +- 2J, so the
1.5 P rule labels none while J <= P/4 (tests
`test_jitter_up_to_a_quarter_period_is_never_missing`, 5-100 Hz). Above, a
share (2J - P/2)² / (8J²) of intervals exceeds 1.5 P: 12.5 % at J = P/2, and
more of the slots, because a long interval is more likely to hold one. On
synthetic 60 s streams with whole-ms jitter at J = P/2 (5 seeds): 50 Hz
+-10 ms labels 12-14 % of intervals and 22-29 % of slots; 100 Hz +-5 ms
labels 12-13 % of intervals and 25-27 % of slots, at the true period. A
sample more than 0.5 P late is labelled at every rate (2 % of samples late
gives about 2 % of intervals), and so is each stall followed by catch-up.
The sample shortfall at the true rate stays within 2 samples of the samples
lost (preprocessing.md 7).

Uniform jitter beyond about ±0.23 P makes a run irregular, so the stored
values use its measured rate (preprocessing.md 3 and 7). Near J = P/4 a few
intervals of about 1.5 P then bridge with nothing lost: up to 11 of 300
slots gap-filled over 60 s at 50 Hz with J = P/4 (100 seeds). Over 60 s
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
slot band, 30 % below it and 15 % above.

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
package's `vm_mean_g`, `mad_native_mg` (and `mad_mg` at 5 Hz),
`enmo_native_mg` and `jerk_g_s` (test `test_zero_inclusion_table`). Each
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

| Case | Eb / X incl / excl | Canonical coverage incl / excl | Segments excl |
|---|---|---|---|
| 5 Hz, 1 zero | 1.0 / 0.98 | 1.0 / 0.98 (1 slot gap-filled) | 1 |
| 5 Hz, 0.4 s of zeros | 1.0 / 0.96 | 1.0 / 0.96 (2 gap-filled) | 1 |
| 5 Hz, 1 s of zeros | 1.0 / 0.90 | 1.0 / 0.90 | 2 (`gap_gt_max`) |
| 5 Hz, all zeros | 1.0 / 0 | 1.0 / 0 | none |
| 50 Hz, 1 zero | 1.0 / 0.998 | 0.62 / 0.60 | 1 |
| 50 Hz, 0.4 s of zeros | 1.0 / 0.96 | 0.62 / 0.58 | 1 |
| 50 Hz, 1 s of zeros | 1.0 / 0.90 | 0.62 / 0.02 | 2 (`gap_gt_max`) |
| 50 Hz, all zeros | 1.0 / 0 | 0.62 / 0 | none |

At 50 Hz the 20 s record's own filter edges hold coverage at 0.62. One
second of excluded zeros is a gap longer than `max_gap_ms`, so it splits the
segment, and the two new ±3.6 s filter edges cut the epoch's coverage from
0.62 to 0.02. Included, a zero on the anti-alias path changes only slots
within `edge_ms` of it.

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

Rules and definitions: [features.md](features.md). Every value below was
made by the package itself (`preprocess`, `grid_5hz`, `quality_tables`,
`feature_tables`) on synthetic signals, except where a closed form is
named. The walking-like signal is the tests' `walk`: x = 0.3 sin(2π·1.93t),
y = 0.1 + 0.05 cos(2π·0.71t), z = 1 + 0.2 sin(2π·1.93t + 0.4) g, 60 s; its
frequencies are not locked to any sampling clock. Values are means of the
10 s epochs from 20 to 50 s (past settling and filter edges). They
illustrate the rules; they are not constants and not validity evidence.

**Rate, aligned and offset timestamps.** Stamps on the 200 ms grid,
37 ms off it, and half a working period off it (the worst case of linear
interpolation); mg, jerk g/s.

| Rate | Stamps | `mad_mg` | `enmo_mg` | `hpfvm_mg` | `sma_dynamic_mg` | `sma_demeaned_mg` | `mad_native_mg` | `enmo_native_mg` | `jerk_g_s` |
|---|---|---|---|---|---|---|---|---|---|
| 5 Hz | aligned | 123.49 | 75.99 | 123.39 | 356.38 | 350.36 | 123.49 | 75.99 | 2.22 |
| 10 Hz | aligned | 123.48 | 75.98 | 123.38 | 356.35 | 350.33 | 123.57 | 76.10 | 2.69 |
| 25 Hz | aligned | 123.52 | 76.01 | 123.42 | 356.47 | 350.45 | 123.68 | 76.00 | 2.83 |
| 50 Hz | aligned | 123.53 | 76.01 | 123.42 | 356.48 | 350.46 | 123.60 | 75.99 | 2.86 |
| 100 Hz | aligned | 123.53 | 76.01 | 123.42 | 356.49 | 350.47 | 123.60 | 75.98 | 2.86 |
| 5 Hz | +37 ms | 123.96 | 76.02 | 123.50 | 356.90 | 350.78 | 123.96 | 76.02 | 2.22 |
| 10 Hz | +37 ms | 103.85 | 62.73 | 103.87 | 302.91 | 297.03 | 123.53 | 75.98 | 2.69 |
| 25 Hz | +37 ms | 122.59 | 75.36 | 122.48 | 353.87 | 347.86 | 123.65 | 75.97 | 2.84 |
| 50 Hz | +37 ms | 123.09 | 75.71 | 122.98 | 355.27 | 349.25 | 123.57 | 75.98 | 2.86 |
| 100 Hz | +37 ms | 123.35 | 75.89 | 123.24 | 355.99 | 349.97 | 123.58 | 75.98 | 2.86 |
| 5 Hz | +100 ms | 122.81 | 75.39 | 122.63 | 355.21 | 349.10 | 123.61 | 76.21 | 2.22 |
| 10 Hz | +50 ms | 102.32 | 61.71 | 102.27 | 298.60 | 292.74 | 123.34 | 76.07 | 2.69 |
| 25 Hz | +20 ms | 120.09 | 73.63 | 119.99 | 346.99 | 341.00 | 123.53 | 75.97 | 2.83 |
| 50 Hz | +10 ms | 122.66 | 75.41 | 122.56 | 354.10 | 348.08 | 123.59 | 75.98 | 2.86 |
| 100 Hz | +5 ms | 123.31 | 75.86 | 123.21 | 355.90 | 349.88 | 123.59 | 75.98 | 2.86 |

- Aligned, the grid features agree across 5-100 Hz within 0.04 % here, and
  so do native MAD and ENMO (within 0.2 %). Native values are per-sample
  means; on this signal, whose frequencies are away from simple fractions
  of every test rate, they agree within 0.2 %. That is not rate invariance
  in general (section "Cross-frequency review"): an exact 2 Hz component,
  which every test rate sees at a few fixed phases, moves native MAD by
  about 3 % between 10 and 25 Hz.
- Offset stamps cost the grid features pass-band amplitude through linear
  working interpolation, and native features nothing. The loss depends on
  the offset's share α of the working period: worst at α = 1/2 (gain
  cos(πf/f_w), the 1.93 Hz component keeping 0.82 at 10 Hz and 0.97 at
  25 Hz), so grid MAD is −17 % at 10 Hz and −2.8 % at 25 Hz in the
  half-period rows, −16 % and −0.8 % with 37 ms. ENMO, HPFVM and both SMAs
  lose alike. The pinned single-tone version, over offsets including half
  the period, is test `test_offset_stamps_lose_amplitude_by_interpolation`.
- At 5 Hz, offset stamps snap to the nearest slot, so grid and native
  values stay equal; they change slightly because other phases are sampled.
- Jerk follows the sinc factor of its 1.93 Hz content: 2.22 / 2.86 = 0.776
  against H(1.93, 5) = 0.772 (features.md, Jerk).

**Band edge (aligned stamps).** z = 1 + 0.3 sin(2πft), grid MAD of the
epoch 30-40 s, mg; native MAD reads 190.7-191.0 mg at every rate:

| f (Hz) | 5 Hz | 10 Hz | 25 Hz | 100 Hz |
|---|---|---|---|---|
| 2.0 | 184.7 | 184.6 | 184.5 | 184.5 |
| 2.1 | 190.7 | 178.2 | 177.6 | 177.5 |
| 2.2 | 190.7 | 130.5 | 130.0 | 129.9 |
| 2.3 | 190.7 | 60.2 | 60.8 | 60.9 |
| 2.4 | 190.7 | 12.5 | 13.1 | 13.3 |
| 2.6 | 190.7 | 0.1 | 0.1 | 0.1 |
| 2.8 | 190.7 | 0.0 | 0.0 | 0.0 |
| 3.0 | 184.7 | 0.0 | 0.1 | 0.1 |

The 5 Hz slot path keeps the full amplitude and folds content above
2.5 Hz (2.0 and 3.0 Hz are locked to the 5 Hz slot clock, so the slots
see five fixed phases, hence 184.7); the
anti-alias path (pass 2.0 Hz, stop 2.5 Hz) attenuates 2.0-2.5 Hz and
removes content above it. A synthetic gait-like pulse train at a 2.8 Hz
step rate (mean of three sampling phases) reads grid MAD 242, 86 and
3.6-7.8 mg and grid ENMO 124, 45 and 5.6-7.0 mg at 5, 10 and 25-100 Hz,
`available` throughout, while native MAD reads 242 mg and native ENMO
124 mg at every rate; at 10 Hz its third harmonic aliases to 1.6 Hz. At a
1.8 Hz step rate grid MAD reads 241, 212 and 226-229 mg.

**Noise floor.** A still device, gravity on z, white noise with a fixed
per-sample SD of 0.01 g per axis, 90 s, mean of the epochs 20-70 s, mg
(jerk g/s; the seeds of test `test_noise_floor_depends_on_the_noise_model`):

| Rate | `mad_mg` | `enmo_mg` | `hpfvm_mg` | `sma_dynamic_mg` | `mad_native_mg` | `enmo_native_mg` | `jerk_g_s` |
|---|---|---|---|---|---|---|---|
| 5 Hz | 7.58 | 4.27 | 7.25 | 24.81 | 7.58 | 4.27 | 0.11 |
| 10 Hz | 5.33 | 2.52 | 5.12 | 17.71 | 7.89 | 3.84 | 0.22 |
| 25 Hz | 3.63 | 1.82 | 3.42 | 11.07 | 8.19 | 4.15 | 0.57 |
| 50 Hz | 2.24 | 0.99 | 2.22 | 7.77 | 7.82 | 3.83 | 1.13 |
| 100 Hz | 1.64 | 0.88 | 1.59 | 5.69 | 7.99 | 4.09 | 2.25 |

Native MAD stays at σ√(2/π) = 7.98 mg; the grid keeps the 0-2.25 Hz share
of the noise band, about √(4.5/fs) of the floor on the anti-alias path
above 5.5 Hz (5.35, 3.39, 2.39 and 1.69 mg predicted; the 5 Hz slot path is
unfiltered and equals native); jerk grows as 2.257·σ·fs.

With a fixed noise density instead (SD 0.01·√(fs/5) g), the same record
reads the reverse: the grid floor stays and the native floor grows as
√(fs/5). Which model a phone follows is unknown (test
`test_noise_floor_depends_on_the_noise_model` pins both):

| Rate | `mad_mg` | `enmo_mg` | `hpfvm_mg` | `sma_dynamic_mg` | `mad_native_mg` | `enmo_native_mg` | `jerk_g_s` |
|---|---|---|---|---|---|---|---|
| 5 Hz | 7.58 | 4.27 | 7.25 | 24.81 | 7.58 | 4.27 | 0.11 |
| 10 Hz | 7.54 | 3.58 | 7.24 | 25.05 | 11.16 | 5.46 | 0.31 |
| 25 Hz | 8.12 | 4.09 | 7.65 | 24.76 | 18.31 | 9.42 | 1.28 |
| 50 Hz | 7.06 | 3.17 | 7.02 | 24.56 | 24.71 | 12.44 | 3.56 |
| 100 Hz | 7.34 | 3.98 | 7.11 | 25.43 | 35.69 | 19.05 | 10.05 |

**Timing jitter.** Stamps with uniform jitter of ±0.3 P around a true 10,
25 or 100 Hz clock, nothing lost, against the same samples on aligned
stamps, 60 s: 4-10 grid slots were gap-filled over 60 s at 10 and 25 Hz
(beyond the P/4 bound of preprocessing.md 7, the rule labels timing).
Supported-only grid values moved by −3.2 to +2.2 % for a 1 Hz tone and by
−7 to −12 % (10 Hz) and −1 to −3 % (25 Hz) for a 1.8 Hz tone, mostly
through interpolation loss; native MAD and ENMO did not move.

**Gap-filled slots (F3).** The same signal at 5 Hz over 120 s, with
isolated samples lost at random (never two in a row, so every hole is
gap-filled), against the same signal without loss; mean relative change
over epochs 30-120 s:

| Gap-filled share | Mode | `mad_mg` | `enmo_mg` | `hpfvm_mg` | `sma_dynamic_mg` | `sma_demeaned_mg` |
|---|---|---|---|---|---|---|
| 8 % | supported only (default) | +0.7 % | +1.1 % | −0.2 % | +1.0 % | +0.4 % |
| 8 % | `include_gap_filled` | −2.4 % | −1.4 % | −5.4 % | −1.7 % | −2.6 % |
| 22 % | supported only (default) | −0.8 % | +1.4 % | −3.3 % | +2.6 % | −0.2 % |
| 22 % | `include_gap_filled` | −6.2 % | −4.1 % | −15.1 % | −3.2 % | −6.8 % |

Supported-only values change because fewer samples, at other phases of the
1.93 Hz component, enter each epoch; averaging the interpolated slots adds a
bias that grows with their share (a midpoint keeps only cos(π·1.93/5) =
0.35 of a 1.93 Hz component's amplitude at 5 Hz). The size depends on the
signal's content near 2 Hz, so these values are not constants.

**Gap-filled slots: indirect influence.** What exclusion does not prevent
(features.md, Input representations). Walking-like (1.93 and 0.71 Hz),
vertical bounce (1.3 Hz, 0.3 g) and slow sway (0.5 Hz) signals, 120 s,
through the whole pipeline, against the same signal without loss; worst
case over 15 hole positions in one epoch, holes ending at the epoch edge
included; mg (share of the value):

| | Walking | Bounce | Sway |
|---|---|---|---|
| **5 Hz, stamps on the slots, holes of 1 / 4 lost samples** | | | |
| High-pass error at the first supported slots after the hole | 167 / 264 | 150 / 223 | 10 / 130 |
| All later supported slots below 1 mg after, high-pass | 39-51 slots | 39-50 | 12-48 |
| Following epochs (`available`, `n_gap_filled = 0`): MAD, ENMO, demeaned SMA | identical | identical | identical |
| The same epochs: HPFVM | ≤ 0.73 / 4.12 (0.6 / 3.3 %) | ≤ 1.30 / 3.35 (0.7 / 1.8 %) | ≤ 0.19 / 3.82 (0.2 / 4.1 %) |
| **25 and 50 Hz, holes of 0.12-0.96 s** | | | |
| Axis error at supported slots 1-5 before / after the hole | 33-114 / 44-137 | 13-64 / 17-81 | 1.4-13 / 2.2-16 |
| Epochs with `n_gap_filled = 0`: MAD / ENMO / demeaned SMA | ≤ 1.55 / 1.32 / 2.30 (≤ 1.7 %) | ≤ 1.06 / 1.16 / 1.06 (≤ 1.2 %) | ≤ 0.14 / 0.14 / 0.43 (≤ 0.25 %) |
| The same epochs: HPFVM | ≤ 3.4 | ≤ 4.6 | ≤ 3.8 |

- On the slot path supported slots before a hole are unchanged (the
  filters are causal); on the anti-alias path the FIR is two-sided, and 5-14
  supported slots on each side moved by 1 mg or more. `filter_gap_weight`
  on supported slots reached 0.21-0.39. A 0.12 s hole at 25 Hz left no
  gap-filled slot at 5 of 15 positions.
- Filter memory per error e in one input slot: the high-pass output moves
  by up to 0.47e at the next slot, 0.016e at 25 slots and 0.002e at 50; the
  dynamic SMA complement (elliptic, from the stored sections) by 0.06e at
  the next slot, up to 0.23e at slot 4, 0.001e at 25 slots and below
  1e-5e at 50.
- A restart after every gap-filled run would remove the filter-memory part
  only, at 14.6 s of HPFVM and 6.0 s of dynamic SMA per hole; it is not
  applied (F3).
- The table has no dynamic SMA values: they were not measured for the
  shipped gravity filter (F16). Its filter memory above (0.06e at the next
  slot, up to 0.23e at slot 4, 0.001e at 25 slots) bounds the mechanism.

**SMA candidates (F16).** 5 Hz, epoch 20-30 s of a 40 s record, mg:

| Case | Raw | `sma_demeaned_mg` | `sma_dynamic_mg` | `mad_mg` | `hpfvm_mg` |
|---|---|---|---|---|---|
| Still, gravity on z | 1000.0 | 0 | 0 | 0 | 0 |
| Still, gravity on the diagonal | 1732.1 | 0 | 0 | 0 | 0 |
| 90° tilt at 25 s | 1000.0 | 1000.0 | 170.9 | 0 | 0 |
| z = 1 + 0.3 sin(2π·2t) | 1000.0 | 184.7 | 184.7 | 184.7 | 190.0 |
| The same, turned 45° | 1414.2 | 261.2 | 261.2 | 184.7 | 190.0 |
| The same, + 0.05 g on each axis | 1150.0 | 184.7 | 184.7 | 184.2 | 189.6 |
| x = 0.3 sin(2π·2t), gravity on z | 1184.7 | 184.7 | 184.7 | 14.2 | 14.0 |

Raw SMA (gravity included, not shipped) is set by orientation at rest.

**SMA gravity filter: candidates compared (F16).** B ships; A, the −3 dB
reading and C are not shipped (decisions.md, F16). Computed outside the
package from SciPy 1.17.1 designs at
fs = 5 Hz, steady start; the shipped coefficients equal B,
`ellip(3, 0.01, 100, 0.25, fs=5)`, to 1e-12. Gains are of the dynamic
path a → a − ĝ; settling is the pole rule / the zero-state step
criterion:

| Candidate | Gravity-path −3 dB | Dynamic-path gain at 0.1 / 0.25 / 0.32 / 0.5 / 1 Hz | Step overshoot of ĝ | Settling, slots |
|---|---|---|---|---|
| A. Butterworth, order 2, 0.25 Hz (not shipped) | 0.250 Hz | 0.58 / 1.23 / 1.27 / 1.18 / 1.05 | 4.4 % | 32 / 33 |
| B. Elliptic 3, 0.01 dB, −100 dB, passband edge 0.25 Hz (Karantonis; shipped) | 0.460 Hz | 0.44 / 1.10 / 1.40 / 1.56 / 1.04 | 10.4 % | 30 / 29 |
| Elliptic 3 with −3 dB at 0.25 Hz (rejected) | 0.250 Hz | 0.82 / 1.63 / 1.39 / 1.08 / 1.00 | | 53 / 52 |
| C. First-order high-pass, 0.11 Hz (Bouten-like; not shipped) | 0.110 Hz | 0.67 / 0.92 / 0.95 / 0.98 / 1.00 | 0 | 50 / 50 |

Deterministic signals, mean over slots after 40 s, mg (true value: the
sampled mean of \|0.3 sin\|, 190.7 mg at 0.3 Hz and 184.7 mg at 1-2 Hz):

| Signal | A | B | Elliptic, −3 dB reading | C |
|---|---|---|---|---|
| 0.3 g sine on x, gravity on z, 0.3 Hz (sway) | 242.7 | 252.8 | 279.7 | 179.5 |
| the same at 1.0 / 1.5 / 2.0 Hz | 193.9 / 187.2 / 185.2 | 193.9 / 185.6 / 184.7 | 185.7 / 184.8 / 184.7 | 188.7 / 187.2 / 185.9 |
| 90° tilt: total leak | 2.04 g·s | 1.71 g·s | 3.17 g·s | 2.89 g·s |
| 90° tilt: the 10 s epoch after it | 204.4 | 171.1 | 317.1 | 288.6 |
| 90° tilt: time at or above 1 mg after it | 6.8 s | 5.8 s | 10.8 s | 10.8 s |

The elliptic designed at 5 Hz and at 45 Hz differ mainly in the stop band
(−25 vs −21.5 dB at 1 Hz; −3 dB at 0.460 vs 0.469 Hz). Their dynamic
paths agree within 1.4 % below 0.5 Hz; the 5 Hz design's reads up to
3.6 % lower between 0.5 and 1 Hz (largest near 0.7 Hz; 2.5 % at 1 Hz,
1.4 % at 1.3 Hz) and under 1 % from about 1.5 Hz. Neither is "the 45 Hz
filter at 5 Hz". A median of 3 samples at 5 Hz keeps 94-100, 76-79, 38-48
and 38-63 % of the mean \|x\| of a sine at 0.5, 1.0, 1.5 and 2.0 Hz,
depending on the sampling phase (64 phases; at 45 Hz, 99.7 % or more).
On the synthetic walking-like records of "Cost" below, B over A per epoch
had a median of 1.005-1.009 (5-95 %: 1.002-1.020).

**Filters (F5, F16, F17).** From the stored coefficients at fs = 5 Hz (closed
form and a direct-form-I loop; tests `test_filter_constants`,
`test_zero_state_start_transient`):

| Quantity | Value |
|---|---|
| HPFVM gain at 0.05 / 0.1 / 0.2 / 0.25 / 0.5 Hz | −48.3 / −24.24 / −3.0103 / −0.66 / −0.002 dB |
| Gravity low-pass and dynamic SMA path, settling cross-checks | features.md, SMA and Filters |
| Slowest pole radius; settling to 1e-3 | HPFVM 0.90896, 72.4 → 73 slots; low-pass 0.78915, 29.2 → 30 slots |
| Zero-state high-pass, still 1 g | 167.6 mg over the first 5 s; last slot at or above 1 mg: 71 (14.2 s) |
| Steady start against a filter with a long history, 0.3 g tones at 0.3-2 Hz, worst of 16 start phases | error below 1 mg from slot 59-61 (high-pass), 24 at the latest per low-pass axis and 28 for the summed dynamic SMA term with 0.3 g on two axes; at most 0.34 mg past 73 slots (high-pass) and 0.42 mg past 30 (dynamic SMA term) |
| A 0.05 g VM step filtered across a gap (no restart) | 4.82 mg over the next 10 s, 0.05 mg over the 10 s after; restarted: 0 |

**Settling threshold (`SETTLING_EPS`).** The pole rule gives 49, 61, 73
and 97 slots (high-pass) and 20, 25, 30 and 39 (low-pass) for ε = 1e-2,
3e-3, 1e-3 and 1e-4. Worst error of a 10 s epoch mean that starts S slots
into a segment, and the mean epochs lost per isolated segment longer than
its settling zone (`filter_settling`), synthetic:

| ε | Slots, high-pass / low-pass | HPFVM epoch error, 0.3 g tones / 1 g start mismatch | Dynamic SMA epoch error, tones | Epochs lost per segment, 10 s epochs | 5 s epochs |
|---|---|---|---|---|---|
| none | 0 / 0 | 3.3-25 / 43 mg | 8.2-47 mg | 0 | 0 |
| 1e-2 | 49 / 20 | ≤ 0.19 / 0.82 mg | ≤ 0.45 mg | 0.98 / 0.40 | 1.96 / 0.80 |
| 1e-3 (shipped) | 73 / 30 | ≤ 0.02 / 0.09 mg | ≤ 0.02 mg | 1.46 / 0.60 | 2.92 / 1.20 |

At ε = 1e-2 every error is below the 5 Hz grid noise floor (about 8 mg at
0.01 g per axis). 1e-3 is kept: it protects at a small cost, about half an epoch per segment
at 10 s. A segment of S slots or fewer loses all its epochs either way. 73
and 30 are an engineering choice, not published minimums. Dynamic SMA
errors: 0.3 g tones at 0.3, 0.5, 1, 1.5 and 2 Hz on x and z, worst of 16
start phases.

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

- *Inputs.* The projected native table takes 38 B per row in pandas. In
  file mode, with 900,000 rows written in row groups of 131,072, Arrow's
  pool peaks at about 51 B per native row while the native file is read
  one row group at a time (about 87 B per row when read whole), and at
  about 60 B per native row once the 5 Hz grid (one row per native row)
  is read too. A file of one row group (up to `WRITE_ROWS` rows) gains
  nothing.
- *Chunk transient.* About 165-180 B per chunk row on top of the inputs,
  whatever the record length: about 47 MB at the shipped `CHUNK_ROWS` =
  2^18, about 150 MB with one 900,000-row chunk. Runtime is 0.05-0.08 s
  per 900,000 rows at any of these chunk sizes.
- *Epochs.* Memory is O(epochs) at about 480 B per epoch (the epoch table
  itself is 212 B), with no guard: a 92-day window at E = 10 s (794,880
  epochs) takes about 0.38 GB; at E = 200 ms it is 50 times larger (about
  19 GB).
- The histograms are sparse: their memory does not depend on
  `max_gap_ms`.
- The test `test_quality_memory_per_row` (chunks of 2^14 rows, 100,000 and
  300,000 rows, a sparse 30-day record) guards < 8 B per native row, a
  fixed part < 160 MiB and < 640 B per epoch; it does not cover file mode
  or the shipped chunk size.

**Features.**

- Filters (F17): on synthetic records with losses and holes (5 Hz for
  24 h, 50 Hz for 2 h, 100 Hz for 1 h), the feature stage on the 5 Hz,
  24 h record (430,592 slots) takes 0.08 s.
- Short segments: each `sosfilt` call costs about 10 µs whatever its
  length, so a segment that ends inside a filter's settling zone (all of
  whose values would be dropped) is not filtered. The filter step alone
  on 430,592 slots cut into segments of 1, 5, 31, 50 and 74 slots, and
  as one segment, takes 0.64, 0.13, 0.21, 0.13, 0.16 and 0.01 s; filtering
  every segment, the 1-slot case takes about 10 s.
- Memory, traced peak inside `feature_tables` (test `test_feature_memory`,
  chunks of 2^12 rows, so the per-epoch part dominates): about 700 B per
  epoch, of which the output table takes about 370 B (37 B per row) and
  the accumulators and the feature currently being constructed the rest; that is
  about 28 B per native row at 5 s epochs and 14 B at 10 s epochs of a
  dense 5 Hz record, and 323 B per epoch besides the output on a sparse
  30-day record. At the default 2^18 rows the chunk temporaries add a part
  that does not grow with the record (two chunks' temporaries can
  overlap). For a 30-day 5 Hz record (about 13 million grid slots) that is
  about 0.36 GB at 5 s epochs and 0.18 GB at 10 s epochs, plus about 1.0 GB
  of projected inputs in file mode (about 80 B per slot). The test guards < 32 B per row at 5 s
  epochs, an intercept < 4 MiB and < 400 B per epoch besides the output.

## Cross-frequency review

Small synthetic signals (60-120 s) through `preprocess`, `grid_5hz`,
`quality_tables` and `feature_tables`; true values computed at 2 kHz. They
back features.md, "Rate, sampling and comparability". Ratios are to the
true epoch value, as mean [min, max] over sampling phases.

**Sampling phase, gait-like signal** (40 ms step impacts of 0.8 g plus a
0.15 g sway, 8 sampling phases, 10 s epochs):

| Step rate | 5 Hz native MAD | 5 Hz native ENMO | 10 Hz native MAD | 25 Hz native MAD | Grid MAD at 100 Hz |
|---|---|---|---|---|---|
| 1.667 Hz | 0.97 [0.52, 2.36] | 1.00 [0.14, 3.45] | 1.01 [0.59, 1.48] | 1.00 [0.97, 1.02] | 0.85 [0.84, 0.86] |
| 1.8 Hz | 1.00 [0.99, 1.01] | 1.00 [0.99, 1.01] | 1.00 | 1.00 | 0.84 |
| 1.93 Hz | 1.00 [0.95, 1.06] | 1.00 [0.90, 1.11] | 1.00 [0.96, 1.04] | 1.00 | 0.85 [0.82, 0.87] |
| 2.0 Hz | 1.02 [0.59, 1.60] | 1.01 [0.27, 1.96] | 1.01 [0.56, 1.60] | 1.00 [0.99, 1.01] | 0.86 |
| 2.2 Hz | 1.00 | 1.00 | 1.00 | 1.00 | 0.59 |
| 2.4 Hz | 1.00 | 1.00 | 1.00 | 1.00 | 0.05 |
| 2.5 Hz | 1.01 [0.52, 2.30] | 1.01 [0.06, 3.98] | 1.04 [0.45, 1.73] | 1.00 [0.95, 1.03] | 0.01 |
| 2.8 Hz | 1.00 | 1.00 | 1.00 | 1.00 | 0.01 (0.47 at 10 Hz) |

- Step-time variability narrows the spread but does not remove it: native
  5 Hz MAD at 1.667 Hz steps spans 0.53-2.35, 0.59-2.15 and 0.60-1.72 for
  step-interval CVs of 0, 2 and 4 %; native ENMO at 2.5 Hz 0.06-3.98 and
  0.16-3.17 (CV 0 and 4 %).
- The grid at a 100 Hz source, signal shifted by 8 shares of 200 ms: tones
  read 0.97-1.02 (1.0 Hz), 0.80-1.11 (1.25 Hz), 0.91-1.06 (1.67 Hz), 1.00
  (1.8 Hz) and 0.97-1.02 (2.0 Hz); the gait-like signal 0.71-0.95 at 1.0 Hz
  steps. Native MAD at 100 Hz stayed within ±0.3 %.
- Near 2.5 Hz at 5 Hz, a 2.48 Hz tone reads native MAD 0.48-1.47 per 10 s
  epoch (2.3-2.45 Hz: 1.00).

**Interpolation by source rate.** Grid / native MAD of a 1.8 Hz tone over
6 stamp offsets:

| Source rate | 4.6 | 4.95 | 5.05 | 5.4 | 6 | 7 | 8 | 10 | 25 | 50 | 100 Hz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ratio | 0.95 | 0.99 | 1.00 | 0.96-1.04 | 0.72-0.77 | 0.80 | 0.84-0.85 | 0.84-1.00 | 0.97-1.00 | 0.995 | 0.998 |

A 10 Hz clock 0.1-0.2 % off its bin makes the ratio swing between 0.85 and
0.98 from one 10 s epoch to the next, with a period of 50-100 s; at 25 Hz
it reads 0.980-0.984 and at 50 Hz 0.995.

**Folding near the sampling rate** (native 5 Hz, mean [min, max]):

| Tone, epoch | Native MAD | Native ENMO | HPFVM / true MAD |
|---|---|---|---|
| 4.95 Hz, 10 s | 0.73 [0.42, 1.00] | 1.01 [0.00, 2.02] | 0.00 |
| 4.95 Hz, 5 s | 0.39 [0.12, 0.58] | 1.01 [0.00, 2.88] | 0.00 |
| 4.8 Hz, 10 s | 1.00 | 1.00 | 0.71 (0 from a 100 Hz source) |

At 100 Hz every native value read 1.00.

**Row weighting.** An epoch half still at 50 Hz and half moving at 5 Hz
reads native MAD 18.3 mg and ENMO 8.2 mg, against 98.3 and 44.9 mg
time-weighted (test `test_native_means_weigh_rows_not_time`); the reverse
arrangement reads 174.1 and 80.1 mg against 98.9 and 44.1 mg. Grid MAD
reads 80.4 mg (`limited`). Quality shows the epoch (an uncertain run, 25
intervals bridging missing samples); the native feature row does not.
Native MAD of broadband signals reads about √((N − 1)/N) of its long-run
value: −2.0 % at 25 rows, −1.0 % at 50 and −0.1 % at 500.
