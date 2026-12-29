# Accelerometer features

[5 Hz workflow](intensity.md) · [Preprocessing](preprocessing.md) · [Quality](quality.md) · [Evidence](evidence.md)

Definitions version 2.0. Units and roles are stored in `report["features"]`.
`jerk_lamp_native_5hz` is the historical comparator. The table below lists all roles.
Measurements in this reference use synthetic signals unless a published source is cited.
These phone features have no validated activity thresholds or energy calibration.

**Labels.** Each statement of origin is one of:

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

The quick start in the repository README runs the four steps on 60 s of
vertical motion (0.3 g at 1.3 Hz, 5 Hz samples). Every 10 s epoch reads MAD
190.7 mg (2A/π = 191.0 mg), ENMO 95.4 mg (A/π = 95.5 mg) and jerk 1.39 g/s
(4fA·sinc(f/fs), section "Jerk"). HPFVM is unavailable in the first epoch
(`filter_settling`), limited (`partial`, 27 slots) in the second, and
191.1 mg after that.

- `acc_intensity_features(pre, grid, quality_report, *, features=None, include_gap_filled=False)`
  takes one name or a sequence. The default computes all eleven. Repeated
  names produce one output in registry order. Empty or unknown selections raise
  `ValueError`. See [naming and migration](intensity.md).
- **Epochs come from quality.** The epoch length and the window are taken
  from `quality_report`: the `report` of `quality_tables`, or the footer of
  its epoch file (`tables.read_table_metadata`). 5 s, 6 s and 10 s tables
  are separate quality calls and separate feature calls on the same
  preprocess outputs; the preprocessing outputs are reused.
- **File mode.**

  ```python
  from cortex2_engine.accelerometer import (
      FEATURE_GRID_COLUMNS,
      FEATURE_NATIVE_COLUMNS,
      acc_intensity_features,
      read_preprocess_outputs,
  )
  from cortex2_engine.accelerometer.tables import read_table_metadata, write_table

  pre, grid = read_preprocess_outputs(paths, native_columns=FEATURE_NATIVE_COLUMNS,
                                      grid_columns=FEATURE_GRID_COLUMNS)
  f = acc_intensity_features(pre, grid, read_table_metadata(quality_epoch_path))
  write_table(f.epochs, out_path, "acc_feature_epoch", f.report)
  ```

  The four input footers are checked before any row is read, as for
  quality. The output equals memory mode.
- **Checks.** The inputs pass `pipeline.check_preprocess_outputs`
  (preprocessing.md, API, Run identity) and the report passes
  `quality.check_quality_report`.
- **Footer** (`f.report`): the run identity (`IDENTITY_KEYS`,
  `code_version`), `epoch_ms`, `quality_config_hash`,
  `exclude_ambiguous_zero`, `include_gap_filled`, `feature_code_version`,
  `feature_definitions_version`, `feature_constants` (the two filters'
  sections and specifications, design names included, settling slots,
  `settling_eps`, `jitter_tol_rel`), `features` (per name: unit, input and role) and
  `feature_config_hash`, the hash of the settings, constants, versions and
  feature list.
- **Cost.** At most one chunked pass per representation
  in the window; only the last eligible row (jerk) and the open segment's
  filter state cross a chunk boundary, so the table is bit-identical for any
  chunk size. This step does not sort, deduplicate, convert, resample or
  anti-alias filter the data. Measured memory and runtime: [evidence.md](evidence.md).

## The features

N is the number of inputs that enter the value (`n_used`). All values are
per epoch. Names here assume a nominal 5 Hz source.

| Name | Role | Input | Unit | Epoch value | Minimum |
|---|---|---|---|---|---|
| `jerk_lamp_native_5hz` | historical | native | g/s | mean of ‖Δa‖ / Δt for 0 < Δt < 0.5 s within segments | 1 pair |
| `jerk_native_5hz` | primary | native | g/s | Σ‖a_i − a_(i−1)‖ / ΣΔt_i over normal pairs | 1 pair |
| `vector_magnitude_native_5hz` | primary | native | g | (1/N) Σ r_i, r = √(x² + y² + z²) | 1 row |
| `mad_uniform_5hz` | secondary | grid | mg | 1000 (1/N) Σ \|r_i − r̄\| | 2 slots |
| `enmo_uniform_5hz` | sensitivity | grid | mg | 1000 (1/N) Σ max(r_i − 1, 0) | 1 slot |
| `hpfvm_uniform_5hz` | primary | grid | mg | 1000 (1/N) Σ \|HP(r)_i\| | 1 slot past settling |
| `sma_dynamic_uniform_5hz` | primary | grid | mg | 1000 (1/N) Σ_i Σ_k \|a_ik − ĝ_ik\| | 1 slot past settling |
| `jerk_all_pairs_native_5hz` | sensitivity | native | g/s | as `jerk_native_5hz`, over every same-segment pair | 1 pair |
| `mad_native_5hz` | sensitivity | native | mg | as `mad_uniform_5hz` on native rows | 2 rows |
| `enmo_native_5hz` | primary | native | mg | as `enmo_uniform_5hz` on native rows | 1 row |
| `sma_demeaned_uniform_5hz` | sensitivity | grid | mg | 1000 (1/N) Σ_i Σ_k \|a_ik − ā_k\| | 2 slots |

Here k runs over the three axes, r̄ and ā_k are means over the epoch's used
inputs, and 1 in ENMO is 1 g. The minimum N is mathematical (MAD of one
value is 0 by construction), never a reliability threshold. The settling
zone that decides which slots count for HPFVM and dynamic SMA is not: it
comes from `SETTLING_EPS`, a provisional threshold (section "Filters").

Variants evaluated and not shipped, with their reasons, are listed in
[decisions.md](decisions.md) (Features).

## Shared rules

### Input representations (F2, F3)

- **Native rows.** The feature-eligible rows of `acc_native`
  (`segment_id >= 0`, preprocessing.md 5), axes `x_g`, `y_g`, `z_g` in g,
  time in integer UTC ms. Exact same-millisecond copies are one row; a
  millisecond with distinct values is `source_ambiguous` and never eligible
  (preprocessing.md 1).
- **Grid slots.** The `acc_grid_5hz` rows in the window. A slot is *valid*
  when `is_valid` (slot assigned, interpolated or filtered, supported or
  gap-filled; never a filter-edge slot). A valid slot is *used* when it is
  also observation-supported (`not is_gap_filled`), or always under
  `include_gap_filled=True`, the labelled sensitivity run. Gap-filled
  slots inside a segment are filter input either way, because a filter
  needs a uniform series; they are counted in `n_gap_filled`. Gap-filled
  slots arise from timing alone, too: a sample delivered late, or jitter
  beyond about ±P/4, labels a slot gap-filled with nothing lost
  (preprocessing.md 7), and supported-only means then move by a few
  percent ([evidence.md](evidence.md), "Timing jitter").
- **What excluding gap-filled slots guarantees (F3).** In the default mode
  no gap-filled slot is averaged, and on the 5 Hz slot path with stamps
  within about ±P/4 of their slots, MAD, ENMO and demeaned SMA of an epoch
  without gap-filled slots are exactly their values without the lost
  samples (test `test_gap_filled_slots`, slot-exact stamps). Exclusion does
  not make a value free of interpolated input:
  - Near a half-slot phase a lost sample can be absorbed by nearest-slot
    re-assignment: a neighbouring sample moves into the empty slot, no slot
    is gap-filled, and the epoch reads `available` with `n_gap_filled = 0`
    yet moves by a few percent in every grid feature.
  - HPFVM and dynamic SMA filter every valid slot, so an interpolated slot
    reaches later supported slots through the filters' memory for several
    seconds. The next epoch can be `available` with `n_gap_filled = 0` and
    still differ: HPFVM by a few percent; dynamic SMA was not re-measured
    for the shipped elliptic gravity filter, whose memory peaks at 0.23 of
    an input slot's error (evidence.md, Gap-filled slots).
  - On the anti-alias path the FIR draws on interpolated working samples up
    to `edge_ms` (about 3.6-3.7 s) on both sides, so supported slots near a
    hole carry interpolated content in every grid feature, and a short hole
    may create no gap-filled slot. The grid's `filter_gap_weight` measures
    this; no feature reads it.
  - A slot-path slot that is interpolated but not gap-filled (its samples at
    most 1.5 P apart) is averaged like an observed one: "supported" is not
    "observed".
  - `include_gap_filled=True` tests none of these, because gap-filled slots
    are filter input in both modes.

  Users who need values free of this memory can drop HPFVM and dynamic SMA
  epochs within 10 s after an epoch with `n_gap_filled > 0` and, on the
  anti-alias path, read `filter_gap_weight`. No restart or guard is applied:
  each would turn a few mg in rare epochs into missing values. Numbers:
  [evidence.md](evidence.md), "Gap-filled slots: indirect influence".
- **VM once.** VM is computed once per representation and chunk and shared:
  native VM by `vector_magnitude_native_5hz`, `mad_native_5hz` and `enmo_native_5hz`; grid VM by
  `mad_uniform_5hz`, `enmo_uniform_5hz` and `hpfvm_uniform_5hz`. VM is never stored.
- **Representation by feature.** Jerk never uses the grid (no interpolated
  value or invented timestamp enters it). VM is native (the published
  per-sample quantity). HPFVM, SMA, MAD (secondary) and the sensitivity
  variant `enmo_uniform_5hz` use the grid: their values share one 200 ms time base
  at every source rate, but not one frequency response, noise floor or
  sampling phase. ENMO's primary is native (`enmo_native_5hz`); native MAD is
  a sensitivity variant. Section "Rate, sampling and comparability".

### Epochs

The epochs are the quality epochs: UTC epochs `[k E, (k + 1) E)` clipped to
the window W, one row per epoch overlapping W for every feature, empty
epochs included (quality.md 1). E is any multiple of 200 ms up to 1 h, so a
grid slot never straddles two epochs. A native row belongs to the epoch of
its timestamp, a grid slot to the epoch of its slot time, and a jerk pair to
the epoch of its later row (as quality counts intervals, quality.md 4).

**Aggregating epochs.** `value × n_used` (means, including LAMP) and
`value × pair_ms / 1000` (time-weighted jerk) are additive numerators, so the value over a
union of epochs (5 s to 10 s, or a day) is exact for every feature except
`mad_uniform_5hz`, `mad_native_5hz` and `sma_demeaned_uniform_5hz`, whose epoch mean depends on
the epoch. Those three are recomputed per epoch length, never averaged.
Filter outputs do not depend on E. There is no feature day table and no
daily threshold.

### Availability and reasons (F9)

Every (epoch, feature) row has one `availability`: `available`, `limited`
(a value, with one documented limitation in `reason`) or `unavailable`
(NaN, with the first cause in `reason`). `value` is NaN exactly when
unavailable. A computed 0 (a constant signal, ENMO at or below 1 g, jerk on
unchanged values) is an available value, never NA and never proof of
inactivity. A value is unavailable exactly when N is below the feature's
minimum.

**Unavailable**, the reason is the first that holds:

| Reason | When | Features |
|---|---|---|
| `no_rows` | No native row of any kind in the epoch (and, for grid features, no grid row either). | all |
| `ambiguous_zero_only` | At least one valid native row, and every valid row is an excluded ambiguous zero. | all |
| `no_eligible_rows` | Rows exist but none is feature-eligible for another cause (invalid, source, batch timing). | all |
| `rate_unknown` | Eligible rows exist, but only in segments with no nominal rate. | `jerk_native_5hz` |
| `no_pairs` | No qualifying pair. | all jerk variants |
| `no_grid_rows` | Eligible native rows but no grid row; quality's `segments.grid_unavailable_reason` gives the cause (`rate_unknown`, `rate_below_slot_band`, `empty_span`). | grid features |
| `filter_edge` | Grid rows, none valid (anti-alias edge). | grid features |
| `gap_filled_only` | Valid slots, all gap-filled (default mode only). | grid features |
| `filter_settling` | Used slots, none past the settling zone of its segment (this includes segments too short ever to settle). | `hpfvm_uniform_5hz`, `sma_dynamic_uniform_5hz` |
| `too_few_samples` | N = 1. | `mad_uniform_5hz`, `mad_native_5hz`, `sma_demeaned_uniform_5hz` |

Native features take `no_rows`, `ambiguous_zero_only`, `no_eligible_rows`,
then their own cause. Grid features with no grid row take the native causes
first and then `no_grid_rows`; with grid rows they take
`ambiguous_zero_only` (only when every valid native row is an excluded
zero), then `filter_edge`, `gap_filled_only`, then `filter_settling` or
`too_few_samples`. The order is a first cause in this sense only, not an
exact diagnosis: `gap_filled_only` requires every valid slot of the epoch
to be gap-filled, so an epoch whose only slots past settling are gap-filled
reads `filter_settling`; and `ambiguous_zero_only`, judged on the native
rows, comes before the grid causes. Read the counts and the joined quality
columns for the full picture.

**Limited**, the first that holds:

| Reason | When | Features |
|---|---|---|
| `rate_uncertain` | Some input comes from a run of the uncertain class (quality.md 2; `quality.run_class`): a normal jerk pair judged against a level-4 nominal rate, or a used grid slot of a grid built from one. | `jerk_native_5hz`, grid features |
| `gap_filled` | Gap-filled valid slots among the feature's candidate slots (past settling, for the filtered features): excluded from the mean in the default mode but filter input, or averaged under `include_gap_filled`. | grid features |
| `partial` | Fewer valid candidate slots than the epoch's expected slots `ceil(b / 200) − ceil(a / 200)` for `[a, b)` = epoch ∩ W (quality.md 5). Settling slots count as missing. | grid features |

- Only the first limitation is stored; read `n_used`, `n_gap_filled` and
  the joined quality columns for the others.
- **Native `available` means computable, never covered.** For native
  features, `available` means computable from at least one eligible row
  (two for `mad_native_5hz`, one pair for jerk). It says nothing about
  coverage: a 10 s epoch with 5 rows is `available`. Judge coverage from
  the joined quality row (the example in section "Relation to the quality
  tables"). Grid `partial` and native `available` are not comparable
  labels. `jerk_native_5hz` is limited only by `rate_uncertain`;
  `jerk_all_pairs_native_5hz` needs no rate and is never limited.
- **Computability is not reliability.** No coverage, count or duration
  threshold is applied anywhere. An epoch with two slots is `available` or
  `limited`; users decide eligibility from `n_used`, `n_gap_filled`,
  `pair_ms` and the joined quality columns.
- **Rate uncertainty never removes a magnitude feature** (table below):
  native magnitudes exist in every run class, `jerk_all_pairs_native_5hz` exists
  without a rate, and grid features exist wherever a grid exists.

**By rate class.** A run's rate class (binned, uncertain, rate unknown;
quality.md 2-3) describes the expected count, the denominator, not the
values: uncertain and rate-unknown rows keep their values, validity and
feature eligibility.

| Feature | Binned run | Uncertain run | Rate-unknown run |
|---|---|---|---|
| Native magnitude (`vector_magnitude_native_5hz`, `mad_native_5hz`, `enmo_native_5hz`) | from feature-eligible rows | from feature-eligible rows | from feature-eligible rows |
| Jerk | pairs within 0.75-1.25 P of the bin | pairs within 0.75-1.25 P of the nominal rate (measured, borrowed or declared; level 4), `limited` / `rate_uncertain` | `jerk_native_5hz` unavailable: no P; `jerk_all_pairs_native_5hz` needs no P |
| Grid features (`mad_uniform_5hz`, `enmo_uniform_5hz`, `hpfvm_uniform_5hz`, both SMAs) | on the grid | on the grid built with the nominal rate where the grid's requirements hold, `limited` / `rate_uncertain` | unavailable: no grid (`rate_unknown`); likewise below the slot band (`rate_below_slot_band`) |

No rate is invented: a level-4 rate is never treated as established, and a
run with no rate gets no grid and no `jerk_native_5hz` while its eligible native
rows stay. ENMO's primary is native (`enmo_native_5hz`, F2), so it exists in
every run class; the grid ENMO (`enmo_uniform_5hz`) is a sensitivity variant that
shares grid MAD's VM.

- A feature can exist where completeness is NA (an uncertain run has no
  rate-known completeness but has VM), and completeness can exist where a
  feature is unavailable. Report both.
- Unavailable is NA, never 0 or inactivity.
- Rate uncertainty neither detects nor removes a second device
  (preprocessing.md 2).
- Uncertain completeness: [quality.md](quality.md) 4.

### Relation to the quality tables (F10)

The feature table holds values and their own counts; the quality tables hold
coverage, completeness and rate classes. No quality column is copied, and no
wide table is built. Join on `epoch_start_ms` after

```python
check_same_run({"features": f_footer, "quality": q_footer},
               {"features": "acc_feature_epoch", "quality": "acc_quality_epoch"},
               JOIN_KEYS)  # IDENTITY_KEYS + ("epoch_ms", "quality_config_hash")
```

A feature table at one epoch length never joins quality at another, nor
quality made under another gap policy or rate provenance: `check_same_run`
rejects both cases and missing metadata.

**Reading coverage.** Coverage comes from quality, never from the feature
row. This example (run by the test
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
coverage = pd.DataFrame({
    "epoch_start_ms": qe["epoch_start_ms"],
    # Native features: read these two together, never one alone.
    "rate_known_share": qe["ms_run_binned"] / ms_in_window,
    "eligible_completeness": qe["n_native_eligible_binned"] / expected.where(expected > 0),
    # Grid features: observation-supported slots over the expected slots.
    "canonical_coverage": qe[["n_grid_slot_assigned", "n_grid_interp_supported",
                              "n_grid_filtered_supported"]].sum(axis=1) / qe["n_grid_expected"],
})
enmo = f.epochs[f.epochs["feature"] == "enmo_native_5hz"].merge(coverage, on="epoch_start_ms")
# The study decides its own eligibility rule; the package applies none. NA stays NA.
```

On 60 s at 5 Hz with a 7 s dropout in the epoch 10-20 s, a 0.6 s hole in
30-40 s and a 9 s dropout in 40-50 s, every epoch reads `available`:

| Epoch | availability | n_used | rate_known_share | eligible_completeness | canonical_coverage |
|---|---|---|---|---|---|
| 10-20 s | available | 15 | 0.30 | 1.00 | 0.30 |
| 30-40 s | available | 48 | 1.00 | 0.96 | 0.96 |
| 40-50 s | available | 5 | 0.10 | 1.00 | 0.10 |

- `eligible_completeness` (quality's
  `feature_eligible_completeness_rate_known`) is conditional on the
  rate-known time, so 5 rows in 10 s read 1.00; it is safe only beside
  `rate_known_share` (quality.md, Headline measures). This example has no
  external rate, so `rate_known_share` is the observed share. With a
  verified rate, `rate_known_share` is 1 and
  `feature_eligible_completeness_verified` is the whole-epoch measure; with
  an assumed rate, `feature_eligible_completeness_assumed` is a whole-epoch
  estimate.
- For jerk, `pair_ms / (epoch length inside W)` from the feature table
  itself is the time the used pairs cover.

| Provenance item | Where |
|---|---|
| Window, epoch bounds | footer `window_start_ms`, `window_end_ms`, `epoch_ms`; row `epoch_start_ms` (end derived in the YAML) |
| Name, units, input representation | row `feature`; footer `features` |
| Run identity, configuration hash | footer, and the table's `attrs` |
| Count of inputs used | `n_used`; `pair_ms` for jerk |
| Expected and valid counts, observation-supported coverage | the joined `acc_quality_epoch` row (native counts, `canonical_coverage`, the grid categories) |
| Gap-filled share | `n_gap_filled` here; quality's grid categories for the whole grid |
| Availability and reason | `availability`, `reason` |

How the reasons map to quality columns:

- `partial` uses the same expected slots `G` as quality's canonical
  coverage, but counts all valid candidate slots (gap-filled included,
  settling excluded); canonical coverage counts supported slots only.
- The valid slots of an epoch are a sum of quality's grid categories (YAML
  `derived.valid_grid_slots`).
- `rate_uncertain` and `rate_unknown` use quality's own run classes, so they
  match quality's uncertain and rate-unknown time.
- `ambiguous_zero_only` matches quality's `n_native_ambiguous_zero` against
  its valid counts; `no_grid_rows` matches `ms_grid_unavailable` or missing
  slots.

### Exact zeros

Zeros follow the shared eligibility rule (preprocessing.md 5); no
feature has zero-specific code. Under the default
(`exclude_ambiguous_zero = True`) an excluded zero is a missing sample:
bridged within `max_gap_ms` on the grid (gap-filled) or left missing, never
zero acceleration; an epoch whose valid rows are all excluded zeros is
`ambiguous_zero_only`. With `exclude_ambiguous_zero = False`, a separate
preprocess run with its own `run_id` (copied to the feature footer), zeros
are ordinary eligible values. The synthetic effects of each setting are in
[evidence.md](evidence.md) (Exact zeros). There is no duration, stuck or flatline rule, and a
constant non-zero signal stays eligible.

### Filters (F5, F13, F16, F17)

Two causal filters run on the 5 Hz grid:

| Filter | Use | Design | Slowest pole radius | Settling |
|---|---|---|---|---|
| Butterworth high-pass, order 4, 0.2 Hz (−3 dB) | HPFVM, on VM | `HPFVM_SOS` | 0.90896 (time constant 2.095 s) | 73 slots = 14.6 s |
| Elliptic low-pass, order 3, passband edge 0.25 Hz (section "SMA") | SMA gravity estimate, per axis | `SMA_GRAVITY_SOS` | 0.78915 (0.845 s) | 30 slots = 6.0 s |

- **Design.** Both are stored as literal second-order sections at
  fs = 5 Hz: the values of `scipy.signal.butter(4, 0.2, "highpass",
  fs=5.0, output="sos")` and `scipy.signal.ellip(3, 0.01, 100, 0.25,
  fs=5.0, output="sos")` in SciPy 1.17.1. Literals keep the run identity
  (`feature_config_hash`) from moving with the SciPy version. The tests
  check them against the SciPy designs (to 1e-12) and against each
  specification from their own frequency response (high-pass −3.0103 dB at
  0.2 Hz and −24.24 dB at 0.1 Hz; the low-pass in section "SMA").
- **Backend.** `scipy.signal.sosfilt`, the only implementation (F17), with
  the filter state carried across chunk boundaries, so the output is
  bit-identical for any chunk size (test `test_chunk_invariance`). The
  footer does not record the SciPy version; results are reproducible to
  rounding, not bit for bit, across SciPy versions. A segment that ends
  inside a filter's settling zone is not filtered: none of its values
  would be averaged.
- **Steady start.** Each segment starts from the steady state of its first
  valid slot: HPFVM filters `VM − VM₀` from a zero state (the high-pass has
  zero gain at 0 Hz), and the gravity estimate is `ĝ = a₀ + LP(a − a₀)` per
  axis (the low-pass has unit gain at 0 Hz). A still start therefore gives
  exactly 0, at any orientation and any VM. This equals SciPy's
  `sosfilt_zi(sos) · x₀` start mathematically, but that start leaves
  rounding, not exactly 0, on a constant input, so it is not used.
- **Settling.** `ceil(ln(1 / ε) / −ln r_max)` slots with ε =
  `SETTLING_EPS` = 1e-3 [PROVISIONAL - NEEDS VALIDATION] and r_max the
  largest pole radius: when the slowest mode of the arbitrary start has
  decayed to 0.1 %. The rule ignores modal amplitudes. It is conservative
  against two criteria: the high-pass's zero-state step response is within
  1e-3 from slot 72, and the tail of its impulse response holds less than
  1e-3 of its L1 norm (a relative measure) from slot 67 (SMA: section
  "SMA"). Against the absolute worst-case bound, the sum of \|h\| past the
  slot (the largest error per g of an arbitrary start mismatch), it is not:
  that bound falls below 1e-3 from slot 77 for the high-pass, 4 slots after
  the rule, and from slot 30 for the SMA dynamic path. The errors of real
  starts stay far smaller ([evidence.md](evidence.md), "Filters"). It is
  an engineering result, not a published or mathematical minimum. Valid
  slots at positions below 73 (HPFVM) or 30 (SMA), counted from the
  segment's first valid slot, are filter input but are not averaged: their
  values are computable but not considered reliable, and an epoch with no
  used slot past the zone is `filter_settling`. Past the zone a value is
  computable, not proven fit for use: that depends on coverage, gap-filled
  share, rate and placement. No threshold is configurable; ε = 1e-2 would also be
  defensible and would save about half a 10 s epoch per segment
  ([evidence.md](evidence.md), "Filters"). On the anti-alias path the
  first valid slot follows the FIR edge (about 3.8 s), so HPFVM starts
  about 18.4 s and dynamic SMA about 9.8 s after a segment's first sample.
- **Segments.** A filter never runs across a segment boundary: a gap longer
  than `max_gap_ms`, or a source, unit or rate change, splits the segment,
  and both filters restart with their own settling (F13). No sentinel, fill
  or NaN enters a filter. Inside a segment the valid slots are contiguous at
  200 ms on both grid paths (holes up to 1 s are gap-filled); the code
  raises if they are not.
- **Not the anti-alias filter.** The grid's Kaiser FIR (preprocessing.md 8)
  only band-limits the grid; it is neither the HPFVM filter nor the SMA
  gravity filter.

**Constants.** The filter sections and specifications, the settling values
and `jitter_tol_rel` are in the footer's `feature_constants` and in
`feature_config_hash`. The minimum inputs (one row, slot or pair; two for
MAD and demeaned SMA) are mathematical, not thresholds, and no coverage or
count threshold exists. `SETTLING_EPS` is the only provisional threshold.

| Name | Class | Basis |
|---|---|---|
| `HPFVM_SOS` (Butterworth order 4, 0.2 Hz high-pass at fs = 5 Hz) | engineering | Published parameters in adapted use: VM input and 0.2 Hz from White et al. 2016; order 4 and the −3 dB meaning from White et al. 2019; Butterworth, causal, bilinear with pre-warp from pampro v0.4.0. Designed for the 5 Hz grid, not the published 60-100 Hz data. The Cortex HPFVM as a whole is provisional: it is neither pampro nor the published method. |
| `SMA_GRAVITY_SOS` (elliptic low-pass, order 3, 0.25 Hz passband edge, at fs = 5 Hz) | engineering | [PROVISIONAL - NEEDS VALIDATION]. A published specification in adapted use (F16): the gravity filter of Karantonis et al. 2006 (verified from the source), redesigned for the 5 Hz grid instead of 45 Hz. Reading 0.25 Hz as the passband edge and applying the filter causally are inferences; the steady start, segment restarts, eligibility rules and mg are this package's adaptations. Not validated at 5 Hz (section "SMA"). |
| `SETTLING_EPS` (1e-3) | engineering threshold | [PROVISIONAL - NEEDS VALIDATION]. The share of a start transient taken as settled; the rule ignores modal amplitudes. Not a published minimum: settling-zone values are computable but not considered reliable. Conservative for both filters, and 1e-2 would also be defensible (above; evidence.md, Filters). |
| `HPFVM_SETTLING_SLOTS` (73), `SMA_SETTLING_SLOTS` (30) | heuristic, derived | `ceil(ln(1 / SETTLING_EPS) / −ln r_max)` from the slowest digital pole; provisional through `SETTLING_EPS`. Computed from the coefficients, never typed. |
| `JITTER_TOL_REL` (reused) | heuristic | The jerk normal band 0.75-1.25 P (preprocessing.md, Configuration and constants). [PROVISIONAL - NEEDS VALIDATION]. |
| 1 g in ENMO | physical | Part of the published definition (norm minus one); nominal, not local gravity. No calibration is applied (L27). |
| ×1000 (g to mg) | physical | Definition. |
| `filter_fs_hz` = `1000 / SLOT_MS` | physical, derived | The grid rate; the filters are designed for it. |
| `include_gap_filled` = False | convention | Supported-only grid means are the default (F3); `True` is the labelled sensitivity run. |
| `FEATURE_CODE_VERSION`, `FEATURE_DEFINITIONS_VERSION` | convention | Incremented manually when outputs or definitions change for the same inputs. |
| `CHUNK_ROWS`, `CHUNK_EPOCHS` (reused) | engineering | Memory bounds; feature outputs do not depend on them (test `test_chunk_invariance` in `tests/test_accelerometer_features.py`). |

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
| Interpolation | None: no grid value, no invented timestamp. Timestamp error is the sensitivity instead (below). |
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
| Gravity | Included and never removed. VM is not a dynamic magnitude; HPFVM and dynamic SMA are. |
| Orientation | Invariant to rotation only with orthonormal axes, equal gains and no offset: a 0.05 g offset per axis gives 1.052 g upright and 1.072 g at 45° (Vähä-Ypyä 2015, PLoS ONE e0134813, p.10). |
| Filtering | None. |
| Minimum | One row. No limited reason. |
| Missing data | Missing rows are absent from the mean; nothing is filled. |
| Interpolation | None (native). Grid VM, used inside MAD, ENMO and HPFVM, is computed from grid axes; interpolating axes between equal-norm vectors biases VM low (the chord is shorter than the arc) [derived]. |

**References.** Vähä-Ypyä 2015, PLoS ONE e0134813, Eq (1) p.4: per sample,
gravity included; van Hees 2013, PLoS ONE e61691: "EN", defined in text
only; White 2016, PLoS ONE e0167472 p.3: per sample including gravity,
after auto-calibration. Historical Cortex: none (the only norm is jerk's).

**Limitations.** VM responds to movement along gravity far more than across
it: r ≈ 1 + a²/2 for a small horizontal a [derived]. The mean is per
row, not per unit time, so under irregular sampling dense stretches weigh
more. Uncalibrated offsets and gains enter directly.

## MAD

`mad_uniform_5hz` (secondary, the standard MAD here; **published** equation,
**standardised** input) and `mad_native_5hz` (**sensitivity**). The two are
not interchangeable (section "Rate, sampling and comparability").

| Item | Rule |
|---|---|
| Equation | 1000 · (1/N) Σ \|r_i − r̄\|, r̄ = (1/N) Σ r_i over the same N inputs (population form). |
| Input, output | `mad_uniform_5hz`: VM of the used grid slots; `mad_native_5hz`: VM of the native eligible rows. g in, mg out. |
| Rate | `mad_uniform_5hz` exists where a grid exists (a nominal rate of at least 4.5 Hz; preprocessing.md 8), limited `rate_uncertain` on grids of uncertain runs. `mad_native_5hz`: any rate. |
| Epoch, aggregation | The published epoch is 6 s; any quality epoch works (5, 6, 10 s are separate calls). Not additive: recomputed per epoch length, never averaged across epochs. |
| Gravity | Included in r; the epoch mean removes its static part. |
| Orientation | Invariant with ideal axes. With an offset, a posture change inside the epoch steps VM: half an epoch at 1.052 g and half at 1.072 g reads 10 mg [derived]. |
| Filtering | None beyond the grid (none on the 5 Hz slot path; the anti-alias FIR above 5.5 Hz). |
| Minimum | N ≥ 2; N = 1 is `too_few_samples` (its MAD is 0 by construction). |
| Missing data | Default: gap-filled slots are not averaged (`gap_filled`, counted in `n_gap_filled`); missing slots simply lower N (`partial`). Sensitivity run: `include_gap_filled=True`. |
| Interpolation | Section "Rate, sampling and comparability": nearest-slot moves on the slot path, pass-band loss of linear working interpolation, and gap-filled slots. |

**References.** Vähä-Ypyä 2015, PLoS ONE e0134813, Eq (2)-(3) p.4: MAD in
mg, 6 s epochs, N = 600 at 100 Hz, hip; cut-points 91 mg (3 MET) and 414 mg
(6 MET), not applied here [PROVISIONAL - NEEDS VALIDATION].
Vähä-Ypyä 2015, Clin Physiol Funct Imaging 35(1):64-70: Table 1 p.66 (printed without Σ); devices at 20-100 Hz; "epoch length had
basically no effect" down to 1 s, p.69. Aittasalo 2015,
BMC Sports Sci Med Rehabil 7:18: the same definition with Σ; 30 and 100 Hz
agree up to about 700 mg. Rate: no source tests 5 Hz; Clevenger
2022, Physiol Meas 43(10): 30 Hz equivalent to 60-100 Hz; Tsanas
2022: correlations, not MAD values, "largely unaffected" at 10 Hz
[UNVERIFIED - NEEDS SOURCE CHECK]. Historical Cortex: none.

**Limitations.** Grid MAD's band depends on the path: the slot path keeps
2.0-2.5 Hz as delivered and receives content above 2.5 Hz folded by the
phone; the anti-alias path attenuates 2.0-2.5 Hz and removes content above
2.5 Hz, including the impact harmonics of walking. `mad_native_5hz` avoids
the package's filtering and interpolation, but not phone filtering, folding
(content near the sampling rate is partly removed by the epoch mean),
sampling phase, noise or row weighting. Neither form is comparable across
rates by construction (section "Rate, sampling and comparability").

**Evidence for MAD in this setting.** Six levels, kept apart. Levels 1-3
and 5 are reached; none of them is validity evidence.

| Level | Status here |
|---|---|
| 1. Equation verified | Done: Vähä-Ypyä 2015, Eq (2)-(3). |
| 2. Implementation verified | Done, on synthetic signals against independent references (test `test_matches_independent_reference`). |
| 3. Equation agreement with an earlier unpublished implementation of grid MAD (re-implemented from its code; that implementation was not run) | Done: equal to 1e-12 on identical grid VM when gap-filled slots are averaged, `include_gap_filled=True` (test `test_reference_epoch_mad_on_identical_arrays`). |
| 4. Reproduction of historical participant outputs | Not done: no historical outputs were available. Recomputation is not reproduction. |
| 5. Synthetic experiments | Done: rate, band, interpolation, noise and phase ([evidence.md](evidence.md)). They show mechanisms and sizes, not phone behaviour. |
| 6. Empirical validation | None. MAD from 5 Hz smartphones is unvalidated. |

Published thresholds and intensity classes and VO2, MET or
energy-expenditure models were derived at 20-100 Hz on research devices
and do not transfer automatically to these values. Any such use is
[PROVISIONAL - NEEDS VALIDATION], and the package enables none. Publishing
the package or running it in production is not evidence of validity: MAD
is a secondary research feature here, never validated for intensity or
energy expenditure.

## ENMO

`enmo_native_5hz` (primary, F2) and `enmo_uniform_5hz` (**sensitivity**).

| Item | Rule |
|---|---|
| Equation | 1000 · (1/N) Σ max(r_i − 1, 0): truncated per sample, then averaged. The 1 is 1 g nominal, not local gravity. Not calibrated. |
| Input, output | `enmo_uniform_5hz`: VM of the used grid slots (the VM MAD uses); `enmo_native_5hz`: VM of the native eligible rows. g in, mg out. |
| Rate | As MAD. `enmo_native_5hz` is the only ENMO where no grid exists. |
| Epoch, aggregation | GGIR's default epoch is 5 s; any quality epoch works; `value × n_used` is additive. |
| Gravity | Removes the nominal 1 g magnitude, not the gravity vector. A perfect still sensor reads 0 at any orientation. |
| Orientation | Invariant with ideal axes; with offsets it depends on orientation (below). |
| Filtering | None beyond the grid. The grid FIR has unit gain at 0 Hz (error < 1e-15), so VM at rest is not scaled. |
| Minimum | One slot or row. |
| Missing data | As MAD. Published pipelines impute missing time as ENMO = 0 (van Hees 2013; GGIR long gaps); this package never does. |
| Interpolation | As MAD. Interpolation lowers peaks, and per-sample truncation turns that into lower ENMO. |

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
inactivity. `enmo_native_5hz` (primary) is a per-row mean of the delivered
samples: no package filter or interpolation, but phone filtering, folding,
sampling phase, noise and row weighting enter, so it is not rate invariant
(section "Rate, sampling and comparability"). `enmo_uniform_5hz` (sensitivity) has
the grid's band and interpolation losses besides: impulsive gait above
2.5 Hz reads near 0 on the anti-alias path while it is `available`.
Published ENMO cut-points are comparator-only [PROVISIONAL - NEEDS
VALIDATION].

## HPFVM

`hpfvm_uniform_5hz` (primary, **standardised**: published filter parameters, Cortex
start, restart and settling; provisional).

| Item | Rule |
|---|---|
| Equation | h = HP(r), HP the order-4, 0.2 Hz (−3 dB) Butterworth high-pass, causal, at 5 Hz, run over the valid slots of each segment from the steady state of its first slot; epoch value 1000 · (1/N) Σ \|h_i\| over used slots at position ≥ 73 in their segment. |
| Input, output | Grid VM in g (every valid slot is filter input, gap-filled ones included); mg. |
| Rate | Where a grid exists; one 5 Hz design for every source rate; `rate_uncertain` as for MAD. |
| Epoch, aggregation | Published: 5 min (White 2016), 5 s (White 2019). Any quality epoch works; the filter output does not depend on E; `value × n_used` is additive. |
| Gravity | Included in VM, then removed by the zero gain at 0 Hz. A posture change at constant VM is invisible; a VM step (from an offset) leaves a transient. |
| Orientation | As VM. |
| Filtering | Section "Filters": steady start, 73-slot settling [PROVISIONAL - NEEDS VALIDATION through `SETTLING_EPS`], restart at every segment. |
| Minimum | One used slot at least 73 valid slots into its segment. A segment of 73 valid slots or fewer never gives a value (`filter_settling`). |
| Missing data | Holes up to 1 s are gap-filled and filtered through (not averaged in the default mode); a longer gap restarts the filter and costs another 14.6 s. |
| Interpolation | As MAD; a gap-filled slot also reaches the following slots through the filter's memory (section "Input representations"). |

**Published method vs this package.**

| Item | Published (White 2016 / 2019) | pampro v0.4.0 (8044fba) | `hpfvm_uniform_5hz` |
|---|---|---|---|
| Signal | VM | VM | grid VM, shared with MAD and ENMO |
| Family, order, cut-off | not stated; 4 (2019); 0.2 Hz, "3 dB" (2019) | Butterworth 4, 0.2 Hz, bilinear with pre-warp | the same design at fs = 5 Hz (one fixed SOS set) |
| Phase | not stated | causal, one forward pass | causal, one pass |
| Initial state | not stated | zero | steady state of the first valid slot |
| Gaps, edges | not stated | none: one pass over the whole array | restart per segment; the first 73 valid slots not averaged |
| Rectification, units | not stated; mg | abs, ×1000 | abs, mean over used slots, ×1000 |
| Epoch | 5 min (2016); 5 s (2019) | per window | the quality epoch |
| Upstream | auto-calibration; 20 Hz low-pass (2016); linear interpolation to 100 Hz (2019) | none in the function | uncalibrated; the 5 Hz grid |
| Source rate | 60 Hz GENEActiv (2016); 100 Hz AX3 (2019) | the channel's rate | any rate with a grid, on 5 Hz slots |

The papers state neither the initial state nor the edge handling, so no
start is "as published". **Steady state vs zero state**: pampro's zero
state gives 167.6 mg in the first 5 s of a still 1 g record and stays at or
above 1 mg until 14.2 s (test `test_zero_state_start_transient`; at
pampro's source rates it is below 1 mg from 14.34-14.40 s);
the steady start reads exactly 0 there. The two starts differ by VM₀ times
the zero-state step response, so past the 73 slots by less than 1 mg per g
of starting VM. This package never filters a fill value.

**References.** White 2016, PLoS ONE e0167472 p.3: a high-pass filter "to
the VM signal at 0.2 Hertz". White 2019, Int J Obes 43:2335: a
"fourth-order high-pass filter ... at a 0.2 Hz cut-off (3 dB)", computed
with pampro v0.4.0. **Reference code**: pampro v0.4.0 = 8044fba,
`butter(4, 0.2 / (0.5 fs), 'high')` then `lfilter`, `1000·abs(y)`.
Historical Cortex: none.

**Limitations.** A band-limited (0.2-2.5 Hz) analogue of a 60-100 Hz
metric; it loses 14.6 s per segment (about 18.4 s on the anti-alias path);
it is nearly blind to horizontal motion (0.3 g at 2 Hz across gravity reads
14 mg, against 190 mg along it; [evidence.md](evidence.md)); offsets turn
posture changes into VM steps.

## SMA: Karantonis-inspired dynamic SMA adapted for 5 Hz

`sma_dynamic_uniform_5hz` (primary; F16) and `sma_demeaned_uniform_5hz` (**sensitivity**).
`sma_dynamic_uniform_5hz` is a **Karantonis-inspired dynamic SMA adapted for 5 Hz
smartphone accelerometry** [PROVISIONAL - NEEDS VALIDATION]: it takes its
formula and gravity filter specification from Karantonis et al. (2006) but
is not an exact reproduction of that method (differences below).

| Item | Rule |
|---|---|
| Equation, dynamic | 1000 · (1/N) Σ_i Σ_k \|a_ik − ĝ_ik\|, ĝ = a₀ + LP(a − a₀) per axis k within the segment, LP the gravity low-pass below; over used slots at position ≥ 30 in their segment. |
| Equation, demeaned | 1000 · (1/N) Σ_i Σ_k \|a_ik − ā_k\|, ā_k the mean of axis k over the epoch's used slots. |
| Input, output | Grid axes in g; mg. Time-normalised (a mean per slot), not time-integrated. |
| Slot sets | Demeaned: all used slots. Dynamic: used slots past settling. A comparison between the two (figures included) uses only the slots they share. |
| Rate | Where a grid exists; `rate_uncertain` as for MAD. |
| Epoch, aggregation | Dynamic: `value × n_used` is additive. Demeaned: depends on the epoch length and alignment, so it is recomputed per epoch length. |
| Gravity | Dynamic: removed by the low-pass estimate. Demeaned: removed by the epoch mean, so a posture change inside an epoch counts as movement. |
| Orientation | Not rotation-invariant: an L1 norm over axes, so the same movement reads up to √3 times more along a diagonal (exactly √2 and √3 in test `test_sma_rotation_counterexample`). Invariant to the 48 signed axis permutations (test `test_sma_signed_axis_permutations`). |
| Filtering | Dynamic: causal, steady start and restart per segment (section "Filters"); 30-slot settling (below). Demeaned: none. |
| Minimum | Dynamic: one used slot past settling. Demeaned: two used slots. |
| Missing data | As MAD; gap-filled slots inside a segment are input to the gravity filter. |
| Interpolation | As MAD. |

**What the two read** (5 Hz, synthetic; values in [evidence.md](evidence.md),
"SMA candidates"): 0 on any still device; a mid-epoch 90° tilt reads as a
full 1 g of movement for demeaned SMA and about a sixth of that for dynamic
SMA; motion along and across gravity reads alike (where MAD nearly misses
the horizontal one); turning the device 45° raises both by √2.

**Gravity filter.** An elliptic low-pass of order 3 with 0.01 dB passband
ripple up to the 0.25 Hz passband edge and 100 dB stopband attenuation,
designed at fs = 5 Hz: `scipy.signal.ellip(3, 0.01, 100, 0.25, fs=5.0,
output="sos")` (SciPy 1.17.1), stored as `SMA_GRAVITY_SOS` and applied per
axis (section "Filters").

**Differences from Karantonis et al. (2006).**

| Item | Karantonis 2006 | Here | Basis |
|---|---|---|---|
| SMA | time-normalised sum of the absolute dynamic (gravity-removed) axis accelerations | the same, as a mean over used slots | verified from the source |
| Gravity filter | elliptic low-pass, order 3, 0.01 dB ripple, −100 dB stop band, "0.25 Hz" | the same specification | verified from the source |
| Rate | 45 Hz acquisition | the canonical 5 Hz grid; the filter redesigned at 5 Hz | adaptation |
| Median pre-filter | 3 samples, first | omitted: at 5 Hz it spans 0.6 s and removes real gait signal (it keeps 38-48 % of a 1.5 Hz sine's mean \|x\|, depending on the sampling phase) | adaptation |
| "0.25 Hz" | not defined further | the passband edge (−3 dB near 0.47 Hz at 45 Hz) | inference [INF], supported by the paper's statement that the response reached −50 dB only at 2.8 Hz (p.165): the passband-edge reading reproduces this at 45 Hz (2.88 Hz), the −3 dB reading does not (1.55 Hz) |
| Phase | not stated | causal | inference [INF] (on-device, per sample) |
| Initial state | not stated | steady state of each segment's first valid slot | adaptation |
| Gaps | not stated | restart at every segment boundary (F13) | adaptation |
| Missing data, eligibility | not stated | gap-filled slots are filter input, not averaged by default; settling slots not averaged (section "Input representations") | adaptation |
| Units, window | g, 1 s | mg, the quality epoch | adaptation |
| Device, placement, validation | belt-worn at the right anterior iliac crest, 45° to the frontal plane; 6 healthy adults, lab, activity vs rest only | carried smartphone, unknown and changing placement; not validated | adaptation |

**Response of the stored sections.** Two responses matter, and they differ
(tests `test_sma_dynamic_path_response` and, end to end,
`test_dynamic_sma_low_frequency_behaviour`).

- **Gravity low-pass H** (what ĝ keeps). Gain exactly 1 at 0 Hz (odd
  order); within 0.01 dB on 0-0.25 Hz and −0.01 dB at 0.25 Hz; −3 dB at
  about 0.460 Hz; \|H\| = 0.0555 at 1 Hz and 0.0078 at 1.5 Hz; −100 dB or
  less from 2.3028 Hz to the Nyquist frequency (2.5 Hz). Poles: one real at
  0.59768 and a complex pair of radius 0.78915, all stable. The 100 dB is
  this low-pass's stop band, not an attenuation of what SMA reads.
- **Dynamic path 1 − H** (what a − ĝ keeps, so what SMA reads):

  | f (Hz) | 0 | 0.1 | 0.2 | 0.3 | 0.43 | 0.5 | 0.6 | 0.8 | 1.0 | 1.3 | 1.5 | 2.0 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | \|1 − H\| | 0 | 0.441 | 0.881 | 1.323 | 1.645 (peak) | 1.564 | 1.353 | 1.112 | 1.038 | 1.008 | 1.003 | 1.000 |

  **Motion near 0.43 Hz is amplified up to 1.65 times.** The causal
  gravity estimate lags the signal by about 3.5 slots (0.71 s) at
  0.05-0.1 Hz (group delay 0.79 s at 0.2 Hz and 1.07 s at 0.43 Hz). So a
  slow orientation change leaks into the dynamic signal (roughly
  2πf · 0.71 s of a slow component at low f), and near 0.43 Hz the lagging
  estimate is partly in antiphase with the signal, so subtracting it adds
  to the motion. The gain is 1 at about 0.23 Hz. Content between about
  0.23 and 1.26 Hz reads high (table), by more than 1.1 times from about
  0.25 to 0.8 Hz; content below about 0.23 Hz is underestimated. The gain is within
  1 % of 1 only above about 1.26 Hz, which covers the step-frequency
  content of walking (about 1.5-2 Hz); stride-frequency components near
  0.8-1 Hz read 4-11 % high.

**Implications** [PROVISIONAL - NEEDS VALIDATION]:

- **Slow sway and slow movement** between about 0.25 and 0.8 Hz are
  amplified by more than 1.1 times, up to 1.65 times near 0.43 Hz.
- **Postural transitions and device orientation changes**: a tilt leaks
  into dynamic SMA as apparent movement. One 90° tilt adds about 1.7 g·s
  over about 6 s, about 170 mg to the 10 s epoch that holds it, comparable
  to a 0.3 g movement (tilt rows in [evidence.md](evidence.md), "SMA
  candidates" and "SMA gravity filter").
- **Low-intensity movement**: where much of its content lies between about
  0.25 and 0.8 Hz it reads high (up to 1.65 times); content below about
  0.23 Hz is underestimated; slow orientation changes add apparent movement. So
  the frequency mix, not only the intensity, sets the value.
- **Smartphone placement** (pocket, hand, bag, table) changes both the
  split over the axes and the low-frequency content; SMA is not rotation
  invariant (row "Orientation").
- **Digital psychiatry**: sedentary and low-activity periods, and
  possibly psychomotor slowing, may carry much of their content in this
  band (not established). Do not over-interpret small SMA differences
  there; prefer within-person comparisons with the same placement, and
  report the sensitivity against `sma_demeaned_uniform_5hz`.

**Settling.** 30 slots (6.0 s at 5 Hz) by the pole rule of section
"Filters". Cross-checks: the low-pass's zero-state step response is within
1e-3 of 1 from slot 29, and the tail of the dynamic path's impulse response
holds less than 1e-3 of its L1 norm from slot 29, so the rule is
conservative against both; the absolute worst-case bound (section
"Filters") is below 1e-3 from slot 30, exactly the rule. It is an
engineering result, not a published minimum:
settling-zone values are computable but not considered reliable, and are
not averaged (`filter_settling`).

**Not validated.** No source tests SMA at 5 Hz, and this filter has not
been validated empirically on 5 Hz smartphone data: a documented
limitation, not a blocker [PROVISIONAL - NEEDS VALIDATION].

### SMA: primary sources

**What the primary sources define.** Karantonis 2006
(IEEE Trans Inf Technol Biomed 10:156, Eq. 1, p.158) and Mathie's 2003 UNSW
thesis (doi:10.26190/unsworks/17012, Eq. 5.20, p.173) define the
normalised signal magnitude area SMA = (1/t)(∫\|x\| dt + ∫\|y\| dt +
∫\|z\| dt) of the body (gravity-removed) components: one absolute value
per axis, summed over three axes, averaged over the window t; neither the
vector magnitude nor gravity-included axes enter. With uniform samples
this is (1/N) Σ_i Σ_k \|a_ik\| (the rectangle rule), the form used here.
Bouten 1997 (IEEE Trans Biomed Eng 44:136, Eq. 4) defines the integral
IMA_tot = Σ_k ∫\|a_k\| dt over T = 1 min, with no division by T, on signals
high-passed at 0.11 Hz in analogue hardware; it never says "SMA", and that
its high-pass removes gravity is an inference. So SMA is
IMA_tot / T: the sources share the outer formula and differ in how the
body component is obtained.

| Item | Karantonis 2006 | Mathie 2003 thesis | Bouten 1997 |
|---|---|---|---|
| Body component | signal minus a low-pass | signal minus a low-pass | analogue high-pass |
| Filter | elliptic, order 3, "0.25 Hz", 0.01 dB ripple, −100 dB stop band | custom FIR, taps not published | 0.11 Hz, about first order [INF] |
| Cut-off meaning | passband edge [INF]; −3 dB near 0.47 Hz at 45 Hz (0.46 Hz in the 5 Hz redesign) | −3 dB at 0.25 Hz | not stated |
| Phase | causal [INF: on-device, per sample] | causal kernel; single pass not shown [UNVERIFIED - NEEDS SOURCE CHECK] | causal (analogue) [INF] |
| Initial state, settling | not stated | not stated | continuous |
| Median pre-filter | 3 samples, first | n samples (13 at the headline setting) | none |
| Rate, band | 45 Hz, no anti-alias filter | 45 Hz effective, 50 Hz RC filter [UNVERIFIED - NEEDS SOURCE CHECK] | 100 Hz after a 20 Hz low-pass |
| Window, units | 1 s; g | 0.8 s and others; g | 1 min; counts·min⁻¹ |
| Placement, validation | belt at the right anterior iliac crest; 6 adults, lab | waist; 26 adults, lab | low back; 13 men, respiration chamber |

- **A citation error.** A secondary source (Sensors 2015;15(5):10734,
  PMC4482003, Eq. 7) cites a 0.2 Hz elliptic filter to Karantonis, who
  specifies 0.25 Hz. Lugade 2014 (Med Eng Phys 36:169) gives
  Karantonis's elliptic specification but calls it zero-phase, which no
  primary source does.
- **Not read.** Mathie et al. 2003 (Med Biol Eng Comput 41:296; publisher
  paywall) and Khan et al. 2010 (IEEE Trans Inf Technol Biomed 14:1166;
  sign-in required) were not read, and nothing here states or infers their
  content [UNVERIFIED - NEEDS SOURCE CHECK]. Mathie 2004 (Med Biol Eng
  Comput 42:679) has no SMA equation [UNVERIFIED - NEEDS SOURCE CHECK: read
  from a copy not yet confirmed against the publisher's PDF].
- **No 5 Hz source.** Every source integrates up to about 20-22 Hz, so its
  values, its thresholds (0.135 g and 0.1575 g; Karantonis's is not printed
  and reads 0.14-0.17 g off Fig. 6 [UNVERIFIED - NEEDS SOURCE CHECK]) and
  Bouten's counts·min⁻¹ regressions do not transfer [PROVISIONAL - NEEDS
  VALIDATION].
- **Orientation.** No definition is rotation invariant (row "Orientation"
  above), so source values are tied to their mounting.

Historical Cortex has no SMA.

| Candidate | Per epoch, uniform samples | Units | Gravity | Lineage | Behaviour | Status here |
|---|---|---|---|---|---|---|
| Raw | (1/N) Σ_i Σ_k \|a_ik\| | mg | included | none citable | 1000-1732 mg at rest, set by orientation | not shipped |
| Demeaned | (1/N) Σ_i ‖a_i − ā‖₁ | mg | epoch mean | no primary source | epoch-length dependent; posture changes count | `sma_demeaned_uniform_5hz`, sensitivity |
| Dynamic | (1/N) Σ_i ‖a_i − ĝ_i‖₁ | mg | low-pass estimate per segment | Karantonis 2006; Mathie 2003 thesis | 0 at rest; additive; settling NA | `sma_dynamic_uniform_5hz`, primary |
| Time-integrated | Σ_i ‖·‖₁ Δt | g·s | any | Bouten 1997 IMA_tot; Mathie 2004's area per second [UNVERIFIED - NEEDS SOURCE CHECK] | scales with window length | not shipped |
| Sample sum | Σ_i ‖·‖₁ | g·samples | any | none | scales with the rate | not shipped |

**Choice of gravity filter (F16).** Karantonis's elliptic specification,
redesigned at 5 Hz: the only primary source that names SMA and fully
specifies its gravity filter (the thesis FIR taps are not published). The
alternatives evaluated and not shipped, with reasons, are in
[decisions.md](decisions.md) (Features); comparison:
[evidence.md](evidence.md), "SMA gravity filter". `sma_demeaned_uniform_5hz` stays
the sensitivity variant and is never substituted when `sma_dynamic_uniform_5hz` is
NA; the raw, time-integrated and sample-sum forms and every threshold stay
out.

## Rate, sampling and comparability

Neither representation makes values comparable across sampling rates,
devices or timestamp patterns. Native features take the samples as
delivered; canonical features share a 200 ms time base, not a frequency
response. Compare values within one rate regime (the segment's `nominal_hz`
and grid path), or show agreement before pooling. The numbers below are
synthetic ([evidence.md](evidence.md), "Features" and
"Cross-frequency review"): they show a mechanism and its size, not how a
real phone behaves.

- **Native** (`jerk_native_5hz`, `vector_magnitude_native_5hz`, `enmo_native_5hz`; sensitivity
  `jerk_all_pairs_native_5hz`, `mad_native_5hz`). No package filter or
  interpolation, so none of the grid's losses below. They keep whatever the
  phone did before delivery (its filtering, decimation or aliasing, unknown
  for these apps), and they still depend on the rate through folding,
  sampling phase, noise and row weighting.
- **Canonical** (`hpfvm_uniform_5hz`, `sma_dynamic_uniform_5hz`, secondary `mad_uniform_5hz`;
  sensitivity `enmo_uniform_5hz`, `sma_demeaned_uniform_5hz`). One 5 Hz series per segment:

| Source rate | Grid path | 0-2.0 Hz | 2.0-2.5 Hz | Above 2.5 Hz |
|---|---|---|---|---|
| 4.5-5.5 Hz | slot: nearest sample, no filter | as delivered | as delivered | folded into 0-2.5 Hz by the phone |
| above 5.5 Hz | anti-alias: linear working grid, then the FIR | kept on aligned stamps; interpolation loss otherwise | 0.93, 0.68, 0.32 and 0.07 of the amplitude at 2.1, 2.2, 2.3 and 2.4 Hz | removed, except what the phone folded below 2.5 Hz |

The rules:

- **Best case.** With stamps on the 200 ms grid and content below 2 Hz away
  from the phase-locked frequencies below, every grid feature agrees across
  5-100 Hz within 0.2 % (test
  `test_grid_features_agree_across_rates_on_aligned_stamps`). Real stamps
  are rarely aligned.
- **Band edge and folding.** Fast movement reads differently by path,
  `available` throughout: a 2.8 Hz gait-like pulse train keeps its grid MAD
  at 5 Hz, loses most of it at 10 Hz and nearly all from 25 Hz up, while
  native MAD is the same at every rate ([evidence.md](evidence.md); tones:
  test `test_grid_band_edge_depends_on_the_path`); even at
  walking step rates the anti-alias path removes the impact harmonics. On
  native 5 Hz rows and the slot path, content above 2.5 Hz is folded, not
  lost; content near 5 Hz folds to near 0 Hz, where the epoch mean partly
  removes it from MAD (evidence.md, Folding) and HPFVM removes it. VM, \|·\| and max(·, 0) after the
  anti-alias filter create content above 2.5 Hz again: slot means are
  unaffected, and the two filters see it folded.
- **Interpolation (anti-alias path).** Linear interpolation onto the
  working grid (period 200/q ms, q = max(2, ceil(f/5)), f_w = 5q Hz) loses
  amplitude unless the stamps fall on it. For stamps a share α of the
  working period off, the gain is √((1 − α)² + α² + 2α(1 − α)
  cos(2πf/f_w)), worst at α = 1/2 (cos(πf/f_w)): for 1.8 Hz −15.6 % at
  10 Hz, −2.5 % at 25 Hz and −0.6 % at 50 Hz (test
  `test_offset_stamps_lose_amplitude_by_interpolation`). Every grid feature
  loses alike. Sources between 5.5 and 10 Hz, other than 10 Hz, lose more,
  because the working grid does not match their samples; a clock 0.1-0.2 %
  off its rate bin sweeps α, so grid values swing from epoch to epoch; random
  jitter loses less than the worst case.
- **Slot path (4.5-5.5 Hz).** Each slot takes its nearest sample, up to
  ±100 ms away and possibly from the neighbouring epoch, so grid and native
  values of one epoch differ unless stamps are slot-exact (tests
  `test_snapping_moves_a_sample_across_an_epoch_edge`,
  `test_missing_samples_slot_exact`). Below 5 Hz some slots are
  interpolated and still count as supported; above 5 Hz some samples win no
  slot.
- **Gap-filled slots.** Linear interpolation inside holes of up to 1 s
  shrinks excursions. In the default mode gap-filled slots are not averaged,
  but they feed the HPFVM and SMA filters and, on the anti-alias path, the
  FIR of their neighbours (section "Input representations"). Under
  `include_gap_filled` they are averaged too, which lowers MAD, ENMO and
  HPFVM by a few percent at 10-20 % gap-filled slots in synthetic walking.
- **Sampling phase.** A sampler sees a movement that repeats at a simple
  fraction of its rate at only a few points of the cycle in each epoch.
  This holds for native rows at their own rate and for the grid at every
  source rate, since the grid samples at 5 Hz. At 5 Hz the fractions
  include 1.0, 1.25, 1.67, 2.0 and 2.5 Hz; 100, 120 and 150 steps per minute
  are 1.67, 2.0 and 2.5 Hz. The average over many epochs is close to the
  true value; a single epoch is not (with sharp step impacts at native
  5 Hz, off by a factor of 2 or more either way). Every feature follows
  this rule.
- **Noise floor.** Sensor noise sets a floor in every feature, and how it
  changes with the rate depends on the device's noise model, which is
  unknown. With a fixed per-sample SD the native floor stays, and the grid
  floor equals it on the slot path and falls with the rate on the
  anti-alias path, which keeps only the 0-2.25 Hz share of the noise; with
  a fixed noise density (SD growing as √fs) the grid floor stays and native
  MAD and ENMO grow ([evidence.md](evidence.md), "Noise floor"; test
  `test_noise_floor_depends_on_the_noise_model`).
  HPFVM and dynamic SMA follow grid MAD.
- **Row weighting.** Native VM, ENMO and MAD are unweighted means over rows
  (the published per-sample form; ENMO stays truncated per sample). Where
  rows are denser in part of an epoch, that part dominates: an epoch half
  still at 50 Hz and half moving at 5 Hz reads native MAD and ENMO at about
  a fifth of their time-weighted values (test
  `test_native_means_weigh_rows_not_time`). Uniform jitter without such
  clustering does not bias them. Grid means count 200 ms slots, so they are
  close to time-weighted; jerk is time-weighted by definition. Such epochs
  show in the joined quality columns (an uncertain run, intervals bridging
  missing samples), not on the native feature row. Native MAD of few rows
  also reads slightly low ([evidence.md](evidence.md), "Row weighting").

**What this means for use.**

- Native ENMO, the primary ENMO, avoids the attenuation that this package's
  interpolation and anti-alias filter add. It is not rate invariant: phone
  filtering, folding, sampling phase, noise, row weighting, calibration and
  placement still enter.
- `mad_uniform_5hz` (secondary, the standard MAD) and `mad_native_5hz` (sensitivity)
  are not interchangeable: they differ by band, interpolation, phase and
  weighting, by amounts that depend on the signal. A difference between
  them is a diagnostic, not a correction.
- Stratify or adjust by `nominal_hz` and grid path whenever records of
  different rates are compared or pooled, and test agreement where both are
  available. The rate changes epoch-to-epoch variability, not only the
  level.
- Thresholds, classifiers and energy-expenditure models built at one rate,
  or published at 20-100 Hz, do not transfer automatically to another rate
  [PROVISIONAL - NEEDS VALIDATION]. On the grid above 5.5 Hz, fast stepping
  can read near zero while `available`.

## Limitations

- **Synthetic only.** Every check is on synthetic signals; nothing shows
  validity for activity, intensity or energy expenditure.
- **The 5 Hz band.** Grid features are 0-2.5 Hz analogues of metrics
  published at 20-100 Hz; no source tests 5 Hz.
- **Rate.** No feature is comparable across rates by construction, native
  or canonical: band, folding, interpolation, sampling phase, noise floor
  and row weighting differ by rate and device (section "Rate, sampling and
  comparability"). Jerk depends on the rate most.
- **Interpolation.** Offset timestamps lose pass-band amplitude, most
  at 10 Hz; nearest-slot moves change epoch membership at 5 Hz; timing
  jitter alone makes gap-filled slots, and interpolated input reaches
  neighbouring supported values through the filters (sections "Input
  representations" and "Rate, sampling and comparability").
- **Delivery timestamps.** Unverified event or arrival times; jerk is
  directly affected (section "Jerk").
- **Uncalibrated phones.** VM, MAD, ENMO and HPFVM inherit offsets and
  gains; ENMO most (section "ENMO").
- **Orientation.** SMA depends on orientation by up to √3.
- **Settling.** HPFVM loses 14.6 s and dynamic SMA 6.0 s at the start of
  every segment, more on the anti-alias path; short segments give no value.
- **Dynamic SMA at low frequencies.** Content between about 0.25 and
  0.8 Hz is amplified by more than 1.1 times (up to 1.65 times near
  0.43 Hz), content below about 0.23 Hz is attenuated, and a tilt leaks in
  as apparent movement for about 6 s; the filter is not validated at 5 Hz
  (section "SMA").
- **Second devices** (a provisional limitation; preprocessing.md 2).
  Same-millisecond values of two devices enter no feature, but the unshared
  rows of an undetected second device mix into every native feature (a
  jerk pair between the devices reads their difference as movement); the
  size of the mixing has not been measured for features.
- **MAD is unvalidated at 5 Hz** (section "MAD"); so is every other
  feature here for intensity or energy expenditure.
- **First limitation only.** An epoch can be `partial` and `gap_filled` at
  once; only the first reason is stored.
- **Carrying.** Features describe the phone's motion. Whether the phone is
  carried is not detected (no stillness or non-wear rule), so low or zero
  values while the phone is set down are indistinguishable from a still
  participant; interpret low-activity epochs with that in mind.
