# Accelerometer data quality

For epoch coverage and gap onsets, use [`acc_missingness(q.epochs)`](intensity.md#missingness).

This reference defines the metrics, denominators and interpretation of the
accelerometer data-quality tables. Column meanings: the schema YAMLs
`acc_quality_epoch`, `acc_quality_day`, `acc_quality_hist` and
`acc_quality_record` in `src/cortex2_engine/schema_specs/`; preprocessing
rules: [preprocessing.md](preprocessing.md); measurements:
[evidence.md](evidence.md); decisions (ids such as L22):
[decisions.md](decisions.md).

The quality module adds no preprocessing. It reads the outputs of one
`preprocess` call and its `grid_5hz` table, and never re-derives runs,
segments, validity, feature eligibility or grid provenance. Nothing here
infers non-wear, sleep, stillness or malfunction, scores a record or decides
eligibility: it counts the eligibility preprocessing stored
(`segment_id >= 0`, preprocessing.md 5).

## Headline measures

Seven measures, kept apart (L22). Each is derived after
summing (section 4; formulas in `acc_quality_epoch.yaml` `derived:`), and NA
is never 0.

| # | Measure | Name | What it is |
|---|---|---|---|
| 1 | Native completeness within rate-known recording intervals | `native_completeness_rate_known` | `Vb / Xm`: valid samples over run time at each run's observed rate (level 3). Conditional: never whole-window completeness. |
| 2 | Native completeness under a verified protocol | `native_completeness_verified` | `n_native_valid / (ms_in_window x f / 1000)`, only with a `verified_*` rate (levels 1-2). |
| 3 | Estimated completeness under an assumed protocol | `native_completeness_assumed` | Same formula, only with an `assumed` rate (level 4); labelled "estimated, assumed rate". |
| 4 | Canonical observation-supported coverage | `canonical_coverage` | Supported grid slots over the slots of the whole window (section 5). |
| 5 | Rate-known share | `rate_known_share` | The share of the window whose rate is known at the levels in force: 1 with a verified rate, else `observed_rate_share`. |
| 6 | Rate-unknown duration | `ms_rate_unknown` | ms with no rate (level 5): `ms_run_rate_unknown + ms_gap_rate_unknown`; 0 with a verified rate. |
| 7 | Missing and unavailable duration | `ms_grid_missing`, `ms_grid_unavailable` | Missing grid slots x 200 ms, and the part of them with no grid possible (`grid_unavailable_reason`). |

Measure 1 is always shown beside 4 and 5, and beside its feature-eligible
variant `feature_eligible_completeness_rate_known` (section 4). It is
conditional on rate-established intervals (stable runs, level 3): how
complete delivery was while such a run was recording, never how much of
the window was recorded. A window with one complete minute of recording in
an hour gives 1. The window-wide measures are `canonical_coverage` (4) and
`rate_known_share` (5), with `ms_rate_unknown` (6) and the missing and
unavailable duration (7); an undefined ratio is NA, never 0. A measured rate
just under 5 Hz is an observed rate (level 3), never evidence of a verified
5 Hz protocol (levels 1-2, section 3).

Additional diagnostics: `observed_rate_share` and `ms_rate_unobserved`
(level 3 only); `native_completeness_rate_bin` with `shortfall_clock`
(relative to the nominal rate bin, inferred, level 4);
`native_completeness_rate_uncertain` (estimated from the record);
`ms_rate_uncertain`; `ms_silence`; the shortfall parts; the invalid
classes; intervals bridging missing samples; the histograms; calibration;
and the `*_midpoint_carry` sensitivity measures.

**Partitioning and aggregation.** The seven `ms_*` time states partition the window
(every epoch, day and record); `observed_rate_share` and
`ms_rate_unobserved / ms_in_window` add to 1; the grid categories plus
missing partition the expected slots; and the shortfall parts partition the
shortfall. With no external rate and no carry, `observed_rate_share`,
`ms_rate_uncertain`, `ms_rate_unknown` and `ms_multi_source` (each over
`ms_in_window`) add to 1, so 1 - `rate_known_share` is not the rate-unknown
share: it also holds level-4 (uncertain) and multi-source time. Nothing else
is a partition: completeness ratios of different denominators never add.

## API

```python
from cortex2_engine.accelerometer import grid_5hz, preprocess, quality_tables

res = preprocess(df, window=(start_ms, end_ms))
grid = grid_5hz(res.native, res.segments)
q = quality_tables(res, grid, epoch_ms=10_000, tz_name="America/New_York",
                   day_boundary_local="04:00",
                   expected_rate_hz=None,          # one rate for the window, from outside
                   expected_rate_provenance=None,  # verified_protocol | verified_device | assumed
                   expected_rate_reference=None,   # required for verified_*
                   gap_carry="none")               # "midpoint": the sensitivity analysis
q.epochs, q.days, q.histograms, q.record, q.report
```

- **File mode.** `read_preprocess_outputs({"native": ..., "runs": ...,
  "segments": ..., "grid": ...}, native_columns=quality.NATIVE_COLUMNS,
  grid_columns=quality.GRID_COLUMNS)` (in `pipeline.py`) checks the four
  footers (preprocessing.md, API), then reads the columns the quality pass
  uses, one row group at a time. The report is the native file's footer.
  The output equals memory mode.
- **Settings** (window, window source, epoch, zone, boundary, daily status,
  `expected_rate_hz` with `expected_rate_provenance` and
  `expected_rate_reference`, `gap_carry`) and the constants, including the
  histogram edges, are in `q.report`, for the table footers. They are not
  table columns. The report also carries:
  - the preprocess run identity (`run_id`, `input_sha256`, `config_hash`,
    `code_version`; preprocessing.md, API);
  - `quality_code_version`, the `quality.QUALITY_CODE_VERSION` of the code
    that made these tables, incremented manually when the quality tables change for
    the same inputs and settings (`code_version` is that of the preprocess
    run, `pipeline.CODE_VERSION`, which also covers
    `grid_5hz`: a grid made by newer code from older preprocess outputs is
    not detected);
  - `quality_config_hash`, a hash of the settings, the constants and
    `quality_code_version`, so tables made under another gap policy, rate
    provenance or quality code are never joined;
  - `exclude_ambiguous_zero`, the eligibility rule behind the eligible
    counts (already in `config_hash`);
  - `max_gap_ms`, the hole/silence line (section 3), and
    `max_gap_ms_is_default` (true only for the default 1,000 ms, D3). A
    non-default value is reported, not rejected;
  - `n_native_same_ms_conflict` and `same_ms_conflict_share` (of native
    rows): milliseconds with two or more distinct values, left unresolved
    (`source_ambiguous`, or `multi_source` where that applies;
    preprocessing.md 1). A high share is the main sign
    of two devices on one phase (Limitations).

  Later tables check the run identity and `quality_config_hash`.
  The four tables carry the run id in `attrs`, so `write_table` writes them
  only with their own report.
- **Checks**, `ValueError` in this order:
  - The arguments: `epoch_ms` not a whole multiple of 200 ms, or above 1 h;
    a boundary that is not `HH:MM`; an expected rate that is not a number
    greater than 0; a rate without a provenance, or a provenance or
    reference without a rate; an unknown provenance; a `verified_*` rate
    without a non-empty reference; a `gap_carry` other than `none` or
    `midpoint`.
  - Inputs from different calls: `pipeline.check_preprocess_outputs`
    (shared with features; preprocessing.md, API, Run identity) checks the
    run identity, then the structure and counts, then each segment's grid
    span; the full list is its Raises section.
  - The zone and days, which need the window: an unknown zone (`TypeError`
    for a zone that is not a string); a day start inside the window that is
    not a multiple of `epoch_ms` (the message names the local day start,
    zone, boundary and remedy; section 1); a zero-length rule-A day.
  - After the row passes, quality only: the per-reason counts,
    Σ `n_native_ambiguous_zero` against the report's `zero.n_valid` and
    Σ `runs.n_observed` against the timeline rows.

- **Expected rate** (L22): only the caller's `expected_rate_hz`, with its
  provenance; without one the footer provenance is `none`. Device metadata
  (`declared_sampling_hz`) is never read for it: it is a declaration, not a
  verification. It never sets the denominator of measures 1-3 or the
  rate-known share, but, like a borrowed rate, it can give a `too_short` run
  its nominal rate, which measures 4, 6 and 7 follow (Limitations). A caller who has verified a rate passes
  it with `verified_protocol` or `verified_device` and the document as
  `expected_rate_reference`. A rate nobody has verified, such as a
  protocol's nominal 5 Hz, is `assumed`; neither the record's own measured
  rate nor app source code makes it verified.
- **Cost.** Two chunked row passes (native, grid) and O(runs + segments)
  interval sums; no sorting or conversion is performed. Native chunks are cut at
  multiples of `UNIT_BLOCK_MS`, so only the last eligible row carries across a
  chunk boundary. Memory is O(epochs) besides the inputs and one chunk, so small
  epochs over long windows need a matching memory budget; the histograms are
  sparse. Measured costs: [evidence.md](evidence.md) (Cost).

## 1. Time base

**Window.** `W = [window_start_ms, window_end_ms)` of the preprocess report,
explicit or inferred. It is never trimmed, widened or re-inferred. Partial
epochs and days keep their clipped length as denominator and are never
scaled up. Grid rows outside W (slot rounding at an inferred window's ends)
are counted only in `acc_quality_record.n_grid_rows_outside_window`.

**Epochs.** Half-open UTC epochs `[kE, (k + 1)E)`, from `floor(ws / E)` to
`ceil(we / E) - 1`. Every epoch that overlaps W has a row, empty or not.
Because E is a multiple of 200 ms, a grid slot never straddles two epochs.
Default E = 10 s.

**Days (rule A).** Day D is `[S(D), S(D + 1))` in an explicit IANA zone,
clipped to W. `S(D)` is the first instant of wall time `D boundary`: the
first one (fold 0) when the wall time repeats, and the transition instant
when it is skipped. Days have their real length. With the default boundary
04:00, a transition between 00:00 and 03:59 lies in the day labelled with
the previous date. Days are exact unions of epochs, since every day start
strictly inside W must be a multiple of E (L26); their values are epoch
sums. The days are those
holding an instant of `[ws, we - 1]`, so a window that ends exactly on a day
start adds no empty day (L9). With no zone (`tz_name=None`) there are no day
rows and `daily_status = deferred_unknown_timezone`. The helper
`day_starts_utc_ms` is the implementation of this rule in this package; it never
uses the machine's zone.

| Zone, boundary | Local date | UTC start to end | Length |
|---|---|---|---|
| America/New_York, 04:00 | 2023-03-11 | 03-11 09:00 to 03-12 08:00 | 23 h (8,280 epochs of 10 s) |
| America/New_York, 04:00 | 2023-11-04 | 11-04 08:00 to 11-05 09:00 | 25 h (9,000 epochs) |
| America/New_York, 02:30 | 2024-03-09, 2024-03-10 | 03-09 07:30 to 03-10 07:00 to 03-11 06:30 | 23.5 h + 23.5 h (02:30 skipped on 03-10: that day starts at the transition, 03:00 EDT) |
| America/New_York, 01:30 | 2023-11-05 | 11-05 05:30 to 11-06 06:30 | 25 h (01:30 repeats: the first instant) |
| Australia/Lord_Howe, 04:00 | 2024-04-06; 2024-10-05 | | 24.5 h; 23.5 h (30-minute shift) |
| Pacific/Apia, 04:00 | 2011-12-29, 2011-12-30 | 12-29 14:00 to 12-30 10:00 to 12-30 14:00 | 20 h + 4 h (12-30 was skipped) |
| Pacific/Apia, 00:00 | 2011-12-30 | | zero length: refused |
| Australia/Lord_Howe, 02:15 | 2024-10-05, 2024-10-06 | 10-04 15:45 to 10-05 15:30 to 10-06 15:15 | 23.75 h + 23.75 h (02:15 skipped on 10-06: that day starts at the transition, 02:00 standard time) |

**The restriction (L26).** No epoch straddles a day:
every rule-A day start strictly inside W must be a multiple of E, or
`quality_tables` raises an error. A start at or outside the window edges is clipped
and harmless. So the restriction never leaves a boundary inside an epoch,
and nothing is assigned wholly to the wrong day.
- Every IANA offset and transition from 1990 to 2040 is a whole minute, so
  any E that divides 60,000 ms (5, 6 and 10 s, for example) works in
  every zone with any `HH:MM` boundary, through non-hour offsets
  (Kathmandu +5:45, Kolkata +5:30, St John's -3:30), DST, Lord Howe's 30
  min shift, and partial first and last epochs and days
  (`test_days_exact_at_minute_divisor_epochs`).
- E = 7 s never divides a day (86,400,000 mod 7,000 ≠ 0) and is rejected
  once a day start falls inside W. Longer E fail where the local day start
  is off their grid: 30 min and 1 h in Kathmandu, 1 h in Kolkata, 1 h in
  Lord Howe winter (+10:30). 15 min, 30 min and 1 h work in whole-hour
  zones. There is no up-front "E divides 60,000" rule, since it would reject
  those valid cases.
- The error names the local day start, the zone and the boundary, and the
  remedy: an `epoch_ms` that divides 60,000, or `tz_name=None`.
- Day sums equal epoch sums even when an epoch is put in the wrong day, so
  the tests also check each day on its own: its states sum to its clipped
  length, and its native rows and grid slots match counts made from the
  timestamps (`assert_days_clipped`).

## 2. Rate classes and run support

Each rate run (`acc_runs`) is in one class (L2):

- **binned:** `rate_fit == binned` and not `rate_unstable`. Its measured
  rate `rate_measured_hz` is the observed rate (level 3, section 3) behind
  the headline; its bin `rate_bin_hz`, an integer used exactly, sets the
  support and the bin-relative diagnostic (level 4).
- **rate unknown:** `rate_source == none`.
- **uncertain:** everything else: `irregular`, `off_bin`, `too_short` with
  a run, neighbour or declared rate, and binned runs with `rate_unstable`;
  rate f = `rate_nominal_hz`, "estimated from the record" (level 4).

**Support.** Run r covers `[start_r - h_r, end_r + h_r)` with
`h = max(rint(500 / f), 1)` ms (f the bin or the nominal rate), exact for every bin (100, 50, 25, 20, 10
and 5 ms); a rate-unknown run covers `[start_r, end_r + 1)` (R4). Two
consecutive runs of one recording segment meet at
`m = (end_r + start_{r+1} + 1) // 2`, so a short hole is run time with a
shortfall, and both end samples stay in their own runs (rounding up: with
an odd sum, rounding down would leave the end sample of run r outside its
support). Runs of different
recording segments are cut at m only where their supports overlap. Supports
are disjoint and clipped to W.

A run's rate class describes the denominator, not its values: uncertain and
rate-unknown rows keep their values, validity and feature eligibility.
Rate uncertainty is neither absence nor inactivity; which features each run
class supports is in features.md (Availability and reasons).

## 3. Time states and the gap policy

**Rate hierarchy (L22).** An expected rate comes from
one of five levels; a measure says which it uses.

| Level | Source | Here |
|---|---|---|
| 1 | Verified study protocol | `expected_rate_provenance = verified_protocol`, with a reference |
| 2 | Verified device or acquisition configuration | `verified_device`, with a reference |
| 3 | A stable observed rate within an identified run | binned, stable runs (`run_binned`), at each run's measured rate (`Xm`) |
| 4 | An inferred, declared or assumed rate, reported separately | the nominal rate bin of a binned run (`Xr`, L23); uncertain runs' nominal rates, borrowed (`too_short`, `neighbour_segment`) and declared (`declared`) rates included; `assumed` |
| 5 | Unknown | rate-unknown runs and silence; footer provenance `none` with no rate passed |

A level-4 rate is never pooled with level 3. Measures 1-3 and the rate-known
share use levels 1-3 only. Canonical coverage, the missing and unavailable
duration and `ms_rate_unknown` follow the run classes and the grid, so they
can rest on a `too_short` run's level-4 rate, borrowed or declared
(Limitations). One external rate covers the whole window (per-interval rates
are not supported).

Every in-window millisecond is in exactly one of seven states; the first
that holds wins. Each is an int32 ms column per epoch, and the seven sum to
the epoch's in-window length.

| State | Time | Native expected rate |
|---|---|---|
| `multi_source` | union of `[start_ms, end_ms + 1)` of the `multi_source_window` events (R5) | none |
| `run_binned` | binned-run support | measured (level 3); the bin (level 4) |
| `run_uncertain` | uncertain-run support | nominal, estimated (level 4) |
| `run_rate_unknown` | rate-unknown run support | none |
| `gap_carried` | midpoint sensitivity only: silence carried from a binned run | that run's bin |
| `gap_carried_uncertain` | midpoint sensitivity only: silence carried from an uncertain run | that run's nominal rate, estimated |
| `gap_rate_unknown` | silence (all of it with no carry) | none |

**No carry is primary (L22).** With `gap_carry = "none"` (default) every
silence is `gap_rate_unknown`: a neighbour's rate is never carried across
it, and gap time enters a denominator only through a verified rate (levels
1-2, measure 2). The two carried states, their row counts and
`native_expected_gap_x1000` are then 0; `ms_silence` is the same under
both policies, so zero carried columns never read as "no gaps".

**`max_gap_ms` is the hole/silence line (L22).** A hole up to `max_gap_ms`
(1,000 ms, D3) between two samples does not split the recording segment, so
it lies inside its run's support and is counted at that run's observed rate:
this is level 3, a stable observed rate within an identified run, not a
carry across silence. A longer hole splits the segment and is silence. No
other cap exists. The footer records `max_gap_ms` and
`max_gap_ms_is_default`. At the line the rate-known denominator jumps by
about `(gap - P) x f` samples (fixture E below: 4 samples at 5 Hz between
holes of 1,000 and 1,001 ms).

**Midpoint carry, the sensitivity (L1).** With
`gap_carry = "midpoint"` silence between two pieces is split at its midpoint
`(a + b) // 2`, and each half takes the class and rate of the piece beside
it; silence at a window end is carried from the one piece beside it; there is
no duration cap. Pinned reference digests of every shared column guard it
(`test_midpoint_reproduces_reference_digests`). Its measures are named
`*_midpoint_carry` and are NA under no carry. Known effect: a short rate-unknown or uncertain run inside a long silence
(one stray sample is enough) takes the half of the silence on each side out
of the carried denominator; in a 20 h silence between two 60 s runs at
5 Hz, one stray sample halves the carried share (1.0 to 0.50) and about
doubles the carried completeness (`test_stray_sample_in_long_silence`).
Under no carry the same sample changes nothing but 1 ms of silence.

**What each policy measures.** Three policies, compared and not ranked
(`test_rate_policy_fixtures`):

| Policy | Denominator | The completeness figure then means | Rate-known share |
|---|---|---|---|
| P: `gap_carry = none`, no rate (primary) | `Xm`, run time at the observed rate | delivery while a stable run was recording; silence is reported apart as `ms_silence` and `ms_rate_unknown` | the observed share: run time over the window |
| M: `gap_carry = midpoint` (sensitivity) | `Xr + Xg`, run time and carried silence at the bins | delivery as if each neighbouring rate had held through the silence; one stray sample moves it | about 1 whenever every silence has a binned neighbour |
| A: `none` with an assumed 5 Hz | `ms_in_window x 5 / 1000`, the whole window | delivery against a protocol nobody verified; only as good as the assumption | the observed share (an assumed rate is level 4) |

Native rows are counted by the state of their timestamp (L3). Rows off the
rate timeline (non-finite, multi-source, excluded batch rows) can lie in
gap or multi-source time; valid rows always lie in run or multi-source
time.

## 4. Native measures

Additive storage: integer counts and ms, int64 expected samples x 1000, and
float64 sums. Day and record values are sums of epochs; every ratio is
formed after summing. A zero denominator gives NA, "unavailable", never 0.
**Conditional completeness is never whole-interval completeness.** Empty
epochs keep their window-based denominators (50 grid slots per 10 s; time x
f for measures 2 and 3), and expected grid counts stay window-based. The
conditional measure is NA in an epoch with no binned-run time, never 0; an
epoch that holds only the P/2 support sliver beside a run's end sample
reads 0 (Limitations, epoch-edge noise).

Symbols: `Xm = native_expected_measured`,
`Xr = native_expected_run_x1000 / 1000`,
`Xg = native_expected_gap_x1000 / 1000`, `Xu = native_expected_uncertain`,
`Vb = n_native_valid_binned`, `Eb = n_native_eligible_binned`,
`Rb = n_native_rows_run_binned`, f the footer's `expected_rate_hz`,
`Wms = ms_in_window`.

    Xm = Σ_binned |support ∩ epoch| x rate_measured_hz / 1000   (level 3)
    Xr = Σ_binned |support ∩ epoch| x rate_bin_hz / 1000        (exact; level 4)
    Xg = Σ |gap_carried ∩ epoch| x carried bin / 1000           (midpoint only)
    Xu = Σ |(run_uncertain ∪ gap_carried_uncertain) ∩ epoch| x nominal / 1000

| Measure | Expression |
|---|---|
| native completeness, rate known (headline 1, L23) | `Vb / Xm`; always beside `rate_known_share` and `canonical_coverage` |
| recording completeness, rate known (L3) | `Rb / Xm`, valid or not |
| relative to the nominal rate bin (inferred, level 4) | `Vb / Xr`, with the clock part `Xr - Xm` beside it |
| verified (headline 2) | `n_native_valid / (Wms x f / 1000)`, only with a `verified_*` provenance |
| assumed (headline 3) | the same, only with `assumed`; "estimated, assumed rate" |
| sample shortfall | `Xm - Vb` = delivery `Xm - Rb` + invalid `Rb - Vb` (signed), the invalid part split by `invalid_class` (L4) |
| shortfall against the bin | `Xr - Vb` = clock `Xr - Xm` + sample shortfall |
| rate deviation | `(Xm - Xr) / Xr`, time-weighted |
| completeness, rate uncertain | `n_native_valid_uncertain / Xu`, "estimated from the record" (level 4), never pooled with the rate-known measures |
| eligible variants (always shown beside) | `Eb / Xm`; `Eb / Xr`; `n_native_eligible / (Wms x f / 1000)` (verified, assumed); `n_native_eligible_uncertain / Xu` |
| eligible shortfall | `Xm - Eb` = sample shortfall + ambiguous-zero part `Vb - Eb` |
| observed-rate share; rate unobserved | `ms_run_binned / Wms`; `Wms - ms_run_binned` |
| rate-known share (headline 5) | 1 with a `verified_*` rate, else the observed share |
| rate-unknown duration (headline 6) | `ms_run_rate_unknown + ms_gap_rate_unknown`, 0 with a `verified_*` rate |
| rate-uncertain duration; silence | `ms_run_uncertain + ms_gap_carried_uncertain`; the three gap states |
| missing and unavailable duration (headline 7) | `n_grid_missing x 200`, of which `n_grid_unavailable x 200` (ms) |
| midpoint sensitivity (NA under no carry) | `Vb / (Xr + Xg)`; `(Rb + n_native_rows_gap_carried) / (Xr + Xg)`; share `(ms_run_binned + ms_gap_carried) / Wms`; carried shortfall `Xg` |
| observed rate | `(Rb + n_native_rows_run_uncertain) x 1000 / (ms_run_binned + ms_run_uncertain)` Hz; run-time weighted when pooled (L20) |

Batch rows whose values pass every check have reason `batch_timing`, class
source: they are never in an invalid-value class (L4).

**Why `Xm` (L23).** Level 3 is a stable *observed* rate within an
identified run. The snapped bin (5 Hz for a run measured at 4.95 Hz) is a
nominal rate, inferred, so it is level 4: `Vb / Xr` mixes a slow clock into
the delivery figure. Fixture I below: a 4.95 Hz clock gives 1.0008 against
`Xm` and 0.9908 against the bin, with a clock part of 5.9 samples.

**Resolution of `Xm`.** A binned run's measured rate is the median of its
whole-millisecond intervals (preprocessing.md 3), so a clock offset under
about 0.5 ms per period is not seen: ±0.25 % at 5 Hz, ±1.25 % at 25 Hz,
±2.5 % at 50 Hz and ±5 % at 100 Hz. Such a deviation reads as delivery
shortfall (or surplus), and `shortfall_clock` reads 0. Synthetic, no loss
or jitter: a 49.5 Hz clock reads 50 Hz and measure 1 reads 0.9905; 99 Hz
reads 100 Hz and 0.9902; 4.95 Hz (202 ms intervals) is resolved.

**Synthetic comparison of the three policies** (pinned in
`test_rate_policy_fixtures`, at most 1,200 rows each; not ranked).
Columns: P `native_completeness_rate_known` and `observed_rate_share`; M
`native_completeness_midpoint_carry` and its share; A
`native_completeness_assumed`. Canonical coverage, `ms_silence` and measure
1 are the same under all three in every fixture, and the epoch tables under
A equal those under P (`test_gap_policies_differ_only_in_silence`).

| Fixture | P | P share | M | M share | A |
|---|---|---|---|---|---|
| A: two 60 s runs at 5 Hz, 10 % loss, 2 h silence | 0.9038 | 0.0163 | 0.0148 | 1.000 | 0.0148 |
| B: A + one stray sample | 0.9038 | 0.0163 | 0.0290 | 0.508 | 0.0148 |
| C: A + a 60 s irregular run | 0.9038 | 0.0163 | 0.0293 | 0.504 | 0.0213 |
| D: A + 30 min leading silence | 0.9030 | 0.0131 | 0.0118 | 1.000 | 0.0118 |
| E: one hole of 1,000 / 1,001 ms | 0.9942 / 1.0008 | 1.000 / 0.993 | 0.9942 / 0.9942 | 1.000 | 0.9942 / 0.9942 |
| F: 10 Hz runs, assumed 5 Hz | 1.0004 | 0.0164 | 0.0164 | 1.000 | 0.0328 |
| G: a 60 s run, window = run | 1.0017 | 0.9983 | 1.0000 | 1.000 | 1.0000 |
| H: 30 s non-finite inside 120 s | 1.0011 | 0.7492 | 0.7500 | 1.000 | 0.7500 |
| I: a 4.95 Hz clock, 120 s | 1.0008 | 0.9991 | 0.9900 | 1.000 | 0.9900 |

Reading it: P's denominator follows the observed runs, so a long silence
moves its share, not its completeness; M fills silence with neighbouring
rates, so its completeness tracks the window and one stray sample (B) or an
irregular run (C) moves it; A divides by the whole window at the assumed
rate, so it follows canonical coverage and doubles when the assumption is
half the true rate (F).

**Ambiguous zeros (L24).** An exact zero is valid, so the measures above are
acquisition-based: they count it as a delivered sample (measures 1-3 alike).
Its exclusion is a feature-eligibility choice, shown by the eligible
variants. The ambiguous-zero part `Vb - Eb` is 0 when the footer's
`exclude_ambiguous_zero` is false; `n_native_ambiguous_zero` counts the
valid zeros in any state whatever the setting. An epoch of zeros alone reads
completeness 1, eligible completeness 0 and canonical coverage 0
([evidence.md](evidence.md), Exact zeros).
Canonical coverage (section 5) is eligibility-based by construction and
unchanged. `acc_runs.n_timing_*` are never added to any
count (preprocessing.md 7).

**Intervals bridging missing samples (L5).** A pair of consecutive
*feature-eligible* rows of one signal segment with
`bridges_missing(dt, P, factor)` (preprocessing.md 7), counted with its
length at the epoch of the later row. A row that is not eligible between
them counts as missing, as in grid provenance.
Every gap-filled grid slot lies inside such an interval, but the counts are
of intervals, not slots or samples: the shortfall is the missing count.

## 5. Canonical grid coverage

`G = ceil(b / 200) - ceil(a / 200)` slots for `[a, b)` = epoch ∩ W, never
counted from rows. Grid rows in W are counted by provenance category
(`acc_grid_5hz`): slot assigned (3), interpolated supported (4) and
gap-filled (5), filtered supported and gap-filled (6), filter edge (7);
missing (8) is `G` minus present.

    canonical coverage = (slot_assigned + interp_supported + filtered_supported) / G

Gap-filled slots never count as observed. Supported, gap-filled, edge and
missing shares sum to 1. `n_grid_unavailable` counts the missing slots
inside segments with a `grid_unavailable_reason` (half-open, minus slots of a
neighbouring grid span), and is checked ≤ missing per epoch (L7).
`filter_gap_weight_sum` sums `filter_gap_weight` over category 6 only, and
`n_grid_filtered_supported_weighted` counts supported filtered slots with a
weight > 0 (L8); no threshold applies to either.

## 6. Histograms, gaps and the longest stretch

- `valid_interval_ms`: intervals between consecutive feature-eligible rows
  of one signal segment (despite the name, eligible rather than valid), one
  bin per whole ms from 1 to `max_gap_ms`, so every 1.5 P is an edge (L18). An interval goes to the day of its later row.
- `segment_gap_ms`: `start_ms - previous end_ms` of each `gap_gt_max`
  segment split, on the day the later segment starts. Bin k holds
  `[edge_k, edge_{k+1})`, a value on an edge goes up, and the last bin is
  open. Edges: `unique(rint(10^(j/100)))` ms for j = 0..900, 780 integer
  edges from 1 ms to 10^9 ms, in the footer.
- Bins are stored only when non-zero, so histograms merge across days,
  records and cohorts by adding `n`.
- `longest_no_valid_ms` (L19; despite the name, eligible rows): the longest `[a, b)` from the
  window start or a feature-eligible row to the next such row or the window
  end, clipped to each day
  and aggregated by max. The record value is the largest day value, or the
  longest stretch over W, unclipped, when days are deferred; so record
  values of different `daily_status` are not comparable.

## 7. Calibration diagnostics (record level only)

**Blocks.** Unit detection's 5 s blocks (`sampling.block_stats`), built
here from feature-eligible rows in g and cut by signal segment rather than recording
segment. A block is full with at least `UNIT_STILL_MIN_EXPECTED_FRAC` of
its expected samples (a run with no rate is never full) and still when the
SD of its vector magnitude is below `UNIT_STILL_REL_SD` x 1 g (L27). No new
stillness constant.

**Outputs** from the still-block mean vectors m_j (g): the counts of full
and still blocks; the median, IQR and RMS of `|m_j| - 1` (mg); the per-axis
minimum and maximum; `cal_sphere_covered`, true when every axis has a block
mean below -0.3 g and one above +0.3 g (`CAL_SPHERE_AXIS_G`: the published
value of van Hees et al. 2014, adapted use; [PROVISIONAL - NEEDS
VALIDATION]). Only when covered and with at least
`UNIT_MIN_STILL_BLOCKS` still blocks, the linear least-squares sphere fit

    |m|² = 2 o·m + c

gives the offsets o (mg), the gain `1 / sqrt(c + |o|²)` that scales
`m - o` onto 1 g, and the RMS of `gain |m - o| - 1` after the fit.
Otherwise these are null: diagnostic unavailable. With no still block every
figure but the two counts is null, `cal_sphere_covered` included.

**This is not the GGIR method** (L27). Only the 0.3 g sphere-coverage
criterion is published; the 5 s block, the VM-SD still test, the minimum
block count, the one-step unweighted fit with one shared gain, and no
duration or acceptance rule are engineering choices or adaptations, and
phone applicability is [UNVERIFIED - NEEDS SOURCE CHECK]. The table of
published requirements against this package, and the measured slow-rotation
bias, are in [evidence.md](evidence.md). The figures describe the gravity
reading in still blocks; they do not prove calibrated accuracy, wear or
malfunction.

**Never:** still counts per epoch or per day; non-wear, sleep, stillness or
malfunction labels; any effect on validity, denominators or eligibility;
applying the offsets or gain; reading "too few blocks" as more than
"diagnostic unavailable".

## 8. Historical comparators

This package contains no comparator code (L10); earlier pipelines keep their
own semantics and are never merged or ranked with these measures. A
comparison needs matched windows and a documented method that separates the
effects of preprocessing, day alignment, denominators, interpolation and
equations; daily values computed over different windows are never
subtracted.

## 9. Joining features

Feature tables (`acc_feature_epoch`, [features.md](features.md)) use these
epochs: `acc_intensity_features` takes the epoch length and window from this
module's report. They join an `acc_quality_epoch` table on
`epoch_start_ms` only after `tables.check_same_run(..., features.JOIN_KEYS)`
(the run identity, `epoch_ms` and `quality_config_hash`). No quality column
is copied into the feature table; how feature availability relates to
these measures is in features.md (Relation to the quality tables).

## Constants

Quality adds no tuned threshold. It reuses, unchanged, preprocessing's
constants (preprocessing.md, Configuration and constants): `UNIT_BLOCK_MS`,
`UNIT_STILL_MIN_EXPECTED_FRAC` and `UNIT_STILL_REL_SD` (against 1 g) define
full and still blocks through `sampling.block_stats`;
`UNIT_MIN_STILL_BLOCKS` is the least number of still blocks for the sphere
fit; `bridges_missing` with `support_period_factor` locates missing-sample
intervals; `max_gap_ms` bounds the interval histogram and is the
hole/silence line. The gap policy and the rate provenance are conventions,
not thresholds (L22). The settings, `CAL_SPHERE_AXIS_G`,
`SEGMENT_GAP_EDGES_MS` and `QUALITY_CODE_VERSION` are in the footer and in
`quality_config_hash`.

| Name | Class | Basis |
|---|---|---|
| `CAL_SPHERE_AXIS_G` | heuristic | Published value, adapted use: van Hees et al. 2014 (J Appl Physiol 117:738-744) require block means beyond -0.3 g and +0.3 g on each axis; here it gates only a record-level diagnostic on 5 s blocks with a VM-SD still test (section 7; [evidence.md](evidence.md)). [PROVISIONAL - NEEDS VALIDATION]; phone applicability [UNVERIFIED - NEEDS SOURCE CHECK]. |
| `SEGMENT_GAP_EDGES_MS` | tolerance | Histogram resolution: 100 log steps per decade, rounded to whole ms (780 edges). `valid_interval_ms` uses one bin per ms. |
| `MAX_EPOCH_MS` | tolerance | Argument guard (1 h); the day-start restriction is in section 1 (L26). |
| `epoch_ms` = 10 s, `day_boundary_local` = 04:00 | engineering | Defaults; both are arguments. |
| `CHUNK_ROWS`, `CHUNK_EPOCHS` | engineering | Memory bounds of the row passes; outputs do not depend on them (test `test_chunk_invariance`). |
| `QUALITY_CODE_VERSION` | convention | Incremented manually when the quality tables change for the same inputs and settings; enters `quality_config_hash`. Separate from `pipeline.CODE_VERSION`, so a preprocess-only change does not move `quality_config_hash` and a quality-only change does not move the preprocess `run_id`. |

## Limitations

- **Inferred window.** The window ends at the first and last samples, so
  the run's end half-cells are clipped: completeness can read up to about 1
  sample high per record. Cohort runs should pass explicit windows.
- **Window-end sliver.** A run's support ends half a period past its end
  samples, so up to P/2 at each window end is rate-unknown time under no
  carry (fixture G: 1.0017, share 0.9983).
- **Values above 1.** Measure 1 can exceed 1 by up to about half a sample
  at each window end, where a run's support is clipped (fixtures E, G, H),
  and by more when a second device adds rows (below). Figures and captions show such
  values as they are, never clipped, with the rate-known share and
  canonical coverage beside them.
- **The `max_gap_ms` jump.** Measure 1 jumps by about `(gap - P) x f`
  samples where a hole crosses `max_gap_ms` (section 3).
- **Rows off the timeline.** A long stretch of non-finite or multi-source
  rows leaves the rate-known denominator but its rows stay counted (fixture
  H: 1.0011, share 0.7492).
- **One rate per window.** An external rate covers the whole window;
  per-interval rates are not supported.
- **Assumed rates.** Measure 3 is only as good as the assumption: an assumed
  5 Hz on a 10 Hz record reads twice the true value (fixture F).
- **Midpoint carry (sensitivity only).** Carried time depends on the
  neighbouring runs; extending a record can change it, and one stray sample
  in a long silence halves the carried share (section 3).
- **Epoch-edge noise.** A 10 s epoch at 5 Hz expects 50 samples; jitter
  moves a sample across an edge, so per-epoch counts read ±1. The error has
  zero mean and cancels in sums, which is why ratios are formed after
  summing. An epoch that holds only the P/2 support sliver beside a run's
  end sample reads measure 1 = 0, not NA (`test_empty_epoch_keeps_expected`).
- **Clock resolution.** A clock offset under about 0.5 ms per period (±2.5 %
  at 50 Hz, ±5 % at 100 Hz) reads as delivery shortfall, not as
  `shortfall_clock` (section 4).
- **Level-4 rates behind measures 4, 6 and 7.** A `too_short` run (fewer
  than 20 intervals) takes a borrowed rate (the nearest run of its recording
  segment, else a binned run up to `RATE_BORROW_MAX_MS` = 1 h away) or the
  device's declared rate (preprocessing.md 3). That rate sets its time
  state and its grid path, so whether its time is rate-unknown (measure 6)
  and whether its slots are supported (measure 4) or missing and
  unavailable (measure 7). Synthetic: a 2 s burst at 5 Hz alone in a 10 min
  window reads coverage 0, 10 unavailable slots and 600,000 ms rate-unknown
  with no metadata, and coverage 0.0033, 10 supported slots and 598,000 ms
  with `declared_sampling_hz = 5` (`test_declared_rate_reaches_grid_measures`);
  a binned run 50 min earlier lends its rate in the same way. Measures 1-3
  and the rate-known share are not affected. With heavy loss at 5 Hz most
  samples sit in `too_short` runs (preprocessing.md 3), so the effect need
  not be small. A labelled option to withhold the grid of borrowed or
  declared runs is not offered.
- **Jitter and irregular runs.** The bounds of the missing-sample rule and
  the shortfall under jitter are in preprocessing.md 7. An uncertain run's
  rate is measured from its own samples, so it absorbs loss and a slow
  clock: its estimated completeness is not comparable with the binned
  headline.
- **Longest stretch.** `longest_no_valid_ms` is clipped to days: a stretch
  across a day start counts in parts, and the record value is the largest
  part. With days deferred it is unclipped, so it is not pooled across
  records of different `daily_status`.
- **Second devices** (a provisional limitation; preprocessing.md 2). An
  undetected second device can make measure 1 read above 1, about 1 or NA,
  never clipped, and a high `same_ms_conflict_share` suggests one on the
  same phase; a detected device's time is `multi_source`, out of the
  denominator and of canonical coverage.
- **Calibration.** A record that never turns through enough orientations
  gives no fit. Slowly turning blocks pass the still test and bias the RMS
  and gain, not the median ([evidence.md](evidence.md)).
