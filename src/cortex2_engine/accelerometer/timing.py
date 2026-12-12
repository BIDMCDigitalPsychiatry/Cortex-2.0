"""Rate runs and the multi-source timing test of one accelerometer record.

Works on the integer time axis of the distinct milliseconds that
:func:`sampling.annotate` puts on its timing set. Its only use of values is
the unit-free value test, which compares adjacent changes with changes two
samples apart. :func:`rate_timeline` is the entry point; :func:`runs_table`
turns its runs into the ``acc_runs`` table.

The rules, with their reasons, are in ``docs/accelerometer/preprocessing.md``
(sections 2 and 3).
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from cortex2_engine.accelerometer.tables import category, json_float

# Every threshold below is listed with its class and basis in
# docs/accelerometer/preprocessing.md (Configuration and constants).

# ---- Rate estimator ----------------------------------------------------------
# Intervals at or below this are ignored by the rate estimator and the
# single-device check. Kept apart from the batch rule, so the batch thresholds
# do not move this floor. ``exclude_batch`` still changes the timing set, and
# so can change runs and multi-source flags.
RATE_MIN_DT_MS = 2  # [PROVISIONAL - NEEDS VALIDATION]
RATE_BINS_HZ = (5.0, 10.0, 20.0, 25.0, 50.0, 100.0)  # [PROVISIONAL - NEEDS VALIDATION]
# Shared rate-agreement tolerance: a regular run's rate within this share of
# a bin snaps to it; adjacent unbinned runs whose rates agree within it are one
# run; a declared rate matches the nominal rate within it; and the periodic-loss
# check needs its period to agree within it.
RATE_TOL_REL = 0.10  # [PROVISIONAL - NEEDS VALIDATION]
# Core interval: median of the intervals <= factor x this quantile.
RATE_CORE_QUANTILE = 0.25  # [PROVISIONAL - NEEDS VALIDATION]
RATE_CORE_FACTOR = 1.5  # [PROVISIONAL - NEEDS VALIDATION]
# Interval jitter tolerance as a share of the period; below 0.5 so that the
# "normal" and "one_missing" timing classes cannot overlap.
JITTER_TOL_REL = 0.25  # [PROVISIONAL - NEEDS VALIDATION]
# Below this share of on-grid intervals a run is "irregular" (never binned).
GRID_CONSISTENCY_MIN = 0.80  # [PROVISIONAL - NEEDS VALIDATION]
# Fewer intervals than this: the run is "too_short".
MIN_RATE_INTERVALS = 20  # [PROVISIONAL - NEEDS VALIDATION]
# Moving window (intervals) that finds rate changes inside a segment.
RATE_WINDOW_INTERVALS = 60  # [PROVISIONAL - NEEDS VALIDATION]
# Candidate rate runs shorter than this merge into a neighbour.
MIN_RATE_RUN_MS = 60_000  # [PROVISIONAL - NEEDS VALIDATION]
# A too-short run may borrow the rate of a binned run this close.
RATE_BORROW_MAX_MS = 3_600_000  # [PROVISIONAL - NEEDS VALIDATION]

# ---- Multi-source timing test --------------------------------------------------
MS_WINDOW_MS = 600_000  # [PROVISIONAL - NEEDS VALIDATION]
# A lag L >= 2 is regular when this share of lag-L spacings is on its median.
MS_LAG_REGULAR_MIN = 0.80  # [PROVISIONAL - NEEDS VALIDATION]
# Tolerance of the lag-1 check, relative to (lag-L median / L).
MS_LAG1_TOL_REL = 0.10  # [PROVISIONAL - NEEDS VALIDATION]
# Flag when fewer than this share of single intervals fit the implied clock.
MS_LAG1_IRREGULAR_MAX = 0.50  # [PROVISIONAL - NEEDS VALIDATION]
# Single-device periodic loss (see _single_device_loss): kept share,
# whole-multiple fit and repeating phase bias.
MS_LOSS_MIN_KEPT_SHARE = 0.55  # [PROVISIONAL - NEEDS VALIDATION]
MS_LOSS_FIT_MIN = 0.80  # [PROVISIONAL - NEEDS VALIDATION]
MS_LOSS_PHASE_BIAS_TOL_REL = 0.03  # [PROVISIONAL - NEEDS VALIDATION]
MS_LOSS_PHASE_BIAS_Z = 3.0  # [PROVISIONAL - NEEDS VALIDATION]
# Rate-unstable spans are tested only with at least this many intervals: with
# fewer, a jittered single device can pass the lag-L test by chance.
MS_SPAN_MIN_INTERVALS = 120  # [PROVISIONAL - NEEDS VALIDATION]
# Largest lag tested: fixed by the acc_runs schema, which stores reg_lag1 ..
# reg_lag4, so another value needs a schema version change.
MS_MAX_LAG = 4

_RECORDED_CONSTANTS = (
    "RATE_MIN_DT_MS",
    "RATE_BINS_HZ",
    "RATE_TOL_REL",
    "RATE_CORE_QUANTILE",
    "RATE_CORE_FACTOR",
    "JITTER_TOL_REL",
    "GRID_CONSISTENCY_MIN",
    "MIN_RATE_INTERVALS",
    "RATE_WINDOW_INTERVALS",
    "MIN_RATE_RUN_MS",
    "RATE_BORROW_MAX_MS",
    "MS_WINDOW_MS",
    "MS_LAG_REGULAR_MIN",
    "MS_LAG1_TOL_REL",
    "MS_LAG1_IRREGULAR_MAX",
    "MS_LOSS_MIN_KEPT_SHARE",
    "MS_LOSS_FIT_MIN",
    "MS_LOSS_PHASE_BIAS_TOL_REL",
    "MS_LOSS_PHASE_BIAS_Z",
    "MS_SPAN_MIN_INTERVALS",
    "MS_MAX_LAG",
)
#: Every timing constant by lower-case name, read-only; part of
#: ``sampling.SAMPLING_CONSTANTS``.
TIMING_CONSTANTS: Mapping[str, Any] = MappingProxyType(
    {name.lower(): globals()[name] for name in _RECORDED_CONSTANTS}
)

# Memory bounds (engineering, not recorded: outputs do not depend on them).
# Values per sorted block of the moving rate window (int32 when possible, so
# about 8 MB); intervals per block of the timing-class pass.
RATE_SORT_BLOCK = 2_000_000
INTERVAL_CHUNK = 1 << 20

# Word lists. Positions are the int8 codes used in the arrays.
#: Timing classes of the intervals between consecutive rate-timeline samples
#: (diagnostics, not missing-sample counts; see :func:`_count_intervals`).
TIMING_CLASSES = (
    "short",
    "normal",
    "one_missing",
    "multi_missing",
    "ambiguous",
    "break",
)
RATE_FITS = ("binned", "off_bin", "irregular", "too_short")
RATE_SOURCES = ("run", "neighbour_segment", "declared", "none")
SPLIT_REASONS = ("start", "gap_gt_max", "rate_change")

_SHORT, _NORMAL, _ONE, _MULTI_MISS, _AMBIG, _BREAK = range(6)
_IV_UNKNOWN = -1
_FIT_BINNED, _FIT_OFF, _FIT_IRREG, _FIT_SHORT = range(4)
_SRC_RUN, _SRC_NEIGHBOUR, _SRC_DECLARED, _SRC_NONE = range(4)
_SPLIT_START, _SPLIT_GAP, _SPLIT_RATE = range(3)
_REG_LAG_KEYS = tuple(f"reg_lag{lag}" for lag in range(1, MS_MAX_LAG + 1))
# _centred_period stops when a step moves the period by at most this share,
# or after this many steps (numerical settings).
_CENTRED_TOL_REL = 1e-9
_CENTRED_MAX_STEPS = 100

# A timing-test result and the value test's (ratio, adjacent median).
_Tested = tuple[dict[str, Any], tuple[float, float]]


@dataclass(frozen=True, eq=False)
class RateTimeline:
    """Rate runs and multi-source flags of one record's timing set.

    Attributes:
        sel: Indices of the rate timeline into the distinct milliseconds: the
            timing set less its multi-source rows.
        t: int64 times of ``sel``, increasing.
        seg: Recording segment of each time in ``t``.
        run_of: int32 index into ``runs`` of each time in ``t``.
        nominal: float64 nominal rate of each run (NaN when unknown).
        run_id: int32 ``run_of`` per distinct millisecond; -1 off the timeline.
        multi_source: Distinct milliseconds flagged by the timing test.
        runs: One dict per rate run in time order (see :func:`runs_table`).
        n_unclassified: Intervals whose run has no rate.
        n_spans: Rate-unstable spans.
        tests: Every timing test run, JSON-ready.
        events: One ``multi_source_window`` event per flagged stretch.
        n_excluded: Stretches flagged by the run and span tests.
    """

    sel: np.ndarray
    t: np.ndarray
    seg: np.ndarray
    run_of: np.ndarray
    nominal: np.ndarray
    run_id: np.ndarray
    multi_source: np.ndarray
    runs: list[dict[str, Any]]
    n_unclassified: int
    n_spans: int
    tests: list[dict[str, Any]]
    events: list[dict[str, Any]]
    n_excluded: int


def rate_timeline(
    t_ms: np.ndarray,
    X: np.ndarray,
    ts_idx: np.ndarray,
    declared_ms: np.ndarray | None,
    device_rate: float | None,
    max_gap_ms: int,
) -> RateTimeline:
    """Multi-source tests and rate runs of the timing set.

    Windows and recording segments are tested first; then the timing test
    also runs on every rate run and long rate-unstable span. A stretch it
    flags is excluded and runs are found again without it, which catches a
    second device covering only part of a 10-minute window.

    Args:
        t_ms: int64 distinct milliseconds, increasing.
        X: (G, 3) values in raw units, one row per distinct millisecond.
        ts_idx: Indices of the timing set into ``t_ms``.
        declared_ms: Declared ``sampling_hz`` per distinct millisecond, or
            None without a ``sampling_hz`` column.
        device_rate: ``declared_sampling_hz`` of the device metadata.
        max_gap_ms: A gap longer than this splits recording segments.

    Returns:
        The :class:`RateTimeline`.
    """
    ms_flag = np.zeros(ts_idx.size, dtype=bool)
    cache: dict[tuple[int, int, int], _Tested] = {}
    tests, events = _multi_source_tests(
        t_ms[ts_idx], X, ts_idx, ms_flag, max_gap_ms, cache
    )
    n_excluded = 0
    while True:
        sel = ts_idx[~ms_flag] if ms_flag.any() else ts_idx
        t = t_ms[sel]
        seg = _segment_ids(t, max_gap_ms)
        runs, spans = _rate_runs(t, seg)
        declared = None if declared_ms is None else declared_ms[sel]
        runs = _estimate_runs(runs, t, X, sel, declared, device_rate, cache)
        flagged = [
            ("rate_run", r["seg"], r["a"], r["b"], r["timing"], r["ratio"])
            for r in runs
            if r["timing"]["multi_source_suspected"]
        ]
        for s0, s1 in spans:
            b = min(s1, t.size - 1) + 1  # samples s0 .. s1 (its intervals' ends)
            if b - s0 - 1 < MS_SPAN_MIN_INTERVALS:
                continue
            res, (ratio, _) = _tests_on(t, X, sel, s0, b, cache)
            if res["multi_source_suspected"]:
                flagged.append(("rate_unstable_span", int(seg[s0]), s0, b, res, ratio))
        # Every flagged stretch holds rows not excluded before, so this ends.
        # The final runs are therefore never flagged by the timing test.
        if not flagged:
            break
        obs_pos = np.flatnonzero(~ms_flag)
        for scope, sid, a, b, res, ratio in flagged:
            ms_flag[obs_pos[a:b]] = True
            tests.append(_ms_test(scope, sid, None, t, a, b, res, ratio))
            events.append(_ms_event(t, a, b, res, scope.replace("_", " ")))
            n_excluded += 1
        del obs_pos
    del declared, cache
    run_of = np.empty(t.size, dtype=np.int32)
    for r, run in enumerate(runs):
        run_of[run["a"] : run["b"]] = r
    _borrow_rates(runs)
    nominal = np.array([r["nominal"] for r in runs], dtype=np.float64)
    n_unclassified = _count_intervals(t, run_of, runs, nominal, max_gap_ms)
    multi_source = np.zeros(t_ms.size, dtype=bool)
    multi_source[ts_idx[ms_flag]] = True
    run_id = np.full(t_ms.size, -1, dtype=np.int32)
    run_id[sel] = run_of
    return RateTimeline(
        sel=sel,
        t=t,
        seg=seg,
        run_of=run_of,
        nominal=nominal,
        run_id=run_id,
        multi_source=multi_source,
        runs=runs,
        n_unclassified=n_unclassified,
        n_spans=len(spans),
        tests=tests,
        events=events,
        n_excluded=n_excluded,
    )


def _segment_ids(t: np.ndarray, max_gap_ms: int) -> np.ndarray:
    """Recording segment (int32) of each sorted time: a new one after every
    long gap."""
    seg = np.zeros(t.size, dtype=np.int32)
    if t.size > 1:
        np.cumsum(np.diff(t) > max_gap_ms, out=seg[1:])
    return seg


# --------------------------------------------------------------------------- tests
def _timing_test(t: np.ndarray) -> dict[str, Any]:
    """Multi-source timing test on sorted int64 times ``t``.

    For each lag L the spacings t[i+L] - t[i] are compared with their median;
    ``reg_lag<L>`` is the share within ±JITTER_TOL_REL x (median / L). L* is the
    smallest L >= 2 that is regular. The stretch is flagged when fewer than
    MS_LAG1_IRREGULAR_MAX of the single intervals lie within the lag-1
    tolerance of (lag-L* median / L*): every L*-th row forms a clock, but
    neighbouring rows do not. The tolerance is MS_LAG1_TOL_REL of that period,
    or the MS_LAG_REGULAR_MIN quantile of the lag-L* deviations if larger: one
    device's timestamp jitter moves its spacings at every lag alike, so its
    single intervals fit as well as its lag-L* spacings. Every stretch tested
    lies inside one recording segment, so no spacing crosses a long gap.

    Strictly periodic loss from ONE device (every 5th sample lost, or two of
    every five) also makes every L*-th row a clock; it is recognised by
    :func:`_single_device_loss` and not flagged. Two devices whose offset
    lies within the lag-1 tolerance of half a period look like one device at
    twice the rate (a known limit: a band that widens with the jitter).
    """
    out: dict[str, Any] = dict.fromkeys(_REG_LAG_KEYS, np.nan)
    out.update(
        reg1_implied=np.nan,
        multi_source_suspected=False,
        n_sources_est=None,
        per_source_rate_hz=np.nan,
        single_device_loss=False,
    )
    medians: dict[int, float] = {}
    for lag in range(1, MS_MAX_LAG + 1):
        if t.size - lag < MIN_RATE_INTERVALS:
            break
        d = (t[lag:] - t[:-lag]).astype(np.float64)
        if lag == 1:
            d1 = d
        med = float(np.median(d))
        medians[lag] = med
        out[f"reg_lag{lag}"] = float(
            np.mean(np.abs(d - med) <= JITTER_TOL_REL * med / lag)
        )
    # A lag L >= 2 has a median only when lag 1 has one, so ``d1`` exists.
    lag = next(
        (
            lag
            for lag in range(2, MS_MAX_LAG + 1)
            if lag in medians and out[f"reg_lag{lag}"] >= MS_LAG_REGULAR_MIN
        ),
        None,
    )
    if lag is None:
        return out
    ref = medians[lag] / lag
    jitter = np.quantile(np.abs(t[lag:] - t[:-lag] - medians[lag]), MS_LAG_REGULAR_MIN)
    reg1 = float(np.mean(np.abs(d1 - ref) <= max(MS_LAG1_TOL_REL * ref, jitter)))
    out["reg1_implied"] = reg1
    if reg1 < MS_LAG1_IRREGULAR_MAX:
        if _single_device_loss(d1, lag, medians[lag]):
            out["single_device_loss"] = True
            return out
        out["multi_source_suspected"] = True
        out["n_sources_est"] = lag
        out["per_source_rate_hz"] = 1000.0 / medians[lag]  # medians[lag] >= lag
    return out


def _single_device_loss(d1: np.ndarray, lag: int, med_lag: float) -> bool:
    """True when one device with periodic sample loss explains the timing.

    ``d1`` are the single intervals of a stretch whose every ``lag``-th row
    forms a regular clock with median spacing ``med_lag`` (>= ``lag`` ms). The
    reading: a device with period P keeps ``lag`` of every m samples
    (m > lag), so ``med_lag`` = m x P and every single interval is k x P for a
    whole k in 1 .. m - lag + 1. Four checks, each a separate rejection:

    1. kept share ``lag / m >= MS_LOSS_MIN_KEPT_SHARE``;
    2. period ``|med_lag - m x core| <= RATE_TOL_REL x core``;
    3. 1000 / P within RATE_TOL_REL of a rate bin;
    4. at least MS_LOSS_FIT_MIN of the intervals within ±JITTER_TOL_REL x P of
       k x P, and no phase bias: the mean product of residuals
       r = d - k x P taken ``lag`` intervals apart, less MS_LOSS_PHASE_BIAS_Z
       standard errors, at most (MS_LOSS_PHASE_BIAS_TOL_REL x P) squared.
       One device's jitter averages out; a second clock leaves a residual
       that repeats every ``lag`` intervals.

    Timing alone cannot separate clocks whose merged times lie on the grid of
    one bin-rate device keeping ``lag`` of m: a rate-R and a rate-2R clock
    with the R clock midway between two 2R samples (read as 4R keeping 3 of
    4), two same-rate clocks at about a third of a bin rate a third of their
    period apart, and three same-rate clocks on a sub-period lattice. They
    are read as that device; with clock drift they leave the lattice and are
    caught.
    """
    valid = d1 > RATE_MIN_DT_MS
    v = d1[valid]
    if v.size < MIN_RATE_INTERVALS:
        return False
    p_core = _core_period(v)  # > RATE_MIN_DT_MS
    m = round(med_lag / p_core)
    # (1) Kept share lag / m, with a small allowance for float rounding.
    if m <= lag or lag / m < MS_LOSS_MIN_KEPT_SHARE - 1e-9:
        return False
    # (2) Period consistency.
    if abs(med_lag - m * p_core) > RATE_TOL_REL * p_core:
        return False
    p = med_lag / m
    # (3) Nominal (rate-bin) period.
    if math.isnan(_snap_to_bin(1000.0 / p)):
        return False
    # (4a) Whole-multiple fit.
    k = np.rint(d1 / p)
    resid = d1 - k * p
    fit = (k >= 1) & (k <= m - lag + 1) & (np.abs(resid) <= JITTER_TOL_REL * p)
    if float(np.mean(fit)) < MS_LOSS_FIT_MIN:
        return False
    # (4b) No residual that repeats every ``lag`` intervals.
    pair = valid[:-lag] & valid[lag:]
    if int(pair.sum()) < MIN_RATE_INTERVALS:
        return False
    prod = resid[:-lag][pair] * resid[lag:][pair]
    excess = float(np.mean(prod)) - MS_LOSS_PHASE_BIAS_Z * float(
        np.std(prod) / math.sqrt(prod.size)
    )
    return excess <= (MS_LOSS_PHASE_BIAS_TOL_REL * p) ** 2


def _value_test(xyz: np.ndarray) -> tuple[float, float]:
    """(median |a[i]-a[i-1]| / median |a[i]-a[i-2]|, adjacent median).

    Two interleaved devices make adjacent changes much larger than changes
    two apart. Raw units. The ratio is NaN only with fewer than 3 samples: 0
    with no adjacent change at all, and with alternating values (two-apart
    median 0) the denominator is raised to the data's resolution.
    """
    if xyz.shape[0] < 3:
        return np.nan, np.nan
    # Axis by axis, so that no (n, 3) difference array is held.
    adj = np.sqrt(sum(np.diff(xyz[:, k]) ** 2 for k in range(3)))
    two = np.sqrt(sum((xyz[2:, k] - xyz[:-2, k]) ** 2 for k in range(3)))
    m1, m2 = float(np.median(adj)), float(np.median(two))
    if m1 == 0:
        return 0.0, m1
    if m2 > 0:
        return m1 / m2, m1
    # m1 > 0 means some axis takes two different values, so a step exists.
    return m1 / float(np.nanmin([_quant_step(xyz[:, k]) for k in range(3)])), m1


def _quant_step(values: np.ndarray) -> float:
    """Smallest positive step between distinct finite values (the data's resolution)."""
    u = np.unique(values[np.isfinite(values)])
    d = np.diff(u)
    d = d[d > 0]
    return float(d.min()) if d.size else np.nan


def _tests_on(
    t: np.ndarray,
    X: np.ndarray,
    rows: np.ndarray,
    a: int,
    b: int,
    cache: dict[tuple[int, int, int], _Tested],
) -> _Tested:
    """Timing and value test of samples ``a .. b - 1`` of the timeline ``t``.

    ``rows`` maps the timeline to ``X``. Results are memoised by (first time,
    last time, count): every timeline tested is a subset of the timing set,
    and each pass's a subset of the last, so equal end points and counts
    mean equal rows.
    """
    key = (int(t[a]), int(t[b - 1]), b - a)
    if key not in cache:
        r0, r1 = int(rows[a]), int(rows[b - 1])
        # ``rows`` increases, so consecutive rows are a view of X, not a copy.
        xyz = X[r0 : r1 + 1] if r1 - r0 == b - a - 1 else X[rows[a:b]]
        cache[key] = (_timing_test(t[a:b]), _value_test(xyz))
    return cache[key]


def _multi_source_tests(
    t: np.ndarray,
    X: np.ndarray,
    rows: np.ndarray,
    flagged: np.ndarray,
    max_gap_ms: int,
    cache: dict[tuple[int, int, int], _Tested],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Timing test per UTC window and per recording segment.

    ``t`` are the timing-set times and ``rows`` their indices into ``X``.
    The test runs on non-overlapping UTC windows of MS_WINDOW_MS inside each
    segment and on the whole segment; rows of a flagged window or segment
    are marked in ``flagged``.
    """
    tests: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    if t.size == 0:
        return tests, events
    pre_seg = _segment_ids(t, max_gap_ms)
    wid = t // MS_WINDOW_MS
    seg_starts = np.flatnonzero(np.r_[True, pre_seg[1:] != pre_seg[:-1]])
    seg_ends = np.r_[seg_starts[1:], t.size]
    for sid, (a, b) in enumerate(
        zip(seg_starts.tolist(), seg_ends.tolist(), strict=True)
    ):
        bounds = np.r_[0, np.flatnonzero(np.diff(wid[a:b]) != 0) + 1, b - a] + a
        window_events = []
        for p0, p1 in itertools.pairwise(bounds.tolist()):
            res, (ratio, _) = _tests_on(t, X, rows, p0, p1, cache)
            tests.append(_ms_test("window", sid, int(wid[p0]), t, p0, p1, res, ratio))
            if res["multi_source_suspected"]:
                flagged[p0:p1] = True
                window_events.append(_ms_event(t, p0, p1, res, "window"))
        if bounds.size > 2:
            res, (ratio, _) = _tests_on(t, X, rows, a, b, cache)
            tests.append(_ms_test("segment", sid, None, t, a, b, res, ratio))
            if res["multi_source_suspected"]:
                flagged[a:b] = True
                # One event for the whole segment instead of one per window.
                window_events = [_ms_event(t, a, b, res, "segment")]
        events.extend(window_events)
    return tests, events


def _ms_test(
    scope: str,
    sid: int,
    wid: int | None,
    t: np.ndarray,
    a: int,
    b: int,
    res: Mapping[str, Any],
    ratio: float,
) -> dict[str, Any]:
    """JSON-ready record of one timing test on samples ``a .. b - 1``."""
    return {
        "scope": scope,
        "pre_segment_id": int(sid),
        "ms_window_id": wid,
        "start_ms": int(t[a]),
        "end_ms": int(t[b - 1]),
        "n_rows": int(b - a),
        **{key: json_float(res[key]) for key in _REG_LAG_KEYS},
        "reg1_implied": json_float(res["reg1_implied"]),
        "multi_source_suspected": bool(res["multi_source_suspected"]),
        "n_sources_est": res["n_sources_est"],
        "per_source_rate_hz": json_float(res["per_source_rate_hz"]),
        "adj_vs_two_apart_ratio": json_float(ratio),
        # Audit only: True when the pattern is explained by periodic loss from
        # one device.
        "single_device_loss": bool(res["single_device_loss"]),
    }


def _ms_event(
    t: np.ndarray, a: int, b: int, res: Mapping[str, Any], scope: str
) -> dict[str, Any]:
    """``multi_source_window`` event of a stretch flagged by the timing test."""
    return {
        "event_type": "multi_source_window",
        "start_ms": int(t[a]),
        "end_ms": int(t[b - 1]),
        "detail": (
            f"{scope} flagged by the timing test; n_sources_est="
            f"{res['n_sources_est']}; per_source_rate_hz="
            f"{res['per_source_rate_hz']:.3f}"
        ),
    }


# --------------------------------------------------------------------------- rates
def _estimate_rate(d: np.ndarray) -> dict[str, Any]:
    """Rate estimate on the intervals ``d`` of one run.

    The run is ``irregular`` when fewer than GRID_CONSISTENCY_MIN of its
    intervals lie on the grid of the core interval (:func:`_core_period`).
    An irregular run never gets a rate bin: its period is the centred period
    (:func:`_centred_period`) and its nominal rate is the measured one. A
    regular run's period is the core interval; its rate snaps to a bin
    within RATE_TOL_REL (:func:`_snap_to_bin`, ``binned``), or else stays
    the measured one (``off_bin``).
    """
    v = d[d > RATE_MIN_DT_MS].astype(np.float64)
    if v.size < MIN_RATE_INTERVALS:
        return {
            "fit": _FIT_SHORT,
            **dict.fromkeys(
                ("p_hat", "measured", "bin", "nominal", "grid", "cont"), np.nan
            ),
        }
    p_hat = _core_period(v)
    k = np.maximum(np.rint(v / p_hat), 1.0)
    on_grid = np.abs(v - k * p_hat) <= JITTER_TOL_REL * p_hat
    grid = float(np.mean(on_grid))
    if grid < GRID_CONSISTENCY_MIN:
        p_hat = _centred_period(v, p_hat)
        snapped = math.nan
        fit = _FIT_IRREG
    else:
        snapped = _snap_to_bin(1000.0 / p_hat)
        fit = _FIT_OFF if math.isnan(snapped) else _FIT_BINNED
    measured = 1000.0 / p_hat
    return {
        "fit": fit,
        "p_hat": p_hat,
        "measured": measured,
        "bin": snapped,
        "nominal": measured if math.isnan(snapped) else snapped,
        "grid": grid,
        "cont": float(np.mean(on_grid & (k == 1))),
    }


def _centred_period(v: np.ndarray, p: float) -> float:
    """Mean of the intervals ``v`` within ±p / 2 of ``p``, iterated from ``p``.

    Symmetric timestamp jitter up to ±P / 2 makes the single intervals
    symmetric about the period P, and a window centred on P keeps that
    symmetry, so P is a fixed point in expectation; intervals spanning a
    lost sample lie near 2P and above. Each whole-millisecond interval
    counts as spread evenly over ±0.5 ms, so the windowed mean moves
    smoothly with ``p`` instead of holding still while the window keeps the
    same whole values (which stopped 100 Hz with ±5 ms at 125 Hz). Measured
    on 60 s streams with ±P / 2 and no loss, the median rate error is -0.4
    to +0.1 % and the mean -0.1 to +0.7 %, but near ±P / 2 the mean pulls
    weakly towards P, so single runs scatter by a few per cent; with lost
    samples the 2P intervals inside the window lengthen the period (rate
    low). docs/accelerometer/evidence.md (Rate of irregular runs) gives the
    table.
    """
    u, count = np.unique(v, return_counts=True)
    for _ in range(_CENTRED_MAX_STEPS):
        lo = np.maximum(u - 0.5, 0.5 * p)
        hi = np.minimum(u + 0.5, 1.5 * p)
        w = count * np.clip(hi - lo, 0.0, None)
        q = float(np.sum(w * (lo + hi)) / (2.0 * np.sum(w)))
        done = abs(q - p) <= _CENTRED_TOL_REL * p
        p = q
        if done:
            break
    return p


def _core_period(v: np.ndarray) -> float:
    """Core interval: median of the intervals ``v`` up to RATE_CORE_FACTOR x
    their RATE_CORE_QUANTILE quantile, so long intervals (missing samples) do
    not bias the period.
    """
    q = float(np.quantile(v, RATE_CORE_QUANTILE))
    return float(np.median(v[v <= RATE_CORE_FACTOR * q]))


def _snap_to_bin(rate_hz: float) -> float:
    """The rate bin within RATE_TOL_REL of ``rate_hz``; NaN when none is."""
    bins = np.asarray(RATE_BINS_HZ)
    rel = np.abs(rate_hz - bins) / bins
    j = int(np.argmin(rel))
    return float(bins[j]) if rel[j] <= RATE_TOL_REL else math.nan


def _rolling_bin_labels(d: np.ndarray) -> np.ndarray:
    """Rate-bin label of each interval from a centred moving core estimate.

    The core estimator runs over RATE_WINDOW_INTERVALS intervals centred on
    each interval (shorter at the ends) and snaps to the nearest bin. The
    label only finds change points; each final run gets its own estimate.
    -1 means no estimate was possible.
    """
    n = d.size
    half = RATE_WINDOW_INTERVALS // 2
    width = 2 * half + 1
    # Intervals are whole milliseconds: an integer sort is several times
    # faster than a float sort with NaN, and int32 (exact for intervals
    # below its maximum) faster still. Excluded intervals become the largest
    # integer, so they sort last like NaN and never count as core values.
    small = d.size == 0 or int(d.max()) < np.iinfo(np.int32).max
    itype = np.int32 if small else np.int64
    na = np.iinfo(itype).max
    pad = np.full(half, na, dtype=itype)
    valid = np.where(d > RATE_MIN_DT_MS, d, na).astype(itype, copy=False)
    padded = np.concatenate((pad, valid, pad))
    del valid
    bins = np.asarray(RATE_BINS_HZ)
    labels = np.empty(n, dtype=np.int64)
    chunk = max(1, RATE_SORT_BLOCK // width)  # bounds the sorted-window block
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        # The valid values of each sorted window form a prefix; the quantile
        # (numpy's linear rule) and the median of the core values are then
        # read off by index, without a per-window loop.
        win = np.sort(sliding_window_view(padded[s : e + 2 * half], width), axis=1)
        rows = np.arange(e - s)
        k = (win != na).sum(axis=1)
        ok = k > 0
        pos = np.where(ok, (k - 1) * RATE_CORE_QUANTILE, 0.0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, np.maximum(k - 1, 0))
        w_lo, w_hi = win[rows, lo].astype(np.float64), win[rows, hi].astype(np.float64)
        q = w_lo + (pos - lo) * (w_hi - w_lo)
        # With k > 0 at least the minimum lies within the cut-off, so m >= 1.
        m = (win <= RATE_CORE_FACTOR * q[:, None]).sum(axis=1)
        p = 0.5 * (
            win[rows, np.maximum((m - 1) // 2, 0)].astype(np.float64)
            + win[rows, np.maximum(m // 2, 0)]
        )
        p[~ok] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = 1000.0 / p
        rel = np.abs(rate[:, None] - bins[None, :]) / bins[None, :]
        finite = np.isfinite(rate)
        lab = np.full(e - s, -1, dtype=np.int64)
        if finite.any():
            lab[finite] = np.argmin(rel[finite], axis=1)
        labels[s:e] = lab
    return labels


def _merge_short_runs(
    starts: list[int], labels: list[int], t: np.ndarray, hi: int, min_ms: int
) -> tuple[list[int], list[tuple[int, int]]]:
    """Merges candidate rate runs shorter than ``min_ms``.

    ``starts`` are sample indices of candidate runs inside one recording
    segment ending at sample ``hi`` (exclusive). The shortest run below
    ``min_ms`` merges into its longer neighbour (ties: the earlier one), and
    neighbours that then share a label are joined.

    Returns:
        The final run starts and the absorbed spans ``(first_sample,
        end_sample)`` (end exclusive) of every short candidate run merged
        away. Only these spans are rate-unstable.
    """
    k = len(starts)
    if k <= 1:
        return list(starts), []
    start = list(starts)
    label = list(labels)
    prev = list(range(-1, k - 1))
    nxt = list(range(1, k)) + [-1]
    alive = [True] * k
    spans: list[tuple[int, int]] = []

    def duration(i: int) -> int:
        end = t[start[nxt[i]]] if nxt[i] >= 0 else t[hi - 1]
        return int(end - t[start[i]])

    dur = [duration(i) for i in range(k)]
    heap = [(dur[i], start[i], i) for i in range(k)]
    heapq.heapify(heap)
    n_alive = k

    def absorb(keep: int, gone: int) -> None:
        # ``gone`` is a direct neighbour of ``keep``; ``keep`` takes its span.
        nonlocal n_alive
        if prev[gone] == keep:
            nxt[keep] = nxt[gone]
            if nxt[gone] >= 0:
                prev[nxt[gone]] = keep
        else:  # gone precedes keep
            start[keep] = start[gone]
            prev[keep] = prev[gone]
            if prev[gone] >= 0:
                nxt[prev[gone]] = keep
        alive[gone] = False
        n_alive -= 1

    while heap and n_alive > 1:
        d, _, i = heapq.heappop(heap)
        if not alive[i] or d != dur[i]:
            continue
        if d >= min_ms:
            break
        p, q = prev[i], nxt[i]
        if p < 0:
            target = q
        elif q < 0:
            target = p
        else:
            target = p if dur[p] >= dur[q] else q
        spans.append((start[i], start[q] if q >= 0 else hi))
        absorb(target, i)
        # Join neighbours that now share the target's label.
        for nb in (prev[target], nxt[target]):
            if nb >= 0 and alive[nb] and label[nb] == label[target]:
                absorb(target, nb)
        touched = {target}
        if prev[target] >= 0:
            touched.add(prev[target])
        for j in touched:
            dur[j] = duration(j)
            heapq.heappush(heap, (dur[j], start[j], j))
    return sorted(start[i] for i in range(k) if alive[i]), spans


def _union_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Joins absorbed spans that overlap or touch into single stretches."""
    out: list[tuple[int, int]] = []
    for s0, s1 in sorted(spans):
        if out and s0 <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], s1))
        else:
            out.append((s0, s1))
    return out


def _refine_boundaries(starts: list[int], t: np.ndarray, hi: int) -> list[int]:
    """Moves each rate-change boundary to where the two rates really meet.

    The moving window changes label only once enough of it lies in the new
    rate, so a candidate boundary lands inside the slower stretch, where the
    faster run would call complete slower intervals ``one_missing``. For each
    boundary between runs A and B, the start of B is searched
    within RATE_WINDOW_INTERVALS // 2 samples and placed where the most
    intervals are ``normal`` under the core interval (:func:`_core_period`)
    of the run that owns them (interval i belongs to the run holding sample
    i + 1). Ties keep the start nearest the old one, then the earlier.

    The core interval, not an irregular run's centred period: that is a rate
    estimate, and for two interleaved clocks it lies between their two
    interval modes, so the intervals it calls ``normal`` follow the drifting
    offset, not the rate change, and the boundary slides up to the search
    edge, past the rate-unstable span the timing test flags.
    """
    starts = list(starts)
    if len(starts) < 2:
        return starts
    half = RATE_WINDOW_INTERVALS // 2

    def core(d: np.ndarray) -> float:
        v = d[d > RATE_MIN_DT_MS].astype(np.float64)
        return _core_period(v) if v.size >= MIN_RATE_INTERVALS else math.nan

    for j in range(1, len(starts)):
        a0, s = starts[j - 1], starts[j]
        b1 = starts[j + 1] if j + 1 < len(starts) else hi
        p_a = core(np.diff(t[a0:s]))
        p_b = core(np.diff(t[s:b1]))
        if not (np.isfinite(p_a) and np.isfinite(p_b)):
            continue
        d = np.diff(t[a0:b1]).astype(np.float64)
        cum_a = np.r_[0, np.cumsum(np.abs(d - p_a) <= JITTER_TOL_REL * p_a)]
        cum_b = np.r_[0, np.cumsum(np.abs(d - p_b) <= JITTER_TOL_REL * p_b)]
        # New start b: intervals with local index < b - a0 - 1 belong to A,
        # the rest to B. Each run keeps at least one interval. Both rates
        # need >= MIN_RATE_INTERVALS intervals, so lo_b <= s <= hi_b.
        lo_b = max(a0 + 2, s - half)
        hi_b = min(b1 - 1, s + half)
        cand = np.arange(lo_b, hi_b + 1)
        cut = cand - a0 - 1
        score = cum_a[cut] + (cum_b[-1] - cum_b[cut])
        ties = cand[score == score.max()]
        starts[j] = int(ties[np.argmin(np.abs(ties - s))])
    return starts


def _join_unbinned(starts: list[int], t: np.ndarray, hi: int) -> list[int]:
    """Drops the boundaries between adjacent unbinned runs of one rate.

    A steady rate between two bins (6.67 Hz lies as far from 5 Hz as from
    10 Hz) makes the moving label flip between them, and every flip would
    start a run and a signal segment. Adjacent runs that are both off-bin or
    irregular, with measured rates within RATE_TOL_REL, are one run.
    """
    if len(starts) < 2:
        return starts
    unbinned = (_FIT_OFF, _FIT_IRREG)
    ends = starts[1:] + [hi]
    est = [_estimate_rate(np.diff(t[a:b])) for a, b in zip(starts, ends, strict=True)]
    kept = starts[:1]
    for start, prev, cur in zip(starts[1:], est[:-1], est[1:], strict=True):
        same = (
            prev["fit"] in unbinned
            and cur["fit"] in unbinned
            and abs(cur["measured"] - prev["measured"])
            <= RATE_TOL_REL * prev["measured"]
        )
        if not same:
            kept.append(start)
    return kept


def _rate_runs(
    t: np.ndarray, seg: np.ndarray
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Rate runs per recording segment, as sample index ranges.

    Also returns the absorbed (rate-unstable) spans as ``(first_sample,
    end_sample)`` pairs. A run holding such a span is marked ``unstable``,
    and ``rate_iv`` marks the intervals of its majority label
    (:func:`_majority_label`).
    """
    runs: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    if t.size == 0:
        return runs, spans
    seg_starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    seg_ends = np.r_[seg_starts[1:], t.size]
    for sid, (lo, hi) in enumerate(
        zip(seg_starts.tolist(), seg_ends.tolist(), strict=True)
    ):
        d = np.diff(t[lo:hi])
        seg_spans: list[tuple[int, int]] = []
        if d.size < MIN_RATE_INTERVALS:
            starts = [lo]
        else:
            labels = _rolling_bin_labels(d)
            change = (np.flatnonzero(labels[1:] != labels[:-1]) + 1).tolist()
            starts, seg_spans = _merge_short_runs(
                [lo] + [lo + c for c in change],
                [int(labels[0])] + [int(labels[c]) for c in change],
                t,
                hi,
                MIN_RATE_RUN_MS,
            )
            starts = _join_unbinned(_refine_boundaries(starts, t, hi), t, hi)
            seg_spans = _union_spans(seg_spans)
        spans.extend(seg_spans)
        for j, (a, b) in enumerate(zip(starts, starts[1:] + [hi], strict=True)):
            reason = _SPLIT_RATE if j else (_SPLIT_START if sid == 0 else _SPLIT_GAP)
            unstable = any(s0 < b and s1 > a for s0, s1 in seg_spans)
            run = {"seg": sid, "a": a, "b": b, "unstable": unstable, "split": reason}
            run["rate_iv"] = (
                _majority_label(labels[a - lo : b - lo - 1], d[a - lo : b - lo - 1])
                if unstable
                else None
            )
            runs.append(run)
    return runs, spans


def _majority_label(labels: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Intervals whose moving label covers the most time among ``d``.

    ``labels`` are the :func:`_rolling_bin_labels` of the intervals ``d``;
    unlabelled intervals (-1) count for no label.
    """
    known = labels >= 0
    share = np.bincount(labels[known], weights=d[known], minlength=1)
    return labels == int(np.argmax(share))


def _estimate_runs(
    runs: list[dict[str, Any]],
    t: np.ndarray,
    X: np.ndarray,
    sel: np.ndarray,
    declared: np.ndarray | None,
    device_rate: float | None,
    cache: dict[tuple[int, int, int], _Tested],
) -> list[dict[str, Any]]:
    """Rate, declared rate, timing and value test of each run (``X[sel]`` rows).

    An unstable run takes its rate from its ``rate_iv`` intervals when they
    are regular (``binned`` or ``off_bin``), so a short faster stretch merged
    into a slower run does not set the rate of the whole run. Otherwise it
    keeps the estimate on all its intervals: under heavy jitter the moving
    labels split one rate in two, and the majority label's intervals are a
    biased sample.

    ``source`` is ``run`` here; :func:`_borrow_rates` sets it for too-short runs.
    """
    for run in runs:
        a, b = run["a"], run["b"]
        tr = t[a:b]
        d = np.diff(tr)
        est = _estimate_rate(d)
        if run["rate_iv"] is not None:
            majority = _estimate_rate(d[run["rate_iv"]])
            if majority["fit"] in (_FIT_BINNED, _FIT_OFF):
                est = majority
        run.update(est)
        run["source"] = _SRC_RUN
        run["start_ms"] = int(tr[0])
        run["end_ms"] = int(tr[-1])
        run["n_observed"] = int(b - a)
        dec = declared[a:b] if declared is not None else np.empty(0)
        dec = dec[np.isfinite(dec)]
        if dec.size:
            run["declared"] = float(np.median(dec))
        else:
            run["declared"] = float(device_rate) if device_rate is not None else np.nan
        timing, (run["ratio"], run["adj_median_raw"]) = _tests_on(
            t, X, sel, a, b, cache
        )
        run["timing"] = timing
        run["gap_before"] = int(tr[0] - t[a - 1]) if a > 0 else None
        run["gap_after"] = int(t[b] - tr[-1]) if b < t.size else None
    return runs


def _borrow_rates(runs: list[dict[str, Any]]) -> None:
    """Nominal rate for too-short runs, then the declared-rate check.

    A too-short run takes the rate of the nearest run of its recording
    segment that has one; failing that, of the nearest binned run within
    RATE_BORROW_MAX_MS; failing that, its declared rate. Runs are in time
    order and never overlap, so the nearest candidate is the closest one
    before or after: a binary search, O(R log R) in the number of runs. The
    choice equals the plain rule "smallest distance, then earliest start"
    over all candidates.
    """
    if not runs:
        return
    fit = np.array([r["fit"] for r in runs], dtype=np.int64)
    seg = np.array([r["seg"] for r in runs], dtype=np.int64)
    start = np.array([r["start_ms"] for r in runs], dtype=np.int64)
    end = np.array([r["end_ms"] for r in runs], dtype=np.int64)
    idx = np.arange(len(runs))
    # Same-segment candidates have a rate of their own. A too_short run looks
    # further only when its segment has none, so every binned run left is in
    # another segment.
    has_rate = idx[fit != _FIT_SHORT]
    binned = idx[fit == _FIT_BINNED]
    for i in np.flatnonzero(fit == _FIT_SHORT).tolist():
        run = runs[i]
        found = _nearest_sorted(i, has_rate, start, end, seg_of=seg)
        if found is not None:
            run["nominal"], run["source"] = runs[found[0]]["nominal"], _SRC_RUN
            continue
        found = _nearest_sorted(i, binned, start, end, seg_of=None)
        if found is not None and found[1] <= RATE_BORROW_MAX_MS:
            run["nominal"], run["source"] = runs[found[0]]["nominal"], _SRC_NEIGHBOUR
        elif np.isfinite(run["declared"]):
            run["nominal"], run["source"] = run["declared"], _SRC_DECLARED
        else:
            run["nominal"], run["source"] = np.nan, _SRC_NONE
    for run in runs:
        dec, nom = run["declared"], run["nominal"]
        ok = np.isfinite(dec) and np.isfinite(nom)
        run["matches"] = bool(abs(nom - dec) / dec <= RATE_TOL_REL) if ok else None


def _nearest_sorted(
    i: int,
    cand: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    seg_of: np.ndarray | None,
) -> tuple[int, int] | None:
    """(index, distance in ms) of the candidate run nearest to run ``i``.

    ``cand`` holds run indices in time order, never ``i`` itself. With
    ``seg_of`` given, only candidates in run ``i``'s segment count. Ties go to
    the earlier start.
    """
    if cand.size == 0:
        return None
    pos = int(np.searchsorted(cand, i))
    best: tuple[int, int, int] | None = None
    for k in (pos - 1, pos):
        if not 0 <= k < cand.size:
            continue
        j = int(cand[k])
        if seg_of is not None and seg_of[j] != seg_of[i]:
            continue
        dist = max(int(start[i] - end[j]), int(start[j] - end[i]), 0)
        if best is None or (dist, int(start[j])) < best[:2]:
            best = (dist, int(start[j]), j)
    return None if best is None else (best[2], best[0])


def _count_intervals(
    t: np.ndarray,
    run_of: np.ndarray,
    runs: list[dict],
    nominal: np.ndarray,
    max_gap_ms: int,
) -> int:
    """Stores per-run timing-class counts; returns the unclassified count.

    One class per interval between consecutive rate-timeline samples, with
    P the period of the run holding the later sample: a gap longer than
    ``max_gap_ms`` is ``break``; otherwise ``short`` (below P - tol),
    ``normal`` (within tol of P), ``one_missing`` (within tol of 2P),
    ``multi_missing`` (on the grid at 3P or more) or ``ambiguous``, with
    tol = JITTER_TOL_REL x P, ties inclusive. An interval whose run has no
    rate has no class. A run's count includes the interval leading into its
    first sample.

    The classes describe timing regularity and count intervals, never
    samples: an interval of 1.3 P is ``ambiguous`` yet hides no missing
    sample. Where samples are missing is ``pipeline.bridges_missing``.
    """
    for r in runs:
        r.update({f"n_{c}": 0 for c in TIMING_CLASSES})
    if t.size < 2:
        return 0
    with np.errstate(divide="ignore"):
        period = 1000.0 / nominal
    n_runs, n_cls = len(runs), len(TIMING_CLASSES)
    # Counts per (class, run); the unknown class (-1) goes to the last row.
    hits = np.zeros((n_cls + 1) * n_runs, dtype=np.int64)
    # In chunks of intervals, so the float temporaries stay bounded.
    for a in range(1, t.size, INTERVAL_CHUNK):
        b = min(t.size, a + INTERVAL_CHUNK)
        dt = (t[a:b] - t[a - 1 : b - 1]).astype(np.float64)
        later = run_of[a:b]
        p = period[later]
        tol = JITTER_TOL_REL * p
        brk = dt > max_gap_ms
        known = ~brk & np.isfinite(p)
        cls = np.full(dt.size, _IV_UNKNOWN, dtype=np.int8)
        with np.errstate(invalid="ignore"):
            k = np.rint(dt / p)
            cls[known] = _AMBIG
            # Later masks take precedence: on-grid k = 1 or 2 become NORMAL or ONE.
            cls[known & (np.abs(dt - k * p) <= tol) & (k >= 3)] = _MULTI_MISS
            cls[known & (np.abs(dt - 2 * p) <= tol)] = _ONE
            cls[known & (np.abs(dt - p) <= tol)] = _NORMAL
            cls[known & (dt < p - tol)] = _SHORT
        cls[brk] = _BREAK
        del dt, p, tol, brk, known, k
        row = np.where(cls < 0, n_cls, cls).astype(np.int64)
        hits += np.bincount(row * n_runs + later, minlength=hits.size)
    hits = hits.reshape(n_cls + 1, n_runs)
    for code, name in enumerate(TIMING_CLASSES):
        for run, count in zip(runs, hits[code].tolist(), strict=True):
            run[f"n_{name}"] = count
    return int(hits[n_cls].sum())


# --------------------------------------------------------------------------- tables
def rate_change_events(runs: list[dict]) -> list[dict]:
    """One ``rate_change`` event per run that starts at a rate change."""
    return [
        {
            "event_type": "rate_change",
            "start_ms": run["start_ms"],
            "end_ms": None,
            "detail": (
                f"rate run {r - 1} -> {r}: "
                f"{prev['nominal']:.3f} Hz -> {run['nominal']:.3f} Hz"
            ),
        }
        for r, (prev, run) in enumerate(itertools.pairwise(runs), start=1)
        if run["split"] == _SPLIT_RATE
    ]


def runs_table(
    runs: list[dict],
    batch_t: np.ndarray,
    adj_median_g: np.ndarray,
    value_unexplained: np.ndarray,
) -> pd.DataFrame:
    """One row per rate run (schema ``acc_runs``).

    ``adj_median_g`` and ``value_unexplained`` are the per-run results of
    the value test in g, which needs the units (``sampling.annotate``).
    ``n_timing_<class>`` counts the intervals of each timing class that end
    at a sample of the run, including the one leading into its first sample.
    A run with no rate has no class for its other intervals (``report["rates"]
    ["n_timing_unclassified"]``). ``n_batch_rows`` counts batch-stamped
    distinct milliseconds inside the run's time span.
    """

    def col(key: str, dtype: type = np.float64) -> np.ndarray:
        return np.array([r[key] for r in runs], dtype=dtype)

    def nullable(key: str) -> pd.api.extensions.ExtensionArray:
        return pd.array([r[key] for r in runs], dtype="Int64")

    start, end = col("start_ms", np.int64), col("end_ms", np.int64)
    return pd.DataFrame(
        {
            "rate_run_id": np.arange(len(runs), dtype=np.int64),
            "recording_segment_id": col("seg", np.int64),
            "start_ms": start,
            "end_ms": end,
            "duration_s": (end - start) / 1000.0,
            "n_observed": col("n_observed", np.int64),
            "p_hat_ms": col("p_hat"),
            "rate_measured_hz": col("measured"),
            "rate_bin_hz": col("bin"),
            "rate_nominal_hz": col("nominal"),
            "rate_fit": category(col("fit", np.int8), RATE_FITS),
            "rate_source": category(col("source", np.int8), RATE_SOURCES),
            "grid_consistency": col("grid"),
            "continuity": col("cont"),
            **{f"n_timing_{c}": col(f"n_{c}", np.int64) for c in TIMING_CLASSES},
            **{
                key: np.array([r["timing"][key] for r in runs], dtype=np.float64)
                for key in (*_REG_LAG_KEYS, "reg1_implied")
            },
            "adj_vs_two_apart_ratio": col("ratio"),
            "adj_median_g": adj_median_g,
            "value_pattern_unexplained": value_unexplained,
            "rate_unstable": col("unstable", bool),
            "split_reason": category(col("split", np.int8), SPLIT_REASONS),
            "gap_before_ms": nullable("gap_before"),
            "gap_after_ms": nullable("gap_after"),
            "declared_rate_hz": col("declared"),
            "rate_matches_declared": pd.array(
                [r["matches"] for r in runs], dtype="boolean"
            ),
            "n_batch_rows": np.searchsorted(batch_t, end, "right")
            - np.searchsorted(batch_t, start, "left"),
        }
    )
