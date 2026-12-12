"""Row annotation of one device's raw accelerometer deliveries.

Annotates each delivered row with its order, its same-millisecond group, its
source (one device, several devices, a batch-stamped delivery), its sampling
rate, its unit and its validity. :func:`annotate` returns one record per
distinct in-window millisecond (:class:`Annotation`); ``pipeline.py`` builds
the native table and the 5 Hz grid from it. Rate runs and the multi-source
timing test are in ``timing.py``.

The rules, with their reasons, are in ``docs/accelerometer/preprocessing.md``;
decision ids (D3, B4, ...) refer to ``docs/accelerometer/decisions.md``. In
short:

* Rows sharing a millisecond are merged by value, never by input position, so
  the result does not depend on caller order. Exact copies collapse; distinct
  values are never averaged: the millisecond is ``source_ambiguous`` (L29).
* A gap longer than ``max_gap_ms`` splits; exactly ``max_gap_ms`` is bridged
  (D3).
* Batch-stamped rows are a timing diagnostic, ``is_batch``, excluded by
  default (D4).
* Units come from the declared unit, then the platform convention (confirm
  only), then detection, then the record-level unit; g, m/s² and mg are
  converted to g once (D7).
* Values beyond the sensor range are masked and kept (D8). An exact
  (0, 0, 0) vector stays valid and is flagged ``is_ambiguous_zero``; the
  shared eligibility rule (``exclude_ambiguous_zero``) keeps it out of
  features by default. No rule looks at how long zeros last, and stillness
  never makes a row invalid.

Time is integer UTC milliseconds throughout. Timestamps that look like
seconds or microseconds raise :class:`TimestampUnitError`; they are never
rescaled.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.tables import (
    is_int,
    is_real,
    json_float,
    word_counts,
)
from cortex2_engine.accelerometer.timing import (
    TIMING_CONSTANTS,
    rate_change_events,
    rate_timeline,
    runs_table,
)
from cortex2_engine.canonical.episodes import DAY_MS

# Standard gravity, m/s² per g (exact by definition).
G_STANDARD = 9.80665

# Every threshold below is listed with its class and basis in
# docs/accelerometer/preprocessing.md (Configuration and constants); the
# timing thresholds are in timing.py.

# ---- Batch rule (B1, B2) -------------------------------------------------------
# Batch run: consecutive distinct milliseconds, every step <= BATCH_MAX_DT_MS,
# holding >= BATCH_MIN_ROWS distinct values.
BATCH_MAX_DT_MS = 2  # [PROVISIONAL - NEEDS VALIDATION]
BATCH_MIN_ROWS = 3  # [PROVISIONAL - NEEDS VALIDATION]
# Unit convention of the current mindLAMP apps (docs/accelerometer/evidence.md).
# Used only to confirm a detected unit: historical app versions are unchecked.
# [UNVERIFIED - NEEDS SOURCE CHECK]
PLATFORM_UNITS = MappingProxyType({"ios": "g", "android": "m_s2"})

# ---- Value test --------------------------------------------------------------
# Value test: adjacent change >= this x the two-apart change, with a median
# adjacent change above MS_VALUE_ADJ_MIN_G. It raises a review flag on the run
# (``runs.value_pattern_unexplained``) and decides nothing else.
MS_VALUE_RATIO_MIN = 3.0  # [PROVISIONAL - NEEDS VALIDATION]
MS_VALUE_ADJ_MIN_G = 0.10  # [PROVISIONAL - NEEDS VALIDATION]

# ---- Unit detection ----------------------------------------------------------
UNIT_BLOCK_MS = 5_000  # [PROVISIONAL - NEEDS VALIDATION]
UNIT_STILL_REL_SD = 0.02  # [PROVISIONAL - NEEDS VALIDATION]
UNIT_MIN_STILL_BLOCKS = 10  # [PROVISIONAL - NEEDS VALIDATION]
# g band; the m/s² and mg bands are this band x 9.80665 and x 1000.
UNIT_G_BAND = (0.80, 1.25)  # [PROVISIONAL - NEEDS VALIDATION]
# A block is full with this share of its expected samples; a block of a run
# with no rate is never full.
UNIT_STILL_MIN_EXPECTED_FRAC = 0.80  # [PROVISIONAL - NEEDS VALIDATION]
# Median magnitude (raw units) below this: gravity_removed_suspected. Does
# not fire on gravity-removed mg data, whose raw values are 1000 times larger.
UNIT_GRAVITY_REMOVED_VM_MAX = 0.10  # [PROVISIONAL - NEEDS VALIDATION]

# ---- Timestamps and file order -----------------------------------------------
# Sanity conventions and report-only diagnostics, not tuned thresholds. The
# file-order pair changes only the file-order report and its events.
CLOCK_BACKSTEP_MS = 1_000
# A file is descending when MORE than this share of its steps go backward.
FILE_DESCENDING_MIN_FRAC = 0.99
# Report size: lists that can grow with the record are cut, never the counts.
# At most this many clock_backstep events per file (its largest back-steps)
# and file_overlap events per file (its earliest-starting partners); the
# file_order entry keeps the exact counts.
FILE_EVENTS_MAX = 10
# At most this many flagged timing tests in report["multi_source"] (the
# earliest); ``n_tests_flagged`` keeps the count. The multi_source_window
# events, which quality reads, are never cut.
MS_REPORT_MAX_FLAGGED = 100
# Plausible time range [2010-01-01, 2100-01-01) UTC.
PLAUSIBLE_MIN_MS = 1_262_304_000_000
PLAUSIBLE_MAX_MS = 4_102_444_800_000
# Median timestamp below this looks like seconds; at or above the next, like
# microseconds (epoch ms are about 1.7e12). Detection only.
TS_SECONDS_MEDIAN_MAX = 1e11
TS_SUBMS_MEDIAN_MIN = 1e14
# Longest window inferred without an explicit one (92 days): one stray
# plausible timestamp (a clock reset) must not stretch the analysis window.
MAX_INFERRED_WINDOW_MS = 92 * DAY_MS

_RECORDED_CONSTANTS = (
    "BATCH_MAX_DT_MS",
    "BATCH_MIN_ROWS",
    "PLATFORM_UNITS",
    "MS_VALUE_RATIO_MIN",
    "MS_VALUE_ADJ_MIN_G",
    "UNIT_BLOCK_MS",
    "UNIT_STILL_REL_SD",
    "UNIT_MIN_STILL_BLOCKS",
    "UNIT_G_BAND",
    "UNIT_STILL_MIN_EXPECTED_FRAC",
    "UNIT_GRAVITY_REMOVED_VM_MAX",
    "CLOCK_BACKSTEP_MS",
    "FILE_DESCENDING_MIN_FRAC",
    "FILE_EVENTS_MAX",
    "MS_REPORT_MAX_FLAGGED",
    "PLAUSIBLE_MIN_MS",
    "PLAUSIBLE_MAX_MS",
    "TS_SECONDS_MEDIAN_MAX",
    "TS_SUBMS_MEDIAN_MIN",
    "MAX_INFERRED_WINDOW_MS",
)
#: Every annotation constant by lower-case name, read-only: those above plus
#: ``timing.TIMING_CONSTANTS``. It goes into the output footer and the
#: configuration hash, so each value is typed once. Reports carry a copy.
SAMPLING_CONSTANTS: Mapping[str, Any] = MappingProxyType(
    {
        **{
            name.lower(): dict(value) if isinstance(value, Mapping) else value
            for name, value in ((n, globals()[n]) for n in _RECORDED_CONSTANTS)
        },
        **TIMING_CONSTANTS,
    }
)

# Word lists. Positions are the int8 codes used in the arrays.
VALUE_SOURCES = ("observed", "unresolved")
#: Validity reasons in precedence order: a row takes the first that applies.
INVALID_REASONS = (
    "multi_source",
    "source_ambiguous",
    "batch_timing",
    "non_finite",
    "unit_conflict",
    "unit_unknown",
    "out_of_range",
)
UNIT_DETECTED = (
    "g",
    "m_s2",
    "mg",
    "gravity_removed_suspected",
    "unknown",
    "undetermined",
)
UNIT_RESOLVED = ("g", "m_s2", "mg", "unknown")
UNIT_SOURCES = (
    "declared_confirmed",
    "declared_unconfirmed",
    "platform_confirmed",
    "detected",
    "record_level",
    "conflict",
    "none",
)
#: Optional run-level device description. Copied into the report, never
#: inferred; ``declared_unit``, ``os_name``, ``declared_range_g`` and
#: ``declared_sampling_hz`` are used.
DEVICE_METADATA_KEYS = (
    "manufacturer",
    "model",
    "os_name",
    "os_version",
    "app_version",
    "sensor_name",
    "axis_frame",
    "declared_sampling_hz",
    "declared_range_g",
    "declared_unit",
    "declared_resolution",
    "metadata_source",
)
#: The raw columns :func:`annotate` reads, hashed into a run's
#: ``input_sha256`` (:func:`tables.input_sha256`): read as numbers, as words,
#: and by file (codes only, since file names may hold ids). Participant and
#: device ids are only checked to hold one value, so they are not hashed.
INPUT_NUMERIC_COLUMNS = ("timestamp_ms", "x", "y", "z", "sampling_hz")
INPUT_WORD_COLUMNS = ("unit",)
INPUT_CODE_COLUMNS = ("source_file",)

_OBSERVED, _UNRESOLVED = range(2)
(
    _R_MULTI,
    _R_AMBIG,
    _R_BATCH,
    _R_NONFINITE,
    _R_UNIT_CONFLICT,
    _R_UNIT_UNKNOWN,
    _R_RANGE,
) = range(7)
_KNOWN_UNITS = ("g", "m_s2", "mg")
_M_S2_ALIASES = frozenset({"m_s2", "m/s^2", "m/s2", "m/s²", "ms-2", "m s-2", "mps2"})


class TimestampUnitError(ValueError):
    """``timestamp_ms`` looks like seconds or microseconds; it is never rescaled."""


@dataclass(frozen=True)
class AccPreprocessConfig:
    """Decision-level settings of the accelerometer preprocessing.

    Every other threshold is a module constant, recorded through
    :data:`SAMPLING_CONSTANTS` (and the grid constants of ``pipeline.py``).

    Attributes:
        max_gap_ms: A gap longer than this splits recording and signal
            segments; a gap of exactly this is bridged (D3).
            [PROVISIONAL - NEEDS VALIDATION]
        support_period_factor: A grid slot is observation-supported when its
            bracketing native interval is at most this many nominal periods
            (D2, B6; used by ``pipeline.bridges_missing``).
            [PROVISIONAL - NEEDS VALIDATION]
        range_fallback_g: Sensor range used when ``device_metadata`` has no
            ``declared_range_g`` (D8). [PROVISIONAL - NEEDS VALIDATION]
        exclude_batch: Leave batch-stamped rows out of the timing tests and
            mark them ``batch_timing`` (D4 sensitivity switch).
        exclude_ambiguous_zero: Leave valid exact-zero rows
            (``is_ambiguous_zero``) out of feature eligibility (L24). False
            is the labelled inclusion sensitivity. Validity does not depend
            on it.
    """

    max_gap_ms: int = 1_000
    support_period_factor: float = 1.5
    range_fallback_g: float = 16.0
    exclude_batch: bool = True
    exclude_ambiguous_zero: bool = True

    def __post_init__(self) -> None:
        if not is_int(self.max_gap_ms) or self.max_gap_ms <= 0:
            raise ValueError(
                f"max_gap_ms must be a positive whole number; got {self.max_gap_ms!r}"
            )
        # NumPy scalars become plain numbers, so the settings stay JSON.
        object.__setattr__(self, "max_gap_ms", int(self.max_gap_ms))
        factor = self.support_period_factor
        if not is_real(factor) or factor < 1:
            raise ValueError(
                f"support_period_factor must be a finite number >= 1; got {factor!r}"
            )
        if not is_real(self.range_fallback_g) or self.range_fallback_g <= 0:
            raise ValueError(
                "range_fallback_g must be a finite number > 0; "
                f"got {self.range_fallback_g!r}"
            )
        for name in ("support_period_factor", "range_fallback_g"):
            object.__setattr__(self, name, float(getattr(self, name)))
        for name in ("exclude_batch", "exclude_ambiguous_zero"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool; got {getattr(self, name)!r}")

    def to_dict(self) -> dict[str, Any]:
        """All settings as plain JSON values."""
        return asdict(self)


@dataclass(frozen=True, eq=False)
class Annotation:
    """One record per distinct in-window millisecond, in time order.

    All arrays have length G, the number of distinct in-window timestamps.
    Raw rows map to records exactly by ``timestamp_ms``: the raw rows behind a
    record are the in-window raw rows with that timestamp. Treat the arrays as
    read-only: ``timestamp_ms`` may share memory with the input frame.

    Attributes:
        timestamp_ms: int64, strictly increasing delivery times (UTC ms).
        x_g, y_g, z_g: float64 device-frame axes in g, converted once with the
            exact factor of the UTC day's resolved unit. Views of one (G, 3)
            array. NaN when the day's unit is unknown or in conflict, for
            ``unresolved`` records, and for a millisecond with no finite
            value; a non-finite axis of a single delivered row stays as
            delivered. Values of invalid records are kept, never zeroed.
        n_merged: int32, distinct finite values behind the record (>= 1);
            1 for exact copies and for a millisecond with no finite value.
        merge_spread_g: float32, largest per-axis (max - min) over those
            distinct values, in g; NaN when ``n_merged == 1`` or the unit is
            unknown.
        value_source: int8 codes into :data:`VALUE_SOURCES`. ``observed``: one
            delivered value (exact copies collapsed). ``unresolved``:
            ``n_merged >= 2`` distinct values, never averaged; axes NaN and
            ``source_ambiguous`` (L29).
        invalid_reason: int8 codes into :data:`INVALID_REASONS`, -1 when
            valid. The first applicable reason in that order.
        is_ambiguous_zero: bool, one delivered value (``n_merged == 1``)
            that is exactly (0, 0, 0) in raw units (-0.0 counts), whatever
            ``invalid_reason`` is. Never set on a conflict row.
        is_batch: bool, part of a batch-stamped run (timing diagnostic, kept
            whatever ``invalid_reason`` is).
        run_id: int32, ``runs.rate_run_id`` of the record, -1 when the record
            is not on the rate timeline (non-finite, multi-source, or batch
            with ``exclude_batch``). Every valid record has a run.
        unit_code: int8 codes into :data:`UNIT_RESOLVED`: the resolved unit of
            the record's UTC day.
        runs: One row per rate run, schema ``acc_runs``. ``rate_nominal_hz``
            is NaN when no rate is known (``rate_source == "none"``).
        timing_tests: Every multi-source timing test, one dict each (in
            memory only; the report keeps the counts and at most
            MS_REPORT_MAX_FLAGGED flagged tests, so the footers stay bounded).
        report: JSON-ready counts and provenance, including ``config`` and
            ``units["days"]``: one entry per UTC day (``unit_window_id`` =
            ``timestamp_ms // DAY_MS``) with its ``unit_resolved`` and
            ``unit_source``.
    """

    timestamp_ms: np.ndarray
    x_g: np.ndarray
    y_g: np.ndarray
    z_g: np.ndarray
    n_merged: np.ndarray
    merge_spread_g: np.ndarray
    value_source: np.ndarray
    invalid_reason: np.ndarray
    is_ambiguous_zero: np.ndarray
    is_batch: np.ndarray
    run_id: np.ndarray
    unit_code: np.ndarray
    runs: pd.DataFrame
    timing_tests: list[dict[str, Any]]
    report: dict[str, Any]


def annotate(
    df: pd.DataFrame,
    config: AccPreprocessConfig | None = None,
    *,
    window: tuple[int, int] | None = None,
    device_metadata: Mapping[str, Any] | None = None,
    record_unit: str | None = None,
) -> Annotation:
    """Annotates one device's raw accelerometer rows.

    Args:
        df: Raw canonical rows (``schema_specs/accelerometer.yaml``) of one
            participant and one device, in any order. Needs integer
            ``timestamp_ms`` and ``x``, ``y``, ``z``. Optional: ``unit``,
            ``sampling_hz``, ``source_file``, ``device_id``,
            ``participant_id``, ``source_participant_id``. Never modified.
        config: Settings; the defaults when omitted.
        window: Half-open analysis window ``(start_ms, end_ms)``. Inferred as
            ``[min, max + 1)`` of the plausible timestamps when omitted.
        device_metadata: Optional run-level description
            (:data:`DEVICE_METADATA_KEYS`).
        record_unit: Unit found on the full record (:func:`full_record_unit`)
            for a run on a slice of it: "g", "m_s2" or "mg". It replaces only
            this run's record-level detection.

    Returns:
        The :class:`Annotation`.

    Raises:
        TimestampUnitError: The median timestamp looks like seconds or
            microseconds.
        TypeError: ``timestamp_ms`` is not an integer dtype.
        ValueError: A missing column, a null timestamp, more than one
            participant or ``device_id``, a bad window, metadata value or
            ``record_unit``.
    """
    cfg = config if config is not None else AccPreprocessConfig()
    device = _device_metadata(device_metadata)
    if record_unit is not None and record_unit not in _KNOWN_UNITS:
        raise ValueError(
            f"record_unit must be None, 'g', 'm_s2' or 'mg'; got {record_unit!r}"
        )
    ts, xyz = _input_arrays(df)
    n_device_ids = _check_one_source(df)
    if ts.size:
        med = float(np.median(ts))
        if med < TS_SECONDS_MEDIAN_MAX or med >= TS_SUBMS_MEDIAN_MIN:
            looks = "seconds" if med < TS_SECONDS_MEDIAN_MAX else "µs or ns"
            raise TimestampUnitError(
                f"median timestamp_ms is {med:.6g}, which looks like {looks}; "
                "integer milliseconds are needed and timestamps are never rescaled"
            )
    ws, we = _resolve_window(ts, window)
    file_report, events = _file_order_report(df, ts)

    # ---- in-window rows in time order --------------------------------------
    plausible = (ts >= PLAUSIBLE_MIN_MS) & (ts < PLAUSIBLE_MAX_MS)
    inside = (ts >= ws) & (ts < we)
    if window is None:
        # The window was inferred from the plausible rows, so an implausible
        # row is outside it only because of its bad timestamp.
        n_bad_ts, n_outside = int((~plausible).sum()), int((plausible & ~inside).sum())
    else:
        n_outside, n_bad_ts = int((~inside).sum()), int((inside & ~plausible).sum())
    keep = inside & plausible
    del inside, plausible
    declared_by_day = _declared_units_by_day(df, ts, keep)
    take = None if keep.all() else np.flatnonzero(keep)
    del keep
    t_in = ts if take is None else ts[take]
    if t_in.size > 1 and bool(np.any(t_in[1:] < t_in[:-1])):
        order = np.argsort(t_in, kind="stable")
        take = order if take is None else take[order]
        t_in = t_in[order]
        del order
    v_in = xyz if take is None else xyz[take]
    del xyz
    n_in = t_in.size
    starts = (
        np.flatnonzero(np.r_[True, t_in[1:] != t_in[:-1]]) if n_in else _empty_index()
    )
    rate_ms = _declared_rate_per_ms(df, take, starts)
    del take, ts
    groups = _merge_same_ms(t_in, v_in, starts)
    del t_in, v_in, starts
    t_ms, X, n_merged = groups["t"], groups["X"], groups["n_merged"]
    n_ms = t_ms.size
    finite = np.isfinite(X).all(axis=1)
    zero = finite & (n_merged == 1) & (X[:, 0] == 0) & (X[:, 1] == 0) & (X[:, 2] == 0)

    # ---- batch diagnostic and timing set (D4) -------------------------------
    is_batch = _batch_mask(t_ms, finite, n_merged)
    in_timing = finite & ~is_batch if cfg.exclude_batch else finite
    ts_idx = np.flatnonzero(in_timing)
    if n_ms < np.iinfo(np.int32).max:
        ts_idx = ts_idx.astype(np.int32)  # held throughout the rate timeline
    del in_timing

    # ---- multi-source tests and rate runs (timing.py) ----------------------
    tl = rate_timeline(
        t_ms, X, ts_idx, rate_ms, device["declared_sampling_hz"], cfg.max_gap_ms
    )
    del rate_ms, ts_idx
    runs = tl.runs

    # ---- units (D7) -----------------------------------------------------------
    units = _detect_units(
        t_ms=t_ms,
        t=tl.t,
        X=X,
        sel=tl.sel,
        seg=tl.seg,
        run_of=tl.run_of,
        nominal=tl.nominal,
        zero=zero[tl.sel],
        declared_by_day=declared_by_day,
        device=device,
        record_unit=record_unit,
    )
    day_rows, bounds = units["days"], units["bounds"]
    day_len = np.diff(bounds)
    day_scale = np.array([d["scale_to_g"] for d in day_rows], dtype=np.float64)
    run_scale = day_scale[
        np.searchsorted(
            units["day_ids"],
            np.array([r["start_ms"] for r in runs], dtype=np.int64) // DAY_MS,
        )
    ]
    adj_median_g = (
        np.array([r["adj_median_raw"] for r in runs], dtype=np.float64) * run_scale
    )
    ratio = np.array([r["ratio"] for r in runs], dtype=np.float64)
    # A review flag on the run only. With an unknown unit the change cannot be
    # put in g, so the unit-free ratio alone decides.
    big_change = np.where(
        np.isfinite(adj_median_g),
        adj_median_g > MS_VALUE_ADJ_MIN_G,
        ~np.isfinite(run_scale),
    )
    bad_run = (ratio >= MS_VALUE_RATIO_MIN) & big_change  # False for a NaN ratio
    day_unit = [UNIT_RESOLVED.index(d["unit_resolved"]) for d in day_rows]
    unit_code = np.repeat(np.array(day_unit, dtype=np.int8), day_len)
    scale = np.repeat(day_scale, day_len)
    X *= scale[:, None]  # the one unit conversion

    # ---- value checks: range and exact zero (D8) -------------------------------
    range_g = device["declared_range_g"]
    range_source = "device_metadata" if range_g is not None else "config_fallback"
    range_g = float(range_g) if range_g is not None else float(cfg.range_fallback_g)
    out_of_range = np.abs(X[:, 0]) > range_g
    out_of_range |= np.abs(X[:, 1]) > range_g
    out_of_range |= np.abs(X[:, 2]) > range_g
    # B4: both mindLAMP apps record gravity-included acceleration, so a day
    # detected as gravity-removed never resolves a unit and its rows are invalid
    # by unit first. Zeros on such days are only counted.
    n_zero_gravity_removed = sum(
        int(np.count_nonzero(zero[lo:hi]))
        for d, lo, hi in zip(day_rows, bounds[:-1], bounds[1:], strict=True)
        if d["unit_detected"] == "gravity_removed_suspected"
    )
    # L24: an exact zero is ambiguous (no verified placeholder
    # convention), not invalid. It stays valid with its value and is flagged;
    # eligibility decides whether features use it. No rule looks at how long
    # zeros last.
    n_zero = int(zero.sum())

    # ---- same-ms conflicts: never averaged (L29) -------------------------------
    # Nothing in the input shows that distinct values at one millisecond come
    # from one source, so the record is unresolved (axes NaN) and
    # source_ambiguous, which outranks the value reasons. The timing tests and
    # unit detection above saw the mean of every member.
    c_ms = groups["conflict_ms"]
    c_scale = scale[c_ms]
    value_source = np.full(n_ms, _OBSERVED, dtype=np.int8)
    value_source[c_ms] = _UNRESOLVED
    X[c_ms] = np.nan
    source_ambiguous = np.zeros(n_ms, dtype=bool)
    source_ambiguous[c_ms] = True
    spread = np.full(n_ms, np.nan, dtype=np.float32)
    spread[c_ms] = groups["conflict_spread"] * c_scale
    del scale, c_scale
    # Batch milliseconds whose values pass every value check (finite in a known
    # unit, in range): batch_timing outranks the value reasons.
    b = np.flatnonzero(is_batch)
    n_batch_value_ok = int(np.sum(np.isfinite(X[b]).all(axis=1) & ~out_of_range[b]))
    del b

    # ---- invalid reason: the first that applies -------------------------------
    day_state = np.array(
        [
            _R_UNIT_CONFLICT if d["unit_source"] == "conflict" else _R_UNIT_UNKNOWN
            for d in day_rows
        ],
        dtype=np.int8,
    )
    day_state[np.isfinite(day_scale)] = -1
    unit_reason = np.repeat(day_state, day_len)
    reason = np.full(n_ms, -1, dtype=np.int8)
    for code, mask in (
        (_R_RANGE, out_of_range),
        (_R_UNIT_UNKNOWN, unit_reason == _R_UNIT_UNKNOWN),
        (_R_UNIT_CONFLICT, unit_reason == _R_UNIT_CONFLICT),
        (_R_NONFINITE, ~finite),
        (_R_BATCH, is_batch & cfg.exclude_batch),
        (_R_AMBIG, source_ambiguous),
        (_R_MULTI, tl.multi_source),
    ):
        reason[mask] = code

    # ---- runs table and report --------------------------------------------------
    n_valid = int(np.sum(reason < 0))
    n_zero_valid = int(np.sum(zero & (reason < 0)))
    batch_t = t_ms[is_batch]
    runs_df = runs_table(runs, batch_t, adj_median_g, bad_run)
    events += tl.events + rate_change_events(runs) + _unit_change_events(day_rows)
    events.sort(key=lambda e: (e["start_ms"], e["event_type"], e["detail"]))
    flagged = [x for x in tl.tests if x["multi_source_suspected"]]
    report = {
        "window_start_ms": ws,
        "window_end_ms": we,
        "window_source": "inferred" if window is None else "explicit",
        "config": cfg.to_dict(),
        "device_metadata": device,
        "n_device_ids": n_device_ids,
        "rows": {
            "n_input": len(df),
            "n_out_of_window": n_outside,
            "n_invalid_timestamp": n_bad_ts,
            "n_in_window": int(n_in),
            "n_non_finite_members_dropped": groups["n_dropped"],
        },
        "native": {
            "n_ms": int(n_ms),
            "n_valid": n_valid,
            "n_feature_eligible": (
                n_valid - n_zero_valid if cfg.exclude_ambiguous_zero else n_valid
            ),
            "n_multi_row_ms": groups["n_multi_row_ms"],
            "value_source": word_counts(value_source, VALUE_SOURCES),
            "invalid_reason": word_counts(reason, INVALID_REASONS),
        },
        "batch": {
            "excluded": cfg.exclude_batch,
            "n_ms": int(batch_t.size),
            "n_values": int(n_merged[is_batch].sum()),
            "n_ms_value_ok": n_batch_value_ok,
        },
        "zero": {
            "n_ms": n_zero,
            "n_valid": n_zero_valid,
            "n_on_gravity_removed_day": n_zero_gravity_removed,
            "n_conflicts_with_zero_member": int(groups["conflict_zero"].sum()),
        },
        "range": {"range_g": range_g, "range_source": range_source},
        "units": {
            "days": day_rows,
            "record_level": units["record_level"],
            "record_unit_supplied": record_unit,
            "platform": units["platform"],
        },
        "rates": {
            "n_runs": len(runs),
            "sampling_hz_column_present": "sampling_hz" in df.columns,
            "device_declared_sampling_hz": device["declared_sampling_hz"],
            "n_timing_unclassified": tl.n_unclassified,
            "n_rate_unstable_spans": tl.n_spans,
        },
        "multi_source": {
            "n_tests": len(tl.tests),
            "n_tests_flagged": len(flagged),
            "n_stretches_excluded": tl.n_excluded,
            "flagged_tests": flagged[:MS_REPORT_MAX_FLAGGED],
            "flagged_tests_truncated": len(flagged) > MS_REPORT_MAX_FLAGGED,
        },
        "events": events,
        "file_order": file_report,
    }
    return Annotation(
        timestamp_ms=t_ms,
        x_g=X[:, 0],
        y_g=X[:, 1],
        z_g=X[:, 2],
        n_merged=n_merged,
        merge_spread_g=spread,
        value_source=value_source,
        invalid_reason=reason,
        is_ambiguous_zero=zero,
        is_batch=is_batch,
        run_id=tl.run_id,
        unit_code=unit_code,
        runs=runs_df,
        timing_tests=tl.tests,
        report=report,
    )


def full_record_unit(report: Mapping[str, Any]) -> str:
    """Returns the unit a full-record run found, for runs on slices of it.

    Pass the result as ``record_unit`` to the slice runs. Nothing is guessed.

    Args:
        report: The ``report`` of a run on the participant's full record.

    Returns:
        "g", "m_s2" or "mg": the record-level detection.

    Raises:
        ValueError: The run itself used a supplied unit, the record-level
            detection found no unit, or some UTC day resolved to another unit.
    """
    units = report["units"]
    if units["record_unit_supplied"] is not None:
        raise ValueError("this run used a supplied unit itself; pass a full-record run")
    detected = units["record_level"]["unit_detected"]
    if detected not in _KNOWN_UNITS:
        raise ValueError(
            f"the full-record run found no record-level unit (got {detected!r})"
        )
    resolved = {d["unit_resolved"] for d in units["days"]} - {"unknown"}
    if resolved - {detected}:
        raise ValueError(
            f"UTC days of the full record resolved to {sorted(resolved)}; "
            "no single unit can be supplied"
        )
    return detected


# --------------------------------------------------------------------------- input
def _empty_index() -> np.ndarray:
    return np.empty(0, dtype=np.int64)


def _device_metadata(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = dict.fromkeys(DEVICE_METADATA_KEYS)
    if meta is None:
        return out
    unknown = sorted(set(meta) - set(DEVICE_METADATA_KEYS))
    if unknown:
        raise ValueError(f"unknown device_metadata keys {unknown}")
    for key, value in meta.items():
        if isinstance(value, np.generic):
            value = value.item()  # NumPy scalars become plain JSON values
        plain = value is None or isinstance(value, (str, int, bool))
        if not plain and not (isinstance(value, float) and math.isfinite(value)):
            raise ValueError(
                f"device_metadata {key} must be None, str, int, bool or a finite "
                f"float; got {value!r}"
            )
        out[key] = value
    for key in ("declared_sampling_hz", "declared_range_g"):
        if out[key] is not None:
            if not is_real(out[key]) or out[key] <= 0:
                raise ValueError(f"device_metadata {key} must be a number > 0")
            out[key] = float(out[key])
    unit = out["declared_unit"]
    if unit is not None and _normalise_declared_unit(unit) == "unknown":
        raise ValueError(f"device_metadata declared_unit {unit!r} is not g, m/s² or mg")
    return out


def _input_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    missing = [c for c in ("timestamp_ms", "x", "y", "z") if c not in df.columns]
    if missing:
        raise ValueError(f"accelerometer rows need columns {missing}")
    col = df["timestamp_ms"]
    if bool(col.isna().any()):
        raise ValueError(f"timestamp_ms has {int(col.isna().sum())} null values")
    if len(col) and not pd.api.types.is_integer_dtype(col.dtype):
        raise TypeError(
            f"timestamp_ms must be integer milliseconds; got dtype {col.dtype}"
        )
    ts = col.to_numpy(dtype=np.int64)
    xyz = np.empty((len(df), 3), dtype=np.float64)
    for k, c in enumerate(("x", "y", "z")):
        xyz[:, k] = pd.to_numeric(df[c], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    return ts, xyz


def _check_one_source(df: pd.DataFrame) -> int:
    """Refuses rows of several participants or devices; returns the device count."""
    for col in ("source_participant_id", "participant_id", "device_id"):
        if col in df.columns and df[col].nunique(dropna=True) > 1:
            raise ValueError(
                f"{col} holds several values; pass one participant and device"
            )
    return int(df["device_id"].nunique(dropna=True)) if "device_id" in df.columns else 0


def _resolve_window(ts: np.ndarray, window: tuple[int, int] | None) -> tuple[int, int]:
    if window is not None:
        ws, we = window
        if not (is_int(ws) and is_int(we)):
            raise ValueError("window must hold two integer epoch milliseconds")
        if we <= ws:
            raise ValueError("window end must be greater than window start")
        return int(ws), int(we)
    ok = ts[(ts >= PLAUSIBLE_MIN_MS) & (ts < PLAUSIBLE_MAX_MS)]
    if ok.size == 0:
        raise ValueError("no plausible timestamps; pass an explicit window")
    ws, we = int(ok.min()), int(ok.max()) + 1
    if we - ws > MAX_INFERRED_WINDOW_MS:
        raise ValueError(
            f"the rows span {(we - ws) / DAY_MS:.1f} days, more than "
            f"{MAX_INFERRED_WINDOW_MS / DAY_MS:.0f}; a stray timestamp (a clock "
            "reset) would stretch the analysis window. Pass an explicit window."
        )
    return ws, we


def _declared_units_by_day(
    df: pd.DataFrame, ts: np.ndarray, keep: np.ndarray
) -> dict[int, set[str]]:
    """Known declared units (g, m_s2, mg) of the in-window rows, per UTC day."""
    if "unit" not in df.columns:
        return {}
    codes, uniques = pd.factorize(df["unit"])
    norm = [_normalise_declared_unit(u) for u in uniques]
    known = np.array(
        [_KNOWN_UNITS.index(u) if u in _KNOWN_UNITS else -1 for u in norm] + [-1]
    )
    code = known[codes]  # a null (code -1) picks the trailing -1
    sel = keep & (code >= 0)
    out: dict[int, set[str]] = {}
    for pair in np.unique(ts[sel] // DAY_MS * 4 + code[sel]).tolist():
        out.setdefault(pair // 4, set()).add(_KNOWN_UNITS[pair % 4])
    return out


def _declared_rate_per_ms(
    df: pd.DataFrame, take: np.ndarray | None, starts: np.ndarray
) -> np.ndarray | None:
    """Declared ``sampling_hz`` per distinct millisecond (largest of its rows)."""
    if "sampling_hz" not in df.columns:
        return None
    rate = pd.to_numeric(df["sampling_hz"], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if take is not None:
        rate = rate[take]
    # A new array: ``to_numpy`` may return a read-only view of the caller's frame.
    rate = np.where((rate > 0) & np.isfinite(rate), rate, np.nan)
    if starts.size == 0:
        return np.empty(0)
    with np.errstate(invalid="ignore"):
        return np.fmax.reduceat(rate, starts)


# --------------------------------------------------------------------------- groups
def _merge_same_ms(t: np.ndarray, v: np.ndarray, starts: np.ndarray) -> dict[str, Any]:
    """One value per distinct millisecond of the sorted rows ``t``, ``v``.

    Only groups of two or more rows are processed. Their non-finite members
    are dropped and counted; members are sorted by value bits so that exact
    copies collapse and the sums do not depend on input order; the
    representative is the mean of the distinct finite values. That mean
    feeds only the timing tests and unit detection: ``annotate`` leaves a
    group with two or more distinct values (``conflict_ms``) unresolved.
    Their spread and whether one member is an exact zero are kept for the
    report.
    """
    n_ms = starts.size
    size = np.diff(starts, append=t.size)
    multi = size > 1
    n_merged = np.ones(n_ms, dtype=np.int32)
    out = {
        "t": t if n_ms == t.size else t[starts],
        "n_merged": n_merged,
        "conflict_ms": _empty_index(),
        "conflict_spread": np.empty(0),
        "conflict_zero": np.zeros(0, dtype=bool),
        "n_dropped": 0,
        "n_multi_row_ms": int(multi.sum()),
    }
    if not multi.any():
        out["X"] = v
        return out
    X = v[starts]
    rows = np.flatnonzero(np.repeat(multi, size))
    gid = np.repeat(np.flatnonzero(multi), size[multi])
    vals = v[rows] + 0.0  # -0.0 becomes 0.0, so copies compare by value
    finite = np.isfinite(vals).all(axis=1)
    out["n_dropped"] = int((~finite).sum())
    gid, vals = gid[finite], vals[finite]
    bits = vals.view(np.int64)
    order = np.lexsort((bits[:, 2], bits[:, 1], bits[:, 0], gid))
    gid, vals, bits = gid[order], vals[order], bits[order]
    distinct = np.r_[True, (gid[1:] != gid[:-1]) | (bits[1:] != bits[:-1]).any(axis=1)]
    gid, vals = gid[distinct], vals[distinct]
    X[multi] = np.nan  # a group with no finite member has no value
    if gid.size:
        g0 = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
        g = gid[g0]
        count = np.diff(g0, append=gid.size)
        total = np.add.reduceat(vals, g0, axis=0)
        X[g] = total / count[:, None]
        n_merged[g] = count
        two = count > 1
        rng = np.maximum.reduceat(vals, g0) - np.minimum.reduceat(vals, g0)
        out["conflict_spread"] = rng.max(axis=1)[two]
        out["conflict_ms"] = g[two]
        is_zero = (vals == 0.0).all(axis=1)
        out["conflict_zero"] = np.logical_or.reduceat(is_zero, g0)[two]
    out["X"] = X
    return out


def _batch_mask(t: np.ndarray, finite: np.ndarray, n_merged: np.ndarray) -> np.ndarray:
    """Distinct finite milliseconds in a batch-stamped run (D4).

    A batch run is a maximal run of consecutive finite milliseconds with
    every step <= BATCH_MAX_DT_MS holding >= BATCH_MIN_ROWS distinct values
    (>= 3 rows, every step <= 2 ms, exact copies removed), on the collapsed
    timeline.
    """
    is_batch = np.zeros(t.size, dtype=bool)
    idx = np.flatnonzero(finite)
    if idx.size == 0:
        return is_batch
    tf = t[idx]
    cluster = np.r_[0, np.cumsum(np.diff(tf) > BATCH_MAX_DT_MS, dtype=np.int64)]
    total = np.bincount(cluster, weights=n_merged[idx])
    is_batch[idx] = total[cluster] >= BATCH_MIN_ROWS
    return is_batch


# --------------------------------------------------------------------------- units
def _normalise_declared_unit(value: object) -> str:
    if not isinstance(value, str):
        return "unknown"
    text = value.strip().lower()
    if text in ("g", "mg"):
        return text
    return "m_s2" if text in _M_S2_ALIASES else "unknown"


def _classify_g_est(g_est: float) -> str:
    lo, hi = UNIT_G_BAND
    for unit, factor in (("g", 1.0), ("m_s2", G_STANDARD), ("mg", 1000.0)):
        if lo * factor <= g_est <= hi * factor:
            return unit
    return "unknown"


def _scale_to_g(unit: str) -> float:
    return {"g": 1.0, "m_s2": 1.0 / G_STANDARD, "mg": 1e-3}.get(unit, math.nan)


def _resolve_unit(
    declared: str, platform: str | None, detected: str, record_unit: str
) -> tuple[str, str]:
    """(unit, source) by the D7 hierarchy; disagreements are conflicts.

    A gravity-removed detection disagrees with every unit, so such a day is
    a conflict when a unit is declared or the platform is known, and unknown
    otherwise (B4 in docs/accelerometer/decisions.md).

    1. A declared unit (one per day) needs detection to agree or be
       ``undetermined``; it also conflicts with a different platform unit.
    2. The platform convention only confirms a detection: a different
       detection is a conflict, an undetermined one skips this level.
    3. The day's detection, then the record-level unit for an undetermined
       day (a record-level unit that contradicts the platform conflicts).
    4. Otherwise unknown.
    """
    if declared == "conflict":
        return "unknown", "conflict"
    if declared in _KNOWN_UNITS:
        if platform is not None and platform != declared:
            return "unknown", "conflict"
        if detected == declared:
            return declared, "declared_confirmed"
        if detected == "undetermined":
            return declared, "declared_unconfirmed"
        return "unknown", "conflict"
    if platform is not None and detected != "undetermined":
        return (
            (platform, "platform_confirmed")
            if detected == platform
            else ("unknown", "conflict")
        )
    if detected in _KNOWN_UNITS:
        return detected, "detected"
    if detected == "undetermined" and record_unit in _KNOWN_UNITS:
        if platform is not None and record_unit != platform:
            return "unknown", "conflict"
        return record_unit, "record_level"
    return "unknown", "none"


def _detect_units(
    *,
    t_ms: np.ndarray,
    t: np.ndarray,
    X: np.ndarray,
    sel: np.ndarray,
    seg: np.ndarray,
    run_of: np.ndarray,
    nominal: np.ndarray,
    zero: np.ndarray,
    declared_by_day: Mapping[int, set[str]],
    device: Mapping[str, Any],
    record_unit: str | None,
) -> dict[str, Any]:
    """Unit per UTC day and for the record (D7).

    Detection uses full 5 s still blocks of the rate timeline ``t`` (rows
    ``X[sel]``; recording segment ``seg``, rate run ``run_of``), cut at
    recording segments, leaving exact zeros (``zero``) out of the block
    statistics (B4). Every UTC day holding a distinct in-window millisecond
    (``t_ms``) gets a record.
    """
    keep = ~zero
    if not keep.all():
        t, sel, seg, run_of = t[keep], sel[keep], seg[keep], run_of[keep]
    xs = X[sel]
    vm = np.sqrt(np.einsum("ij,ij->i", xs, xs))
    del xs
    b0, size, mean, sd, full = block_stats(t, seg, vm, nominal, run_of)
    row_full = np.repeat(full, size)
    block_day = t[b0] // DAY_MS  # a day is a whole number of blocks
    record = _detect_one(vm[row_full], mean[full], sd[full])
    record_eff = record_unit if record_unit is not None else record["unit_detected"]
    os_name = device["os_name"]
    platform = (
        PLATFORM_UNITS.get(os_name.strip().lower())
        if isinstance(os_name, str)
        else None
    )
    meta = (
        set()
        if device["declared_unit"] is None
        else {_normalise_declared_unit(device["declared_unit"])}
    )

    # Days holding at least one distinct millisecond, and where they start.
    day_ids = _empty_index()
    bounds = np.zeros(1, dtype=np.int64)
    if t_ms.size:
        span = np.arange(t_ms[0] // DAY_MS, t_ms[-1] // DAY_MS + 2)
        edges = np.searchsorted(t_ms, span * DAY_MS)
        nonempty = edges[1:] > edges[:-1]
        day_ids = span[:-1][nonempty]
        bounds = np.r_[edges[:-1][nonempty], t_ms.size]
    days = []
    for day in day_ids.tolist():
        lo, hi = np.searchsorted(t, [day * DAY_MS, (day + 1) * DAY_MS])
        blo, bhi = np.searchsorted(block_day, [day, day + 1])
        bfull = full[blo:bhi]
        det = _detect_one(
            vm[lo:hi][row_full[lo:hi]], mean[blo:bhi][bfull], sd[blo:bhi][bfull]
        )
        found = declared_by_day.get(day, set())
        units = found | meta
        declared = (
            units.pop() if len(units) == 1 else ("conflict" if units else "unknown")
        )
        resolved, source = _resolve_unit(
            declared, platform, det["unit_detected"], record_eff
        )
        days.append(
            _json_record(
                {
                    "unit_window_id": day,
                    "n_observed": int(hi - lo),
                    **det,
                    "unit_declared": declared,
                    "units_declared": sorted(found),
                    "unit_resolved": resolved,
                    "unit_source": source,
                    "scale_to_g": _scale_to_g(resolved),
                }
            )
        )
    return {
        "days": days,
        "day_ids": day_ids,
        "bounds": bounds,
        "platform": platform,
        "record_level": _json_record(record),
    }


def block_stats(
    t: np.ndarray,
    seg: np.ndarray,
    vm: np.ndarray,
    nominal_hz: np.ndarray,
    rate_of: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Statistics of the UNIT_BLOCK_MS blocks of rows ``t``, cut where ``seg`` changes.

    The one block definition: unit detection here and the calibration
    diagnostics of ``quality.py`` both use it, so a block and a full block
    mean the same in both.

    Args:
        t: Row times, in order.
        seg: Segment of each row; a block never spans two.
        vm: Vector magnitude of each row.
        nominal_hz: Nominal rate, indexed by ``rate_of``.
        rate_of: Index into ``nominal_hz`` of each row.

    Returns:
        First row, size, VM mean and VM SD of each block, and whether it is
        full: at least UNIT_STILL_MIN_EXPECTED_FRAC of its expected samples. A
        block with no rate is never full (NaN compares False).
    """
    if not t.size:
        none = _empty_index()
        return none, none, np.empty(0), np.empty(0), np.zeros(0, dtype=bool)
    blk = t // UNIT_BLOCK_MS
    b0 = np.flatnonzero(np.r_[True, (blk[1:] != blk[:-1]) | (seg[1:] != seg[:-1])])
    del blk
    size = np.diff(b0, append=t.size)
    mean = np.add.reduceat(vm, b0) / size
    sd = np.sqrt(np.add.reduceat((vm - np.repeat(mean, size)) ** 2, b0) / size)
    expected = nominal_hz[rate_of[b0]] * UNIT_BLOCK_MS / 1000.0
    return b0, size, mean, sd, size >= UNIT_STILL_MIN_EXPECTED_FRAC * expected


def _json_record(record: dict[str, Any]) -> dict[str, Any]:
    """The record with non-finite floats as None (valid JSON)."""
    return {k: json_float(v) if isinstance(v, float) else v for k, v in record.items()}


def _detect_one(
    vm_full: np.ndarray, block_means: np.ndarray, block_sds: np.ndarray
) -> dict[str, Any]:
    """Unit detection on one day (or the record) from its full blocks.

    The block means of the still blocks estimate 1 g in raw units; their
    median is classified by :data:`UNIT_G_BAND`.

    ``n_still_blocks`` is always reported, also when the gravity-removed check
    decides first.
    """
    out: dict[str, Any] = {
        "n_full_blocks": int(block_means.size),
        "vm_median_window": np.nan,
        "n_still_blocks": 0,
        "g_est": np.nan,
        "unit_detected": "undetermined",
    }
    if block_means.size == 0:
        return out
    out["vm_median_window"] = float(np.median(vm_full))
    still = block_sds < UNIT_STILL_REL_SD * float(np.median(block_means))
    out["n_still_blocks"] = int(still.sum())
    if block_means.size < UNIT_MIN_STILL_BLOCKS:
        return out
    if out["vm_median_window"] < UNIT_GRAVITY_REMOVED_VM_MAX:
        out["unit_detected"] = "gravity_removed_suspected"
        return out
    if out["n_still_blocks"] < UNIT_MIN_STILL_BLOCKS:
        return out
    out["g_est"] = float(np.median(block_means[still]))
    out["unit_detected"] = _classify_g_est(out["g_est"])
    return out


# --------------------------------------------------------------------------- events
def _file_order_report(
    df: pd.DataFrame, ts: np.ndarray
) -> tuple[list[dict], list[dict]]:
    """Per-file order, clock back-steps and overlaps.

    Files are named only by ``file_index`` (order of first appearance): no
    file name or hash of one enters the report, since names may hold ids.

    ``file_order`` is ``descending`` above FILE_DESCENDING_MIN_FRAC backward
    steps, ``ascending`` at or below 1 - that share, else ``mixed``. A
    backward step larger than CLOCK_BACKSTEP_MS in a file that is not
    descending is a clock back-step: in a short file one jump alone is more
    than 1 % of the steps, and tiny reorders must not hide it. Each file
    entry counts its back-steps (``n_clock_backsteps``) and the files it
    overlaps in time (``n_overlapping_files``); events list at most
    FILE_EVENTS_MAX of each per file (the largest back-steps, the
    earliest-starting overlapping files), so the report stays bounded for
    shuffled rows or many overlapping exports.
    """
    if "source_file" in df.columns:
        codes, files = pd.factorize(df["source_file"], use_na_sentinel=False)
    else:
        codes, files = np.zeros(ts.size, dtype=np.int64), [None] if ts.size else []
    report: list[dict] = []
    events: list[dict] = []
    # Files numbered in order of first appearance; rows kept in source order.
    by_file = np.argsort(codes, kind="stable")
    cuts = np.searchsorted(codes[by_file], np.arange(len(files) + 1))
    ranges = []
    for k in range(len(files)):
        ft = ts[by_file[cuts[k] : cuts[k + 1]]]
        steps = np.diff(ft)
        back = steps < 0
        n_back = int(back.sum())
        frac = n_back / steps.size if steps.size else 0.0
        if steps.size and frac > FILE_DESCENDING_MIN_FRAC:
            order = "descending"
        elif frac <= 1.0 - FILE_DESCENDING_MIN_FRAC:
            order = "ascending"
        else:
            order = "mixed"
        jumps = (
            np.flatnonzero(steps < -CLOCK_BACKSTEP_MS)
            if order != "descending"
            else np.empty(0, dtype=np.int64)
        )
        report.append(
            {
                "file_index": k,
                "n_rows": int(ft.size),
                "n_backward_steps": n_back,
                "max_backward_step_ms": int(-steps[back].min()) if n_back else 0,
                "file_order": order,
                "n_clock_backsteps": int(jumps.size),
                "n_overlapping_files": 0,
            }
        )
        if ft.size:
            ranges.append((int(ft.min()), int(ft.max()), k))
        if order == "descending":
            events.append(
                {
                    "event_type": "file_descending",
                    "start_ms": int(ft.min()),
                    "end_ms": int(ft.max()),
                    "detail": f"file #{k} is in descending time order",
                }
            )
            continue
        if jumps.size > FILE_EVENTS_MAX:
            # The largest back-steps (the earlier on a tie), in file order.
            largest = np.argsort(steps[jumps], kind="stable")[:FILE_EVENTS_MAX]
            jumps = np.sort(jumps[largest])
        for j in jumps.tolist():
            events.append(
                {
                    "event_type": "clock_backstep",
                    "start_ms": int(ft[j + 1]),
                    "end_ms": int(ft[j]),
                    "detail": f"backward step of {int(-steps[j])} ms inside file #{k}",
                }
            )

    sorted_times: dict[int, np.ndarray] = {}

    def n_rows(k: int, lo: int, hi: int) -> int:
        if k not in sorted_times:
            sorted_times[k] = np.sort(ts[by_file[cuts[k] : cuts[k + 1]]])
        ft = sorted_times[k]
        return int(np.searchsorted(ft, hi, "right") - np.searchsorted(ft, lo, "left"))

    # Sweep the files by first time: a file overlaps only the files that
    # start before it ends, so only overlapping pairs are visited.
    ranges.sort()
    n_listed = [0] * len(files)
    for i, (lo_i, hi_i, k_i) in enumerate(ranges):
        j = i + 1
        while j < len(ranges) and ranges[j][0] <= hi_i:
            lo, hi_j, k_j = ranges[j]
            j += 1
            report[k_i]["n_overlapping_files"] += 1
            report[k_j]["n_overlapping_files"] += 1
            if n_listed[k_i] >= FILE_EVENTS_MAX:
                continue
            n_listed[k_i] += 1
            hi = min(hi_i, hi_j)
            ka, kb = sorted((k_i, k_j))
            events.append(
                {
                    "event_type": "file_overlap",
                    "start_ms": lo,
                    "end_ms": hi,
                    "detail": (
                        f"file #{ka} and file #{kb} overlap in time: "
                        f"{n_rows(ka, lo, hi)} and {n_rows(kb, lo, hi)} rows in "
                        "the shared range"
                    ),
                }
            )
    return report, events


def _unit_change_events(days: list[dict]) -> list[dict]:
    events = []
    last = None
    for day in days:
        if day["n_observed"] == 0 or day["unit_resolved"] == "unknown":
            continue
        if last is not None and day["unit_resolved"] != last:
            start = day["unit_window_id"] * DAY_MS
            events.append(
                {
                    "event_type": "unit_change",
                    "start_ms": start,
                    "end_ms": start + DAY_MS,
                    "detail": f"unit changed from {last} to {day['unit_resolved']}",
                }
            )
        last = day["unit_resolved"]
    return events
