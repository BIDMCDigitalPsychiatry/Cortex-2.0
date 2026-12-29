"""Standardized data quality of one device's preprocessed accelerometer record.

:func:`quality_tables` reads the outputs of :func:`pipeline.preprocess` and
:func:`pipeline.grid_5hz` once and returns four additive tables: UTC epochs,
local days, interval and gap histograms, and one record row. It adds no
preprocessing: runs, segments, validity, eligibility and grid provenance are taken as
given. Every stored value is an integer count, a millisecond total or a float
sum, so days and the record are sums of epochs and ratios are formed only
after summing (the ``derived:`` blocks of ``schema_specs/acc_quality_*.yaml``).

Expected counts never come from stored rows. Every in-window millisecond is in
exactly one of seven time states (:data:`TIME_STATES`), built from the rate
runs and the multi-source events; the native expected count is time times
rate, and the expected grid slots are arithmetic. Silence carries no rate
(``gap_carry="none"``); the midpoint carry is a labelled sensitivity
analysis, and an external rate enters only with its provenance. Days follow rule A in an
explicit IANA zone (:func:`day_starts_utc_ms`). The definitions are in
``docs/accelerometer/quality.md``.

Calibration figures are record-level diagnostics of the gravity reading in
still blocks. This module does not infer non-wear, sleep or malfunction, score a
record or change validity.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.pipeline import (
    GRID_VALUE_SOURCES,
    SLOT_MS,
    AccPreprocessResult,
    bridges_missing,
    check_preprocess_outputs,
)
from cortex2_engine.accelerometer.sampling import (
    DEVICE_METADATA_KEYS,
    INVALID_REASONS,
    UNIT_BLOCK_MS,
    UNIT_MIN_STILL_BLOCKS,
    UNIT_SOURCES,
    UNIT_STILL_REL_SD,
    AccPreprocessConfig,
    block_stats,
)
from cortex2_engine.accelerometer.tables import (
    RUN_ID_ATTR,
    category,
    config_hash,
    is_int,
    is_real,
)

#: Enters ``quality_config_hash``. Increment this version whenever the quality
#: tables change for the same inputs and settings; independent of
#: ``pipeline.CODE_VERSION``, which covers preprocess and the grid.
QUALITY_CODE_VERSION = "accq-1.0"
# Longest epoch (1 h). Every rule-A day start strictly inside the window must
# also be a multiple of epoch_ms, so no epoch straddles a day. An epoch_ms that
# divides 60,000 (5, 6 or 10 s) meets this in every IANA zone with any HH:MM
# boundary (offsets and transitions are whole minutes); 7 s never does.
MAX_EPOCH_MS = 3_600_000
# Rows per chunk of the native and grid passes, and the most epochs one chunk
# spans (bounds the dense bincounts). Outputs do not depend on them.
CHUNK_ROWS = 1 << 18
CHUNK_EPOCHS = 1 << 16
# A still-block mean below -this and one above +this on every axis: enough
# orientations for a sphere fit. Published value (van Hees et al. 2014, J Appl
# Physiol 117:738-744), adapted use: here it gates a record-level diagnostic
# on 5 s blocks with a VM-SD still test, not the GGIR fit (evidence.md).
# [UNVERIFIED - NEEDS SOURCE CHECK]: applicability to phones.
CAL_SPHERE_AXIS_G = 0.3  # [PROVISIONAL - NEEDS VALIDATION]
#: Lower edges in ms of the ``segment_gap_ms`` histogram bins: 100 per decade
#: from 1 ms to 1e9 ms, rounded to whole ms (780 edges); the last bin is open.
SEGMENT_GAP_EDGES_MS = np.unique(np.rint(10 ** (np.arange(901) / 100))).astype(np.int64)

#: Time states, in priority order (the first that holds wins).
TIME_STATES = (
    "multi_source",
    "run_binned",
    "run_uncertain",
    "run_rate_unknown",
    "gap_carried",
    "gap_carried_uncertain",
    "gap_rate_unknown",
)
#: ``invalid_class`` of acc_native.
INVALID_CLASSES = ("source", "unavailable", "confirmed_invalid")
_CLASS_OF_REASON = {
    "multi_source": "source",
    "source_ambiguous": "source",
    "batch_timing": "source",
    "non_finite": "confirmed_invalid",
    "unit_conflict": "unavailable",
    "unit_unknown": "unavailable",
    "out_of_range": "confirmed_invalid",
}
#: Grid provenance categories 3-7 of acc_grid_5hz, by (value_source,
#: is_valid, is_gap_filled); no other combination occurs.
_GRID_CATEGORY = {
    ("native_sample", True, False): "slot_assigned",
    ("interpolated", True, False): "interp_supported",
    ("interpolated", True, True): "interp_gap_filled",
    ("aa_filtered", True, False): "filtered_supported",
    ("aa_filtered", True, True): "filtered_gap_filled",
    ("aa_filtered", False, False): "filter_edge",
    ("aa_filtered", False, True): "filter_edge",
}
_GRID_CATEGORIES = tuple(dict.fromkeys(_GRID_CATEGORY.values()))
HISTOGRAMS = ("valid_interval_ms", "segment_gap_ms")
DAILY_STATUS = ("computed", "deferred_unknown_timezone")
#: Where a caller's expected rate comes from: rate hierarchy levels 1, 2 and
#: 4 (docs/accelerometer/quality.md section 3). Level 3 is the record's own
#: binned runs; level 5 is no rate (footer provenance ``none``).
RATE_PROVENANCES = ("verified_protocol", "verified_device", "assumed")
#: Silence policy: ``none`` (primary) carries no rate across silence;
#: ``midpoint`` is the labelled sensitivity analysis (carry to the midpoint).
GAP_CARRY = ("none", "midpoint")

# Time states, in TIME_STATES order; the run classes are 1-3 (:func:`run_class`).
_MS, _BINNED, RUN_UNCERTAIN, _UNKNOWN, _CARRIED, _CARRIED_UNC, _GAP_UNKNOWN = range(7)
# State of silence next to a piece of each state (no neighbour: -1 -> last),
# under the midpoint sensitivity; with no carry every silence is rate-unknown.
_CARRY = np.array([_GAP_UNKNOWN, _CARRIED, _CARRIED_UNC, _GAP_UNKNOWN, _GAP_UNKNOWN])
_NO_CARRY = np.full(_CARRY.size, _GAP_UNKNOWN)

# int32 epoch columns, in table order; x1000 and float columns follow.
_INT_COLUMNS = (
    *(f"ms_{s}" for s in TIME_STATES),
    *(f"n_native_rows_{s}" for s in TIME_STATES),
    "n_native_valid_binned",
    "n_native_valid_uncertain",
    "n_native_eligible_binned",
    "n_native_eligible_uncertain",
    "n_native_ambiguous_zero",
    "n_native_batch",
    *(f"n_invalid_{r}" for r in INVALID_REASONS),
    *(f"n_invalid_binned_{c}" for c in INVALID_CLASSES),
    "n_valid_intervals",
    "n_intervals_bridging_missing",
    "ms_intervals_bridging_missing",
    "n_grid_expected",
    "n_grid_slot_assigned",
    "n_grid_interp_supported",
    "n_grid_interp_gap_filled",
    "n_grid_filtered_supported",
    "n_grid_filtered_supported_weighted",
    "n_grid_filtered_gap_filled",
    "n_grid_filter_edge",
    "n_grid_unavailable",
)
_I = {name: i for i, name in enumerate(_INT_COLUMNS)}
_ROWS_AT = [_I[f"n_native_rows_{s}"] for s in TIME_STATES]
_INVALID_AT = [_I[f"n_invalid_{r}"] for r in INVALID_REASONS]
_CLASS_AT = [_I[f"n_invalid_binned_{c}"] for c in INVALID_CLASSES]
_GRID_AT = [_I[f"n_grid_{c}"] for c in _GRID_CATEGORIES]
_X1000_COLUMNS = ("native_expected_run_x1000", "native_expected_gap_x1000")
_FLOAT_COLUMNS = (
    "native_expected_measured",
    "native_expected_uncertain",
    "filter_gap_weight_sum",
)
# Columns read by the quality pass (file mode reads only these).
NATIVE_COLUMNS = (
    "timestamp_ms",
    "invalid_reason",
    "is_ambiguous_zero",
    "is_batch",
    "segment_id",
    "x_g",
    "y_g",
    "z_g",
)
GRID_COLUMNS = (
    "timestamp_ms",
    "value_source",
    "is_gap_filled",
    "is_valid",
    "filter_gap_weight",
)

# Quality arguments and constants behind ``quality_config_hash``.
_QUALITY_SETTINGS = (
    "epoch_ms",
    "tz_name",
    "day_boundary_local",
    "expected_rate_hz",
    "expected_rate_provenance",
    "expected_rate_reference",
    "gap_carry",
    "constants",
    "quality_code_version",
)

_BOUNDARY_RE = re.compile(r"([01][0-9]|2[0-3]):([0-5][0-9])")
_UTC = dt.timezone.utc
_UNIX_EPOCH = dt.datetime(1970, 1, 1, tzinfo=_UTC)
_ONE_MS = dt.timedelta(milliseconds=1)
_ONE_DAY = dt.timedelta(days=1)


@dataclass(frozen=True, eq=False)
class AccQualityResult:
    """Output of :func:`quality_tables`.

    Attributes:
        epochs: One row per UTC epoch overlapping the window
            (``acc_quality_epoch``).
        days: One row per rule-A local day overlapping the window
            (``acc_quality_day``); no rows when the zone is unknown.
        histograms: Non-zero histogram bins by day (``acc_quality_hist``).
        record: One row of record-level values (``acc_quality_record``).
        report: Settings, constants and histogram edges, the preprocess run
            identity, ``quality_code_version`` and ``quality_config_hash``,
            for the footers. The four
            tables carry the run id in ``attrs[tables.RUN_ID_ATTR]``.
    """

    epochs: pd.DataFrame
    days: pd.DataFrame
    histograms: pd.DataFrame
    record: pd.DataFrame
    report: dict[str, Any]


@dataclass(frozen=True)
class _Layout:
    """Epoch grid of the window and the day bins that sum epochs."""

    epoch_ms: int
    k0: int  # first epoch index
    edges: np.ndarray  # epoch edges clipped to the window, K + 1
    bins: np.ndarray  # day starts (or the window), n_bins + 1
    epoch_bin: np.ndarray  # day bin of each epoch, K


@dataclass
class _Totals:
    """Values the passes accumulate besides the epoch columns."""

    longest: np.ndarray  # (n_bins,) longest time with no eligible row
    intervals: list[np.ndarray] = field(default_factory=list)  # (3, k) bin, ms, n
    still_means: list[np.ndarray] = field(default_factory=list)
    n_full_blocks: int = 0


def quality_tables(
    pre: AccPreprocessResult,
    grid: pd.DataFrame,
    *,
    epoch_ms: int = 10_000,
    tz_name: str | None = None,
    day_boundary_local: str = "04:00",
    expected_rate_hz: float | None = None,
    expected_rate_provenance: str | None = None,
    expected_rate_reference: str | None = None,
    gap_carry: str = "none",
) -> AccQualityResult:
    """Quality tables of one preprocessed record.

    Two chunked row passes (native, grid) and a few O(runs + segments)
    interval sums; no sorting or conversion is performed. Native rows are read in
    chunks cut at multiples of UNIT_BLOCK_MS, so only the last eligible row
    carries across a chunk boundary.

    Args:
        pre: The result of :func:`pipeline.preprocess`, or of
            ``pipeline.read_preprocess_outputs(paths,
            native_columns=NATIVE_COLUMNS, grid_columns=GRID_COLUMNS)``;
            never modified.
        grid: The :func:`pipeline.grid_5hz` table of the same call.
        epoch_ms: UTC epoch length: a whole multiple of 200 ms, at most
            :data:`MAX_EPOCH_MS`.
        tz_name: IANA zone of the local days; None gives no day rows
            (``daily_status = deferred_unknown_timezone``).
        day_boundary_local: Local wall time ``HH:MM`` at which days start.
        expected_rate_hz: One expected sampling rate (Hz) for the whole
            window, established outside the record; None (default) gives
            none. Device metadata is never read for it.
        expected_rate_provenance: Required with ``expected_rate_hz``, one of
            :data:`RATE_PROVENANCES`: ``verified_*`` gives the verified
            measure, ``assumed`` the estimated one.
        expected_rate_reference: Where a verified rate is documented;
            required for ``verified_*``.
        gap_carry: ``"none"`` (primary): silence carries no rate.
            ``"midpoint"``: the labelled sensitivity analysis that splits
            silence at its midpoint and carries each neighbour's rate.

    Returns:
        The four tables and the footer report.

    Raises:
        ValueError: In this order: a bad argument other than ``tz_name``;
            inputs that are not from one preprocess call
            (:func:`pipeline.check_preprocess_outputs`); an unknown zone, a
            zero-length rule-A day or a day start inside the window that is
            not a multiple of ``epoch_ms`` (these need the window); then the
            row counts against the report.
    """
    native, runs, segments, report = pre.native, pre.runs, pre.segments, pre.report
    epoch_ms = _check_epoch(epoch_ms)
    _parse_boundary(day_boundary_local)
    rate, provenance = _expected_rate(
        expected_rate_hz, expected_rate_provenance, expected_rate_reference
    )
    if not isinstance(gap_carry, str) or gap_carry not in GAP_CARRY:
        raise ValueError(f"gap_carry must be one of {GAP_CARRY}; got {gap_carry!r}")
    grid_t = check_preprocess_outputs(pre, grid)
    ws, we = int(report["window_start_ms"]), int(report["window_end_ms"])

    k0, edges = epoch_layout(ws, we, epoch_ms)
    if tz_name is None:
        starts, bins = None, np.array([ws, we], dtype=np.int64)
    else:
        starts = bins = day_starts_utc_ms(ws, we - 1, tz_name, day_boundary_local)
        _check_day_starts(starts, ws, we, epoch_ms, tz_name, day_boundary_local)
    lay = _Layout(
        epoch_ms, k0, edges, bins, np.searchsorted(bins, edges[:-1], "right") - 1
    )
    n_bins, n_epochs = bins.size - 1, edges.size - 1
    acc = np.zeros((len(_INT_COLUMNS), n_epochs), dtype=np.int32)
    fsum = np.zeros((len(_FLOAT_COLUMNS), n_epochs))
    tot = _Totals(np.zeros(n_bins, np.int64))

    pieces = _time_pieces(runs, report, ws, we, gap_carry == "midpoint")
    x1000 = _expected(pieces, lay, acc, fsum)
    _native_pass(native, segments, pieces, lay, acc, tot)
    n_outside = _grid_pass(grid, grid_t, ws, we, lay, acc, fsum)
    _unavailable_slots(segments, lay, acc)
    _check_counts(acc, runs, report)
    gaps = _segment_spans(segments, ws, we, lay, tot)

    epochs = {"epoch_start_ms": (k0 + np.arange(n_epochs, dtype=np.int64)) * epoch_ms}
    epochs.update(zip(_INT_COLUMNS, acc, strict=True))
    epochs.update(zip(_X1000_COLUMNS, x1000, strict=True))
    epochs.update(zip(_FLOAT_COLUMNS, fsum, strict=True))
    epochs = pd.DataFrame(epochs, copy=False)
    days = _days(epochs, starts, lay, tot, gaps)
    max_gap = int(report["config"]["max_gap_ms"])
    n_conflict = int(report["native"]["value_source"].get("unresolved", 0))
    n_ms = int(report["native"]["n_ms"])
    out_report = {
        "window_start_ms": ws,
        "window_end_ms": we,
        "window_source": report["window_source"],
        "epoch_ms": epoch_ms,
        "tz_name": tz_name,
        "day_boundary_local": day_boundary_local,
        "daily_status": DAILY_STATUS[tz_name is None],
        "expected_rate_hz": rate,
        "expected_rate_provenance": provenance,
        "expected_rate_reference": expected_rate_reference,
        "gap_carry": gap_carry,
        # The hole/silence line: holes up to it inside a run are counted at
        # the run's rate (level 3); longer ones are silence.
        "max_gap_ms": max_gap,
        "max_gap_ms_is_default": max_gap == AccPreprocessConfig().max_gap_ms,
        # Same-ms conflicts (unresolved rows: source_ambiguous, or
        # multi_source where that applies): the visible symptom of an
        # undetected second device on the same phase.
        "n_native_same_ms_conflict": n_conflict,
        "same_ms_conflict_share": n_conflict / n_ms if n_ms else None,
        "constants": {
            "cal_sphere_axis_g": CAL_SPHERE_AXIS_G,
            "segment_gap_edges_ms": SEGMENT_GAP_EDGES_MS.tolist(),
        },
        # The preprocess run, so later tables can check they join its quality.
        "run_id": report["run_id"],
        "input_sha256": report["input_sha256"],
        "config_hash": report["config_hash"],
        "code_version": report["code_version"],
        # The code that made these tables; the grid's is code_version.
        "quality_code_version": QUALITY_CODE_VERSION,
        # The eligibility rule behind the n_native_eligible_* columns.
        "exclude_ambiguous_zero": report["config"]["exclude_ambiguous_zero"],
    }
    out_report["quality_config_hash"] = _quality_config_hash(out_report)
    out = AccQualityResult(
        epochs=epochs,
        days=days,
        histograms=_histograms(starts, tot, gaps),
        record=_record(report, tot, gaps, n_outside),
        report=out_report,
    )
    for table in (out.epochs, out.days, out.histograms, out.record):
        table.attrs[RUN_ID_ATTR] = report["run_id"]
    return out


# ------------------------------------------------------------------ arguments
def _check_epoch(epoch_ms: object) -> int:
    if not is_int(epoch_ms) or not 0 < epoch_ms <= MAX_EPOCH_MS or epoch_ms % SLOT_MS:
        raise ValueError(
            f"epoch_ms must be a whole multiple of {SLOT_MS} ms, at most "
            f"{MAX_EPOCH_MS}; got {epoch_ms!r}"
        )
    return int(epoch_ms)


def _quality_config_hash(report: Mapping[str, Any]) -> str:
    """``quality_config_hash`` of a quality report's settings (KeyError if absent)."""
    return config_hash({k: report[k] for k in _QUALITY_SETTINGS})


def check_quality_report(report: Mapping[str, Any]) -> int:
    """Checks that ``report`` is an unedited quality report; returns its epoch_ms.

    Args:
        report: The ``report`` of :func:`quality_tables`, or the footer of
            one of its files (:func:`tables.read_table_metadata`).

    Returns:
        The report's ``epoch_ms``.

    Raises:
        ValueError: ``epoch_ms`` is invalid, a setting is missing, or
            ``quality_config_hash`` does not match the settings.
    """
    epoch_ms = _check_epoch(report.get("epoch_ms"))
    try:
        recomputed = _quality_config_hash(report)
    except KeyError as exc:
        raise ValueError(f"the quality report has no {exc.args[0]!r}") from exc
    if recomputed != report.get("quality_config_hash"):
        raise ValueError(
            "the quality report's quality_config_hash does not match its "
            "settings: pass an unedited quality report or footer"
        )
    return epoch_ms


def epoch_layout(ws: int, we: int, epoch_ms: int) -> tuple[int, np.ndarray]:
    """First UTC epoch index and the K + 1 epoch edges clipped to ``[ws, we]``.

    Epoch k is ``[k epoch_ms, (k + 1) epoch_ms)``; the K epochs are those
    overlapping the window (quality.md section 1). Shared with features.
    """
    k0, k1 = ws // epoch_ms, -(-we // epoch_ms)
    return k0, np.clip(np.arange(k0, k1 + 1, dtype=np.int64) * epoch_ms, ws, we)


def _expected_rate(
    rate: object, provenance: object, reference: object
) -> tuple[float | None, str]:
    """The caller's expected rate (Hz) and its provenance (``none`` without one)."""
    if reference is not None and not (isinstance(reference, str) and reference.strip()):
        raise ValueError(
            f"expected_rate_reference must be a non-empty string; got {reference!r}"
        )
    if rate is None:
        if provenance is not None or reference is not None:
            raise ValueError(
                "expected_rate_provenance and expected_rate_reference need "
                "expected_rate_hz"
            )
        return None, "none"
    if not (is_real(rate) and rate > 0):
        raise ValueError(f"expected_rate_hz must be a number > 0; got {rate!r}")
    if not isinstance(provenance, str) or provenance not in RATE_PROVENANCES:
        raise ValueError(
            f"expected_rate_hz needs expected_rate_provenance, one of "
            f"{RATE_PROVENANCES}; got {provenance!r}"
        )
    if provenance != "assumed" and reference is None:
        raise ValueError(
            f"a {provenance} rate needs expected_rate_reference (where it is "
            "documented)"
        )
    return float(rate), provenance


def _check_day_starts(
    starts: np.ndarray, ws: int, we: int, epoch_ms: int, tz_name: str, boundary: str
) -> None:
    """Raises ValueError if a day start strictly inside W is off the epoch grid.

    Starts at or outside the window edges are clipped and harmless.
    """
    inside = starts[(starts > ws) & (starts < we)]
    bad = inside[inside % epoch_ms != 0]
    if bad.size:
        local = _local(int(bad[0]), ZoneInfo(tz_name)).isoformat(timespec="seconds")
        raise ValueError(
            f"the local day starting at {local} ({tz_name}, boundary "
            f"{boundary}) is not on the epoch grid of epoch_ms = {epoch_ms}, so "
            "an epoch would straddle two days: use an epoch_ms that divides "
            "60,000 (5,000, 6,000 and 10,000 do), or tz_name=None"
        )


def _check_counts(
    acc: np.ndarray, runs: pd.DataFrame, report: Mapping[str, Any]
) -> None:
    """Raises ValueError unless the row counts match the preprocess report."""
    n_invalid = acc[_INVALID_AT].sum(axis=1)
    by_reason = dict(zip(INVALID_REASONS, n_invalid.tolist(), strict=True))
    n_rows = int(acc[_ROWS_AT].sum())
    # Off the rate timeline: non-finite, multi-source, and excluded batch rows.
    off = by_reason["non_finite"] + by_reason["multi_source"]
    if report["batch"]["excluded"]:
        off += int(acc[_I["n_native_batch"]].sum())
    if (
        by_reason != report["native"]["invalid_reason"]
        or n_rows != report["native"]["n_ms"]
        or int(runs["n_observed"].sum()) != n_rows - off
        or int(acc[_I["n_native_ambiguous_zero"]].sum()) != report["zero"]["n_valid"]
    ):
        raise ValueError(
            "native row counts do not match the preprocess report: pass the "
            "outputs of one preprocess call"
        )


# ------------------------------------------------------------------ local days
def day_starts_utc_ms(
    first_ms: int, last_ms: int, tz_name: str, boundary_local: str = "04:00"
) -> np.ndarray:
    """UTC starts of the rule-A local days covering ``[first_ms, last_ms]``.

    Rule A: day D starts at the first instant of wall time ``D boundary``
    (fold 0 when the wall time repeats); when the wall time is skipped, at
    the transition. Days have their real length (23, 23.5, 24.5 or 25 h
    across DST). Never uses the machine's zone.

    Args:
        first_ms: First instant to cover, UTC epoch ms.
        last_ms: Last instant to cover (inclusive), UTC epoch ms.
        tz_name: IANA zone of the local days.
        boundary_local: Local wall time ``HH:MM`` at which days start.

    Returns:
        int64 UTC ms: the start of every local day holding an instant from
        ``first_ms`` to ``last_ms``, then the end of the last such day, so n
        days give n + 1 values.

    Raises:
        TypeError: ``tz_name`` is not a string.
        ValueError: ``last_ms < first_ms``, a bad zone or boundary, or a
            calendar date of zero length under rule A (a whole skipped day,
            such as Pacific/Apia 2011-12-30 at 00:00).
    """
    if not isinstance(tz_name, str):
        raise TypeError(f"tz_name must be an IANA zone name; got {tz_name!r}")
    try:
        zone = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ValueError(f"invalid IANA timezone name: {tz_name!r}") from exc
    boundary = _parse_boundary(boundary_local)
    first_ms, last_ms = int(first_ms), int(last_ms)
    if last_ms < first_ms:
        raise ValueError("last_ms must be greater than or equal to first_ms")
    # Two calendar days of margin on each side cover any boundary and a
    # fully skipped calendar day.
    day = _local(first_ms, zone).date() - 2 * _ONE_DAY
    n = (_local(last_ms, zone).date() - day).days + 3
    starts = np.array(
        [_rule_a_start_ms(day + i * _ONE_DAY, boundary, zone) for i in range(n)],
        dtype=np.int64,
    )
    bad = np.flatnonzero(np.diff(starts) <= 0)
    if bad.size:
        raise ValueError(
            f"local date {(day + int(bad[0]) * _ONE_DAY).isoformat()} has zero "
            f"length under rule A in {tz_name} with boundary {boundary_local}"
        )
    i0 = int(np.searchsorted(starts, first_ms, "right")) - 1
    i1 = int(np.searchsorted(starts, last_ms, "right"))
    return starts[i0 : i1 + 1]


def _parse_boundary(text: object) -> dt.time:
    match = _BOUNDARY_RE.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        raise ValueError(f"day_boundary_local must be 'HH:MM'; got {text!r}")
    return dt.time(int(match[1]), int(match[2]))


def _local(ms: int, zone: ZoneInfo) -> dt.datetime:
    return (_UNIX_EPOCH + dt.timedelta(milliseconds=ms)).astimezone(zone)


def _to_ms(value: dt.datetime) -> int:
    return (value - _UNIX_EPOCH) // _ONE_MS


def _rule_a_start_ms(day: dt.date, boundary: dt.time, zone: ZoneInfo) -> int:
    """Rule-A start of local day ``day`` (quality.md, Time base)."""
    naive = dt.datetime.combine(day, boundary)
    first = naive.replace(tzinfo=zone, fold=0)
    if first.astimezone(_UTC).astimezone(zone).replace(tzinfo=None) == naive:
        return _to_ms(first)  # a normal or repeated wall time: fold 0
    # Skipped: fold=1 reads it with the offset after the change (earlier
    # instant), fold=0 with the one before; the transition lies in (lo, hi].
    lo, hi = _to_ms(naive.replace(tzinfo=zone, fold=1)), _to_ms(first)
    after = _local(hi, zone).utcoffset()
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if _local(mid, zone).utcoffset() == after else (mid, hi)
    return hi


# ------------------------------------------------------------------ time states
def _time_pieces(
    runs: pd.DataFrame, report: Mapping[str, Any], ws: int, we: int, carry: bool
) -> dict[str, np.ndarray]:
    """The window cut into sorted, disjoint pieces, each in one time state.

    Run r covers ``[start - h, end + h)`` with h half its period (``[start,
    end + 1)`` with no rate); consecutive runs meet at the midpoint between
    them inside one recording segment, or where their supports overlap.
    Multi-source events win over runs. Silence is ``gap_rate_unknown``,
    unless ``carry`` (the midpoint sensitivity): then silence between pieces
    is split at its midpoint and each half carried from its neighbour
    (:data:`_CARRY`); at the window ends from the one neighbour; with none
    it is ``gap_rate_unknown``.

    Returns:
        ``lo``, ``hi`` (ms), ``state`` and, per piece, the integer bin rate
        (binned and carried states), the nominal rate (uncertain states) and
        the measured rate (binned runs).
    """
    start = runs["start_ms"].to_numpy(np.int64)
    end = runs["end_ms"].to_numpy(np.int64)
    cls = run_class(runs)
    binned, unknown = cls == _BINNED, cls == _UNKNOWN
    rate = runs["rate_nominal_hz"].to_numpy(np.float64)  # the bin when binned
    half = np.where(
        unknown, 0, np.maximum(np.rint(500 / np.where(unknown, 1, rate)), 1)
    )
    lo, hi = start - half.astype(np.int64), end + np.maximum(half, 1).astype(np.int64)
    mid = (end[:-1] + start[1:] + 1) // 2  # keeps both end samples in their runs
    rec = runs["recording_segment_id"].to_numpy()
    cut = (rec[1:] == rec[:-1]) | (hi[:-1] > lo[1:])
    hi[:-1] = np.where(cut, mid, hi[:-1])
    lo[1:] = np.where(cut, mid, lo[1:])
    lo[1:] = np.maximum(lo[1:], np.maximum.accumulate(hi[:-1]))  # disjoint
    lo, hi = np.clip(lo, ws, we), np.clip(hi, ws, we)
    keep = lo < hi
    run_lo, run_hi, run_idx = lo[keep], hi[keep], np.flatnonzero(keep)

    ev = [e for e in report["events"] if e["event_type"] == "multi_source_window"]
    ma = np.array([e["start_ms"] for e in ev], dtype=np.int64)
    mb = np.array([e["end_ms"] for e in ev], dtype=np.int64) + 1
    if ma.size:  # the union of [start_ms, end_ms + 1), clipped to W
        order = np.argsort(ma, kind="stable")
        ma, mb = ma[order], np.maximum.accumulate(mb[order])
        new = np.flatnonzero(np.r_[True, ma[1:] > mb[:-1]])
        ma, mb = ma[new], np.r_[mb[new[1:] - 1], mb[-1]]
        ma, mb = np.clip(ma, ws, we), np.clip(mb, ws, we)

    pts = np.unique(np.r_[ws, we, run_lo, run_hi, ma, mb])
    p_lo, p_hi = pts[:-1], pts[1:]
    # Index -1 picks the trailing sentinel of each lookup (no run, no state).
    run = np.r_[run_idx, -1][_covering(run_lo, run_hi, p_lo)]
    in_ms = _covering(ma, mb, p_lo) >= 0
    state = np.where(in_ms, _MS, np.r_[cls, -1][run])
    run[in_ms] = -1

    # Silence: each gap piece is split between its neighbours' carried states.
    gap = state < 0
    n = p_lo.size
    prev = np.maximum.accumulate(np.where(gap, -1, np.arange(n)))
    nxt = np.minimum.accumulate(np.where(gap, n, np.arange(n))[::-1])[::-1]
    nxt[nxt == n] = -1
    g_lo = np.where(prev >= 0, p_hi[prev], ws)
    g_hi = np.where(nxt >= 0, p_lo[nxt], we)
    split = np.where(prev >= 0, np.where(nxt >= 0, (g_lo + g_hi) // 2, g_hi), g_lo)
    state_s, run_s = np.r_[state, -1], np.r_[run, -1]
    g = np.flatnonzero(gap)
    lo = np.r_[p_lo[~gap], p_lo[g], np.maximum(p_lo[g], split[g])]
    hi = np.r_[p_hi[~gap], np.minimum(p_hi[g], split[g]), p_hi[g]]
    to = _CARRY if carry else _NO_CARRY
    state = np.r_[state[~gap], to[state_s[prev[g]]], to[state_s[nxt[g]]]]
    run = np.r_[run[~gap], run_s[prev[g]], run_s[nxt[g]]]
    keep = lo < hi
    order = np.argsort(lo[keep], kind="stable")
    lo, hi, state, run = (a[keep][order] for a in (lo, hi, state, run))
    run[np.isin(state, (_MS, _UNKNOWN, _GAP_UNKNOWN))] = -1
    binned_s = np.r_[binned, False]
    rate_s = np.r_[np.nan_to_num(rate), 0.0]
    measured_s = np.r_[runs["rate_measured_hz"].to_numpy(np.float64), 0.0]
    return {
        "lo": lo,
        "hi": hi,
        "state": state.astype(np.int8),
        "bin_hz": np.where(binned_s[run], np.rint(rate_s[run]), 0).astype(np.int64),
        "nominal_hz": rate_s[run],
        "measured_hz": measured_s[run],
    }


def run_class(runs: pd.DataFrame) -> np.ndarray:
    """Class of each rate run: binned, :data:`RUN_UNCERTAIN` or rate unknown.

    Binned: a stable binned fit (level 3). Rate unknown: no rate source
    (level 5). Uncertain: any other nominal rate (level 4). Shared with
    features.
    """
    stable = ~runs["rate_unstable"].to_numpy(bool)
    binned = (runs["rate_fit"] == "binned").to_numpy() & stable
    unknown = (runs["rate_source"] == "none").to_numpy()
    return np.where(binned, _BINNED, np.where(unknown, _UNKNOWN, RUN_UNCERTAIN))


def _covering(lo: np.ndarray, hi: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Index of the sorted, disjoint interval ``[lo, hi)`` holding each x, else -1."""
    j = np.searchsorted(lo, x, "right") - 1
    inside = (j >= 0) & (x < hi[np.maximum(j, 0)]) if lo.size else j >= 0
    return np.where(inside, j, -1)


def _by_epoch(
    lo: np.ndarray, hi: np.ndarray, weight: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Sum of ``weight * |[lo, hi) ∩ [edges[k], edges[k + 1])|`` for each k.

    The intervals are sorted and disjoint. Evaluates the cumulative,
    piecewise linear sum at the edges: O((K + I) log I), exact for integers.
    """
    if lo.size == 0:
        return np.zeros(edges.size - 1, dtype=weight.dtype)
    cum = np.r_[0, np.cumsum(weight * (hi - lo))]
    j = np.searchsorted(lo, edges, "right") - 1
    jj = np.maximum(j, 0)
    at = cum[jj] + weight[jj] * (np.minimum(edges, hi[jj]) - lo[jj])
    return np.diff(np.where(j >= 0, at, 0))


def _expected(
    pieces: Mapping[str, np.ndarray], lay: _Layout, acc: np.ndarray, fsum: np.ndarray
) -> list[np.ndarray]:
    """Time states and expected native counts per epoch; returns the x1000 pair."""
    lo, hi, state = pieces["lo"], pieces["hi"], pieces["state"]

    def by(states: tuple[int, ...], weight: np.ndarray) -> np.ndarray:
        sel = np.isin(state, states)
        return _by_epoch(lo[sel], hi[sel], weight[sel], lay.edges)

    ones = np.ones(lo.size, dtype=np.int64)
    for s in range(len(TIME_STATES)):
        acc[s] = by((s,), ones)
    fsum[_FLOAT_COLUMNS.index("native_expected_measured")] = by(
        (_BINNED,), pieces["measured_hz"] / 1000
    )
    fsum[_FLOAT_COLUMNS.index("native_expected_uncertain")] = by(
        (RUN_UNCERTAIN, _CARRIED_UNC), pieces["nominal_hz"] / 1000
    )
    return [by((_BINNED,), pieces["bin_hz"]), by((_CARRIED,), pieces["bin_hz"])]


# ------------------------------------------------------------------ row passes
def chunks(t: np.ndarray, align_ms: int, span_ms: int) -> Iterator[tuple[int, int]]:
    """Row ranges of sorted times ``t`` for the chunked passes.

    About CHUNK_ROWS rows and at most ``span_ms`` each, cut at multiples of
    ``align_ms``; a chunk holds at least one aligned block. Shared with
    features.
    """
    a, n = 0, t.size
    while a < n:
        b = a + CHUNK_ROWS
        if b < n:
            first = int(t[a]) // align_ms * align_ms + align_ms
            cut = min(int(t[b]), int(t[a]) + span_ms) // align_ms * align_ms
            b = int(np.searchsorted(t, max(cut, first), "left"))
        yield a, min(b, n)
        a = b


def _bincount(
    e: np.ndarray, code: np.ndarray, width: int
) -> tuple[np.ndarray, int, int]:
    """Counts of each code (0 .. width - 1) per epoch of the sorted epochs ``e``.

    Returns the (width, n) counts, the first epoch and n.
    """
    e0 = int(e[0])
    n = int(e[-1]) - e0 + 1
    counts = np.bincount((e - e0) * width + code, minlength=n * width)
    return counts.reshape(n, width).T, e0, n


def _native_pass(
    native: pd.DataFrame,
    segments: pd.DataFrame,
    pieces: Mapping[str, np.ndarray],
    lay: _Layout,
    acc: np.ndarray,
    tot: _Totals,
) -> None:
    """Rows by state, reason, eligibility and batch; eligible intervals; still blocks.

    Intervals, the longest stretch and the calibration blocks use the
    feature-eligible rows (``segment_id >= 0``), as the grid does.
    """
    t_all = native["timestamp_ms"].to_numpy()
    reason_all = _codes(native["invalid_reason"], INVALID_REASONS)
    zero_all = native["is_ambiguous_zero"].to_numpy()
    batch_all = native["is_batch"].to_numpy()
    seg_all = native["segment_id"].to_numpy()
    xyz_all = [native[c].to_numpy() for c in ("x_g", "y_g", "z_g")]
    nominal = segments["nominal_hz"].to_numpy(np.float64)
    period, factor = 1000.0 / nominal, segments["support_period_factor"].to_numpy()
    p_lo, p_state = pieces["lo"], pieces["state"]
    # Row code: an invalid row's reason (+ nr in binned-run time); a valid
    # row nr * 2 in binned-run time, nr * 2 + 1 in uncertain-run time, else
    # nr * 2 + 2.
    nr, ns = len(INVALID_REASONS), len(TIME_STATES)
    inv_shift = np.where(np.arange(ns) == _BINNED, nr, 0)
    valid_code = np.full(ns, 2 * nr + 2)
    valid_code[[_BINNED, RUN_UNCERTAIN]] = 2 * nr, 2 * nr + 1
    class_of = [INVALID_CLASSES.index(_CLASS_OF_REASON[r]) for r in INVALID_REASONS]
    to_class = np.eye(len(INVALID_CLASSES), dtype=np.int64)[class_of].T
    last: tuple[Any, Any] | None = None
    for a, b in chunks(t_all, UNIT_BLOCK_MS, CHUNK_EPOCHS * lay.epoch_ms):
        t, reason = t_all[a:b], reason_all[a:b]
        e = t // lay.epoch_ms - lay.k0
        j0, j1 = np.searchsorted(p_lo, [t[0], t[-1]], "right")
        cuts = np.searchsorted(t, p_lo[j0 - 1 : j1])
        state = np.repeat(p_state[j0 - 1 : j1], np.diff(np.r_[cuts, t.size]))
        c, e0, n = _bincount(e, state * 2 + batch_all[a:b], 2 * ns)
        ep = slice(e0, e0 + n)
        acc[_ROWS_AT, ep] += c[0::2] + c[1::2]
        acc[_I["n_native_batch"], ep] += c[1::2].sum(axis=0)
        code = np.where(reason >= 0, reason + inv_shift[state], valid_code[state])
        c, e0, n = _bincount(e, code, 2 * nr + 3)
        ep = slice(e0, e0 + n)
        acc[_INVALID_AT, ep] += c[:nr] + c[nr : 2 * nr]
        acc[_CLASS_AT, ep] += to_class @ c[nr : 2 * nr]
        acc[_I["n_native_valid_binned"], ep] += c[2 * nr]
        acc[_I["n_native_valid_uncertain"], ep] += c[2 * nr + 1]
        # Eligible rows are valid, so code - 2 nr is their state (0 binned, 1
        # uncertain, 2 other); 3 is a row that is not eligible. The low bit
        # marks a valid ambiguous zero.
        sv = seg_all[a:b]
        eligible = sv >= 0
        zero_valid = zero_all[a:b] & (reason < 0)
        c, e0, n = _bincount(
            e, np.where(eligible, code - 2 * nr, 3) * 2 + zero_valid, 8
        )
        ep = slice(e0, e0 + n)
        acc[_I["n_native_eligible_binned"], ep] += c[0] + c[1]
        acc[_I["n_native_eligible_uncertain"], ep] += c[2] + c[3]
        acc[_I["n_native_ambiguous_zero"], ep] += c[1::2].sum(axis=0)

        tv, sv = t[eligible], sv[eligible]
        if tv.size:
            xyz = [x[a:b][eligible] for x in xyz_all]
            _calibration_blocks(tv, sv, xyz, nominal, tot)
        if last is not None:
            tv, sv = np.r_[last[0], tv], np.r_[last[1], sv]
        if tv.size:
            last = (tv[-1], sv[-1])
        if tv.size < 2:
            continue
        same = sv[1:] == sv[:-1]
        dt_ms = np.diff(tv)[same]
        t1, s1 = tv[1:][same], sv[1:][same]
        if not t1.size:
            continue
        bridged = bridges_missing(dt_ms, period[s1], factor[s1])
        ev = t1 // lay.epoch_ms - lay.k0
        c, e0, n = _bincount(ev, bridged.astype(np.int64), 2)
        ep = slice(e0, e0 + n)
        acc[_I["n_valid_intervals"], ep] += c[0] + c[1]
        acc[_I["n_intervals_bridging_missing"], ep] += c[1]
        acc[_I["ms_intervals_bridging_missing"], ep] += np.bincount(
            ev[bridged] - e0, weights=dt_ms[bridged], minlength=n
        ).astype(np.int64)
        day = lay.epoch_bin[ev]
        cut = np.flatnonzero(day[1:] != day[:-1]) + 1
        for d, part in zip(day[np.r_[0, cut]], np.split(dt_ms, cut)):
            counts = np.bincount(part)  # sparse over days: O(rows + max interval)
            k = np.flatnonzero(counts)
            tot.intervals.append(np.stack([np.full(k.size, d), k, counts[k]]))
        _longest(tot.longest, t1 - dt_ms, t1, lay.bins)


def _calibration_blocks(
    t: np.ndarray,
    seg: np.ndarray,
    xyz: list[np.ndarray],
    nominal: np.ndarray,
    tot: _Totals,
) -> None:
    """Adds the full and still blocks of eligible rows (unit detection's blocks)."""
    vm = np.sqrt(xyz[0] ** 2 + xyz[1] ** 2 + xyz[2] ** 2)
    b0, size, _, sd, full = block_stats(t, seg, vm, nominal, seg)
    # The data are in g, so the relative SD limit is taken against 1 g.
    still = full & (sd < UNIT_STILL_REL_SD)
    tot.n_full_blocks += int(full.sum())
    if still.any():
        means = [np.add.reduceat(x, b0)[still] / size[still] for x in xyz]
        tot.still_means.append(np.column_stack(means))


def _grid_pass(
    grid: pd.DataFrame,
    t_all: np.ndarray,
    ws: int,
    we: int,
    lay: _Layout,
    acc: np.ndarray,
    fsum: np.ndarray,
) -> int:
    """Grid rows by provenance category per epoch; returns the rows outside W."""
    i0, i1 = np.searchsorted(t_all, [ws, we], "left")
    src_all = _codes(grid["value_source"], GRID_VALUE_SOURCES)
    valid_all = grid["is_valid"].to_numpy()
    gap_all = grid["is_gap_filled"].to_numpy()
    w_all = grid["filter_gap_weight"].to_numpy()
    lut = np.full(len(GRID_VALUE_SOURCES) * 4, -1)  # -1: cannot occur
    for (source, valid, gap), name in _GRID_CATEGORY.items():
        lut[GRID_VALUE_SOURCES.index(source) * 4 + valid * 2 + gap] = (
            _GRID_CATEGORIES.index(name)
        )
    supported = _GRID_CATEGORIES.index("filtered_supported")
    filtered = [supported, _GRID_CATEGORIES.index("filtered_gap_filled")]
    for a, b in chunks(t_all[i0:i1], 1, CHUNK_EPOCHS * lay.epoch_ms):
        rows = slice(i0 + a, i0 + b)
        w = w_all[rows]
        cls = lut[src_all[rows] * 4 + valid_all[rows] * 2 + gap_all[rows]]
        if np.any(cls < 0):
            raise ValueError("grid rows with impossible provenance flags")
        e = t_all[rows] // lay.epoch_ms - lay.k0
        c, e0, n = _bincount(e, cls, len(_GRID_CATEGORIES))
        ep = slice(e0, e0 + n)
        acc[_GRID_AT, ep] += c
        weighted = (cls == supported) & (w > 0)
        acc[_I["n_grid_filtered_supported_weighted"], ep] += np.bincount(
            e[weighted] - e0, minlength=n
        )
        cat6 = np.isin(cls, filtered)  # provenance 6: valid aa_filtered rows
        fsum[_FLOAT_COLUMNS.index("filter_gap_weight_sum"), ep] += np.bincount(
            e[cat6] - e0, weights=w[cat6], minlength=n
        )
    return int(t_all.size - (i1 - i0))


def _unavailable_slots(segments: pd.DataFrame, lay: _Layout, acc: np.ndarray) -> None:
    """Expected slots per epoch, and the unavailable ones among the missing."""
    slot_edges = -(-lay.edges // SLOT_MS)
    acc[_I["n_grid_expected"]] = np.diff(slot_edges)
    n = segments["n_grid_rows"].to_numpy(np.int64)
    g_lo = segments["grid_start_ms"].to_numpy(np.int64, na_value=0)[n > 0] // SLOT_MS
    g_hi = g_lo + n[n > 0]
    none = segments["grid_unavailable_reason"].notna().to_numpy()
    u_lo = -(-segments["start_ms"].to_numpy(np.int64)[none] // SLOT_MS)
    u_hi = segments["end_ms"].to_numpy(np.int64)[none] // SLOT_MS + 1
    # Unavailable slots minus those inside a neighbouring grid span.
    pts = np.unique(np.r_[u_lo, u_hi, g_lo, g_hi])
    lo, hi = pts[:-1], pts[1:]
    keep = (_covering(u_lo, u_hi, lo) >= 0) & (_covering(g_lo, g_hi, lo) < 0)
    ones = np.ones(int(keep.sum()), dtype=np.int64)
    count = _by_epoch(lo[keep], hi[keep], ones, slot_edges)
    acc[_I["n_grid_unavailable"]] = count
    present = acc[_I["n_grid_slot_assigned"] : _I["n_grid_unavailable"]].sum(axis=0)
    present -= acc[_I["n_grid_filtered_supported_weighted"]]
    if np.any(count > acc[_I["n_grid_expected"]] - present):
        raise ValueError("grid rows lie in slots of segments with no grid")


# ------------------------------------------------------------------ days, record
def _longest(
    longest: np.ndarray, a: np.ndarray, b: np.ndarray, bins: np.ndarray
) -> None:
    """``longest[d] = max(longest[d], |[a, b) ∩ bin d|)`` for sorted disjoint spans."""
    keep = b > a
    a, b = a[keep], b[keep]
    if not a.size:
        return
    da = np.searchsorted(bins, a, "right") - 1
    n = np.searchsorted(bins, b - 1, "right") - da
    d = np.repeat(da, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    length = np.minimum(np.repeat(b, n), bins[d + 1]) - np.maximum(
        np.repeat(a, n), bins[d]
    )
    first = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
    days = d[first]
    longest[days] = np.maximum(longest[days], np.maximum.reduceat(length, first))


def _segment_spans(
    segments: pd.DataFrame, ws: int, we: int, lay: _Layout, tot: _Totals
) -> dict[str, np.ndarray]:
    """Segment gaps (gap_gt_max) and the time with no eligible row between segments."""
    start = segments["start_ms"].to_numpy(np.int64)
    end = segments["end_ms"].to_numpy(np.int64)
    _longest(tot.longest, np.r_[ws, end], np.r_[start, we], lay.bins)
    split = np.flatnonzero((segments["split_reason"] == "gap_gt_max").to_numpy())
    return {
        "gap_ms": start[split] - end[split - 1],
        "bin": np.searchsorted(lay.bins, start[split], "right") - 1,
    }


def _days(
    epochs: pd.DataFrame,
    starts: np.ndarray | None,
    lay: _Layout,
    tot: _Totals,
    gaps: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Day sums of the epoch columns (exact unions of epochs)."""
    n_days = 0 if starts is None else starts.size - 1
    cuts = np.searchsorted(lay.epoch_bin, np.arange(n_days))
    if np.any(np.diff(np.r_[cuts, lay.epoch_bin.size]) <= 0):
        raise RuntimeError("a day holds no epoch; this is a bug")
    out = {
        "day_start_utc_ms": np.empty(0, np.int64) if starts is None else starts[:-1],
        "day_end_utc_ms": np.empty(0, np.int64) if starts is None else starts[1:],
    }
    for col in epochs.columns[1:]:
        values = epochs[col].to_numpy()
        dtype = np.float64 if values.dtype.kind == "f" else np.int64
        out[col] = (
            np.add.reduceat(values, cuts, dtype=dtype) if n_days else np.empty(0, dtype)
        )
    out["n_segment_gaps"] = np.bincount(gaps["bin"], minlength=n_days)[:n_days]
    out["longest_no_valid_ms"] = tot.longest[:n_days]
    return pd.DataFrame(out)


def _histograms(
    starts: np.ndarray | None, tot: _Totals, gaps: Mapping[str, np.ndarray]
) -> pd.DataFrame:
    """Non-zero bins, by day bin, of the two histograms (long format)."""
    gap_bin = np.searchsorted(SEGMENT_GAP_EDGES_MS, gaps["gap_ms"], "right") - 1
    iv = np.concatenate([np.empty((3, 0), np.int64), *tot.intervals], axis=1)
    gap = np.stack([gaps["bin"], gap_bin, np.ones(gap_bin.size, np.int64)])
    d, k, n = np.concatenate([iv, gap], axis=1)
    h = np.repeat(np.arange(2, dtype=np.int8), [iv.shape[1], gap.shape[1]])
    # Sort by day, histogram and bin; add up bins that several chunks hold.
    order = np.lexsort((k, h, d))
    d, h, k, n = d[order], h[order], k[order], n[order]
    new = np.ones(d.size, bool)
    new[1:] = (d[1:] != d[:-1]) | (h[1:] != h[:-1]) | (k[1:] != k[:-1])
    first = np.flatnonzero(new)
    d, h, k, n = d[first], h[first], k[first], np.add.reduceat(n, first)
    day = pd.arrays.IntegerArray(
        np.zeros(d.size, np.int64) if starts is None else starts[d],
        np.full(d.size, starts is None),
    )
    return pd.DataFrame(
        {
            "day_start_utc_ms": day,
            "histogram": category(h, HISTOGRAMS),
            "bin": k.astype(np.int32),
            "n": n.astype(np.int64),
        }
    )


def _record(
    report: Mapping[str, Any],
    tot: _Totals,
    gaps: Mapping[str, np.ndarray],
    n_outside: int,
) -> pd.DataFrame:
    """The one record row: unit days, metadata presence, record-level values."""
    sources = [d["unit_source"] for d in report["units"]["days"]]
    row: dict[str, Any] = {"n_utc_days": len(sources)}
    row.update({f"n_utc_days_unit_{s}": sources.count(s) for s in UNIT_SOURCES})
    meta = report["device_metadata"]
    row.update({f"has_{k}": meta.get(k) is not None for k in DEVICE_METADATA_KEYS})
    row["n_segment_gaps"] = gaps["gap_ms"].size
    row["longest_no_valid_ms"] = int(tot.longest.max())
    row["n_grid_rows_outside_window"] = n_outside
    row.update(_calibration(tot))
    out = pd.DataFrame({k: [v] for k, v in row.items()})
    ints = [c for c in out.columns if c.startswith(("n_", "cal_n_"))]
    out[ints] = out[ints].astype(np.int64)
    out["cal_sphere_covered"] = out["cal_sphere_covered"].astype("boolean")
    return out


def _calibration(tot: _Totals) -> dict[str, Any]:
    """Record-level gravity diagnostics from the still-block means (in g).

    The sphere fit ``|m|^2 = 2 o.m + c`` runs only when every axis has still
    blocks beyond -/+ CAL_SPHERE_AXIS_G and there are UNIT_MIN_STILL_BLOCKS
    of them; ``cal_gain`` scales ``m - o`` onto a 1 g sphere. With no still
    block every figure but the counts is null. Nothing is applied to the
    data.
    """
    m = np.concatenate(tot.still_means) if tot.still_means else np.empty((0, 3))
    out: dict[str, Any] = {
        "cal_n_full_blocks": tot.n_full_blocks,
        "cal_n_still_blocks": len(m),
        **dict.fromkeys(
            ("cal_vm_error_median_mg", "cal_vm_error_iqr_mg", "cal_rms_before_mg"),
            np.nan,
        ),
        **{f"cal_{a}_{f}_g": np.nan for a in "xyz" for f in ("min", "max")},
        "cal_sphere_covered": pd.NA,  # null: no still block
        **{f"cal_offset_{a}_mg": np.nan for a in "xyz"},
        "cal_gain": np.nan,
        "cal_rms_after_mg": np.nan,
    }
    if not len(m):
        return out
    norm = np.sqrt((m**2).sum(axis=1))
    err = (norm - 1.0) * 1000.0
    q25, q50, q75 = np.percentile(err, [25, 50, 75])
    out.update(
        cal_vm_error_median_mg=q50,
        cal_vm_error_iqr_mg=q75 - q25,
        cal_rms_before_mg=float(np.sqrt(np.mean(err**2))),
    )
    for k, a in enumerate("xyz"):
        out[f"cal_{a}_min_g"], out[f"cal_{a}_max_g"] = m[:, k].min(), m[:, k].max()
    covered = bool(
        np.all(
            (m.min(axis=0) < -CAL_SPHERE_AXIS_G) & (m.max(axis=0) > CAL_SPHERE_AXIS_G)
        )
    )
    out["cal_sphere_covered"] = covered
    if covered and len(m) >= UNIT_MIN_STILL_BLOCKS:
        sol = np.linalg.lstsq(np.c_[2 * m, np.ones(len(m))], norm**2, rcond=None)[0]
        offset, radius2 = sol[:3], sol[3] + sol[:3] @ sol[:3]
        if radius2 > 0:
            gain = 1.0 / np.sqrt(radius2)
            after = (gain * np.sqrt(((m - offset) ** 2).sum(axis=1)) - 1.0) * 1000.0
            out.update(
                {f"cal_offset_{a}_mg": o * 1000.0 for a, o in zip("xyz", offset)}
            )
            out.update(
                cal_gain=gain, cal_rms_after_mg=float(np.sqrt(np.mean(after**2)))
            )
    return out


def _codes(series: pd.Series, words: tuple[str, ...]) -> np.ndarray:
    """Int codes of a categorical column in the order of ``words`` (-1 null)."""
    cats = list(series.cat.categories)
    codes = series.cat.codes.to_numpy()
    if cats == list(words[: len(cats)]):
        return codes
    lut = np.array([words.index(c) for c in cats] + [-1], dtype=np.int8)
    return lut[codes]


def acc_missingness(quality_epochs: pd.DataFrame) -> pd.DataFrame:
    """Summarize the grid and native evidence in each ordered quality epoch.

    Pass the complete epochs table for one record. Count interruptions once
    at the first empty epoch after a nonempty epoch. The first epoch can
    already be empty, in which case the start of that gap is unknown.
    """
    e = quality_epochs
    t = e["epoch_start_ms"]
    if not t.is_monotonic_increasing or not t.is_unique:
        raise ValueError("Pass ordered, unique quality epochs for one record")
    rows = sum(e[f"n_native_rows_{state}"] for state in TIME_STATES)
    invalid = sum(e[f"n_invalid_{reason}"] for reason in INVALID_REASONS)
    expected = e["n_grid_expected"]
    supported = (
        e.n_grid_slot_assigned + e.n_grid_interp_supported + e.n_grid_filtered_supported
    )
    filled = e.n_grid_interp_gap_filled + e.n_grid_filtered_gap_filled
    missing = expected - supported - filled - e.n_grid_filter_edge
    empty = (expected > 0) & (missing == expected)
    states = (
        "outside_grid",
        "complete",
        "partial",
        "unsupported",
        "no_samples",
        "invalid_only",
        "valid_without_grid",
    )
    code = np.select(
        [
            expected == 0,
            supported == expected,
            supported > 0,
            ~empty,
            rows == 0,
            rows == invalid,
        ],
        list(range(6)),
        default=6,
    )
    out = pd.DataFrame(
        {
            "epoch_start_ms": t,
            "state": pd.Categorical.from_codes(code, states),
            "n_expected": expected,
            "n_supported": supported,
            "n_gap_filled": filled,
            "n_filter_edge": e.n_grid_filter_edge,
            "n_missing": missing,
            "coverage": supported / expected.where(expected > 0),
            "empty_onset": empty & (missing < expected).shift(fill_value=False),
        }
    )
    out.attrs.update(e.attrs)
    return out
