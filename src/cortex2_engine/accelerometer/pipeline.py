"""Native cleaned table and canonical 5 Hz grid of one device's accelerometer record.

Two steps (decision B10 in ``docs/accelerometer/decisions.md``):

* :func:`preprocess` annotates the raw rows (:func:`sampling.annotate`), cuts the
  feature-eligible records into signal segments and returns the native table
  (one row per distinct in-window millisecond), the rate runs, the segments
  and a report.
* :func:`grid_5hz` puts the native table on the 5 Hz UTC grid, reading each
  segment's path, decimation factor and filter edge from the segments table.

Grid slots are UTC multiples of :data:`SLOT_MS`. A slot exists only inside a
segment: missing data have no row and are never zero. Segments whose nominal
rate is 4.5-5.5 Hz take the slot path: each native sample moves unchanged to its
nearest slot, at most once, and empty slots are filled linearly. Faster segments
take the anti-alias path: linear interpolation onto a 5q Hz working grid, a
Kaiser-window FIR low-pass and decimation by q. Slower segments, and those with
no known rate, get no grid rows. The equations and their reasons are in
``docs/accelerometer/preprocessing.md``.

The grid does not call SciPy (its FIR is designed and applied in NumPy), so
grid outputs and run ids do not move with the SciPy version; within the
package SciPy is used only by the feature filters (``features.py``).
"""

from __future__ import annotations

import copy
import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from cortex2_engine.accelerometer.sampling import (
    INPUT_CODE_COLUMNS,
    INPUT_NUMERIC_COLUMNS,
    INPUT_WORD_COLUMNS,
    INVALID_REASONS,
    SAMPLING_CONSTANTS,
    VALUE_SOURCES,
    AccPreprocessConfig,
    Annotation,
    annotate,
)
from cortex2_engine.accelerometer.tables import (
    RUN_ID_ATTR,
    category,
    check_same_run,
    check_same_stamp,
    config_hash,
    input_sha256,
    read_table,
    read_table_metadata,
)
from cortex2_engine.accelerometer.timing import RATE_TOL_REL

# The canonical grid: 5 Hz, slots at UTC multiples of 200 ms.
SLOT_MS = 200
SLOT_HZ = 1000 / SLOT_MS
# Nominal rates in this band, the 5 Hz rate bin's snap window (A2, A3), take
# the slot path with no filter. Slower sources would have most slots
# interpolated, so they get no grid.
SLOT_PATH_MIN_HZ = SLOT_HZ * (1 - RATE_TOL_REL)
SLOT_PATH_MAX_HZ = SLOT_HZ * (1 + RATE_TOL_REL)
# Anti-alias FIR above the slot band (A1): pass edge, stop edge (the grid's
# Nyquist rate) and stop-band attenuation.
AA_PASS_HZ = 2.0  # [PROVISIONAL - NEEDS VALIDATION]
AA_STOP_HZ = SLOT_HZ / 2
AA_ATTEN_DB = 60.0  # [PROVISIONAL - NEEDS VALIDATION]
# Memory bounds. Slot-path blocks hold about this many native rows.
# FIR_BLOCK_BYTES caps the strided window view of one FIR block's three value
# rows, that is the work per block (with the gap row, 4/3 of it); the view is
# never allocated. A block allocates its working buffer (three value rows and
# one gap row), about 4 q / (3 n_taps) (1/27) of this. The slot path does not
# depend on them; the FIR path only to rounding (about 1e-15 g), because a
# block's size sets the summation order.
GRID_CHUNK_ROWS = 1 << 21
FIR_BLOCK_BYTES = 32 << 20

# Recorded with the derived values, so the record shows every edge in use.
_GRID_CONSTANTS = (
    "SLOT_MS",
    "SLOT_PATH_MIN_HZ",
    "SLOT_PATH_MAX_HZ",
    "AA_PASS_HZ",
    "AA_STOP_HZ",
    "AA_ATTEN_DB",
)
#: Every threshold behind the outputs, by lower-case name, read-only: the
#: annotation constants plus the grid constants above. Each report records a
#: copy, hashed with the configuration.
PREPROCESS_CONSTANTS: Mapping[str, Any] = MappingProxyType(
    {
        **SAMPLING_CONSTANTS,
        **{name.lower(): globals()[name] for name in _GRID_CONSTANTS},
    }
)

#: Enters every run id. Increment this version whenever outputs change for the same
#: input and configuration; a code change without a bump is not detected.
#: Independent of the schema versions.
CODE_VERSION = "acc-1.5"

# Word lists. Positions are the int8 codes used in the arrays.
GRID_VALUE_SOURCES = ("native_sample", "interpolated", "aa_filtered")
GRID_PATHS = ("slot", "aa", "none")
SEGMENT_SPLITS = (
    "start",
    "gap_gt_max",
    "rate_change",
    "unit_change",
    "source_boundary",
)
#: Why a segment has no grid rows; null when it has some.
GRID_UNAVAILABLE = ("rate_unknown", "rate_below_slot_band", "empty_span")

# File keys of read_preprocess_outputs and their schemas.
_OUTPUT_TABLES = {
    "native": "acc_native",
    "runs": "acc_runs",
    "segments": "acc_segments",
    "grid": "acc_grid_5hz",
}

_NATIVE, _INTERPOLATED, _FILTERED = range(3)
_SLOT, _AA, _NONE = range(3)
_AXES = ("x_g", "y_g", "z_g")
# Rows excluded for their source: a segment never spans one (D3).
_SOURCE_REASONS = [
    INVALID_REASONS.index(word)
    for word in ("multi_source", "source_ambiguous", "batch_timing")
]


@dataclass(frozen=True, eq=False)
class AccPreprocessResult:
    """Output of :func:`preprocess`.

    Attributes:
        native: One row per distinct in-window millisecond (schema
            ``acc_native``).
        runs: One row per rate run (schema ``acc_runs``).
        segments: One row per signal segment (schema ``acc_segments``); the
            input of :func:`grid_5hz`.
        report: JSON-ready counts and provenance: the annotation report plus
            ``constants`` (a copy of :data:`PREPROCESS_CONSTANTS`),
            ``config_hash``, ``segments`` and the run identity
            (``input_sha256``, ``code_version``, ``run_id``). The three tables
            carry ``run_id`` in ``attrs[tables.RUN_ID_ATTR]``.
    """

    native: pd.DataFrame
    runs: pd.DataFrame
    segments: pd.DataFrame
    report: dict[str, Any]


def bridges_missing(
    dt_ms: np.ndarray | float, period_ms: np.ndarray | float, factor: float
) -> np.ndarray | bool:
    """Whether an interval between two samples hides a missing sample (B6).

    Shared missing-sample interval rule: grid provenance on both paths and
    quality's interval counts use it. An interval of exactly
    ``factor`` periods does not bridge one. With timestamp jitter of at most
    P / 4 it is exact; beyond that, and for a sample delivered more than
    P / 2 late, it also labels timing (``docs/accelerometer/preprocessing.md``
    section 7). It locates missing samples; it does not count them.

    Args:
        dt_ms: Interval between the two samples.
        period_ms: Nominal sampling period, 1000 / nominal rate.
        factor: ``AccPreprocessConfig.support_period_factor``.

    Returns:
        ``dt_ms > factor * period_ms``, element-wise.
    """
    return dt_ms > factor * period_ms


def preprocess(
    df: pd.DataFrame,
    config: AccPreprocessConfig | None = None,
    *,
    window: tuple[int, int] | None = None,
    device_metadata: Mapping[str, Any] | None = None,
    record_unit: str | None = None,
) -> AccPreprocessResult:
    """Cleans one device's raw accelerometer rows into the native table.

    Memory per in-window row: see ``docs/accelerometer/evidence.md``
    (Cost). Pass only the columns used and drop ``df`` before :func:`grid_5hz`.

    Args:
        df: Raw canonical rows (``schema_specs/accelerometer.yaml``) of one
            participant and one device, in any order; never modified. Needs
            integer ``timestamp_ms`` and ``x``, ``y``, ``z``. Optional:
            ``unit``, ``sampling_hz``, ``source_file``, ``device_id``,
            ``participant_id``, ``source_participant_id`` (the last three
            are checked to hold one value).
        config: Settings; the defaults when omitted.
        window: Half-open analysis window ``(start_ms, end_ms)``; inferred
            from the plausible timestamps when omitted.
        device_metadata: Optional run-level description
            (``sampling.DEVICE_METADATA_KEYS``).
        record_unit: For a run on a slice of a record: the unit the full
            record found (:func:`full_record_unit`).

    Returns:
        The native table, runs, segments and report. The native table's
        ``timestamp_ms`` may share memory with ``df``; treat it as read-only.
        The report's ``run_id`` (:func:`run_identity`) is stamped on the three
        tables.

    Raises:
        TimestampUnitError: The timestamps look like seconds or microseconds.
        TypeError: ``timestamp_ms`` is not an integer dtype.
        ValueError: Bad input columns, window, metadata or ``record_unit``, or
            more than one participant or device.
    """
    cfg = config if config is not None else AccPreprocessConfig()
    ann = annotate(
        df,
        cfg,
        window=window,
        device_metadata=device_metadata,
        record_unit=record_unit,
    )
    digest = input_sha256(
        df, INPUT_NUMERIC_COLUMNS, INPUT_WORD_COLUMNS, INPUT_CODE_COLUMNS
    )
    valid = ann.invalid_reason < 0
    # The shared feature-eligibility rule (L24): segment_id >= 0 is its test.
    eligible = valid & ~(ann.is_ambiguous_zero & cfg.exclude_ambiguous_zero)
    segment_id, segments, n_unassigned = _signal_segments(ann, eligible, cfg)
    native = pd.DataFrame(
        {
            "timestamp_ms": ann.timestamp_ms,
            "n_merged": ann.n_merged,
            "x_g": ann.x_g,
            "y_g": ann.y_g,
            "z_g": ann.z_g,
            "value_source": category(ann.value_source, VALUE_SOURCES),
            "merge_spread_g": ann.merge_spread_g,
            "is_valid": valid,
            "invalid_reason": category(ann.invalid_reason, INVALID_REASONS),
            "is_ambiguous_zero": ann.is_ambiguous_zero,
            "is_batch": ann.is_batch,
            "segment_id": segment_id,
        },
        copy=False,
    )
    report = ann.report
    # A copy, so that a caller editing its report cannot change later runs.
    report["constants"] = copy.deepcopy(dict(PREPROCESS_CONSTANTS))
    report["config_hash"] = config_hash(
        {"config": report["config"], "constants": report["constants"]}
    )
    report["segments"] = _segments_report(segments, n_unassigned)
    report["input_sha256"] = digest
    report["code_version"] = CODE_VERSION
    report["run_id"] = run_identity(report)
    for table in (native, ann.runs, segments):
        table.attrs[RUN_ID_ATTR] = report["run_id"]
    return AccPreprocessResult(native, ann.runs, segments, report)


def run_identity(report: Mapping[str, Any]) -> str:
    """The run id of a :func:`preprocess` report, recomputed from its fields.

    A hash of the configuration hash, the input digest, the window and its
    source, the device metadata, the supplied record unit and the code
    version, so a re-run of the same input, arguments and code gets the same
    id.

    Raises:
        KeyError: The report lacks one of these fields.
    """
    return config_hash(
        {
            "config_hash": report["config_hash"],
            "input_sha256": report["input_sha256"],
            "window": [report["window_start_ms"], report["window_end_ms"]],
            "window_source": report["window_source"],
            "device_metadata": report["device_metadata"],
            "record_unit": report["units"]["record_unit_supplied"],
            "code_version": report["code_version"],
        }
    )


def grid_5hz(native: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    """Puts the native table on the 5 Hz UTC grid (schema ``acc_grid_5hz``).

    Slot path (4.5-5.5 Hz): the native sample nearest each slot (the earlier
    one on a tie) moves there unchanged, so a sample fills at most one slot;
    samples that lose every slot stay only in the native table. An empty slot
    is linear between its two bracketing samples. No filter runs: aliasing
    already happened in the phone.

    Anti-alias path (above 5.5 Hz): the segment is linearly interpolated onto
    the working grid of ``200 / q`` ms steps, extended by odd reflection,
    low-pass filtered (linear phase, delay removed) and kept at every q-th
    point. Slots within ``edge_ms`` of a segment end are ``is_valid = False``;
    their values are kept. Linear working values lose pass-band amplitude at
    low native rates, and timestamp jitter limits the stop band; measured
    values are in ``docs/accelerometer/evidence.md``.

    A filled slot is gap-filled when its bracketing samples, the nearest
    feature-eligible samples with ``t_left <= tau <= t_right``, are far
    enough apart to hide a missing one (:func:`bridges_missing`); a slot on a
    sample, and a slot holding a native sample, is not. On the anti-alias
    path this looks at the slot's own bracket only (A6);
    ``filter_gap_weight`` is the share of the filter's absolute tap weight on
    working samples strictly inside such an interval, from the same blocks
    and taps (reflected working samples take their mirror's state).

    Args:
        native: The native table of :func:`preprocess`.
        segments: The segments table of the same call.

    Returns:
        One row per slot of every segment's grid span, in time order, stamped
        with the inputs' run id.

    Raises:
        ValueError: The two tables are not both stamped with one run id
            (:func:`tables.check_same_stamp`), are not from one
            :func:`preprocess` call, or the segments were built with other
            filter constants.
    """
    run = check_same_stamp({"native": native, "segments": segments})
    t_all = native["timestamp_ms"].to_numpy()
    seg_all = native["segment_id"].to_numpy()
    lo = np.searchsorted(t_all, segments["start_ms"].to_numpy(), "left")
    hi = np.searchsorted(t_all, segments["end_ms"].to_numpy(), "right")
    _check_same_call(t_all, seg_all, segments, lo, hi)
    n_slots = segments["n_grid_rows"].to_numpy(dtype=np.int64)
    base = np.r_[0, np.cumsum(n_slots)]
    k0 = segments["grid_start_ms"].to_numpy(dtype=np.int64, na_value=0) // SLOT_MS
    seg_of_slot = np.repeat(segments["segment_id"].to_numpy(np.int32), n_slots)
    slot_ms = np.repeat(k0 - base[:-1], n_slots)
    slot_ms += np.arange(base[-1])
    slot_ms *= SLOT_MS
    out = _GridArrays(
        xyz=np.empty((3, base[-1])),
        source=np.empty(base[-1], dtype=np.int8),
        gap_filled=np.zeros(base[-1], dtype=bool),
        gap_weight=np.full(base[-1], np.nan, dtype=np.float32),
        valid=np.ones(base[-1], dtype=bool),
        dt=np.zeros(base[-1], dtype=np.int8),
        dt_null=np.ones(base[-1], dtype=bool),
    )
    spans = _Spans(
        k0=k0,
        base=base,
        slot_ms=slot_ms,
        period_ms=1000.0 / segments["nominal_hz"].to_numpy(np.float64),
        factor=segments["support_period_factor"].to_numpy(np.float64),
    )
    v_all = [native[axis].to_numpy() for axis in _AXES]
    path = segments["grid_path"].to_numpy(dtype=object)
    has_rows = n_slots > 0

    slot_ids = np.flatnonzero(has_rows & (path == "slot"))
    take = np.zeros(len(segments) + 1, dtype=bool)
    take[slot_ids + 1] = True  # ineligible rows (segment -1) map to take[0]
    blocks = _row_blocks(lo[slot_ids], hi[slot_ids])
    carry = np.empty(0, dtype=np.int64)  # rows whose slot continues
    for j, (a, b) in enumerate(blocks):
        idx = np.r_[carry, a + np.flatnonzero(take[seg_all[a:b] + 1])]
        done = _fill_slots(
            t_all[idx],
            [v[idx] for v in v_all],
            seg_all[idx],
            spans,
            out,
            final=j == len(blocks) - 1,
        )
        carry = idx[done:]

    q_all = segments["q"].to_numpy(dtype=np.int64, na_value=0)
    edge_ms = segments["edge_ms"].to_numpy(np.float64)
    for s in np.flatnonzero(has_rows & (path == "aa")).tolist():
        q = int(q_all[s])
        if _edge_ms(q) != edge_ms[s]:
            raise ValueError(
                f"segment {s} has edge_ms {edge_ms[s]}, but the filter for q={q} "
                f"has {_edge_ms(q)}: the segments were built with other filter "
                "constants"
            )
        a, b = lo[s], hi[s]
        rows = seg_all[a:b] >= 0  # inside a segment's span, eligible rows are its own
        if rows.all():
            t, v = t_all[a:b], [v[a:b] for v in v_all]
        else:
            t, v = t_all[a:b][rows], [v[a:b][rows] for v in v_all]
        _fill_filtered(s, q, t, v, spans, out)

    grid = pd.DataFrame(
        {
            "timestamp_ms": slot_ms,
            "x_g": out.xyz[0],
            "y_g": out.xyz[1],
            "z_g": out.xyz[2],
            "segment_id": seg_of_slot,
            "value_source": category(out.source, GRID_VALUE_SOURCES),
            "is_gap_filled": out.gap_filled,
            "filter_gap_weight": out.gap_weight,
            "is_valid": out.valid,
            "native_dt_ms": pd.arrays.IntegerArray(out.dt, out.dt_null),
        },
        copy=False,
    )
    grid.attrs[RUN_ID_ATTR] = run
    return grid


def check_preprocess_outputs(
    pre: AccPreprocessResult, grid: pd.DataFrame
) -> np.ndarray:
    """Checks that the four tables and the report are of one preprocess call.

    Quality and features run this before reading any row. In order: the run
    identity (O(1)), the structure and counts (O(S) plus one O(n) pass), and
    the grid spans (O(S log n)). Equal row counts never make tables of two
    runs acceptable.

    Args:
        pre: The :func:`preprocess` result, or one read from files.
        grid: The :func:`grid_5hz` table of the same call.

    Returns:
        The grid's ``timestamp_ms`` as an array.

    Raises:
        ValueError: The report's ``run_id`` is missing or does not match its
            fields (:func:`run_identity`); a table is unstamped or stamped
            with another run; or the tables do not belong together.
    """
    native, runs, segments, report = pre.native, pre.runs, pre.segments, pre.report
    try:
        consistent = report.get("run_id") == run_identity(report)
    except KeyError:
        consistent = False
    if not consistent:
        raise ValueError(
            "the report has no run identity, or its run_id does not match its "
            "fields: pass the report of one preprocess call (re-run preprocess "
            "for outputs made before run identity existed)"
        )
    tables = {"native": native, "runs": runs, "segments": segments, "grid": grid}
    check_same_stamp(tables, report["run_id"])

    t = native["timestamp_ms"].to_numpy()
    lo = np.searchsorted(t, segments["start_ms"].to_numpy(), "left")
    hi = np.searchsorted(t, segments["end_ms"].to_numpy(), "right")
    _check_same_call(t, native["segment_id"].to_numpy(), segments, lo, hi)
    run_id = segments["rate_run_id"].to_numpy()
    ok = (
        report["native"]["n_ms"] == len(native)
        and report["segments"]["n_segments"] == len(segments)
        and bool(np.all((run_id >= 0) & (run_id < len(runs))))
    )
    if ok:
        run_hz = runs["rate_nominal_hz"].to_numpy(np.float64)[run_id]
        seg_hz = segments["nominal_hz"].to_numpy(np.float64)
        ok = np.array_equal(run_hz, seg_hz, equal_nan=True)
    if not ok:
        raise ValueError(
            "native, runs, segments and report do not belong together: pass "
            "the outputs of one preprocess call"
        )

    grid_t = grid["timestamp_ms"].to_numpy()
    n = segments["n_grid_rows"].to_numpy(np.int64)
    first = segments["grid_start_ms"].to_numpy(np.int64, na_value=0)[n > 0]
    last = first + (n[n > 0] - 1) * SLOT_MS
    counts = np.searchsorted(grid_t, last, "right")
    counts -= np.searchsorted(grid_t, first, "left")
    if grid_t.size != n.sum() or not np.array_equal(counts, n[n > 0]):
        raise ValueError(
            "grid and segments do not belong together: pass the grid_5hz "
            "output of the same preprocess call"
        )
    return grid_t


def read_preprocess_outputs(
    paths: Mapping[str, Path],
    *,
    native_columns: tuple[str, ...] | None = None,
    grid_columns: tuple[str, ...] | None = None,
) -> tuple[AccPreprocessResult, pd.DataFrame]:
    """Reads the :func:`preprocess` and :func:`grid_5hz` outputs from files.

    The four footers are checked before any row is read
    (:func:`tables.check_same_run`). The native table and the grid are read
    one row group at a time (:func:`tables.read_table`), only the columns
    asked for; the report is the native file's footer.

    Args:
        paths: Files written by :func:`tables.write_table` under the keys
            ``native``, ``runs``, ``segments`` and ``grid``.
        native_columns: Native columns to read; all when None. Pass
            ``quality.NATIVE_COLUMNS`` for quality and
            ``features.FEATURE_NATIVE_COLUMNS`` for features.
        grid_columns: Grid columns to read, likewise (``quality.GRID_COLUMNS``,
            ``features.FEATURE_GRID_COLUMNS``).

    Returns:
        The preprocess result (with a projected native table) and the grid,
        each table stamped with the run id of the footers.

    Raises:
        ValueError: A file has no footer, no run identity, another table name
            or schema version, or a run identity (:data:`tables.IDENTITY_KEYS`)
            that differs from the others. Equal row counts do not make files
            of different runs acceptable.
    """
    footers = {key: read_table_metadata(paths[key]) for key in _OUTPUT_TABLES}
    check_same_run(footers, _OUTPUT_TABLES)
    pre = AccPreprocessResult(
        native=read_table(paths["native"], native_columns),
        runs=read_table(paths["runs"]),
        segments=read_table(paths["segments"]),
        report=footers["native"],
    )
    return pre, read_table(paths["grid"], grid_columns)


def _check_same_call(
    t: np.ndarray,
    seg: np.ndarray,
    segments: pd.DataFrame,
    lo: np.ndarray,
    hi: np.ndarray,
) -> None:
    """Raises ValueError unless ``segments`` describes the native rows ``t, seg``.

    O(n) time; the only temporary is a 1 B mask over the rows (then over one
    segment's rows). Segment ids are 0..S-1; the spans ``[lo, hi)`` are in
    order, each starts and ends on its own rows at ``start_ms`` and
    ``end_ms`` and holds ``n_native`` eligible rows, and these are all the
    eligible rows. A segments table of other settings with the same boundaries
    and counts describes the same segmentation and passes.
    """
    ids = segments["segment_id"].to_numpy(np.int64)
    n_native = segments["n_native"].to_numpy(np.int64)
    # Checked in this order, so the spans are sound before they index rows.
    same = (
        np.array_equal(ids, np.arange(ids.size))
        and np.count_nonzero(seg >= 0) == n_native.sum()
        and bool((lo < hi).all() and (lo[1:] >= hi[:-1]).all())
        and np.array_equal(t[lo], segments["start_ms"].to_numpy())
        and np.array_equal(t[hi - 1], segments["end_ms"].to_numpy())
        and np.array_equal(seg[lo], ids)
        and np.array_equal(seg[hi - 1], ids)
        and np.array_equal(
            np.fromiter(
                (
                    np.count_nonzero(seg[a:b] >= 0)
                    for a, b in zip(lo.tolist(), hi.tolist(), strict=True)
                ),
                np.int64,
                lo.size,
            ),
            n_native,
        )
    )
    if not same:
        raise ValueError(
            "native and segments do not belong together: pass the two tables "
            "of one preprocess call"
        )


# --------------------------------------------------------------------- segments
def _signal_segments(
    ann: Annotation, eligible: np.ndarray, cfg: AccPreprocessConfig
) -> tuple[np.ndarray, pd.DataFrame, int]:
    """Signal segment of every record (-1 if not feature-eligible) and the table.

    Over the feature-eligible records in time order, a segment starts where
    (a) the gap is longer than ``max_gap_ms``, (b) the rate run changes, (c)
    the resolved unit changes, or (d) a record excluded for its source lies
    between; the first that holds is the split reason. Value-invalid records
    (non-finite, out of range) and excluded ambiguous zeros are missing
    observations, not boundaries. Also returns the number of slot-path
    samples that win no slot.
    """
    idx = np.flatnonzero(eligible)
    t = ann.timestamp_ms[idx]
    run = ann.run_id[idx]
    unit = ann.unit_code[idx]
    excluded = np.flatnonzero(np.isin(ann.invalid_reason, _SOURCE_REASONS))
    n_excluded_before = np.searchsorted(excluded, idx)
    why = np.select(
        [
            np.diff(t) > cfg.max_gap_ms,
            np.diff(run) != 0,
            np.diff(unit) != 0,
            np.diff(n_excluded_before) > 0,
        ],
        [1, 2, 3, 4],
        0,
    )
    del unit, n_excluded_before
    new = np.r_[True, why > 0][: idx.size]
    seg = np.cumsum(new, dtype=np.int32) - 1
    segment_id = np.full(ann.timestamp_ms.size, -1, dtype=np.int32)
    segment_id[idx] = seg
    first = np.flatnonzero(new)
    n_native = np.diff(np.r_[first, idx.size])
    start_ms, end_ms = t[first], t[first + n_native - 1]
    run_id = run[first].astype(np.int64)
    nominal_hz = ann.runs["rate_nominal_hz"].to_numpy(np.float64)[run_id]
    path = np.full(first.size, _NONE, dtype=np.int8)
    path[nominal_hz >= SLOT_PATH_MIN_HZ] = _SLOT
    path[nominal_hz > SLOT_PATH_MAX_HZ] = _AA
    aa = path == _AA
    q = np.zeros(first.size, dtype=np.int64)
    q[aa] = np.maximum(2, np.ceil(nominal_hz[aa] * SLOT_MS / 1000.0))
    edge_ms = np.full(first.size, np.nan)
    for value in np.unique(q[aa]).tolist():
        edge_ms[q == value] = _edge_ms(value)
    k0, n_slots = _grid_spans(start_ms, end_ms, path)
    unavailable = np.select(
        [np.isnan(nominal_hz), path == _NONE, n_slots == 0], [0, 1, 2], -1
    )

    # Slot path: one sample per distinct nearest slot wins it; a first slot
    # already taken by the previous segment is lost with its samples.
    k = (t + SLOT_MS // 2) // SLOT_MS
    slot_start = new.copy()
    slot_start[1:] |= k[1:] != k[:-1]
    n_won = np.bincount(seg[slot_start], minlength=first.size)
    n_won -= k0 != (start_ms + SLOT_MS // 2) // SLOT_MS
    n_unassigned = int((n_native - n_won)[path == _SLOT].sum())

    segments = pd.DataFrame(
        {
            "segment_id": np.arange(first.size, dtype=np.int32),
            "rate_run_id": run_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "n_native": n_native,
            "nominal_hz": nominal_hz,
            "split_reason": category(np.r_[0, why][first], SEGMENT_SPLITS),
            "grid_path": category(path, GRID_PATHS),
            "q": pd.arrays.IntegerArray(q, ~aa),
            "edge_ms": edge_ms,
            "support_period_factor": np.full(first.size, cfg.support_period_factor),
            "grid_start_ms": pd.arrays.IntegerArray(k0 * SLOT_MS, n_slots == 0),
            "n_grid_rows": n_slots,
            "grid_unavailable_reason": category(unavailable, GRID_UNAVAILABLE),
        }
    )
    return segment_id, segments, n_unassigned


def _grid_spans(
    start_ms: np.ndarray, end_ms: np.ndarray, path: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """First slot index and slot count of each segment's grid span.

    Slot path: from the first sample's nearest slot to the last's (a tie goes
    to the later slot). Anti-alias path: the slots inside ``[start, end]``, so
    no extrapolation is performed (B7). When a segment's first slot is already
    taken by an earlier segment, the earlier one keeps it. A span can be
    empty; segments with no grid path have none.
    """
    slot = path == _SLOT
    half = SLOT_MS // 2
    k0 = np.where(slot, (start_ms + half) // SLOT_MS, -(-start_ms // SLOT_MS))
    k1 = np.where(slot, (end_ms + half) // SLOT_MS, end_ms // SLOT_MS)
    has = path != _NONE
    taken = np.maximum.accumulate(np.where(has, k1, np.iinfo(np.int64).min))
    k0[1:] = np.maximum(k0[1:], taken[:-1] + 1)
    return k0, np.where(has, np.maximum(k1 - k0 + 1, 0), 0)


def _segments_report(segments: pd.DataFrame, n_unassigned: int) -> dict[str, Any]:
    """Report section of the segments: counts by split reason, grid path and
    grid-unavailable reason."""
    by_path = segments.groupby("grid_path", observed=False)["n_native"].sum()
    why = segments["grid_unavailable_reason"].cat.codes.to_numpy()
    n_native = np.bincount(
        why[why >= 0],
        weights=segments["n_native"].to_numpy()[why >= 0],
        minlength=len(GRID_UNAVAILABLE),
    )
    return {
        "n_segments": len(segments),
        "split_reason": {
            k: int(v) for k, v in segments["split_reason"].value_counts().items()
        },
        "n_native_by_grid_path": {k: int(v) for k, v in by_path.items()},
        "n_native_unassigned": n_unassigned,
        **{
            f"n_native_{word}": int(count)
            for word, count in zip(GRID_UNAVAILABLE, n_native.tolist(), strict=True)
        },
        "n_grid_rows": int(segments["n_grid_rows"].sum()),
    }


# --------------------------------------------------------------------- grid
@dataclass(frozen=True)
class _GridArrays:
    """The grid's output columns, filled in place."""

    xyz: np.ndarray
    source: np.ndarray
    gap_filled: np.ndarray
    gap_weight: np.ndarray
    valid: np.ndarray
    dt: np.ndarray
    dt_null: np.ndarray


@dataclass(frozen=True)
class _Spans:
    """Per-segment grid layout (indexed by segment id) and every slot time."""

    k0: np.ndarray
    base: np.ndarray
    slot_ms: np.ndarray
    period_ms: np.ndarray
    factor: np.ndarray


def _row_blocks(lo: np.ndarray, hi: np.ndarray) -> list[tuple[int, int]]:
    """Native row ranges of at most GRID_CHUNK_ROWS covering each ``[lo, hi)``.

    Neighbouring short ranges share a block; a long one is cut.
    """
    blocks: list[tuple[int, int]] = []
    a = b = -1
    for start, end in zip(lo.tolist(), hi.tolist(), strict=True):
        if a >= 0 and end - a > GRID_CHUNK_ROWS:
            blocks.append((a, b))
            a = -1
        if a < 0:
            a = start
        while end - a > GRID_CHUNK_ROWS:
            blocks.append((a, a + GRID_CHUNK_ROWS))
            a += GRID_CHUNK_ROWS
        b = end
    if a >= 0:
        blocks.append((a, b))
    return blocks


def _fill_slots(
    t: np.ndarray,
    v: list[np.ndarray],
    seg: np.ndarray,
    spans: _Spans,
    out: _GridArrays,
    final: bool,
) -> int:
    """Slot path on consecutive eligible rows ``t``, ``v`` of slot-path segments.

    Returns how many leading rows are done. Unless ``final``, the rows of the
    last slot are not: that slot may have more candidates in the next block.
    """
    if t.size == 0:
        return 0
    k = (t + SLOT_MS // 2) // SLOT_MS
    new = np.r_[True, (k[1:] != k[:-1]) | (seg[1:] != seg[:-1])]
    first = np.flatnonzero(new)
    done = t.size if final else int(first[-1])
    first = first[first < done]
    if first.size:
        # Winner of each slot: the nearest sample, the earlier on a tie.
        off = t[:done] - k[:done] * SLOT_MS
        dist = np.abs(off)
        group = np.cumsum(new[:done]) - 1
        cand = np.flatnonzero(dist == np.minimum.reduceat(dist, first)[group])
        win = cand[np.r_[True, group[cand[1:]] != group[cand[:-1]]]]  # earliest
        del dist, group, cand
        s = seg[win]
        pos = k[win] - spans.k0[s]
        # A segment's first slot, when the previous segment holds it, is lost.
        inside = (pos >= 0) & (pos < spans.base[s + 1] - spans.base[s])
        win, dest = win[inside], spans.base[s[inside]] + pos[inside]
        for axis in range(3):
            out.xyz[axis, dest] = v[axis][win]
        out.source[dest] = _NATIVE
        out.dt[dest] = off[win]
        out.dt_null[dest] = False
        del off, win, dest

    # Every empty slot lies strictly between two consecutive samples of one
    # segment whose nearest slots are two or more apart; they bracket it.
    m = min(done, t.size - 1)  # pairs up to the first row not done
    i = np.flatnonzero((seg[1 : m + 1] == seg[:m]) & (k[1 : m + 1] - k[:m] > 1))
    n = k[i + 1] - k[i] - 1
    left = np.repeat(i, n)
    slot_k = np.repeat(k[i] + 1 - (np.cumsum(n) - n), n) + np.arange(n.sum())
    s = seg[left]
    dest = spans.base[s] + slot_k - spans.k0[s]
    gap = t[left + 1] - t[left]
    w = (slot_k * SLOT_MS - t[left]) / gap
    for axis in range(3):
        vl = v[axis][left]
        out.xyz[axis, dest] = vl + w * (v[axis][left + 1] - vl)
    out.source[dest] = _INTERPOLATED
    out.gap_filled[dest] = bridges_missing(gap, spans.period_ms[s], spans.factor[s])
    return done


def _fill_filtered(
    s: int, q: int, t: np.ndarray, v: list[np.ndarray], spans: _Spans, out: _GridArrays
) -> None:
    """Anti-alias path for segment ``s``, whose eligible rows are ``t``, ``v``.

    The output is computed in blocks of slots. Each block interpolates only
    the working samples its filter windows need, so memory stays bounded;
    the FIR has no state, so the block size changes the result only to
    rounding. The same windows, with the absolute taps, give each slot's
    ``filter_gap_weight``.
    """
    h = _fir_taps(q)
    h_abs = np.abs(h) / np.abs(h).sum()
    m = (h.size - 1) // 2
    period_ms, factor = spans.period_ms[s], spans.factor[s]
    w_first = -(-int(t[0]) * q // SLOT_MS)  # working indices inside [t0, t_end]
    w_last = int(t[-1]) * q // SLOT_MS
    k_first, base = int(spans.k0[s]), int(spans.base[s])
    n = int(spans.base[s + 1]) - base
    block = max(1, FIR_BLOCK_BYTES // (3 * 8 * h.size))
    for j0 in range(0, n, block):
        j1 = min(n, j0 + block)
        need0 = (k_first + j0) * q - m
        need1 = (k_first + j1 - 1) * q + m
        a, b = max(need0, w_first), min(need1, w_last)
        # The samples bracketing the block; integer keys, so that searchsorted
        # does not convert all of ``t`` to float.
        r0 = max(int(np.searchsorted(t, a * SLOT_MS // q, "right")) - 1, 0)
        r1 = int(np.searchsorted(t, -(-b * SLOT_MS // q), "left")) + 1
        tb = t[r0:r1]
        # Times relative to the block's first sample, exact in integers before
        # a single division, so float rounding does not scale with epoch ms.
        origin = int(tb[0])
        w_rel = (np.arange(a, b + 1, dtype=np.int64) * SLOT_MS - origin * q) / q
        tb_rel = tb - origin
        pad = (a - need0, need1 - b)
        ext = np.empty((4, need1 - need0 + 1))
        for axis in range(3):
            ext[axis] = np.pad(
                np.interp(w_rel, tb_rel, v[axis][r0:r1]),
                pad,
                mode="reflect",
                reflect_type="odd",
            )
        # Working samples strictly inside an interval that bridges a missing
        # sample: working index w lies inside (t0, t1) when
        # t0 q / SLOT_MS < w < t1 q / SLOT_MS. Marked by a difference array
        # over the block's working indices; the extension mirrors them.
        br = np.flatnonzero(bridges_missing(np.diff(tb), period_ms, factor))
        n_w = b - a + 1
        first = np.clip(tb[br] * q // SLOT_MS + 1 - a, 0, n_w)
        stop = np.clip(-(-tb[br + 1] * q // SLOT_MS) - a, 0, n_w)
        depth = np.bincount(first, minlength=n_w + 1) - np.bincount(
            stop, minlength=n_w + 1
        )
        ext[3] = np.pad(np.cumsum(depth[:-1]) > 0, pad, mode="reflect")
        windows = sliding_window_view(ext, h.size, axis=1)[:, ::q]
        out.xyz[:, base + j0 : base + j1] = windows[:3] @ h
        out.gap_weight[base + j0 : base + j1] = windows[3] @ h_abs
        k_work = np.arange(k_first + j0, k_first + j1) * q
        # Valid only when the whole filter window lies inside the segment.
        out.valid[base + j0 : base + j1] = (k_work - m >= w_first) & (
            k_work + m <= w_last
        )
    rows = slice(base, base + n)
    out.source[rows] = _FILTERED
    left, right = _brackets(t, spans.slot_ms[rows])
    out.gap_filled[rows] = bridges_missing(t[right] - t[left], period_ms, factor)


def _brackets(t: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the samples bracketing each time: ``t[left] <= tau <= t[right]``.

    A time on a sample has ``left == right`` (an interval of 0 ms). Every
    time lies within ``[t[0], t[-1]]``.
    """
    left = np.searchsorted(t, tau, "right") - 1
    right = np.searchsorted(t, tau, "left")
    return left, right


def _edge_ms(q: int) -> float:
    """Half-length of the q filter in ms: slots this close to an end are invalid."""
    return (_fir_taps(q).size - 1) // 2 * SLOT_MS / q


@functools.cache
def _fir_taps(q: int) -> np.ndarray:
    """Kaiser-window low-pass FIR for the 5q Hz working grid (read-only).

    Kaiser's formulas, as in ``scipy.signal.kaiserord`` and ``firwin``: odd
    length (an integer delay, so the delay is removed exactly), cut-off
    midway between the pass and stop edges, unit gain at 0 Hz. NumPy rather
    than ``firwin``, so grid outputs do not move with the SciPy version;
    equal to the SciPy design to rounding (test
    ``test_fir_taps_equal_the_scipy_design``).
    """
    fs_hz = 1000.0 / SLOT_MS * q
    width = (AA_STOP_HZ - AA_PASS_HZ) / (fs_hz / 2)  # share of the Nyquist rate
    n = math.ceil((AA_ATTEN_DB - 7.95) / (2.285 * math.pi * width) + 1) | 1
    beta = 0.1102 * (AA_ATTEN_DB - 8.7)  # Kaiser's beta for attenuation > 50 dB
    cutoff = (AA_PASS_HZ + AA_STOP_HZ) / fs_hz  # share of the Nyquist rate
    h = cutoff * np.sinc(cutoff * (np.arange(n) - (n - 1) / 2)) * np.kaiser(n, beta)
    h /= h.sum()
    # Backed by immutable bytes, so the cached array can never be made writeable.
    return np.frombuffer(h.tobytes(), dtype=np.float64)
