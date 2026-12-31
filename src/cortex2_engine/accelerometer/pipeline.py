"""Native cleaned table of one device's accelerometer record.

:func:`preprocess` annotates the raw rows (:func:`sampling.annotate`), cuts
the feature-eligible records into signal segments and returns the native table
(one row per distinct in-window millisecond), the rate runs, the segments and
a report.

Every value in the native table is one delivered reading at its own delivered
time, converted to g once. Nothing is interpolated, resampled, filtered or
filled: a missing reading has no row, and is never written as zero. The rules
and their reasons are in ``docs/accelerometer/preprocessing.md``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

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

#: Width of the occupancy bins: UTC multiples of 200 ms, one nominal 5 Hz
#: period. Bins count where readings are; they never move or create one.
SLOT_MS = 200

#: Every threshold behind the outputs, by lower-case name, read-only. Each
#: report records a copy, hashed with the configuration.
PREPROCESS_CONSTANTS: Mapping[str, Any] = MappingProxyType(dict(SAMPLING_CONSTANTS))

#: Enters every run id. Increment this version whenever outputs change for the same
#: input and configuration; a code change without a bump is not detected.
#: Independent of the schema versions.
CODE_VERSION = "acc-2.0"

# Word lists. Positions are the int8 codes used in the arrays.
SEGMENT_SPLITS = (
    "start",
    "gap_gt_max",
    "rate_change",
    "unit_change",
    "source_boundary",
)
# File keys of read_preprocess_outputs and their schemas.
_OUTPUT_TABLES = {
    "native": "acc_native",
    "runs": "acc_runs",
    "segments": "acc_segments",
}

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
        segments: One row per signal segment (schema ``acc_segments``).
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

    The missing-sample rule of quality's interval counts. It labels an
    interval and fills nothing. An interval of exactly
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
    (Cost). Pass only the columns used.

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
    segment_id, segments = _signal_segments(ann, eligible, cfg)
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
    report["segments"] = _segments_report(segments)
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


def check_preprocess_outputs(pre: AccPreprocessResult) -> None:
    """Checks that the three tables and the report are of one preprocess call.

    Quality and features run this before reading any row. In order: the code
    version and the run identity (O(1)), then the structure and counts (O(S)
    plus one O(n) pass). Equal row counts never make tables of two runs
    acceptable.

    Args:
        pre: The :func:`preprocess` result, or one read from files.

    Raises:
        ValueError: The outputs are of another code version, so they may rest
            on reconstructed samples; the report's ``run_id`` is missing or
            does not match its fields (:func:`run_identity`); a table is
            unstamped or stamped with another run; or the tables do not
            belong together.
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
    if report["code_version"] != CODE_VERSION:
        raise ValueError(
            f"the outputs were made by {report['code_version']}, this package is "
            f"{CODE_VERSION}: run preprocess again on the source rows"
        )
    tables = {"native": native, "runs": runs, "segments": segments}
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


def read_preprocess_outputs(
    paths: Mapping[str, Path],
    *,
    native_columns: tuple[str, ...] | None = None,
) -> AccPreprocessResult:
    """Reads the :func:`preprocess` outputs from files.

    The three footers are checked before any row is read
    (:func:`tables.check_same_run`). The native table is read one row group
    at a time (:func:`tables.read_table`), only the columns asked for; the
    report is the native file's footer.

    Args:
        paths: Files written by :func:`tables.write_table` under the keys
            ``native``, ``runs`` and ``segments``.
        native_columns: Native columns to read; all when None. Pass
            ``quality.NATIVE_COLUMNS`` for quality and
            ``features.FEATURE_NATIVE_COLUMNS`` for features.

    Returns:
        The preprocess result (with a projected native table), each table
        stamped with the run id of the footers.

    Raises:
        ValueError: ``paths`` names another table; or a file has no footer,
            no run identity, another table name or schema version (as files
            of the retired 5 Hz grid version do), or a run identity
            (:data:`tables.IDENTITY_KEYS`) that differs from the others.
            Equal row counts do not make files of different runs acceptable.
    """
    extra = sorted(set(paths) - set(_OUTPUT_TABLES))
    if extra:
        raise ValueError(
            f"unknown preprocess tables {extra}: pass {list(_OUTPUT_TABLES)}. The "
            "5 Hz grid is retired."
        )
    footers = {key: read_table_metadata(paths[key]) for key in _OUTPUT_TABLES}
    check_same_run(footers, _OUTPUT_TABLES)
    return AccPreprocessResult(
        native=read_table(paths["native"], native_columns),
        runs=read_table(paths["runs"]),
        segments=read_table(paths["segments"]),
        report=footers["native"],
    )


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
) -> tuple[np.ndarray, pd.DataFrame]:
    """Signal segment of every record (-1 if not feature-eligible) and the table.

    Over the feature-eligible records in time order, a segment starts where
    (a) the gap is longer than ``max_gap_ms``, (b) the rate run changes, (c)
    the resolved unit changes, or (d) a record excluded for its source lies
    between; the first that holds is the split reason. Value-invalid records
    (non-finite, out of range) and excluded ambiguous zeros are missing
    observations, not boundaries.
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

    segments = pd.DataFrame(
        {
            "segment_id": np.arange(first.size, dtype=np.int32),
            "rate_run_id": run_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "n_native": n_native,
            "nominal_hz": nominal_hz,
            "split_reason": category(np.r_[0, why][first], SEGMENT_SPLITS),
            "support_period_factor": np.full(first.size, cfg.support_period_factor),
        }
    )
    return segment_id, segments


def _segments_report(segments: pd.DataFrame) -> dict[str, Any]:
    """Report section of the segments: their number, by split reason."""
    return {
        "n_segments": len(segments),
        "split_reason": {
            k: int(v) for k, v in segments["split_reason"].value_counts().items()
        },
    }
