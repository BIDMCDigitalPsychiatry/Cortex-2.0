"""Accelerometer intensity by UTC epoch. See docs/accelerometer/features.md."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.pipeline import (
    AccPreprocessResult,
    check_preprocess_outputs,
)
from cortex2_engine.accelerometer.quality import (
    CHUNK_EPOCHS,
    RATE_5HZ_MAX,
    RATE_5HZ_MIN,
    RUN_UNCERTAIN,
    check_quality_report,
    chunks,
    epoch_layout,
    run_class,
)
from cortex2_engine.accelerometer.tables import (
    IDENTITY_KEYS,
    RUN_ID_ATTR,
    category,
    check_same_run,
    config_hash,
)
from cortex2_engine.accelerometer.timing import JITTER_TOL_REL

#: Increment this version whenever outputs change for the same inputs.
FEATURE_CODE_VERSION = "accf-3.0"
#: Version of the definitions in docs/accelerometer/features.md.
FEATURE_DEFINITIONS_VERSION = "3.0"

#: name -> (unit, input, role), in table order. Every input is ``native``:
#: feature-eligible delivered readings. Role ``primary``, ``historical`` or
#: ``sensitivity``; a role is not a validation status.
FEATURES: Mapping[str, tuple[str, str, str]] = MappingProxyType(
    {
        "jerk_lamp_native_5hz": ("g/s", "native", "historical"),
        "jerk_native_5hz": ("g/s", "native", "primary"),
        "vector_magnitude_native_5hz": ("g", "native", "primary"),
        "jerk_all_pairs_native_5hz": ("g/s", "native", "sensitivity"),
        "mad_native_5hz": ("mg", "native", "primary"),
        "enmo_native_5hz": ("mg", "native", "primary"),
    }
)
#: Selectors that no longer exist. Their values came from interpolated,
#: filtered or resampled samples, so no native measure stands in for one.
RETIRED_FEATURES = frozenset(
    {
        "mad_uniform_5hz",
        "enmo_uniform_5hz",
        "hpfvm_uniform_5hz",
        "sma_dynamic_uniform_5hz",
        "sma_demeaned_uniform_5hz",
        "mad_mg",
        "enmo_mg",
        "hpfvm_mg",
        "sma_dynamic_mg",
        "sma_demeaned_mg",
    }
)
LAMP_THRESHOLD_MS = 500
# Labels of the retired features at other rates, as in ``mad_50to5hz``.
_RESAMPLED = re.compile(r"\w+_[0-9.]+to5hz")
#: Nominal rates (Hz) for which native MAD is defined: the snap window of the
#: 5 Hz rate bin. MAD weighs every reading equally, so its value depends on
#: the sampling density; other rates are deferred, not downsampled.
MAD_RATE_MIN_HZ = RATE_5HZ_MIN
MAD_RATE_MAX_HZ = RATE_5HZ_MAX


def refuse_retired(names: Iterable[str]) -> None:
    """Raises for selectors of the retired 5 Hz grid; never maps one to another.

    Raises:
        ValueError: Naming every retired selector in ``names``.
    """
    retired = sorted({n for n in names if _is_retired(n)})
    if retired:
        raise ValueError(
            f"{retired} are retired: they were computed on interpolated or filtered "
            "samples. No measure replaces them automatically. mad_native_5hz and "
            "enmo_native_5hz are other measures on observed readings; request them "
            "by name if you want them."
        )


def _is_retired(name: object) -> bool:
    return isinstance(name, str) and (
        name in RETIRED_FEATURES or bool(_RESAMPLED.fullmatch(name))
    )


def intensity_feature_names(pre: AccPreprocessResult) -> dict[str, str]:
    """Map stable selectors to output labels for this record's known nominal rates."""
    rates = pre.segments["nominal_hz"].dropna().unique()
    rate = "unknown" if not len(rates) else "mixed"
    if len(rates) == 1:
        rate = np.format_float_positional(float(rates[0]), trim="-") + "hz"
    return {name: name.replace("native_5hz", "native_" + rate) for name in FEATURES}


AVAILABILITY = ("available", "limited", "unavailable")
#: Reasons of unavailable values (first seven) and of limited ones (the last).
REASONS = (
    "no_rows",
    "ambiguous_zero_only",
    "no_eligible_rows",
    "rate_not_supported",
    "rate_unknown",
    "no_pairs",
    "too_few_samples",
    "rate_uncertain",
)
#: Footer keys that must agree before a feature table joins a quality table.
JOIN_KEYS = (*IDENTITY_KEYS, "epoch_ms", "quality_config_hash")
#: Columns the feature passes read (file mode: ``read_preprocess_outputs``).
FEATURE_NATIVE_COLUMNS = (
    "timestamp_ms",
    "x_g",
    "y_g",
    "z_g",
    "segment_id",
    "invalid_reason",
    "is_ambiguous_zero",
)

_R = {word: i for i, word in enumerate(REASONS)}
_AXES = ("x_g", "y_g", "z_g")
# Per-epoch accumulators: rows, valid rows, valid excluded zeros, eligible rows
# (all, in segments with a rate, and in segments whose rate MAD does not
# support); VM, ENMO and MAD sums; jerk pairs, their ms and step sums (all
# pairs, normal pairs, normal pairs of uncertain runs).
_SUMS = (
    "rows",
    "valid",
    "zero_excluded",
    "eligible",
    "eligible_rate",
    "eligible_other_rate",
    "vm",
    "enmo",
    "mad",
    "pairs_lamp",
    "pair_ms_lamp",
    "jerk_lamp",
    "pairs_all",
    "pair_ms_all",
    "jerk_all",
    "pairs",
    "pair_ms",
    "jerk",
    "pairs_uncertain",
)


@dataclass(frozen=True, eq=False)
class AccFeatureResult:
    """Output of :func:`acc_intensity_features`.

    Attributes:
        epochs: The long ``acc_feature_epoch`` table, feature-major, stamped
            with the run id in ``attrs[tables.RUN_ID_ATTR]``.
        report: Footer metadata: run identity, ``epoch_ms``,
            ``quality_config_hash``, settings, constants, feature units and
            roles, and ``feature_config_hash``.
    """

    epochs: pd.DataFrame
    report: dict[str, Any]


def _lamp_pairs(dt: np.ndarray, step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """LAMP-cortex f44f78d on distinct timestamps, with dt in ms."""
    keep = (dt > 0) & (dt < LAMP_THRESHOLD_MS)
    return keep, step[keep] * 1000 / dt[keep]


def iter_lamp_jerk_pairs(pre: AccPreprocessResult) -> Iterator[pd.DataFrame]:
    """Yield original pair values in chronological batches after preprocessing.

    Timestamps are unique. Never cross a segment boundary. Use this for
    pair-level diagnostics without allocating a record-sized pair table.
    """
    native = pre.native
    last = None
    for start in range(0, len(native), 250_000):
        part = native.iloc[start : start + 250_000]
        part = part.loc[part.segment_id >= 0, ["timestamp_ms", "segment_id", *_AXES]]
        if part.empty:
            continue
        if last is not None:
            part = pd.concat([last, part], ignore_index=True)
        last = part.tail(1).copy()
        same = np.diff(part.segment_id.to_numpy()) == 0
        t = part.timestamp_ms.to_numpy()
        step = np.sqrt(sum(np.diff(part[c].to_numpy())[same] ** 2 for c in _AXES))
        keep, values = _lamp_pairs(np.diff(t)[same], step)
        if len(values):
            yield pd.DataFrame(
                {
                    "start_ms": t[:-1][same][keep],
                    "end_ms": t[1:][same][keep],
                    "acc_jerk": values,
                }
            )


def acc_intensity_features(
    pre: AccPreprocessResult,
    quality_report: Mapping[str, Any],
    *,
    features: str | Sequence[str] | None = None,
) -> AccFeatureResult:
    """Compute selected accelerometer features using existing quality epochs.

    Every feature reads the observed, feature-eligible native rows only, and
    only the requested ones are computed.

    Args:
        pre: The :func:`pipeline.preprocess` result.
        quality_report: ``quality_tables(...).report`` of the same call.
        features: One name, a sequence of names, or None for all. Use
            ``intensity_feature_names(pre).values()`` for this record's names.

    Returns:
        The long epoch table, in registry order, and its report.

    Raises:
        ValueError: An unknown or retired name (:data:`RETIRED_FEATURES`), or
            inputs that are not of one preprocess call.
    """
    labels = intensity_feature_names(pre)
    if features is not None:
        names = [features] if isinstance(features, str) else list(features)
        if not names or not all(isinstance(n, str) for n in names):
            raise ValueError("features must contain one or more feature names")
        refuse_retired(names)
        unknown = set(names) - set(labels.values())
        if unknown:
            raise ValueError(
                f"Unknown features {sorted(unknown)}. Choose from {list(labels.values())}"
            )
        labels = {key: name for key, name in labels.items() if name in names}
    if not isinstance(quality_report, Mapping):
        raise TypeError(
            "quality_report must be a mapping: pass quality_tables(...).report "
            f"or the epoch file's footer; got {type(quality_report).__name__}"
        )
    missing = [c for c in FEATURE_NATIVE_COLUMNS if c not in pre.native.columns]
    if missing:
        raise ValueError(
            f"the native table has no {missing}: in file mode pass "
            "native_columns=FEATURE_NATIVE_COLUMNS to read_preprocess_outputs"
        )
    report = pre.report
    check_preprocess_outputs(pre)
    check_same_run(
        {"preprocess": report, "quality": quality_report},
        {"preprocess": None, "quality": None},
        IDENTITY_KEYS,
    )
    epoch_ms = check_quality_report(quality_report)

    ws, we = int(report["window_start_ms"]), int(report["window_end_ms"])
    k0, edges = epoch_layout(ws, we, epoch_ms)
    acc = {name: np.zeros(edges.size - 1) for name in _SUMS}
    seg_rate = pre.segments["nominal_hz"].to_numpy(np.float64)
    run_id = pre.segments["rate_run_id"].to_numpy(np.int64)
    seg_uncertain = (run_class(pre.runs) == RUN_UNCERTAIN)[run_id]
    _native_pass(pre.native, seg_rate, seg_uncertain, k0, epoch_ms, acc, set(labels))

    out = {k: report[k] for k in IDENTITY_KEYS}
    out.update(
        code_version=report["code_version"],
        epoch_ms=epoch_ms,
        quality_config_hash=quality_report["quality_config_hash"],
        exclude_ambiguous_zero=report["config"]["exclude_ambiguous_zero"],
        feature_code_version=FEATURE_CODE_VERSION,
        feature_definitions_version=FEATURE_DEFINITIONS_VERSION,
        feature_constants={
            "lamp_threshold_ms": LAMP_THRESHOLD_MS,
            "jitter_tol_rel": JITTER_TOL_REL,
            "mad_rate_min_hz": MAD_RATE_MIN_HZ,
            "mad_rate_max_hz": MAD_RATE_MAX_HZ,
        },
        features={
            name: dict(zip(("unit", "input", "role"), FEATURES[key], strict=True))
            for key, name in labels.items()
        },
    )
    out["feature_config_hash"] = config_hash(
        {
            k: out[k]
            for k in (
                "exclude_ambiguous_zero",
                "feature_code_version",
                "feature_definitions_version",
                "feature_constants",
                "features",
            )
        }
    )
    epochs = _table(acc, k0, epoch_ms, labels)
    epochs.attrs[RUN_ID_ATTR] = report["run_id"]
    return AccFeatureResult(epochs=epochs, report=out)


# ------------------------------------------------------------------ passes
def _deviation(e: np.ndarray, x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-epoch sums of ``x`` and of ``|x - epoch mean of x|`` (units of x).

    ``e`` holds local epoch indices 0..n-1. The chunk holds whole epochs, so
    each epoch mean is final.
    """
    total = np.bincount(e, x, minlength=n)
    mean = total / np.maximum(np.bincount(e, minlength=n), 1)
    return total, np.bincount(e, np.abs(x - mean[e]), minlength=n)


def _native_pass(
    native: pd.DataFrame,
    seg_rate: np.ndarray,
    seg_uncertain: np.ndarray,
    k0: int,
    epoch_ms: int,
    acc: dict[str, np.ndarray],
    selected: set[str],
) -> None:
    """Row counts, VM, ENMO and MAD sums and jerk pairs of the native rows.

    Chunks are cut at epoch edges; only the last eligible row crosses a chunk boundary.
    A jerk pair is two consecutive eligible rows of one segment, counted at
    the epoch of the later row; it is normal when
    ``|dt - P| <= JITTER_TOL_REL * P`` with P = 1000 / nominal_hz ms.
    """
    t_all = native["timestamp_ms"].to_numpy()
    seg_all = native["segment_id"].to_numpy()
    valid_all = native["invalid_reason"].isna().to_numpy()
    zero_all = native["is_ambiguous_zero"].to_numpy()
    xyz_all = [native[c].to_numpy() for c in _AXES]
    # A known rate outside the supported band; an unknown one is not refused.
    off_rate = (seg_rate < MAD_RATE_MIN_HZ) | (seg_rate > MAD_RATE_MAX_HZ)
    period = 1000.0 / seg_rate  # NaN without a rate: no normal pair
    last: tuple[Any, ...] | None = None  # t, segment, xyz
    for a, b in chunks(t_all, epoch_ms, CHUNK_EPOCHS * epoch_ms):
        t = t_all[a:b]
        e = t // epoch_ms - k0
        e0, n = int(e[0]), int(e[-1] - e[0]) + 1
        e -= e0
        ep = slice(e0, e0 + n)
        seg = seg_all[a:b]
        eligible, valid = seg >= 0, valid_all[a:b]
        acc["rows"][ep] += np.bincount(e, minlength=n)
        acc["valid"][ep] += np.bincount(e[valid], minlength=n)
        excluded = valid & zero_all[a:b] & ~eligible
        acc["zero_excluded"][ep] += np.bincount(e[excluded], minlength=n)
        tv, sv, ev = t[eligible], seg[eligible], e[eligible]
        xyz = [x[a:b][eligible] for x in xyz_all]
        acc["eligible"][ep] += np.bincount(ev, minlength=n)
        rated = np.isfinite(seg_rate[sv])
        acc["eligible_rate"][ep] += np.bincount(ev[rated], minlength=n)
        acc["eligible_other_rate"][ep] += np.bincount(ev[off_rate[sv]], minlength=n)
        if selected.intersection(
            {"vector_magnitude_native_5hz", "mad_native_5hz", "enmo_native_5hz"}
        ):
            vm = np.sqrt(sum(x**2 for x in xyz))
            if "vector_magnitude_native_5hz" in selected:
                acc["vm"][ep] += np.bincount(ev, vm, minlength=n)
            if "mad_native_5hz" in selected:
                acc["mad"][ep] += _deviation(ev, vm, n)[1]
            if "enmo_native_5hz" in selected:
                acc["enmo"][ep] += np.bincount(
                    ev, np.maximum(vm - 1.0, 0.0), minlength=n
                )
        if not any(key.startswith("jerk_") for key in selected):
            continue
        if last is not None:
            tv, sv = np.r_[last[0], tv], np.r_[last[1], sv]
            xyz = [np.r_[x0, x] for x0, x in zip(last[2], xyz, strict=True)]
            ev = np.r_[-1, ev]  # pairs go to the later row: never used
        if tv.size:
            last = (tv[-1], sv[-1], [x[-1] for x in xyz])
        pair = sv[1:] == sv[:-1]
        if not pair.any():
            continue
        dt = np.diff(tv)[pair].astype(np.float64)
        step = np.sqrt(sum(np.diff(x)[pair] ** 2 for x in xyz))
        s1, e1 = sv[1:][pair], ev[1:][pair]
        # LAMP-cortex f44f78d acc_jerk, on already distinct eligible timestamps.
        # Each accepted pair has equal weight in our epoch summary.
        if "jerk_lamp_native_5hz" in selected:
            ok, lamp = _lamp_pairs(dt, step)
            acc["pairs_lamp"][ep] += np.bincount(e1[ok], minlength=n)
            acc["pair_ms_lamp"][ep] += np.bincount(e1[ok], dt[ok], minlength=n)
            acc["jerk_lamp"][ep] += np.bincount(e1[ok], lamp, minlength=n)
        p = period[s1]
        normal = np.abs(dt - p) <= JITTER_TOL_REL * p
        for suffix, keep in (("_all", slice(None)), ("", normal)):
            if (
                "jerk_all_pairs_native_5hz" if suffix else "jerk_native_5hz"
            ) not in selected:
                continue
            acc[f"pairs{suffix}"][ep] += np.bincount(e1[keep], minlength=n)
            acc[f"pair_ms{suffix}"][ep] += np.bincount(e1[keep], dt[keep], minlength=n)
            acc[f"jerk{suffix}"][ep] += np.bincount(e1[keep], step[keep], minlength=n)
        unc = normal & seg_uncertain[s1]
        acc["pairs_uncertain"][ep] += np.bincount(e1[unc], minlength=n)


# ------------------------------------------------------------------ table
@dataclass(frozen=True)
class _Inputs:
    """One feature's per-epoch inputs to :func:`_table`.

    ``value = numerator / denominator`` where ``n >= minimum``, else NaN with
    reason ``why``; ``limit`` is the limited reason (-1: none); ``ms`` (jerk)
    fills ``pair_ms``.
    """

    n: np.ndarray
    numerator: np.ndarray
    denominator: np.ndarray
    minimum: int
    why: np.ndarray
    limit: np.ndarray | int
    ms: np.ndarray | None = None


def _table(
    acc: dict[str, np.ndarray],
    k0: int,
    epoch_ms: int,
    labels: Mapping[str, str],
) -> pd.DataFrame:
    """Values, availability and reasons of every feature, as the long table."""
    n_epochs = acc["rows"].size
    az = (acc["valid"] > 0) & (acc["zero_excluded"] == acc["valid"])
    native_why = np.select(
        [acc["rows"] == 0, az, acc["eligible"] == 0],
        [_R["no_rows"], _R["ambiguous_zero_only"], _R["no_eligible_rows"]],
        -1,
    )

    def then(first: np.ndarray, otherwise: np.ndarray | int) -> np.ndarray:
        return np.where(first >= 0, first, otherwise)

    def native(total: np.ndarray, minimum: int) -> _Inputs:
        n = acc["eligible"]
        return _Inputs(
            n, total, n, minimum, then(native_why, _R["too_few_samples"]), -1
        )

    def jerk(
        suffix: str, why: np.ndarray | int, uncertain: np.ndarray | int
    ) -> _Inputs:
        ms = acc[f"pair_ms{suffix}"]
        limit = np.where(uncertain > 0, _R["rate_uncertain"], -1)
        n, total = acc[f"pairs{suffix}"], acc[f"jerk{suffix}"]
        return _Inputs(n, total, ms / 1000, 1, then(native_why, why), limit, ms=ms)

    def mad() -> _Inputs:
        # Readings of a rate MAD is not defined for: no value, with the reason.
        n = np.where(acc["eligible_other_rate"] > 0, 0, acc["eligible"])
        why = np.where(
            acc["eligible_other_rate"] > 0,
            _R["rate_not_supported"],
            then(native_why, _R["too_few_samples"]),
        )
        return _Inputs(n, acc["mad"] * 1000, acc["eligible"], 2, why, -1)

    rate_why = np.where(acc["eligible_rate"] == 0, _R["rate_unknown"], _R["no_pairs"])
    # Built one at a time inside the loop, so only one feature's inputs are
    # held besides the accumulators and the output (memory guard).
    spec = {
        "jerk_lamp_native_5hz": lambda: _Inputs(
            acc["pairs_lamp"],
            acc["jerk_lamp"],
            acc["pairs_lamp"],
            1,
            then(native_why, _R["no_pairs"]),
            -1,
            ms=acc["pair_ms_lamp"],
        ),
        "jerk_native_5hz": lambda: jerk("", rate_why, acc["pairs_uncertain"]),
        "vector_magnitude_native_5hz": lambda: native(acc["vm"], 1),
        "jerk_all_pairs_native_5hz": lambda: jerk("_all", _R["no_pairs"], 0),  # F8
        "mad_native_5hz": mad,
        "enmo_native_5hz": lambda: native(acc["enmo"] * 1000, 1),
    }
    shape = (len(labels), n_epochs)
    value = np.full(shape, np.nan)
    # Final dtypes from the start: no astype copy at the peak (memory guard).
    n_used = np.zeros(shape, np.int32)
    pair_ms = np.zeros(shape, np.int64)
    avail, reason = np.empty(shape, np.int8), np.empty(shape, np.int8)
    is_jerk = np.zeros(len(labels), bool)
    for i, name in enumerate(labels):
        f = spec[name]()
        na = f.n < f.minimum
        n_used[i] = f.n
        np.divide(f.numerator, f.denominator, out=value[i], where=~na)
        avail[i] = np.where(na, 2, np.where(f.limit >= 0, 1, 0))
        reason[i] = np.where(na, f.why, f.limit)
        is_jerk[i] = f.ms is not None
        if is_jerk[i]:
            pair_ms[i] = f.ms
    feature = np.repeat(np.arange(len(labels), dtype=np.int8), n_epochs)
    starts = (k0 + np.arange(n_epochs, dtype=np.int64)) * epoch_ms
    return pd.DataFrame(
        {
            "epoch_start_ms": np.tile(starts, len(labels)),
            "feature": category(feature, tuple(labels.values())),
            "value": value.ravel(),
            "availability": category(avail.ravel(), AVAILABILITY),
            "reason": category(reason.ravel(), REASONS),
            "n_used": n_used.ravel(),
            "pair_ms": pd.arrays.IntegerArray(pair_ms.ravel(), ~is_jerk[feature]),
        },
        copy=False,
    )
