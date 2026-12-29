"""Accelerometer intensity by UTC epoch. See docs/accelerometer/features.md."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import sosfilt

from cortex2_engine.accelerometer.pipeline import (
    SLOT_MS,
    AccPreprocessResult,
    check_preprocess_outputs,
)
from cortex2_engine.accelerometer.quality import (
    CHUNK_EPOCHS,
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
FEATURE_CODE_VERSION = "accf-2.0"
#: Version of the definitions in docs/accelerometer/features.md.
FEATURE_DEFINITIONS_VERSION = "2.0"

#: name -> (unit, input, role), in table order. Input ``native``: feature-
#: eligible native rows; ``grid``: valid 5 Hz grid slots. Role ``primary``
#: (five), ``secondary`` (MAD), ``historical`` or ``sensitivity``; a role is not a
#: validation status.
FEATURES: Mapping[str, tuple[str, str, str]] = MappingProxyType(
    {
        "jerk_lamp_native_5hz": ("g/s", "native", "historical"),
        "jerk_native_5hz": ("g/s", "native", "primary"),
        "vector_magnitude_native_5hz": ("g", "native", "primary"),
        "mad_uniform_5hz": ("mg", "grid", "secondary"),
        "enmo_uniform_5hz": ("mg", "grid", "sensitivity"),
        "hpfvm_uniform_5hz": ("mg", "grid", "primary"),
        "sma_dynamic_uniform_5hz": ("mg", "grid", "primary"),
        "jerk_all_pairs_native_5hz": ("g/s", "native", "sensitivity"),
        "mad_native_5hz": ("mg", "native", "sensitivity"),
        "enmo_native_5hz": ("mg", "native", "primary"),
        "sma_demeaned_uniform_5hz": ("mg", "grid", "sensitivity"),
    }
)
LAMP_THRESHOLD_MS = 500
# Original table labels remain readable by existing notebooks.
_OLD_NAMES = {
    "jerk_native_5hz": "jerk_g_s",
    "vector_magnitude_native_5hz": "vm_mean_g",
    "mad_uniform_5hz": "mad_mg",
    "enmo_uniform_5hz": "enmo_mg",
    "hpfvm_uniform_5hz": "hpfvm_mg",
    "sma_dynamic_uniform_5hz": "sma_dynamic_mg",
    "jerk_all_pairs_native_5hz": "jerk_all_pairs_g_s",
    "mad_native_5hz": "mad_native_mg",
    "enmo_native_5hz": "enmo_native_mg",
    "sma_demeaned_uniform_5hz": "sma_demeaned_mg",
}
LEGACY_FEATURES = MappingProxyType(
    {old: FEATURES[key] for key, old in _OLD_NAMES.items()}
)


def intensity_feature_names(pre: AccPreprocessResult) -> dict[str, str]:
    """Map stable selectors to output labels for this record's known nominal rates."""
    rates = pre.segments["nominal_hz"].dropna().unique()
    rate = "unknown" if not len(rates) else "mixed"
    if len(rates) == 1:
        rate = np.format_float_positional(float(rates[0]), trim="-") + "hz"
    grid = "uniform_5hz"
    if len(rates) == 1 and rates[0] > 5.5:
        grid = rate[:-2] + "to5hz"
    return {
        name: name.replace("native_5hz", "native_" + rate).replace("uniform_5hz", grid)
        for name in FEATURES
    }


AVAILABILITY = ("available", "limited", "unavailable")
#: Reasons of unavailable values (first ten) and of limited ones (last three).
REASONS = (
    "no_rows",
    "ambiguous_zero_only",
    "no_eligible_rows",
    "rate_unknown",
    "no_pairs",
    "no_grid_rows",
    "filter_edge",
    "gap_filled_only",
    "filter_settling",
    "too_few_samples",
    "rate_uncertain",
    "gap_filled",
    "partial",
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
FEATURE_GRID_COLUMNS = (
    "timestamp_ms",
    "x_g",
    "y_g",
    "z_g",
    "segment_id",
    "is_valid",
    "is_gap_filled",
)

# Second-order sections at fs = 5 Hz, rows (b0, b1, b2, 1, a1, a2), kept as
# literals so the run identity does not move with the SciPy version; the
# tests check them against the SciPy designs and the stated specifications.
# HPFVM: Butterworth order 4, 0.2 Hz (-3 dB) high-pass of VM (White et al.
# 2016): scipy.signal.butter(4, 0.2, "highpass", fs=5.0, output="sos").
HPFVM_DESIGN, HPFVM_ORDER, HPFVM_CUTOFF_HZ = "butterworth_highpass", 4, 0.2
HPFVM_SOS = (
    (
        0.7193595528106433,
        -1.4387191056212867,
        0.7193595528106433,
        1.0,
        -1.5752399777881516,
        0.6263342591591414,
    ),
    (1.0, -2.0, 1.0, 1.0, -1.7688278599237215, 0.8262013329476159),
)
# Gravity estimate of dynamic SMA, per axis: elliptic low-pass of order 3,
# 0.01 dB passband ripple up to the 0.25 Hz passband edge, 100 dB stopband
# attenuation (Karantonis et al. 2006, redesigned at 5 Hz):
# scipy.signal.ellip(3, 0.01, 100, 0.25, fs=5.0, output="sos").
# [PROVISIONAL - NEEDS VALIDATION]: reading 0.25 Hz as the passband edge and
# applying it causally are inferences (features.md, SMA).
SMA_GRAVITY_DESIGN = "elliptic_lowpass"
SMA_GRAVITY_ORDER, SMA_GRAVITY_PASSBAND_HZ = 3, 0.25
SMA_GRAVITY_RIPPLE_DB, SMA_GRAVITY_STOPBAND_DB = 0.01, 100.0
SMA_GRAVITY_SOS = (
    (
        0.012537030960904803,
        0.024497134982588157,
        0.0125370309609048,
        1.0,
        -0.5976763685364808,
        0.0,
    ),
    (1.0, 1.0, 0.0, 1.0, -1.3763259451548828, 0.6227504304582905),
)
# A start transient is taken as settled once the slowest pole has decayed to
# this share: a provisional threshold behind the filter_settling NA, not a
# mathematical minimum. [PROVISIONAL - NEEDS VALIDATION]
SETTLING_EPS = 1e-3


def _settling_slots(sos: tuple[tuple[float, ...], ...]) -> int:
    """Slots until the slowest digital pole decays to SETTLING_EPS.

    ``ceil(ln(1 / eps) / -ln(r_max))``, r_max the largest pole radius: a
    heuristic that ignores modal amplitudes (73 for HPFVM, 30 for SMA).
    """
    r_max = max(np.abs(np.roots(section[3:])).max() for section in sos)
    return math.ceil(math.log(1 / SETTLING_EPS) / -math.log(r_max))


#: Valid slots from a segment's first valid slot that are not averaged.
HPFVM_SETTLING_SLOTS = _settling_slots(HPFVM_SOS)
SMA_SETTLING_SLOTS = _settling_slots(SMA_GRAVITY_SOS)

_R = {word: i for i, word in enumerate(REASONS)}
# Grid slot groups and the settling slots before their candidates: all valid
# slots (MAD, ENMO, demeaned SMA), HPFVM, dynamic SMA.
_GROUPS = {"slots": 0, "hp": HPFVM_SETTLING_SLOTS, "lp": SMA_SETTLING_SLOTS}
_AXES = ("x_g", "y_g", "z_g")
# Per-epoch accumulators. Native: rows, valid rows, valid excluded zeros,
# eligible rows (all, and in segments with a rate); VM, ENMO and MAD sums;
# jerk pairs, their ms and step sums (all pairs, normal pairs, normal pairs of
# uncertain runs). Grid: rows; per slot group (all valid, HPFVM past
# settling, SMA past settling) the candidates, gap-filled candidates and used
# slots of uncertain runs; sums.
_SUMS = (
    "rows",
    "valid",
    "zero_excluded",
    "eligible",
    "eligible_rate",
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
    "grid_rows",
    *(f"{g}_{c}" for g in _GROUPS for c in ("n", "gap", "unc")),
    "grid_enmo",
    "grid_mad",
    "sma_demeaned",
    "hpfvm",
    "sma_dynamic",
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
    grid: pd.DataFrame,
    quality_report: Mapping[str, Any],
    *,
    features: str | Sequence[str] | None = None,
    include_gap_filled: bool = False,
) -> AccFeatureResult:
    """Compute selected accelerometer features using existing quality epochs.

    Pass one name, a sequence of names, or None for all. Use
    intensity_feature_names(pre).values() for the names of this record.
    The result follows registry order. Gap-filled slots are excluded by default.
    """
    labels = intensity_feature_names(pre)
    if features is not None:
        names = [features] if isinstance(features, str) else list(features)
        if not names or not all(isinstance(n, str) for n in names):
            raise ValueError("features must contain one or more feature names")
        unknown = set(names) - set(labels.values())
        if unknown:
            raise ValueError(
                f"Unknown features {sorted(unknown)}. Choose from {list(labels.values())}"
            )
        labels = {key: name for key, name in labels.items() if name in names}
    return _compute(pre, grid, quality_report, include_gap_filled, labels)


def feature_tables(
    pre: AccPreprocessResult,
    grid: pd.DataFrame,
    quality_report: Mapping[str, Any],
    *,
    include_gap_filled: bool = False,
) -> AccFeatureResult:
    """Compatibility API for the original ten features and labels."""
    return _compute(pre, grid, quality_report, include_gap_filled, _OLD_NAMES)


def _compute(
    pre: AccPreprocessResult,
    grid: pd.DataFrame,
    quality_report: Mapping[str, Any],
    include_gap_filled: bool,
    labels: Mapping[str, str],
) -> AccFeatureResult:
    if not isinstance(include_gap_filled, bool):
        raise TypeError(
            f"include_gap_filled must be a bool; got {include_gap_filled!r}"
        )
    if not isinstance(quality_report, Mapping):
        raise TypeError(
            "quality_report must be a mapping: pass quality_tables(...).report "
            f"or the epoch file's footer; got {type(quality_report).__name__}"
        )
    for name, table, columns in (
        ("native", pre.native, FEATURE_NATIVE_COLUMNS),
        ("grid", grid, FEATURE_GRID_COLUMNS),
    ):
        missing = [c for c in columns if c not in table.columns]
        if missing:
            raise ValueError(
                f"the {name} table has no {missing}: in file mode pass "
                "native_columns=FEATURE_NATIVE_COLUMNS and "
                "grid_columns=FEATURE_GRID_COLUMNS to read_preprocess_outputs"
            )
    report = pre.report
    grid_t = check_preprocess_outputs(pre, grid)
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
    selected = set(labels)
    if any(FEATURES[key][1] == "native" for key in selected):
        _native_pass(pre.native, seg_rate, seg_uncertain, k0, epoch_ms, acc, selected)
    if any(FEATURES[key][1] == "grid" for key in selected):
        _grid_pass(
            grid,
            grid_t,
            seg_uncertain,
            (ws, we),
            k0,
            epoch_ms,
            include_gap_filled,
            acc,
            selected,
        )
    expected = np.diff(-(-edges // SLOT_MS))  # quality.md section 5

    out = {k: report[k] for k in IDENTITY_KEYS}
    out.update(
        code_version=report["code_version"],
        epoch_ms=epoch_ms,
        quality_config_hash=quality_report["quality_config_hash"],
        exclude_ambiguous_zero=report["config"]["exclude_ambiguous_zero"],
        include_gap_filled=include_gap_filled,
        feature_code_version=FEATURE_CODE_VERSION,
        feature_definitions_version=FEATURE_DEFINITIONS_VERSION,
        feature_constants={
            "lamp_threshold_ms": LAMP_THRESHOLD_MS,
            "hpfvm_sos": [list(s) for s in HPFVM_SOS],
            "hpfvm_design": HPFVM_DESIGN,
            "hpfvm_order": HPFVM_ORDER,
            "hpfvm_cutoff_hz": HPFVM_CUTOFF_HZ,
            "hpfvm_settling_slots": HPFVM_SETTLING_SLOTS,
            "sma_gravity_sos": [list(s) for s in SMA_GRAVITY_SOS],
            "sma_gravity_design": SMA_GRAVITY_DESIGN,
            "sma_gravity_order": SMA_GRAVITY_ORDER,
            "sma_gravity_passband_hz": SMA_GRAVITY_PASSBAND_HZ,
            "sma_gravity_ripple_db": SMA_GRAVITY_RIPPLE_DB,
            "sma_gravity_stopband_db": SMA_GRAVITY_STOPBAND_DB,
            "sma_settling_slots": SMA_SETTLING_SLOTS,
            "filter_fs_hz": 1000 / SLOT_MS,
            "settling_eps": SETTLING_EPS,
            "jitter_tol_rel": JITTER_TOL_REL,
        },
        features={
            name: dict(
                zip(
                    ("unit", "input", "role"),
                    LEGACY_FEATURES[name] if labels is _OLD_NAMES else FEATURES[key],
                    strict=True,
                )
            )
            for key, name in labels.items()
        },
    )
    out["feature_config_hash"] = config_hash(
        {
            k: out[k]
            for k in (
                "exclude_ambiguous_zero",
                "include_gap_filled",
                "feature_code_version",
                "feature_definitions_version",
                "feature_constants",
                "features",
            )
        }
    )
    epochs = _table(acc, expected, k0, epoch_ms, include_gap_filled, labels)
    epochs.attrs[RUN_ID_ATTR] = report["run_id"]
    return AccFeatureResult(epochs=epochs, report=out)


# ------------------------------------------------------------------ filters
def _filters(
    t: np.ndarray,
    seg: np.ndarray,
    vm: np.ndarray,
    xyz: np.ndarray,
    carry: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
    """HPFVM and dynamic SMA terms of consecutive valid slots, per segment.

    Each segment's filters start from the steady state of its first valid
    slot and never cross a segment boundary; ``carry`` continues the open
    segment of the previous chunk. The steady start is a zero-state filter
    of ``value - value_0``: the same output as ``sosfilt_zi`` scaled by
    ``value_0``, except that a constant input gives exactly 0, not rounding.

    Returns:
        The slot position from its segment's first valid slot, HP(VM) in g
        and the dynamic SMA term ``sum |a - g_hat|`` over the axes in g (each
        NaN in a segment that closes inside that filter's settling zone), and
        the carry for the next chunk.
    """
    pos = np.empty(t.size, np.int64)
    hp, dyn = np.empty(t.size), np.empty(t.size)
    n_hp, n_lp = len(HPFVM_SOS), len(SMA_GRAVITY_SOS)
    same = seg[1:] == seg[:-1]
    joins = carry is not None and carry["seg"] == seg[0]
    if np.any(np.diff(t)[same] != SLOT_MS) or (joins and t[0] - carry["t"] != SLOT_MS):
        raise ValueError(
            "a segment's valid grid slots are not contiguous: pass the grid_5hz "
            "output of the same preprocess call"
        )
    starts = np.flatnonzero(np.r_[True, ~same])
    for a, b in zip(starts.tolist(), np.r_[starts[1:], t.size].tolist(), strict=True):
        if not (a == 0 and joins):
            carry = {
                "pos": 0,
                "vm0": vm[a],
                "a0": xyz[a].copy(),
                "hp": np.zeros((n_hp, 2)),
                "lp": np.zeros((n_lp, 2, 3)),
            }
        pos[a:b] = carry["pos"] + np.arange(b - a)
        # A segment that ends in this chunk inside a filter's settling zone
        # never has that filter's output averaged: skip the call (about
        # 10 us each, which dominates very short segments) and leave NaN.
        n_seen = carry["pos"] + b - a
        closed = b < t.size
        z_hp, z_lp = carry["hp"], carry["lp"]
        if closed and n_seen <= HPFVM_SETTLING_SLOTS:
            hp[a:b] = np.nan
        else:
            hp[a:b], z_hp = sosfilt(HPFVM_SOS, vm[a:b] - carry["vm0"], zi=z_hp)
        if closed and n_seen <= SMA_SETTLING_SLOTS:
            dyn[a:b] = np.nan
        else:
            u = xyz[a:b] - carry["a0"]
            # gravity is g_hat - a0 per axis; then |a - g_hat| in place.
            gravity, z_lp = sosfilt(SMA_GRAVITY_SOS, u, axis=0, zi=z_lp)
            np.subtract(u, gravity, out=gravity)
            dyn[a:b] = np.abs(gravity, out=gravity).sum(axis=1)
        carry = {
            **carry,
            "seg": int(seg[b - 1]),
            "t": int(t[b - 1]),
            "pos": carry["pos"] + b - a,
            "hp": z_hp,
            "lp": z_lp,
        }
    return pos, hp, dyn, carry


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


def _grid_pass(
    grid: pd.DataFrame,
    t_all: np.ndarray,
    seg_uncertain: np.ndarray,
    window: tuple[int, int],
    k0: int,
    epoch_ms: int,
    include_gap_filled: bool,
    acc: dict[str, np.ndarray],
    selected: set[str],
) -> None:
    """Slot counts and MAD, ENMO, HPFVM and SMA sums of the grid rows in W.

    Chunks are cut at epoch edges; only the open segment's filter state
    crosses a chunk boundary. Valid slots are filter input; the used slots (valid and,
    unless ``include_gap_filled``, not gap-filled; past settling for HPFVM
    and dynamic SMA) are averaged.
    """
    i0, i1 = np.searchsorted(t_all, window, "left")
    seg_all = grid["segment_id"].to_numpy()
    valid_all = grid["is_valid"].to_numpy()
    gap_all = grid["is_gap_filled"].to_numpy()
    xyz_all = [grid[c].to_numpy() for c in _AXES]
    carry = None
    for a, b in chunks(t_all[i0:i1], epoch_ms, CHUNK_EPOCHS * epoch_ms):
        rows = slice(i0 + a, i0 + b)
        e = t_all[rows] // epoch_ms - k0
        e0, n = int(e[0]), int(e[-1] - e[0]) + 1
        e -= e0
        ep = slice(e0, e0 + n)
        acc["grid_rows"][ep] += np.bincount(e, minlength=n)
        valid = valid_all[rows]
        if not valid.any():
            continue
        e, t, seg = e[valid], t_all[rows][valid], seg_all[rows][valid]
        gap = gap_all[rows][valid]
        xyz = np.empty((t.size, 3))
        for k, x in enumerate(xyz_all):
            xyz[:, k] = x[rows][valid]
        vm = np.sqrt(xyz[:, 0] ** 2 + xyz[:, 1] ** 2 + xyz[:, 2] ** 2)
        filtered = selected.intersection(
            {"hpfvm_uniform_5hz", "sma_dynamic_uniform_5hz"}
        )
        if filtered:
            pos, hp, dyn, carry = _filters(t, seg, vm, xyz, carry)
        else:
            pos = np.zeros_like(t)
        used = np.ones_like(gap) if include_gap_filled else ~gap
        unc = seg_uncertain[seg]
        for group, settling in _GROUPS.items():
            if settling and not filtered:
                continue
            cand = pos >= settling
            acc[f"{group}_n"][ep] += np.bincount(e[cand], minlength=n)
            acc[f"{group}_gap"][ep] += np.bincount(e[cand & gap], minlength=n)
            acc[f"{group}_unc"][ep] += np.bincount(e[cand & used & unc], minlength=n)

        eu, vu = e[used], vm[used]
        if "enmo_uniform_5hz" in selected:
            acc["grid_enmo"][ep] += np.bincount(
                eu, np.maximum(vu - 1.0, 0.0), minlength=n
            )
        if "mad_uniform_5hz" in selected:
            acc["grid_mad"][ep] += _deviation(eu, vu, n)[1]
        if "sma_demeaned_uniform_5hz" in selected:
            for k in range(3):
                acc["sma_demeaned"][ep] += _deviation(eu, xyz[used, k], n)[1]
        if filtered:
            keep = used & (pos >= HPFVM_SETTLING_SLOTS)
            acc["hpfvm"][ep] += np.bincount(e[keep], np.abs(hp[keep]), minlength=n)
            keep = used & (pos >= SMA_SETTLING_SLOTS)
            acc["sma_dynamic"][ep] += np.bincount(e[keep], dyn[keep], minlength=n)


# ------------------------------------------------------------------ table
@dataclass(frozen=True)
class _Inputs:
    """One feature's per-epoch inputs to :func:`_table`.

    ``value = numerator / denominator`` where ``n >= minimum``, else NaN with
    reason ``why``; ``limit`` is the limited reason (-1: none); ``n_gap``
    (grid features) and ``ms`` (jerk) fill ``n_gap_filled`` and ``pair_ms``.
    """

    n: np.ndarray
    numerator: np.ndarray
    denominator: np.ndarray
    minimum: int
    why: np.ndarray
    limit: np.ndarray | int
    n_gap: np.ndarray | None = None
    ms: np.ndarray | None = None


def _table(
    acc: dict[str, np.ndarray],
    expected: np.ndarray,
    k0: int,
    epoch_ms: int,
    include_gap_filled: bool,
    labels: Mapping[str, str],
) -> pd.DataFrame:
    """Values, availability and reasons of every feature, as the long table."""
    n_epochs = expected.size
    az = (acc["valid"] > 0) & (acc["zero_excluded"] == acc["valid"])
    no_grid = acc["grid_rows"] == 0
    native_why = np.select(
        [acc["rows"] == 0, az, acc["eligible"] == 0],
        [_R["no_rows"], _R["ambiguous_zero_only"], _R["no_eligible_rows"]],
        -1,
    )

    def used(group: str) -> np.ndarray:
        n = acc[f"{group}_n"]
        return n if include_gap_filled else n - acc[f"{group}_gap"]

    grid_why = np.select(
        [
            no_grid & (acc["rows"] == 0),
            az,
            no_grid & (acc["eligible"] == 0),
            no_grid,
            acc["slots_n"] == 0,  # the valid slots (no settling)
            used("slots") == 0,
        ],
        [
            _R["no_rows"],
            _R["ambiguous_zero_only"],
            _R["no_eligible_rows"],
            _R["no_grid_rows"],
            _R["filter_edge"],
            _R["gap_filled_only"],
        ],
        -1,
    )
    few, settling = _R["too_few_samples"], _R["filter_settling"]

    def then(first: np.ndarray, otherwise: np.ndarray | int) -> np.ndarray:
        return np.where(first >= 0, first, otherwise)

    def native(total: np.ndarray, minimum: int) -> _Inputs:
        n = acc["eligible"]
        return _Inputs(n, total, n, minimum, then(native_why, few), -1)

    def jerk(
        suffix: str, why: np.ndarray | int, uncertain: np.ndarray | int
    ) -> _Inputs:
        ms = acc[f"pair_ms{suffix}"]
        limit = np.where(uncertain > 0, _R["rate_uncertain"], -1)
        n, total = acc[f"pairs{suffix}"], acc[f"jerk{suffix}"]
        return _Inputs(n, total, ms / 1000, 1, then(native_why, why), limit, ms=ms)

    def gridded(total: np.ndarray, minimum: int, group: str = "slots") -> _Inputs:
        n, why = used(group), then(grid_why, settling if _GROUPS[group] else few)
        limit = np.select(
            [
                acc[f"{group}_unc"] > 0,
                acc[f"{group}_gap"] > 0,
                acc[f"{group}_n"] < expected,
            ],
            [_R["rate_uncertain"], _R["gap_filled"], _R["partial"]],
            -1,
        )
        return _Inputs(n, total, n, minimum, why, limit, n_gap=acc[f"{group}_gap"])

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
        "mad_uniform_5hz": lambda: gridded(acc["grid_mad"] * 1000, 2),
        "enmo_uniform_5hz": lambda: gridded(acc["grid_enmo"] * 1000, 1),
        "hpfvm_uniform_5hz": lambda: gridded(acc["hpfvm"] * 1000, 1, "hp"),
        "sma_dynamic_uniform_5hz": lambda: gridded(acc["sma_dynamic"] * 1000, 1, "lp"),
        "jerk_all_pairs_native_5hz": lambda: jerk("_all", _R["no_pairs"], 0),  # F8
        "mad_native_5hz": lambda: native(acc["mad"] * 1000, 2),
        "enmo_native_5hz": lambda: native(acc["enmo"] * 1000, 1),
        "sma_demeaned_uniform_5hz": lambda: gridded(acc["sma_demeaned"] * 1000, 2),
    }
    shape = (len(labels), n_epochs)
    value = np.full(shape, np.nan)
    # Final dtypes from the start: no astype copy at the peak (memory guard).
    n_used, gap = np.zeros(shape, np.int32), np.zeros(shape, np.int32)
    pair_ms = np.zeros(shape, np.int64)
    avail, reason = np.empty(shape, np.int8), np.empty(shape, np.int8)
    is_grid, is_jerk = np.zeros(len(labels), bool), np.zeros(len(labels), bool)
    for i, name in enumerate(labels):
        f = spec[name]()
        na = f.n < f.minimum
        n_used[i] = f.n
        np.divide(f.numerator, f.denominator, out=value[i], where=~na)
        avail[i] = np.where(na, 2, np.where(f.limit >= 0, 1, 0))
        reason[i] = np.where(na, f.why, f.limit)
        is_grid[i], is_jerk[i] = f.n_gap is not None, f.ms is not None
        if is_grid[i]:
            gap[i] = f.n_gap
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
            "n_gap_filled": pd.arrays.IntegerArray(gap.ravel(), ~is_grid[feature]),
            "pair_ms": pd.arrays.IntegerArray(pair_ms.ravel(), ~is_jerk[feature]),
        },
        copy=False,
    )
