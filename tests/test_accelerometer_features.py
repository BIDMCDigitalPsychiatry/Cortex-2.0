"""Tests of the accelerometer features (``accelerometer/features.py``).

Every fixture is synthetic and seconds long (at most 9,000 rows; 50 and
100 Hz only for seconds) and goes through the real ``preprocess``,
``grid_5hz`` and ``quality_tables``; only the memory guard (section 26,
marked slow) builds 200,000 rows, in a subprocess. Expected values come from
closed forms or from references written here (pandas group-bys, a
direct-form-I filter loop, literal SciPy coefficients, SciPy
itself (a core dependency), and historical pair and epoch-MAD equations
re-implemented here as stated in docs/accelerometer/features.md), never from
production helpers. Section numbers group the tests by topic. Synthetic
agreement does not establish empirical validity.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from cortex2_engine.accelerometer import (
    JOIN_KEYS,
    AccPreprocessConfig,
    feature_tables,
    grid_5hz,
    preprocess,
    quality_tables,
    read_preprocess_outputs,
)
from cortex2_engine.accelerometer.features import (
    FEATURE_GRID_COLUMNS,
    FEATURE_NATIVE_COLUMNS,
    HPFVM_SETTLING_SLOTS,
    HPFVM_SOS,
    SMA_GRAVITY_SOS,
    SMA_SETTLING_SLOTS,
    acc_intensity_features,
)
from cortex2_engine.accelerometer.features import (
    LEGACY_FEATURES as FEATURES,
)
from cortex2_engine.accelerometer.tables import (
    RUN_ID_ATTR,
    check_same_run,
    check_table,
    read_table,
    read_table_metadata,
    write_table,
)
from cortex2_engine.canonical.schemas import load_schema

T0 = 1_700_000_400_000  # a multiple of 10 min
DAY_MS = 86_400_000
G = 9.80665
QUALITY = importlib.import_module("cortex2_engine.accelerometer.quality")
SCHEMA = load_schema("acc_feature_epoch")
NAMES = tuple(FEATURES)
NATIVE = [n for n in NAMES if FEATURES[n][1] == "native"]
GRID = [n for n in NAMES if FEATURES[n][1] == "grid"]
JERKS = ("jerk_g_s", "jerk_all_pairs_g_s")
MEANS = ("vm_mean_g", "enmo_mg", "hpfvm_mg", "sma_dynamic_mg", "enmo_native_mg")
TWO_STEP = ("mad_mg", "mad_native_mg", "sma_demeaned_mg")
RATES = (5, 10, 25, 50, 100)
# scipy.signal.butter(4, 0.2, "highpass", fs=5.0, output="sos") and
# ellip(3, 0.01, 100, 0.25, fs=5.0, output="sos"), SciPy 1.17.1.
SCIPY_HP = [
    [
        0.7193595528106433,
        -1.4387191056212867,
        0.7193595528106433,
        1.0,
        -1.5752399777881516,
        0.6263342591591414,
    ],
    [1.0, -2.0, 1.0, 1.0, -1.7688278599237215, 0.8262013329476159],
]
SCIPY_LP = [
    [
        0.012537030960904803,
        0.024497134982588157,
        0.0125370309609048,
        1.0,
        -0.5976763685364808,
        0.0,
    ],
    [1.0, 1.0, 0.0, 1.0, -1.3763259451548828, 0.6227504304582905],
]


# ------------------------------------------------------------------- builders
def regular(rate, seconds, t0=T0) -> np.ndarray:
    return np.round(t0 + np.arange(round(seconds * rate)) * 1000 / rate).astype(
        np.int64
    )


def rows(t, xyz=None, unit="g") -> pd.DataFrame:
    t = np.asarray(t, dtype=np.int64)
    xyz = np.tile([0.0, 0.2, 1.0], (t.size, 1)) if xyz is None else np.asarray(xyz)
    df = pd.DataFrame({"timestamp_ms": t, "x": xyz[:, 0], "y": xyz[:, 1]})
    df["z"] = xyz[:, 2]
    df["unit"] = unit
    return df


def seconds(t) -> np.ndarray:
    return (np.asarray(t) - T0) / 1000


def walk(t) -> np.ndarray:
    """A walking-like signal: 1.93 and 0.71 Hz content, gravity mostly on z.

    The frequencies are not locked to any sampling clock (an exact 2 Hz is:
    it is seen at the same few phases at every test rate).
    """
    s = seconds(t)
    return np.column_stack(
        [
            0.3 * np.sin(2 * np.pi * 1.93 * s),
            0.1 + 0.05 * np.cos(2 * np.pi * 0.71 * s),
            1.0 + 0.2 * np.sin(2 * np.pi * 1.93 * s + 0.4),
        ]
    )


def bounce(t, f_hz=1.3, amp=0.3) -> np.ndarray:
    """Vertical motion z = 1 + amp sin(2 pi f t): VM = z, epoch mean 1 g."""
    s = seconds(t)
    return np.column_stack([0 * s, 0 * s, 1 + amp * np.sin(2 * np.pi * f_hz * s)])


def run(df, *, window=None, config=None, epoch_ms=10_000, include_gap_filled=False):
    """preprocess -> grid_5hz -> quality_tables -> feature_tables, with invariants."""
    res = preprocess(df, config, window=window)
    grid = grid_5hz(res.native, res.segments)
    q = quality_tables(res, grid, epoch_ms=epoch_ms)
    before = copy.deepcopy((res.native, res.runs, res.segments, res.report, grid))
    f = feature_tables(res, grid, q.report, include_gap_filled=include_gap_filled)
    after = (res.native, res.runs, res.segments, res.report, grid)
    # Verify that the inputs remain unchanged.
    for old, new in zip(before, after, strict=True):
        if isinstance(old, pd.DataFrame):
            pd.testing.assert_frame_equal(old, new, check_exact=True)
        else:
            assert old == new
    check(f, q)
    return f, q, res, grid


def check(f, q) -> None:
    """Check feature table invariants."""
    ep = f.epochs
    check_table(ep, SCHEMA)
    json.dumps(f.report, allow_nan=False)
    assert ep.attrs == {RUN_ID_ATTR: q.report["run_id"]}
    assert {k: f.report[k] for k in JOIN_KEYS} == {k: q.report[k] for k in JOIN_KEYS}
    starts = q.epochs["epoch_start_ms"].to_numpy()
    # Feature-major order, every epoch of every feature.
    assert ep["feature"].astype(str).tolist() == [n for n in NAMES for _ in starts]
    assert np.array_equal(ep["epoch_start_ms"], np.tile(starts, len(NAMES)))
    na = ep["availability"] == "unavailable"
    assert np.array_equal(ep["value"].isna(), na)  # NaN exactly when unavailable
    assert np.array_equal(ep["reason"].isna(), ep["availability"] == "available")
    native = ep["feature"].isin(NATIVE)
    assert np.array_equal(ep["n_gap_filled"].isna(), native)
    assert np.array_equal(ep["pair_ms"].isna(), ~ep["feature"].isin(JERKS))
    assert (ep.loc[~na, "n_used"] > 0).all()


def wide(f, column="value") -> pd.DataFrame:
    """One column per feature, indexed by epoch start."""
    return f.epochs.pivot(index="epoch_start_ms", columns="feature", values=column)[
        list(NAMES)
    ]


def cell(f, name, epoch_start, column):
    ep = f.epochs
    row = ep[(ep["feature"] == name) & (ep["epoch_start_ms"] == epoch_start)]
    assert len(row) == 1
    value = row[column].iloc[0]
    return None if pd.isna(value) else value


def status(f, name, epoch_start) -> tuple[str, str | None]:
    return (
        cell(f, name, epoch_start, "availability"),
        cell(f, name, epoch_start, "reason"),
    )


def assert_na(f, name, epoch_start, reason) -> None:
    """NaN, unavailable and exactly this reason."""
    assert status(f, name, epoch_start) == ("unavailable", reason), name
    assert cell(f, name, epoch_start, "value") is None


# ---------------------------------------------------------------- references
def df1(sos, x) -> np.ndarray:
    """Cascaded direct-form-I difference equations, zero initial state."""
    y = np.asarray(x, dtype=float)
    for b0, b1, b2, _, a1, a2 in sos:
        out = np.zeros_like(y)
        for n in range(y.size):
            out[n] = b0 * y[n]
            if n >= 1:
                out[n] += b1 * y[n - 1] - a1 * out[n - 1]
            if n >= 2:
                out[n] += b2 * y[n - 2] - a2 * out[n - 2]
        y = out
    return y


def used_slots(res, grid, include_gap_filled=False) -> pd.DataFrame:
    """Valid in-window grid slots with VM, their position in the segment and k."""
    ws, we = res.report["window_start_ms"], res.report["window_end_ms"]
    g = grid[grid["timestamp_ms"].between(ws, we - 1) & grid["is_valid"]].copy()
    g["vm"] = np.linalg.norm(g[["x_g", "y_g", "z_g"]].to_numpy(), axis=1)
    g["pos"] = g.groupby("segment_id").cumcount()
    g["used"] = include_gap_filled | ~g["is_gap_filled"]
    return g


def reference(res, grid, epoch_ms, include_gap_filled=False) -> pd.DataFrame:
    """Every feature per epoch from the definitions, by pandas group-bys."""
    nat = res.native[res.native["segment_id"] >= 0]
    a = nat[["x_g", "y_g", "z_g"]].to_numpy()
    t = nat["timestamp_ms"].to_numpy()
    seg = nat["segment_id"].to_numpy()
    vm = pd.Series(np.linalg.norm(a, axis=1))
    k = pd.Series(t // epoch_ms * epoch_ms)
    out = {
        "vm_mean_g": vm.groupby(k).mean(),
        "mad_native_mg": vm.groupby(k).agg(
            lambda v: 1000 * np.mean(np.abs(v - v.mean())) if len(v) > 1 else np.nan
        ),
        "enmo_native_mg": vm.groupby(k).agg(
            lambda v: 1000 * np.mean(np.clip(v - 1, 0, None))
        ),
    }
    pair = seg[1:] == seg[:-1]
    dt = np.diff(t)
    period = 1000 / res.segments["nominal_hz"].to_numpy()[seg[1:]]
    normal = pair & (dt >= 0.75 * period) & (dt <= 1.25 * period)
    step = np.linalg.norm(np.diff(a, axis=0), axis=1)
    for name, keep in (("jerk_g_s", normal), ("jerk_all_pairs_g_s", pair)):
        sums = (
            pd.DataFrame(
                {
                    "k": t[1:][keep] // epoch_ms * epoch_ms,
                    "s": step[keep],
                    "dt": dt[keep],
                }
            )
            .groupby("k")[["s", "dt"]]
            .sum()
        )
        out[name] = sums["s"] / (sums["dt"] / 1000)

    g = used_slots(res, grid, include_gap_filled)
    g["hp"], g["dyn"] = np.nan, 0.0
    for idx in g.groupby("segment_id").groups.values():
        part = g.loc[idx]
        g.loc[idx, "hp"] = df1(SCIPY_HP, part["vm"] - part["vm"].iloc[0])
        for axis in ("x_g", "y_g", "z_g"):
            u = part[axis] - part[axis].iloc[0]
            g.loc[idx, "dyn"] += np.abs(u - df1(SCIPY_LP, u))
    g = g[g["used"]]
    g["k"] = g["timestamp_ms"] // epoch_ms * epoch_ms
    by = g.groupby("k")

    def mad(v):
        return 1000 * np.mean(np.abs(v - v.mean())) if len(v) > 1 else np.nan

    def demeaned(d):
        if len(d) < 2:
            return np.nan
        xyz = d[["x_g", "y_g", "z_g"]]
        return 1000 * np.abs(xyz - xyz.mean()).sum(axis=1).mean()

    out["mad_mg"] = by["vm"].agg(mad)
    out["enmo_mg"] = by["vm"].agg(lambda v: 1000 * np.mean(np.clip(v - 1, 0, None)))
    out["sma_demeaned_mg"] = by[["x_g", "y_g", "z_g"]].apply(demeaned)
    hp = g[g["pos"] >= 73]
    out["hpfvm_mg"] = hp.groupby("k")["hp"].agg(lambda v: 1000 * np.mean(np.abs(v)))
    lp = g[g["pos"] >= 30]
    out["sma_dynamic_mg"] = lp.groupby("k")["dyn"].mean() * 1000
    return pd.DataFrame(out)


def assert_matches(f, ref, rtol=1e-10, atol=1e-9) -> None:
    got = wide(f)
    ref = ref.reindex(index=got.index, columns=got.columns)
    for name in NAMES:
        np.testing.assert_allclose(
            got[name].to_numpy(float),
            ref[name].to_numpy(float),
            rtol=rtol,
            atol=atol,
            equal_nan=True,
            err_msg=name,
        )


def mixed(rate) -> pd.DataFrame:
    """90 s with a missing sample, a 1.5 s gap, a same-ms conflict and a zero."""
    t = regular(rate, 90)
    xyz = walk(t)
    hole = (seconds(t) > 30.1) & (seconds(t) < 30.35)  # 1-2 lost samples
    gap = (seconds(t) >= 50) & (seconds(t) < 51.5)
    keep = ~hole & ~gap
    df = rows(t[keep], xyz[keep])
    dup = rows(t[[40]], xyz[[40]] + [0.01, 0, 0])  # same ms, another value
    zero = rows(t[[len(t) - 60]], np.zeros((1, 3)))  # replaces a sample
    df = df[df["timestamp_ms"] != zero["timestamp_ms"].iloc[0]]
    return pd.concat([df, dup, zero], ignore_index=True)


@pytest.mark.parametrize("include", [False, True], ids=["supported", "all_valid"])
@pytest.mark.parametrize("epoch_ms", [5_000, 6_000, 10_000])
@pytest.mark.parametrize("rate", [5, 50])
def test_matches_independent_reference(rate, epoch_ms, include):
    window = (T0, T0 + 90_000)
    f, _, res, grid = run(
        mixed(rate), window=window, epoch_ms=epoch_ms, include_gap_filled=include
    )
    assert (res.native["value_source"] == "unresolved").sum() == 1
    assert res.native["is_ambiguous_zero"].sum() == 1
    assert len(res.segments) == 3  # the gap and the conflict split
    assert_matches(f, reference(res, grid, epoch_ms, include))
    assert f.report["include_gap_filled"] is include
    # One VM per representation: its features use the same inputs.
    n_used = wide(f, "n_used")
    for same in (
        ["vm_mean_g", "mad_native_mg", "enmo_native_mg"],
        ["mad_mg", "enmo_mg"],
    ):
        assert n_used[same].nunique(axis=1).eq(1).all(), same
    # n_used of grid features: the used slots (supported only by default).
    used = grid["is_valid"] & (include | ~grid["is_gap_filled"])
    counts = (grid.loc[used, "timestamp_ms"] // epoch_ms * epoch_ms).value_counts()
    n = wide(f, "n_used")["mad_mg"]
    assert np.array_equal(n, counts.reindex(n.index, fill_value=0))


# ----------------------------------------------------------- 1 constants
@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize(
    "a", [(0.0, 0.0, 1.0), (0.6, 0.0, 0.8), (0.3, 0.2, 1.1)], ids=["z", "tilt", "not1g"]
)
def test_constant_signal(rate, a):
    t = regular(rate, 40)
    f, *_ = run(rows(t, np.tile(a, (t.size, 1))), window=(T0, T0 + 40_000))
    v = wide(f)
    vm = float(np.linalg.norm(a))
    assert (v["jerk_g_s"] == 0).all() and (v["jerk_all_pairs_g_s"] == 0).all()
    np.testing.assert_allclose(v["vm_mean_g"], vm, rtol=1e-14)
    for name in ("mad_mg", "mad_native_mg", "sma_demeaned_mg"):
        assert v[name].dropna().abs().max() < 1e-9, name
    # The steady-state start makes both filter inputs exactly 0.
    for name in ("hpfvm_mg", "sma_dynamic_mg"):
        assert (v[name].dropna() == 0).all(), name
    for name in ("enmo_mg", "enmo_native_mg"):
        np.testing.assert_allclose(v[name].dropna(), max(vm - 1, 0) * 1000, atol=1e-9)
    if vm > 1:  # (0.3, 0.2, 1.1): ENMO 157 mg while MAD, SMA and jerk are 0
        assert (v["enmo_mg"] > 150).all() and (v["enmo_native_mg"] > 150).all()
    # Past settling every computed 0 is a value (available past the FIR edges).
    late = f.epochs[f.epochs["epoch_start_ms"] >= T0 + 20_000]
    assert len(late) == 2 * len(NAMES) and late["value"].notna().all()
    row = f.epochs[f.epochs["epoch_start_ms"] == T0 + 20_000]
    assert (row["availability"] == "available").all()


# -------------------------------------------------------- 2 linear change
@pytest.mark.parametrize("rate", RATES)
def test_linear_change(rate):
    b = np.array([0.01, -0.02, 0.005])  # g/s
    t = regular(rate, 30)
    xyz = np.array([0.1, 0.2, 0.95]) + np.outer(seconds(t), b)
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 30_000))
    v = wide(f)
    for name in JERKS:
        np.testing.assert_allclose(v[name], np.linalg.norm(b), rtol=1e-9)


# ----------------------------------------------------- 3 analytic sinusoid
@pytest.mark.parametrize("rate", [5, 100])
def test_sinusoid_magnitudes(rate):
    # z = 1 + A sin(2 pi f t): VM = z, epoch mean exactly 1 g over the 13
    # whole periods of each 10 s epoch; 1.3 Hz on the 5 Hz grid visits 50
    # phases, so sample means are close to the continuous ones.
    amp, f_hz = 0.3, 1.3
    t = regular(rate, 30)
    f, *_ = run(rows(t, bounce(t, f_hz, amp)), window=(T0, T0 + 30_000))
    v = wide(f)
    # ENMO = MAD / 2 when the epoch mean VM is 1 g (both representations).
    np.testing.assert_allclose(v["enmo_native_mg"], v["mad_native_mg"] / 2, rtol=1e-9)
    full = T0 + 10_000  # whole on the grid at both rates (no FIR edge)
    assert v.loc[full, "enmo_mg"] == pytest.approx(v.loc[full, "mad_mg"] / 2, rel=1e-6)
    if rate == 100:  # near the continuous limit: ENMO = A / pi, MAD = 2 A / pi
        np.testing.assert_allclose(v["enmo_native_mg"], 1000 * amp / np.pi, rtol=1e-3)
        np.testing.assert_allclose(v["mad_native_mg"], 2000 * amp / np.pi, rtol=1e-3)
    else:  # slot path, slot-aligned: grid values equal native values
        np.testing.assert_allclose(v["mad_mg"], v["mad_native_mg"], rtol=1e-12)
    # HPFVM -> mean |A sin| = 2 A / pi for f >> 0.2 Hz (gain 1 - 3e-8 here).
    np.testing.assert_allclose(
        v["hpfvm_mg"].loc[T0 + 20_000], 2000 * amp / np.pi, rtol=5e-3
    )
    # Dynamic SMA -> 2 A / pi x |1 - H(f)|, H the gravity low-pass: the
    # dynamic path keeps 1.0081 of a 1.3 Hz sinusoid, not its stopband share.
    dynamic = abs(1 - response(SMA_GRAVITY_SOS, f_hz))
    assert dynamic == pytest.approx(1.0081, abs=1e-4)
    np.testing.assert_allclose(
        v["sma_dynamic_mg"].loc[full], 2000 * amp / np.pi * dynamic, rtol=5e-3
    )
    # Jerk: 4 f A H(f, fs), H = sinc(f / fs), the phase average.
    h = np.sinc(f_hz / rate)
    np.testing.assert_allclose(v["jerk_g_s"], 4 * f_hz * amp * h, rtol=0.01)


# ------------------------------------------ 4 direction change at constant VM
def test_direction_change_at_constant_vm():
    # A 90 degree gravity turn over 10 s at 5 Hz, still before and after.
    t = regular(5, 30)
    theta = np.pi / 2 * np.clip(seconds(t) - 10, 0, 10) / 10
    xyz = np.column_stack([np.sin(theta), 0 * theta, np.cos(theta)])
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 30_000))
    v = wide(f)
    chord = 2 * np.sin(np.pi / 200)  # |delta a| of one 0.2 s step of pi / 100
    expected = np.array([0.0, 49 * chord / 10, chord / 10])  # later-row epochs
    np.testing.assert_allclose(v["jerk_g_s"], expected, rtol=1e-12, atol=1e-15)
    # Over the 10 s of the turn: pi / 20 g/s up to the chord (0.157073).
    pair_ms = wide(f, "pair_ms")["jerk_g_s"]
    assert pair_ms.sum() == 149 * 200
    assert (v["jerk_g_s"] * pair_ms / 1000).sum() / 10 == pytest.approx(
        np.pi / 20, rel=5e-5
    )
    for name in ("mad_mg", "enmo_mg", "hpfvm_mg", "mad_native_mg", "enmo_native_mg"):
        assert v[name].dropna().abs().max() < 1e-9, name
    assert v["sma_dynamic_mg"].iloc[1] > 100 and v["sma_demeaned_mg"].iloc[1] > 100


def test_dynamic_sma_low_frequency_behaviour():
    # The documented limitation, end to end at 5 Hz (features.md, SMA;
    # evidence.md, "SMA candidates"). x = 0.3 sin(2 pi 0.43 t), gravity on
    # z: in steady state the dynamic term is the sampled |(1 - H) x|, 1.65
    # times what the epoch-mean (demeaned) SMA reads.
    amp, f_hz = 0.3, 0.43
    t = regular(5, 60)
    s = seconds(t)
    xyz = np.column_stack([amp * np.sin(2 * np.pi * f_hz * s), 0 * s, 1 + 0 * s])
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 60_000))
    v = wide(f)
    d = 1 - response(SMA_GRAVITY_SOS, f_hz)
    e = T0 + 40_000
    mid = s[(t >= e) & (t < e + 10_000)]
    steady = 1000 * np.mean(
        np.abs(amp * abs(d) * np.sin(2 * np.pi * f_hz * mid + np.angle(d)))
    )
    assert v.loc[e, "sma_dynamic_mg"] == pytest.approx(steady, rel=1e-4)
    assert v.loc[e, "sma_dynamic_mg"] > 1.6 * v.loc[e, "sma_demeaned_mg"]
    # A 90 degree tilt at 25 s of a still 40 s record (gravity z -> x) leaks
    # about 171 mg into the 10 s epoch that holds it, comparable to a 0.3 g
    # movement, while MAD and HPFVM read 0.
    t = regular(5, 40)
    tilted = seconds(t) >= 25
    xyz = np.column_stack([tilted, 0 * t, ~tilted]).astype(float)
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 40_000))
    v = wide(f)
    assert v.loc[T0 + 20_000, "sma_dynamic_mg"] == pytest.approx(170.9, abs=0.1)
    assert v.loc[T0 + 20_000, "sma_demeaned_mg"] == pytest.approx(1000, abs=1e-9)
    assert v.loc[T0 + 20_000, "mad_mg"] == 0 and v.loc[T0 + 20_000, "hpfvm_mg"] == 0


@pytest.mark.parametrize("rate", RATES)
def test_horizontal_circle(rate):
    # a = (A cos wt, A sin wt, 1): |a| constant, so every VM feature reads
    # no movement; |delta a| = 2 A sin(pi f / fs) per step, so jerk is
    # 2 pi f A sinc(f / fs) exactly. SMA sees the horizontal movement.
    amp, f_hz = 0.3, 1.3
    t = regular(rate, 30)
    w = 2 * np.pi * f_hz * seconds(t)
    xyz = np.column_stack([amp * np.cos(w), amp * np.sin(w), np.ones(t.size)])
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 30_000))
    v = wide(f)
    jerk = 2 * np.pi * f_hz * amp * np.sinc(f_hz / rate)
    for name in JERKS:
        np.testing.assert_allclose(v[name], jerk, rtol=1e-9)
    vm = math.hypot(1, amp)
    np.testing.assert_allclose(v["vm_mean_g"], vm, rtol=1e-12)
    np.testing.assert_allclose(v["enmo_native_mg"], 1000 * (vm - 1), rtol=1e-9)
    for name in ("mad_mg", "mad_native_mg", "hpfvm_mg"):
        assert v[name].dropna().abs().max() < 1e-6, name
    assert (v["sma_demeaned_mg"] > 300).all()
    assert (v["sma_dynamic_mg"].iloc[1:] > 300).all()  # the first: settling


# -------------------------------------------------------------- 5 rotation
def rotation_to(u) -> np.ndarray:
    """The rotation taking e_z to the unit vector u (Rodrigues' formula)."""
    u = np.asarray(u, dtype=float) / np.linalg.norm(u)
    axis = np.cross([0.0, 0.0, 1.0], u)
    s, c = np.linalg.norm(axis), u[2]
    k = axis / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * kx + (1 - c) * kx @ kx


@pytest.mark.parametrize("rate", [5, 50])
@pytest.mark.parametrize(
    "u, ratio",
    [((1, 0, 1), math.sqrt(2)), ((1, 1, 1), math.sqrt(3))],
    ids=["45deg", "diagonal"],
)
def test_sma_rotation_counterexample(rate, u, ratio):
    # Vertical motion with gravity on z, then the same device turned so that
    # z points along u. Every axis carries the u_i share of one signal, so
    # both SMAs scale by sum |u_i| (sqrt 2, sqrt 3); VM features do not move.
    rot = rotation_to(u)
    assert np.allclose(rot @ rot.T, np.eye(3)) and np.isclose(np.linalg.det(rot), 1)
    assert np.allclose(rot @ [0, 0, 1], np.asarray(u) / np.linalg.norm(u))
    t = regular(rate, 40)
    xyz = bounce(t)
    window = (T0, T0 + 40_000)
    base = wide(run(rows(t, xyz), window=window)[0])
    turned = wide(run(rows(t, xyz @ rot.T), window=window)[0])
    invariant = [n for n in NAMES if not n.startswith("sma")]
    np.testing.assert_allclose(turned[invariant], base[invariant], rtol=1e-9)
    for name in ("sma_dynamic_mg", "sma_demeaned_mg"):
        assert base[name].notna().sum() >= 2
        np.testing.assert_allclose(turned[name], ratio * base[name], rtol=1e-9)


def test_sma_signed_axis_permutations():
    # The 48 signed axis permutations leave every feature, SMA included,
    # unchanged (to the summation order of the three axes).
    t = regular(5, 30)
    xyz = walk(t)
    window = (T0, T0 + 30_000)
    base = wide(run(rows(t, xyz), window=window)[0])
    moves = list(
        itertools.product(itertools.permutations(range(3)), [-1, 1], [-1, 1], [-1, 1])
    )
    assert len(moves) == 48
    for perm, *sign in moves:
        moved = wide(run(rows(t, xyz[:, list(perm)] * sign), window=window)[0])
        np.testing.assert_allclose(moved, base, rtol=1e-12, atol=1e-12)


# ----------------------------------------------------------------- 6 units
@pytest.mark.parametrize("unit, scale", [("m/s2", G), ("mg", 1000.0)])
def test_units_agree(unit, scale):
    # The same signal in g, m/s^2 and mg gives the same features: values in
    # mg are 1000 x g by definition, jerk is g/s with ms timestamps.
    t = regular(25, 30)
    xyz = walk(t)
    window = (T0, T0 + 30_000)
    in_g = wide(run(rows(t, xyz), window=window)[0])
    other = wide(run(rows(t, xyz * scale, unit=unit), window=window)[0])
    np.testing.assert_allclose(other, in_g, rtol=1e-12, atol=1e-12)


# ------------------------------------------------------ 7 rate sensitivity
GRID_VALUES = ["mad_mg", "enmo_mg", "hpfvm_mg", "sma_dynamic_mg", "sma_demeaned_mg"]
STEADY = [T0 + 20_000, T0 + 30_000, T0 + 40_000]  # past settling and FIR edges


def grid_values(rate, f_hz, offset_ms=0) -> np.ndarray:
    t = np.round(T0 + offset_ms + np.arange(60 * rate) * 1000 / rate).astype(np.int64)
    f, *_ = run(rows(t, bounce(t, f_hz)), window=(T0, T0 + 60_000))
    return wide(f).loc[STEADY, GRID_VALUES].to_numpy(float)


@pytest.mark.parametrize("f_hz", [0.5, 1.0, 1.8])
def test_grid_features_agree_across_rates_on_aligned_stamps(f_hz):
    # Interpolation: with timestamps on the grid, every rate gives the same grid
    # features for content below the 2 Hz pass edge, within the anti-alias
    # filter's pass-band ripple (both SMAs included).
    ref = grid_values(100, f_hz)
    for rate in (5, 10, 25, 50):
        np.testing.assert_allclose(grid_values(rate, f_hz), ref, rtol=2e-3)


def interp_gain(f_hz, period_ms, offset_ms) -> float:
    """Amplitude gain of linear interpolation at a fixed fraction of a period."""
    alpha = offset_ms / period_ms
    w = 2 * np.pi * f_hz * period_ms / 1000
    return math.sqrt(
        (1 - alpha) ** 2 + alpha**2 + 2 * alpha * (1 - alpha) * math.cos(w)
    )


@pytest.mark.parametrize("offset", ["37ms", "half"])
@pytest.mark.parametrize("rate", [10, 25, 50, 100])
@pytest.mark.parametrize("f_hz", [1.0, 1.8])
def test_offset_stamps_lose_amplitude_by_interpolation(f_hz, rate, offset):
    # Interpolation limitation: stamps off the grid are linearly interpolated
    # onto the working grid (the source period P), which loses pass-band
    # amplitude exactly as interpolation predicts for the offset's share
    # alpha of P. The worst case is alpha = 1/2, gain cos(pi f / fs): grid
    # MAD -15.6 % at 10 Hz and -2.5 % at 25 Hz for 1.8 Hz.
    period = 1000 // rate
    offset_ms = 37 if offset == "37ms" else period // 2
    ref = grid_values(100, f_hz)
    gain = interp_gain(f_hz, period, offset_ms % period)
    np.testing.assert_allclose(
        grid_values(rate, f_hz, offset_ms) / ref, gain, atol=3e-3
    )
    if offset == "half":  # closed form of the worst case
        assert gain == pytest.approx(math.cos(math.pi * f_hz / rate), abs=1e-12)
    worst = {(1.8, 10): 0.844, (1.8, 25): 0.974, (1.0, 10): 0.951}
    if offset == "half" and (f_hz, rate) in worst:
        assert gain == pytest.approx(worst[f_hz, rate], abs=1e-3)


@pytest.mark.parametrize("f_hz", [2.2, 2.4, 2.8])
def test_grid_band_edge_depends_on_the_path(f_hz):
    # Aligned stamps, z = 1 + 0.3 sin: the 5 Hz slot path keeps the full
    # amplitude up to 2.5 Hz and folds content above it (grid = native);
    # from 10 Hz the anti-alias FIR attenuates 2.0-2.5 Hz and removes
    # content above 2.5 Hz. Shares of the 5 Hz value measured here:
    # 0.68 at 2.2 Hz, 0.07 at 2.4 Hz, under 1e-3 above 2.5 Hz.
    slot = grid_values(5, f_hz)[:, 0]  # mad_mg
    assert (slot > 180).all()
    low, high = {2.2: (0.65, 0.71), 2.4: (0.05, 0.09), 2.8: (0.0, 1e-3)}[f_hz]
    for rate in (10, 25, 100):
        share = grid_values(rate, f_hz)[:, 0] / slot
        assert ((share > low) & (share < high)).all(), (rate, share)


@pytest.mark.parametrize("model", ["fixed_sd", "fixed_density"])
def test_noise_floor_depends_on_the_noise_model(model):
    # A still device with white noise of SD sigma per axis: VM is about
    # 1 + noise_z, so native MAD reads sigma sqrt(2 / pi). The 5 Hz slot
    # path is unfiltered and reads the same; the anti-alias path keeps only
    # the 0-2.25 Hz share of the noise band, sqrt(4.5 / fs) of it. With a
    # fixed per-sample SD (0.01 g) the grid floor
    # falls with the rate and the native one stays; with a fixed noise
    # density (SD 0.01 g at 5 Hz, growing as sqrt(fs / 5)) the grid floor
    # stays and the native one grows. Which a phone follows is unknown.
    # Tolerances are 4 SD over seeds (5 % and 2.4 % SD).
    for rate in RATES:
        sigma = 0.01 * (math.sqrt(rate / 5) if model == "fixed_density" else 1)
        floor = 1000 * sigma * math.sqrt(2 / math.pi)
        t = regular(rate, 90)
        noise = np.random.default_rng(rate).normal(0, sigma, (t.size, 3))
        f, *_ = run(rows(t, noise + [0, 0, 1]), window=(T0, T0 + 90_000))
        v = wide(f).loc[T0 + 20_000 : T0 + 70_000]
        assert v["mad_native_mg"].mean() == pytest.approx(floor, rel=0.1)
        band = 1.0 if rate == 5 else math.sqrt(4.5 / rate)
        assert v["mad_mg"].mean() == pytest.approx(floor * band, rel=0.2)
        if rate == 5:  # slot-exact stamps: the grid is the native rows
            assert v["mad_mg"].mean() == pytest.approx(v["mad_native_mg"].mean())


def test_native_means_weigh_rows_not_time():
    # Every 10 s epoch: 5 s still at 50 Hz, then 5 s of 1.3 Hz motion at
    # 5 Hz (one 50 Hz run with holes). Native MAD and ENMO are means over
    # rows, so the 250 still rows dominate the 25 moving ones; weighting
    # each row by its interval would give the halves equal weight. Grid
    # means count 200 ms slots and read closer to the time-weighted value.
    t = np.concatenate(
        [
            T0 + e * 10_000 + np.r_[np.arange(250) * 20, 5_000 + np.arange(25) * 200]
            for e in range(6)
        ]
    )
    s = seconds(t)
    moving = s % 10 >= 5
    z = np.where(moving, 1 + 0.3 * np.sin(2 * np.pi * 1.3 * s), 1.0)
    f, *_ = run(rows(t, np.column_stack([0 * s, 0 * s, z])), window=(T0, T0 + 60_000))
    v = wide(f)
    weight = np.where(moving, 200.0, 20.0)
    for start in (T0 + 10_000, T0 + 20_000):
        m = (t >= start) & (t < start + 10_000)
        vm, w = z[m], weight[m]
        timed = np.average(vm, weights=w)
        per_row = {
            "mad_native_mg": 1000 * np.mean(np.abs(vm - vm.mean())),
            "enmo_native_mg": 1000 * np.mean(np.maximum(vm - 1, 0)),
        }
        per_time = {
            "mad_native_mg": 1000 * np.average(np.abs(vm - timed), weights=w),
            "enmo_native_mg": 1000 * np.average(np.maximum(vm - 1, 0), weights=w),
        }
        for name, value in per_row.items():
            assert v.loc[start, name] == pytest.approx(value, rel=1e-12)
            assert value < 0.5 * per_time[name]
        mad = v.loc[start, "mad_mg"]
        assert abs(mad - per_time["mad_native_mg"]) < abs(
            mad - per_row["mad_native_mg"]
        )


@pytest.mark.parametrize("rate", RATES)
def test_jerk_noise_floor(rate):
    # A still device with white noise sigma per axis: |delta a| is
    # sqrt(2) sigma chi_3, mean 4 sigma / sqrt(pi), so jerk reads
    # 2.257 sigma fs at rest (rate dependence documented, not removed).
    # Tolerance: about 3 SD over seeds of the 60 s mean (3 % SD at 5 Hz).
    sigma = 0.01
    t = regular(rate, 60)
    noise = np.random.default_rng(rate).normal(0, sigma, (t.size, 3))
    f, *_ = run(rows(t, noise + [0, 0, 1]), window=(T0, T0 + 60_000))
    v, ms = wide(f)["jerk_g_s"], wide(f, "pair_ms")["jerk_g_s"]
    whole = (v * ms).sum() / ms.sum()  # additive numerators (section 21)
    assert whole == pytest.approx(4 / math.sqrt(math.pi) * sigma * rate, rel=0.1)


# ------------------------------------------------------- 8 missing data
@pytest.mark.parametrize("include", [False, True], ids=["supported", "all_valid"])
def test_missing_samples_slot_exact(include):
    # Slot-exact fixture: 5 Hz on the grid, 24 isolated samples lost.
    # Supported grid slots are then the native samples, so the grid MAD,
    # ENMO and demeaned SMA equal their native values; include_gap_filled
    # averages the filled slots too (ENMO, HPFVM and SMA both ways).
    t = regular(5, 60)
    rng = np.random.default_rng(11)  # 4 of the even slots 2..46 of each epoch
    lost = np.concatenate(
        [rng.choice(np.arange(2, 48, 2), 4, False) + 50 * e for e in range(6)]
    )
    keep = np.ones(t.size, bool)
    keep[lost] = False
    f, _, res, grid = run(
        rows(t[keep], walk(t[keep])),
        window=(T0, T0 + 60_000),
        include_gap_filled=include,
    )
    assert len(res.segments) == 1
    assert_matches(f, reference(res, grid, 10_000, include))
    v = wide(f)
    k = t[lost] // 10_000 * 10_000
    n_lost = pd.Series(k).value_counts().reindex(v.index, fill_value=0)
    assert (n_lost > 0).all() and f.report["include_gap_filled"] is include
    gaps = wide(f, "n_gap_filled")
    assert np.array_equal(gaps["mad_mg"], n_lost)  # every valid slot
    assert (gaps[GRID].sum() > 0).all()  # the filters count past settling only
    for start in v.index:
        assert status(f, "mad_mg", start) == ("limited", "gap_filled")
        assert cell(f, "mad_mg", start, "n_used") == 50 - (
            0 if include else n_lost[start]
        )
    if not include:
        np.testing.assert_allclose(v["mad_mg"], v["mad_native_mg"], rtol=1e-12)
        np.testing.assert_allclose(v["enmo_mg"], v["enmo_native_mg"], rtol=1e-12)
        a = pd.DataFrame(walk(t[keep]), columns=list("xyz"))
        by = a.groupby(t[keep] // 10_000 * 10_000)
        sma = by.apply(lambda d: 1000 * (d - d.mean()).abs().sum(axis=1).mean())
        np.testing.assert_allclose(v["sma_demeaned_mg"], sma, rtol=1e-12)


def test_n_gap_filled_counts_candidates_past_settling():
    # Lost sample at 10.2 s: slot position 51 of the segment, past dynamic
    # SMA settling (30) but not HPFVM settling (73).
    t = regular(5, 60)
    t = t[t != T0 + 10_200]
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 60_000))
    e = T0 + 10_000
    counts = {n: cell(f, n, e, "n_gap_filled") for n in GRID}
    assert counts == {**dict.fromkeys(GRID, 1), "hpfvm_mg": 0}
    assert status(f, "hpfvm_mg", e) == ("limited", "partial")
    assert status(f, "sma_dynamic_mg", e) == ("limited", "gap_filled")


@pytest.mark.parametrize("include", [False, True], ids=["supported", "all_valid"])
def test_missing_samples_on_the_anti_alias_path(include):
    # 50 Hz with 10 % isolated samples lost and a 0.6 s hole (<= 1 s).
    t = regular(50, 40)
    lost = np.random.default_rng(12).choice(np.arange(2, t.size - 2, 2), 200, False)
    keep = np.ones(t.size, bool)
    keep[lost] = False
    keep[(seconds(t) > 20) & (seconds(t) < 20.6)] = False
    f, _, res, grid = run(
        rows(t[keep], walk(t[keep])),
        window=(T0, T0 + 40_000),
        include_gap_filled=include,
    )
    assert len(res.segments) == 1
    assert_matches(f, reference(res, grid, 10_000, include))
    assert wide(f, "n_gap_filled")["hpfvm_mg"].sum() > 0
    assert status(f, "enmo_mg", T0 + 20_000) == ("limited", "gap_filled")


def test_snapping_moves_a_sample_across_an_epoch_edge():
    # Interpolation limitation: the sample stamped 9.96 s is in native epoch
    # [0, 10 s) but wins slot 10.0 s, so supported-only grid MAD differs
    # from native MAD in both epochs (by a few mg here).
    t = regular(5, 30)
    t[t == T0 + 10_000] = T0 + 9_960
    xyz = walk(t)
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 30_000))
    n = wide(f, "n_used")
    assert (n.loc[T0, "mad_native_mg"], n.loc[T0 + 10_000, "mad_native_mg"]) == (51, 49)
    assert (n.loc[T0, "mad_mg"], n.loc[T0 + 10_000, "mad_mg"]) == (50, 50)
    vm = np.linalg.norm(xyz, axis=1)
    slot_epoch = (t + 100) // 200 * 200 // 10_000 * 10_000  # nearest slot's epoch
    for start in (T0, T0 + 10_000):
        r = vm[slot_epoch == start]
        mad = 1000 * np.mean(np.abs(r - r.mean()))
        assert cell(f, "mad_mg", start, "value") == pytest.approx(mad, rel=1e-12)
        diff = cell(f, "mad_mg", start, "value") - cell(
            f, "mad_native_mg", start, "value"
        )
        assert 0 < abs(diff) < 5


def test_gap_filled_slots():
    # One lost sample at 30.2 s: one gap-filled slot, inside the segment.
    # What exclusion guarantees on the slot path with slot-exact stamps
    # (features.md, Input representations): MAD, ENMO and demeaned SMA of
    # every other epoch are exactly the values without the loss (stamps near
    # a half-slot phase void this). What it does not: the filters carry the
    # interpolated slot into the next epoch, which is available with no
    # gap-filled slot and still differs.
    full = regular(5, 60)
    t = full[full != T0 + 30_200]
    xyz = walk(t)
    window = (T0, T0 + 60_000)
    f, *_ = run(rows(t, xyz), window=window)
    v, v0 = wide(f), wide(run(rows(full, walk(full)), window=window)[0])
    other = v.index != T0 + 30_000
    exact = ["mad_mg", "enmo_mg", "sma_demeaned_mg"]
    pd.testing.assert_frame_equal(v.loc[other, exact], v0.loc[other, exact])
    e = T0 + 40_000
    for name in ("hpfvm_mg", "sma_dynamic_mg"):
        assert status(f, name, e) == ("available", None)
        assert cell(f, name, e, "n_gap_filled") == 0
        assert v.loc[e, name] != v0.loc[e, name]
    # Epochs of one slot: the gap-filled slot alone.
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 60_000), epoch_ms=200)
    for name in GRID:
        assert_na(f, name, T0 + 30_200, "gap_filled_only")
    f, *_ = run(
        rows(t, xyz), window=(T0, T0 + 60_000), epoch_ms=200, include_gap_filled=True
    )
    assert status(f, "enmo_mg", T0 + 30_200) == ("limited", "gap_filled")


# ------------------------------------------------- 9 short and long gaps
def test_one_second_hole_is_bridged():
    # Samples 29.8 s and 30.8 s, 1.000 s apart: one segment, four
    # gap-filled slots, the filters continue (one settling zone); the
    # 1 s pair is not normal but enters the all-pairs sensitivity.
    t = regular(5, 60)
    t = t[(t <= T0 + 29_800) | (t >= T0 + 30_800)]
    f, _, res, grid = run(rows(t, walk(t)), window=(T0, T0 + 60_000))
    assert len(res.segments) == 1 and grid["is_gap_filled"].sum() == 4
    assert_matches(f, reference(res, grid, 10_000))
    n = wide(f, "n_used").sum()
    assert n["hpfvm_mg"] == 300 - HPFVM_SETTLING_SLOTS - 4
    assert n["sma_dynamic_mg"] == 300 - SMA_SETTLING_SLOTS - 4
    assert (n["jerk_all_pairs_g_s"], n["jerk_g_s"]) == (t.size - 1, t.size - 2)


def test_filter_settling_restarts_at_a_split():
    # A 1.001 s gap splits the segment: no pair across, both filters restart.
    t = np.r_[regular(5, 30), regular(5, 30, T0 + 30_801)]
    f, _, res, grid = run(rows(t, walk(t)), window=(T0, T0 + 61_000))
    assert res.segments["split_reason"].astype(str).tolist() == ["start", "gap_gt_max"]
    assert_matches(f, reference(res, grid, 10_000))
    n = wide(f, "n_used")
    # Each segment loses its first 73 (HPFVM) and 30 (SMA) valid slots.
    assert n["hpfvm_mg"].sum() == len(grid) - 2 * HPFVM_SETTLING_SLOTS
    assert n["sma_dynamic_mg"].sum() == len(grid) - 2 * SMA_SETTLING_SLOTS
    # The second segment starts at 30.8 s: its 73rd slot is at 45.4 s.
    assert n["hpfvm_mg"].loc[T0 + 40_000] == (50_000 - 45_400) // 200
    assert n["jerk_all_pairs_g_s"].sum() == len(t) - 2


def test_short_segment_never_settles():
    # 30 s, a 2 s gap, then an 8 s segment (40 slots < 73): its epoch has
    # HPFVM NA for settling only; dynamic SMA keeps its last 8 slots.
    t = np.r_[regular(5, 30), regular(5, 8, T0 + 32_000)]
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 40_000))
    e = T0 + 30_000
    assert_na(f, "hpfvm_mg", e, "filter_settling")
    assert cell(f, "hpfvm_mg", e, "n_used") == 0
    assert status(f, "sma_dynamic_mg", e) == ("limited", "partial")
    assert cell(f, "sma_dynamic_mg", e, "n_used") == 40 - SMA_SETTLING_SLOTS
    for name in ("mad_mg", "enmo_mg", "sma_demeaned_mg"):
        assert status(f, name, e) == ("limited", "partial")


@pytest.mark.parametrize("chunk", [None, 32, 110])
def test_many_short_segments(monkeypatch, chunk):
    # Segments of 1-90 slots split by 2 s gaps, on both sides of each
    # settling zone (30 and 73 slots). Segments that close inside a zone are
    # not filtered; the table must still equal the reference, and be
    # bit-identical across chunk sizes (boundaries inside short segments).
    lengths = (1, 2, 5, 29, 30, 31, 35, 72, 73, 74, 90, 3, 30, 74)
    starts = np.cumsum(np.r_[0, np.add(lengths[:-1], 10)]) * 200
    t = np.concatenate(
        [regular(5, n / 5, T0 + a) for n, a in zip(lengths, starts, strict=True)]
    )
    window = (T0, T0 + 140_000)
    whole, _, res, grid = run(rows(t, walk(t)), window=window)
    assert len(res.segments) == len(lengths)
    assert_matches(whole, reference(res, grid, 10_000))
    n = wide(whole, "n_used")
    assert n["hpfvm_mg"].sum() == sum(max(k - HPFVM_SETTLING_SLOTS, 0) for k in lengths)
    assert n["sma_dynamic_mg"].sum() == sum(
        max(k - SMA_SETTLING_SLOTS, 0) for k in lengths
    )
    if chunk is not None:
        monkeypatch.setattr(QUALITY, "CHUNK_ROWS", chunk)
        parts, *_ = run(rows(t, walk(t)), window=window)
        assert parts.epochs.equals(whole.epochs)


def test_single_slot_epoch_and_settling():
    # 51 samples: the epoch [10 s, 20 s) holds one native row and one slot,
    # the segment's 51st (position 50: past SMA settling, not HPFVM's).
    t = regular(5, 10.2)
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 20_000))
    e = T0 + 10_000
    for name in ("mad_mg", "mad_native_mg", "sma_demeaned_mg"):
        assert_na(f, name, e, "too_few_samples")
        assert cell(f, name, e, "n_used") == 1
    assert_na(f, "hpfvm_mg", e, "filter_settling")
    assert_na(f, "hpfvm_mg", T0, "filter_settling")
    assert status(f, "sma_dynamic_mg", e) == ("limited", "partial")
    assert cell(f, "sma_dynamic_mg", T0, "n_used") == 50 - SMA_SETTLING_SLOTS
    assert status(f, "enmo_mg", e) == ("limited", "partial")
    assert status(f, "jerk_g_s", e) == ("available", None)
    assert cell(f, "jerk_g_s", e, "n_used") == 1


# ------------------------------------------------------------ 10 duplicates
def test_same_ms_rows():
    # An exact copy collapses into one observed row; a conflicting same-ms
    # row is unresolved (NaN, source_ambiguous): in no feature and in no
    # jerk pair, and it splits the segment.
    t = regular(5, 30)
    xyz = walk(t)
    extra = pd.concat(
        [rows(t[[20]], xyz[[20]]), rows(t[[40]], xyz[[40]] + [0.01, 0, 0])]
    )
    f, _, res, _ = run(
        pd.concat([rows(t, xyz), extra], ignore_index=True), window=(T0, T0 + 30_000)
    )
    nat = res.native.set_index("timestamp_ms")
    assert nat.loc[t[20], "value_source"] == "observed"
    assert nat.loc[t[40], "value_source"] == "unresolved"
    assert nat.loc[t[40], "invalid_reason"] == "source_ambiguous"
    assert np.isnan(nat.loc[t[40], "x_g"])
    assert list(res.segments["split_reason"].astype(str))[1] == "source_boundary"
    vm = np.linalg.norm(np.delete(xyz[:50], 40, axis=0), axis=1)
    assert cell(f, "vm_mean_g", T0, "value") == pytest.approx(vm.mean(), rel=1e-12)
    assert cell(f, "vm_mean_g", T0, "n_used") == 49
    assert cell(f, "mad_native_mg", T0, "n_used") == 49
    for name in JERKS:  # 49 pairs less the two that touch the conflict row
        assert cell(f, name, T0, "n_used") == 47
        assert cell(f, name, T0, "pair_ms") == 47 * 200


def test_isolated_conflict_splits_and_drops_one_slot():
    # One same-ms conflict at 60 s of a 120 s 5 Hz record keeps its
    # diagnostics, splits the segment (source_boundary), leaves its slot
    # missing (never interpolated) and costs the filters one settling.
    t = regular(5, 120)
    xyz = walk(t)
    clean = rows(t, xyz)
    df = pd.concat([clean, rows(t[[300]], xyz[[300]] + [0.05, 0, 0])])
    window = (T0, T0 + 120_000)
    f, q, res, grid = run(df, window=window)
    f0, _, _, grid0 = run(clean, window=window)
    row = res.native.iloc[300]
    assert row["invalid_reason"] == "source_ambiguous" and row["n_merged"] == 2
    assert row["merge_spread_g"] == pytest.approx(0.05, rel=1e-6)
    assert (res.native["segment_id"] >= 0).sum() == 599
    assert res.segments["split_reason"].astype(str).tolist()[1] == "source_boundary"
    assert len(grid0) == 600 and len(grid) == 599
    assert t[300] not in set(grid["timestamp_ms"])
    assert q.epochs["n_invalid_source_ambiguous"].sum() == 1
    hp, hp0 = (x.epochs[x.epochs["feature"] == "hpfvm_mg"] for x in (f, f0))
    assert hp["value"].notna().sum() == hp0["value"].notna().sum() - 1 == 10


# ------------------------------------------------------- 11 ambiguous zero
def test_ambiguous_zero_only():
    t = regular(5, 40)
    xyz = walk(t)
    zeros = (seconds(t) >= 9) & (seconds(t) < 21)
    xyz[zeros] = 0.0
    f, _, res, _ = run(rows(t, xyz), window=(T0, T0 + 40_000))
    assert res.native["is_ambiguous_zero"].sum() == zeros.sum()
    for name in NAMES:
        assert_na(f, name, T0 + 10_000, "ambiguous_zero_only")
    # Inclusion (a separate run): the zeros are eligible values.
    incl = AccPreprocessConfig(exclude_ambiguous_zero=False)
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 40_000), config=incl)
    assert cell(f, "vm_mean_g", T0 + 10_000, "value") == 0.0
    assert status(f, "vm_mean_g", T0 + 10_000) == ("available", None)
    assert f.report["exclude_ambiguous_zero"] is False


def test_zero_among_invalid_rows():
    # Epoch [10 s, 20 s): out-of-range rows, one zero and one more valid,
    # non-zero row, which makes the epoch computable (without it the reason
    # is ambiguous_zero_only: next test).
    t = regular(5, 30)
    xyz = walk(t)
    mid = (seconds(t) >= 10) & (seconds(t) < 20)
    xyz[mid, 0] = 20.0  # beyond 16 g: invalid
    xyz[t == T0 + 15_000] = 0.0
    xyz[t == T0 + 16_000] = [0.0, 0.1, 1.0]
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 30_000))
    e = T0 + 10_000
    assert status(f, "vm_mean_g", e) == ("available", None)
    assert cell(f, "vm_mean_g", e, "value") == pytest.approx(math.hypot(0.1, 1))
    assert_na(f, "mad_native_mg", e, "too_few_samples")
    assert_na(f, "jerk_all_pairs_g_s", e, "no_pairs")


def test_zero_rows_invalid_for_another_reason_do_not_count():
    # Epoch [10 s, 20 s): out-of-range rows, two zeros and batch-stamped
    # zero rows. Every valid row is a zero (ambiguous_zero_only); the batch
    # rows are ambiguous zeros but invalid (batch_timing), so they are
    # neither valid rows nor excluded zeros, and the reason stays.
    t = regular(5, 30)
    xyz = walk(t)
    mid = (seconds(t) >= 10) & (seconds(t) < 20)
    xyz[mid, 0] = 20.0
    xyz[np.isin(t, [T0 + 15_000, T0 + 16_000])] = 0.0
    b = T0 + 17_050
    extra = rows([b, b + 1, b + 2], np.zeros((3, 3)))
    df = pd.concat([rows(t, xyz), extra], ignore_index=True)
    f, _, res, _ = run(df, window=(T0, T0 + 30_000))
    nat = res.native
    invalid_zero = nat["is_ambiguous_zero"] & nat["invalid_reason"].notna()
    assert invalid_zero.sum() >= 1
    for name in NAMES:
        assert_na(f, name, T0 + 10_000, "ambiguous_zero_only")


@pytest.mark.parametrize(
    "rate, zero_s, vm, mad, pairs",
    [
        (5, [5.0], (0.98, 1.0), (39.2, 0.0), (49, 47)),
        (5, [5.0, 5.2, 5.4, 5.6, 5.8], (0.90, 1.0), (180.0, 0.0), (49, 43)),
        (50, [5.0], (0.998, 1.0), (3.99, 0.0), (499, 497)),
    ],
    ids=["5Hz-1zero", "5Hz-1s-zeros", "50Hz-1zero"],
)
def test_zero_inclusion_table(rate, zero_s, vm, mad, pairs):
    # evidence.md (Exact zeros) table, through package code: a 20 s still
    # record, zeros from 5 s, the first 10 s as the epoch; each pair is
    # included / excluded.
    t = regular(rate, 20)
    xyz = np.tile([0.0, 0.0, 1.0], (t.size, 1))
    xyz[np.isin(t, T0 + np.round(np.array(zero_s) * 1000))] = 0.0
    window = (T0, T0 + 20_000)
    for i, config in enumerate(
        [AccPreprocessConfig(exclude_ambiguous_zero=False), None]
    ):
        f, *_ = run(rows(t, xyz), window=window, config=config)
        assert cell(f, "vm_mean_g", T0, "value") == pytest.approx(vm[i], abs=5e-4)
        assert cell(f, "mad_native_mg", T0, "value") == pytest.approx(mad[i], abs=5e-3)
        assert cell(f, "enmo_native_mg", T0, "value") == 0
        assert cell(f, "jerk_g_s", T0, "n_used") == pairs[i]
        if rate == 5:  # slot path: the grid holds the same values
            assert cell(f, "mad_mg", T0, "value") == pytest.approx(mad[i], abs=5e-3)


def test_no_eligible_rows():
    t = regular(5, 30)
    xyz = walk(t)
    xyz[(seconds(t) >= 9) & (seconds(t) < 21), 0] = 20.0  # beyond 16 g
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 30_000))
    for name in NAMES:
        assert_na(f, name, T0 + 10_000, "no_eligible_rows")


# ----------------------------------- 12 source, unit and rate boundaries
def _source_boundary():
    t = regular(5, 60)
    b = int(t[150]) + 50  # three batch-stamped rows: excluded for their source
    df = pd.concat([rows(t, walk(t)), rows([b, b + 1, b + 2])], ignore_index=True)
    return df, (T0, T0 + 60_000), "source_boundary"


def _unit_boundary():
    mid = (T0 // DAY_MS + 1) * DAY_MS
    t = regular(5, 90, mid - 45_000)
    xyz = walk(t)
    after = t >= mid
    xyz[after] *= G
    df = rows(t, xyz, unit=np.where(after, "m/s^2", "g"))
    return df, (mid - 45_000, mid + 45_000), "unit_change"


def _rate_boundary():
    slow = regular(5, 90)
    t = np.r_[slow, regular(10, 90, int(slow[-1]) + 200)]
    return rows(t, walk(t)), (T0, int(t[-1]) + 1), "rate_change"


@pytest.mark.parametrize("build", [_source_boundary, _unit_boundary, _rate_boundary])
def test_no_pair_or_filter_across_a_boundary(build):
    df, window, split = build()
    f, _, res, grid = run(df, window=window)
    assert res.segments["split_reason"].astype(str).tolist() == ["start", split]
    assert_matches(f, reference(res, grid, 10_000))
    n = wide(f, "n_used").sum()
    # No pair across: one pair fewer than eligible rows in each segment.
    assert n["jerk_all_pairs_g_s"] == (res.segments["n_native"] - 1).sum()
    # Each segment restarts both filters, so each loses its own settling.
    g = used_slots(res, grid)
    for name, settling in (("hpfvm_mg", 73), ("sma_dynamic_mg", 30)):
        restarted = (g["used"] & (g["pos"] >= settling)).sum()
        assert n[name] == restarted
        assert n[name] < g["used"].sum() - 2 * settling + 1  # two settling zones


# ------------------------------------------------------------ 13 rate classes
def test_rate_unknown():
    # Ten samples, no rate: native magnitudes and all-pairs jerk exist.
    t = regular(5, 2, T0 + 20_000)
    f, _, res, _ = run(rows(t, walk(t)), window=(T0, T0 + 40_000))
    assert res.runs["rate_source"].astype(str).tolist() == ["none"]
    e = T0 + 20_000
    assert_na(f, "jerk_g_s", e, "rate_unknown")
    assert status(f, "jerk_all_pairs_g_s", e) == ("available", None)
    assert cell(f, "jerk_all_pairs_g_s", e, "n_used") == 9
    for name in ("vm_mean_g", "mad_native_mg", "enmo_native_mg"):
        assert status(f, name, e) == ("available", None)
    for name in GRID:
        assert_na(f, name, e, "no_grid_rows")


def test_rate_below_the_slot_band():
    # 4 Hz: a rate, but no grid (rate_below_slot_band in quality).
    t = regular(4, 60)
    f, _, res, _ = run(rows(t, walk(t)), window=(T0, T0 + 60_000))
    assert res.segments["grid_unavailable_reason"].astype(str).tolist() == [
        "rate_below_slot_band"
    ]
    for start in wide(f).index:
        for name in GRID:
            assert_na(f, name, start, "no_grid_rows")
        for name in NATIVE:  # 4 Hz is not a rate bin: jerk_g_s is limited
            expected = ("limited", "rate_uncertain") if name == "jerk_g_s" else None
            assert status(f, name, start) == (expected or ("available", None))


def test_rate_uncertain_is_limited():
    # A 2 s burst between binned runs borrows its rate (level 4).
    t = np.r_[regular(5, 60), regular(5, 2, T0 + 70_000), regular(5, 60, T0 + 82_000)]
    f, _, res, _ = run(rows(t, walk(t)), window=(T0, T0 + 142_000))
    assert res.runs["rate_source"].astype(str).tolist()[1] == "neighbour_segment"
    e = T0 + 70_000
    assert status(f, "jerk_g_s", e) == ("limited", "rate_uncertain")
    assert status(f, "jerk_all_pairs_g_s", e) == ("available", None)  # F8
    assert status(f, "vm_mean_g", e) == ("available", None)
    for name in ("mad_mg", "enmo_mg", "sma_demeaned_mg"):
        assert status(f, name, e) == ("limited", "rate_uncertain")
    for name in ("hpfvm_mg", "sma_dynamic_mg"):  # 10 slots never settle
        assert_na(f, name, e, "filter_settling")


def test_rate_uncertain_comes_before_gap_filled():
    # The burst above with one interior sample lost: both limits hold, and
    # rate_uncertain is stored.
    t = np.r_[regular(5, 60), regular(5, 2, T0 + 70_000), regular(5, 60, T0 + 82_000)]
    t = t[t != T0 + 70_800]
    f, _, res, _ = run(rows(t, walk(t)), window=(T0, T0 + 142_000))
    assert res.runs["rate_source"].astype(str).tolist()[1] == "neighbour_segment"
    e = T0 + 70_000
    assert cell(f, "mad_mg", e, "n_gap_filled") == 1
    assert status(f, "mad_mg", e) == ("limited", "rate_uncertain")


@pytest.mark.parametrize("include", [False, True], ids=["supported", "all_valid"])
def test_rate_uncertain_needs_a_used_input(include):
    # Epoch [60 s, 70 s): a binned segment to 62 s, then (a 1.4 s gap) a
    # 17-interval burst with every other sample lost and a 1 s hole, which
    # borrows its rate. Its pairs are 400 ms (2P) or longer, never normal,
    # and its only slots past SMA settling, 69.4 to 69.8 s, are gap-filled.
    burst = T0 + np.r_[63_400 + 400 * np.arange(15), 70_000, 70_400, 70_800]
    t = np.r_[regular(5, 62.2), burst, regular(5, 60, T0 + 72_000)]
    f, _, res, _ = run(
        rows(t, walk(t)), window=(T0, T0 + 132_000), include_gap_filled=include
    )
    assert res.runs["rate_source"].astype(str).tolist() == [
        "run",
        "neighbour_segment",
        "run",
    ]
    e = T0 + 60_000
    # No normal pair of the burst: the jerk is not rate_uncertain.
    assert status(f, "jerk_g_s", e) == ("available", None)
    assert cell(f, "jerk_all_pairs_g_s", e, "n_used") == 11 + 14
    assert status(f, "mad_mg", e) == ("limited", "rate_uncertain")
    # Dynamic SMA: the burst's candidates are averaged only with inclusion.
    assert cell(f, "sma_dynamic_mg", e, "n_gap_filled") == 3
    assert cell(f, "sma_dynamic_mg", e, "n_used") == 11 + 3 * include
    expected = "rate_uncertain" if include else "gap_filled"
    assert status(f, "sma_dynamic_mg", e) == ("limited", expected)


# ------------------------------------------------- 14 empty and partial epochs
def test_empty_epochs_are_no_rows():
    t = np.r_[regular(5, 10), regular(5, 10, T0 + 35_000)]
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 45_000))
    for name in NAMES:
        for start in (T0 + 10_000, T0 + 20_000):
            assert_na(f, name, start, "no_rows")
            assert cell(f, name, start, "n_used") == 0


def test_partial_epochs():
    # Data from 3 s: the first epoch is partial for grid features only; a
    # window clipped to the data makes it whole (not partial).
    t = regular(5, 37, T0 + 3_000)
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 40_000))
    assert status(f, "mad_mg", T0) == ("limited", "partial")
    assert status(f, "vm_mean_g", T0) == ("available", None)
    f, q, *_ = run(rows(t, walk(t)), window=(T0 + 3_000, T0 + 40_000))
    assert q.epochs["epoch_start_ms"].iloc[0] == T0
    assert status(f, "mad_mg", T0) == ("available", None)
    assert cell(f, "mad_mg", T0, "n_used") == 35


def test_expected_slots_round_up():
    # Window from 3.1 s, data from 3.2 s: the first epoch expects the 34
    # slots 3.2-9.8 s (ceil(10000 / 200) - ceil(3100 / 200)), all present.
    t = regular(5, 36.8, T0 + 3_200)
    f, *_ = run(rows(t, walk(t)), window=(T0 + 3_100, T0 + 40_000))
    assert cell(f, "mad_mg", T0, "n_used") == 34
    assert status(f, "mad_mg", T0) == ("available", None)


@pytest.mark.parametrize("data_s, partial", [(35, False), (33, True)])
def test_window_clipped_last_epoch(data_s, partial):
    # Window [0, 35 s): the last epoch [30 s, 35 s) expects 25 slots.
    t = regular(5, data_s)
    f, q, *_ = run(rows(t, walk(t)), window=(T0, T0 + 35_000))
    assert q.epochs["epoch_start_ms"].iloc[-1] == T0 + 30_000
    e = T0 + 30_000
    assert cell(f, "mad_mg", e, "n_used") == (data_s - 30) * 5
    assert status(f, "mad_mg", e) == (
        ("limited", "partial") if partial else ("available", None)
    )
    assert status(f, "vm_mean_g", e) == ("available", None)


def test_features_md_coverage_example():
    # Runs the coverage example of features.md (Relation to the quality
    # tables) as written. 60 s at 5 Hz with dropouts of 7 s (12-19 s) and
    # 9 s (41-50 s) and a 0.6 s hole (35.0-35.6 s): native ENMO is
    # available in every epoch; only the joined quality shows coverage.
    t = regular(5, 60)
    s = seconds(t)
    drop = ((s >= 12) & (s < 19)) | ((s > 35.1) & (s < 35.5)) | ((s >= 41) & (s < 50))
    _, q, res, grid = run(rows(t[~drop], walk(t[~drop])), window=(T0, T0 + 60_000))
    # The example documents acc_intensity_features, whose names carry the rate.
    f = acc_intensity_features(res, grid, q.report)
    text = (Path(__file__).parents[1] / "docs/accelerometer/features.md").read_text()
    code = [
        b for b in re.findall(r"```python\n(.*?)```", text, re.DOTALL) if "enmo =" in b
    ]
    assert len(code) == 1
    scope = {"f": f, "q": q}
    exec(code[0], scope)  # noqa: S102 - the repository's own documentation
    got = scope["enmo"].set_index("epoch_start_ms")
    assert got.index.tolist() == [T0 + 10_000 * i for i in range(6)]
    assert (got["availability"] == "available").all()
    # The table printed below the example, as written (two decimals).
    table = re.findall(
        r"^\| (\d+)-\d+ s \| (\w+) \| (\d+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$",
        text,
        re.MULTILINE,
    )
    assert [int(r[0]) for r in table] == [10, 30, 40]
    columns = ["availability", "n_used", "rate_known_share"]
    columns += ["eligible_completeness", "canonical_coverage"]
    for start, availability, n, *shares in table:
        row = got.loc[T0 + int(start) * 1000, columns].tolist()
        assert row[:2] == [availability, int(n)]
        assert row[2:] == pytest.approx([float(x) for x in shares], abs=0.005)


# --------------------------------------------------------- 15 filter edges
def test_filter_edge():
    # 6 s at 50 Hz: every slot lies within the 3.6 s FIR edge.
    t = regular(50, 6)
    f, _, _, grid = run(rows(t, walk(t)), window=(T0, T0 + 10_000))
    assert len(grid) > 0 and not grid["is_valid"].any()
    for name in GRID:
        assert_na(f, name, T0, "filter_edge")
    assert status(f, "vm_mean_g", T0) == ("available", None)


def test_settling_starts_after_the_fir_edge():
    # 50 Hz, 40 s: the first valid slot follows the FIR edge; HPFVM skips
    # the next 73 valid slots and dynamic SMA the next 30.
    t = regular(50, 40)
    f, _, res, grid = run(rows(t, walk(t)), window=(T0, T0 + 40_000))
    edge = res.segments["edge_ms"].iloc[0]
    assert 3_600 <= edge < 3_700
    first = int(grid.loc[grid["is_valid"], "timestamp_ms"].iloc[0])
    assert first == T0 + math.ceil(edge / 200) * 200
    hp_from = first + HPFVM_SETTLING_SLOTS * 200
    lp_from = first + SMA_SETTLING_SLOTS * 200
    n = wide(f, "n_used")
    assert n.loc[T0, "mad_mg"] == (T0 + 10_000 - first) // 200
    assert status(f, "mad_mg", T0) == ("limited", "partial")
    assert_na(f, "hpfvm_mg", T0, "filter_settling")
    assert n.loc[T0 + 10_000, "hpfvm_mg"] == (T0 + 20_000 - hp_from) // 200
    assert status(f, "hpfvm_mg", T0 + 10_000) == ("limited", "partial")
    assert lp_from < T0 + 10_000  # dynamic SMA settles inside the first epoch
    assert n.loc[T0 + 10_000, "sma_dynamic_mg"] == 50
    assert n.loc[T0, "sma_dynamic_mg"] == (T0 + 10_000 - lp_from) // 200
    assert status(f, "sma_dynamic_mg", T0 + 20_000) == ("available", None)


# -------------------------------------------------------- 16 filter design
def response(sos, f_hz, fs_hz=5.0) -> complex:
    """H(e^jw) of second-order sections, from their difference equations."""
    z = np.exp(2j * np.pi * f_hz / fs_hz)
    h = 1.0
    for b0, b1, b2, a0, a1, a2 in sos:
        h *= (b0 + b1 / z + b2 / z**2) / (a0 + a1 / z + a2 / z**2)
    return h


def gain(sos, f_hz, fs_hz=5.0) -> float:
    return abs(response(sos, f_hz, fs_hz))


@pytest.mark.parametrize("f_hz", [0.0, 0.05, 0.1, 0.2, 0.25, 0.4, 1.0, 2.0, 2.5])
def test_hpfvm_magnitude_is_butterworth(f_hz):
    # Bilinear, pre-warped Butterworth high-pass: |H|^2 = 1 / (1 + (wc /
    # w)^(2N)) with w = tan(pi f / fs) (closed form, no design code).
    w = np.tan(np.pi * f_hz / 5.0)
    with np.errstate(divide="ignore"):
        hp = 1 / np.sqrt(1 + (np.tan(np.pi * 0.2 / 5.0) / w) ** 8)
    assert gain(HPFVM_SOS, f_hz) == pytest.approx(hp, abs=1e-12)


def test_sma_gravity_filter_meets_its_specification():
    # The stored sections against the stated specification, from their
    # own frequency response (no design code): order 3, at most 0.01 dB
    # ripple up to the 0.25 Hz passband edge, at least 100 dB attenuation
    # from the stopband edge (2.3028 Hz at fs = 5 Hz) to Nyquist, stable.
    poles = np.concatenate([np.roots(s[3:]) for s in SMA_GRAVITY_SOS])
    assert np.count_nonzero(poles) == 3 and np.abs(poles).max() < 1
    f = np.linspace(0, 2.5, 25_001)
    db = 20 * np.log10([gain(SMA_GRAVITY_SOS, x) for x in f])
    passband = db[f <= 0.25]
    assert passband.max() <= 1e-12 and passband.min() >= -0.01 - 1e-9
    assert db[0] == pytest.approx(0, abs=1e-12)  # odd order: unit DC gain
    assert db[f >= 2.3028].max() <= -100 + 1e-6
    assert db[(f > 0.25) & (f < 2.3027)].min() > -100


def test_sma_dynamic_path_response():
    # What dynamic SMA keeps of a sinusoid is |1 - H|, not the low-pass
    # stopband: the causal gravity estimate lags by about 0.7 s, so slow
    # motion leaks through and the band near 0.43 Hz is amplified 1.65x
    # (features.md, SMA). Reference values of |1 - H(f)|.
    for f_hz, expected in (
        (0.0, 0.0),
        (0.1, 0.4406),
        (0.2, 0.8811),
        (0.43, 1.6453),
        (0.6, 1.3530),
        (0.8, 1.1120),
        (1.0, 1.0376),
        (2.0, 1.0001),
    ):
        h = response(SMA_GRAVITY_SOS, f_hz)
        assert abs(1 - h) == pytest.approx(expected, abs=1e-4), f_hz
    # 1.6453 near 0.43 Hz is the global peak; the gain crosses 1 near
    # 0.227 Hz (below it content reads low) and is within 1 % above 1.26 Hz.
    f = np.linspace(0, 2.5, 25_001)
    d = np.abs(1 - np.array([response(SMA_GRAVITY_SOS, x) for x in f]))
    assert d.max() == pytest.approx(1.6453, abs=1e-4)
    assert 0.42 < f[d.argmax()] < 0.44
    assert 0.226 < f[np.flatnonzero(d >= 1)[0]] < 0.228
    assert 1.25 < f[np.flatnonzero(d > 1.01)[-1]] < 1.26


def test_filter_constants():
    np.testing.assert_allclose(HPFVM_SOS, SCIPY_HP, rtol=0, atol=1e-14)
    np.testing.assert_allclose(SMA_GRAVITY_SOS, SCIPY_LP, rtol=0, atol=1e-14)
    assert 20 * np.log10(gain(HPFVM_SOS, 0.2)) == pytest.approx(-3.0103, abs=1e-4)
    assert 20 * np.log10(gain(SMA_GRAVITY_SOS, 0.25)) == pytest.approx(-0.01, abs=1e-9)
    assert 20 * np.log10(gain(HPFVM_SOS, 0.1)) == pytest.approx(-24.24, abs=0.01)
    # Settling from the poles: ceil(ln 1000 / -ln r_max), r_max the largest
    # pole radius, 0.90896 (HPFVM) and 0.78915 (SMA).
    for sos, r, slots in (
        (SCIPY_HP, 0.90896, HPFVM_SETTLING_SLOTS),
        (SCIPY_LP, 0.78915, SMA_SETTLING_SLOTS),
    ):
        r_max = max(np.abs(np.roots(s[3:])).max() for s in sos)
        assert r_max == pytest.approx(r, abs=1e-5)
        assert slots == math.ceil(math.log(1000) / -math.log(r_max))
    assert (HPFVM_SETTLING_SLOTS, SMA_SETTLING_SLOTS) == (73, 30)
    hp = signal.butter(4, 0.2, "highpass", fs=5.0, output="sos")
    lp = signal.ellip(3, 0.01, 100, 0.25, fs=5.0, output="sos")
    np.testing.assert_allclose(HPFVM_SOS, hp, rtol=0, atol=1e-12)
    np.testing.assert_allclose(SMA_GRAVITY_SOS, lp, rtol=0, atol=1e-12)


def test_df1_reference_matches_scipy():
    x = np.random.default_rng(3).normal(size=400)
    for sos in (SCIPY_HP, SCIPY_LP):
        np.testing.assert_allclose(df1(sos, x), signal.sosfilt(sos, x), atol=1e-12)


# -------------------------------------------------------- 17 filter output
@pytest.mark.parametrize("rate", [5, 50])
def test_filters_match_scipy(rate):
    # sosfilt from the steady state of each segment's first valid slot
    # (sosfilt_zi x value_0), restarted per segment.
    f, _, res, grid = run(mixed(rate), window=(T0, T0 + 90_000))
    g = used_slots(res, grid)
    g["hp"], g["dyn"] = np.nan, 0.0
    for idx in g.groupby("segment_id").groups.values():
        part = g.loc[idx]
        vm = part["vm"].to_numpy()
        zi = signal.sosfilt_zi(SCIPY_HP) * vm[0]
        g.loc[idx, "hp"] = signal.sosfilt(SCIPY_HP, vm, zi=zi)[0]
        for axis in ("x_g", "y_g", "z_g"):
            a = part[axis].to_numpy()
            zi = signal.sosfilt_zi(SCIPY_LP) * a[0]
            g.loc[idx, "dyn"] += np.abs(a - signal.sosfilt(SCIPY_LP, a, zi=zi)[0])
    g["k"] = g["timestamp_ms"] // 10_000 * 10_000
    hp = g[g["used"] & (g["pos"] >= 73)].groupby("k")["hp"]
    lp = g[g["used"] & (g["pos"] >= 30)].groupby("k")["dyn"]
    v = wide(f)
    expected = hp.agg(lambda x: 1000 * np.abs(x).mean()).reindex(v.index)
    np.testing.assert_allclose(v["hpfvm_mg"], expected, atol=1e-9, equal_nan=True)
    expected = (1000 * lp.mean()).reindex(v.index)
    np.testing.assert_allclose(v["sma_dynamic_mg"], expected, atol=1e-9, equal_nan=True)


def test_zero_state_start_transient():
    # The pampro-literal zero-state start (test comparator only) reads
    # 167.6 mg in the first 5 s of a still 1 g record; the steady-state
    # start reads exactly 0 (test_constant_signal).
    transient = 1000 * np.mean(np.abs(df1(SCIPY_HP, np.ones(25))))
    assert transient == pytest.approx(167.6, abs=0.05)
    # The zero-state step response is below 1 mg from 14.4 s (the 73 slots).
    step = np.abs(df1(SCIPY_HP, np.ones(200)))
    assert step[72:].max() < 1e-3 < step[60]
    # The same step criterion for the SMA low-pass gives 29 slots, within the
    # pole rule's 30: its error is 1.0246e-3 at slot 28, 5.339e-4 at 29.
    error = np.abs(1 - df1(SCIPY_LP, np.ones(200)))
    assert error[29:].max() < 1e-3 < error[28] < 1.025e-3
    # Impulse-response tails (features.md, Filters): relative to the L1 norm
    # the tail from slot k is below 1e-3 from 67 (high-pass) and 29 (SMA
    # dynamic path, delta - h_lp); the absolute bound sum_{j>n} |h_j|, the
    # worst error per g of start mismatch, from 77 and 30.
    impulse = np.r_[1.0, np.zeros(399)]
    for h, relative, absolute in (
        (df1(SCIPY_HP, impulse), 67, 77),
        (impulse - df1(SCIPY_LP, impulse), 29, 30),
    ):
        tail = np.cumsum(np.abs(h)[::-1])[::-1]  # sum over j >= k
        assert np.flatnonzero(tail / tail[0] < 1e-3)[0] == relative
        assert np.flatnonzero(tail[1:] < 1e-3)[0] == absolute


# ------------------------------------------------------- 18 chunk invariance
@pytest.mark.parametrize("chunk", [32, 110, 260])
@pytest.mark.parametrize("epoch_ms", [5_000, 6_000, 10_000])
@pytest.mark.parametrize("rate", [5, 50])
def test_chunk_invariance(monkeypatch, rate, epoch_ms, chunk):
    # Chunks of 32 rows hold one epoch each; 110 and 260 rows hold several
    # grid epochs (5 and 2 chunks over the 90 s). Chunk boundaries fall inside both
    # segments and inside the filters' settling zones; the table must be
    # bit-identical.
    window = (T0, T0 + 90_000)
    whole, *_ = run(mixed(rate), window=window, epoch_ms=epoch_ms)
    monkeypatch.setattr(QUALITY, "CHUNK_ROWS", chunk)
    parts, *_ = run(mixed(rate), window=window, epoch_ms=epoch_ms)
    assert parts.epochs.equals(whole.epochs)  # bit for bit
    assert parts.report == whole.report


def test_conflict_row_at_a_chunk_seam(monkeypatch):
    # A same-ms conflict as the last row of an epoch: with one epoch per
    # chunk the row before it is carried, and no pair crosses it.
    t = regular(5, 30)
    xyz = walk(t)
    i = int(np.flatnonzero(t == T0 + 4_800)[0])
    df = pd.concat(
        [rows(t, xyz), rows(t[[i]], xyz[[i]] + [0.01, 0, 0])], ignore_index=True
    )
    window = (T0, T0 + 30_000)
    whole, *_ = run(df, window=window, epoch_ms=5_000)
    monkeypatch.setattr(QUALITY, "CHUNK_ROWS", 16)
    parts, *_ = run(df, window=window, epoch_ms=5_000)
    assert parts.epochs.equals(whole.epochs)
    assert cell(parts, "jerk_g_s", T0 + 5_000, "n_used") == 24
    assert cell(parts, "jerk_g_s", T0, "n_used") == 23


# --------------------------------------------------- 20 provenance mismatch
@pytest.fixture(scope="module")
def two_runs():
    """Two runs of equal shape (rows, slots, segments) and other values."""
    t = regular(5, 60)
    out = []
    for scale in (1.0, 1.1):
        res = preprocess(rows(t, walk(t) * scale), window=(T0, T0 + 60_000))
        grid = grid_5hz(res.native, res.segments)
        out.append((res, grid, quality_tables(res, grid)))
    assert len(out[0][1]) == len(out[1][1])
    assert len(out[0][0].native) == len(out[1][0].native)
    return out


def test_refuses_inputs_of_another_run(two_runs):
    (a, ga, qa), (_, gb, qb) = two_runs
    with pytest.raises(ValueError, match="run_id differs"):
        feature_tables(a, gb, qa.report)
    with pytest.raises(ValueError, match="differs"):
        feature_tables(a, ga, qb.report)
    bare = ga.copy()
    bare.attrs = {}
    with pytest.raises(ValueError, match="no run identity"):
        feature_tables(a, bare, qa.report)
    with pytest.raises(ValueError, match="no run identity"):
        feature_tables(a, ga, {k: v for k, v in qa.report.items() if k != "run_id"})
    native = a.native.copy()
    native.attrs = {}
    with pytest.raises(ValueError, match="no run identity"):
        feature_tables(dataclasses.replace(a, native=native), ga, qa.report)


def test_refuses_restamped_tables_with_equal_row_counts(two_runs):
    # Tables of another run given this run's stamp (a file mix-up): equal
    # row counts never pass; the structure checks refuse them.
    (a, ga, qa), _ = two_runs
    t = regular(5, 60)
    xyz = walk(t)
    xyz[100] = 0.0  # one excluded zero: same rows, other segment counts
    b = preprocess(rows(t, xyz), window=(T0, T0 + 60_000))
    assert len(b.native) == len(a.native)
    native = b.native.copy()
    native.attrs = dict(a.native.attrs)
    with pytest.raises(ValueError, match="do not belong together"):
        feature_tables(dataclasses.replace(a, native=native), ga, qa.report)
    c = preprocess(rows(t + 200, walk(t)), window=(T0, T0 + 60_200))
    grid = grid_5hz(c.native, c.segments)
    assert len(grid) == len(ga)
    grid.attrs = dict(ga.attrs)
    with pytest.raises(ValueError, match="grid and segments do not belong"):
        feature_tables(a, grid, qa.report)
    # A report whose row count was edited keeps its run id; features (which
    # run no count pass of their own) still refuse it.
    report = copy.deepcopy(a.report)
    report["native"]["n_ms"] += 1
    with pytest.raises(ValueError, match="do not belong together"):
        feature_tables(dataclasses.replace(a, report=report), ga, qa.report)


def test_refuses_an_edited_quality_report(two_runs):
    (a, ga, qa), _ = two_runs
    edited = {**qa.report, "epoch_ms": 5_000}  # hash no longer matches
    with pytest.raises(ValueError, match="quality_config_hash"):
        feature_tables(a, ga, edited)
    with pytest.raises(ValueError, match="epoch_ms"):
        feature_tables(a, ga, {**qa.report, "epoch_ms": 250})
    no_hash = {k: v for k, v in qa.report.items() if k != "quality_config_hash"}
    with pytest.raises(ValueError, match="quality_config_hash"):
        feature_tables(a, ga, no_hash)
    with pytest.raises(TypeError, match="include_gap_filled"):
        feature_tables(a, ga, qa.report, include_gap_filled=1)


@pytest.mark.parametrize("chunk", [None, 16])
def test_refuses_non_contiguous_valid_slots(monkeypatch, two_runs, chunk):
    # One valid slot (10.0 s) marked invalid: a hole inside a segment, at a
    # chunk boundary when chunked.
    (a, ga, qa), _ = two_runs
    bad = ga.copy()
    bad.attrs = dict(ga.attrs)
    bad.loc[bad["timestamp_ms"] == T0 + 10_000, "is_valid"] = False
    if chunk:
        monkeypatch.setattr(QUALITY, "CHUNK_ROWS", chunk)
    with pytest.raises(ValueError, match="not contiguous"):
        feature_tables(a, bad, qa.report)


@pytest.mark.parametrize("key", ["tz_name", "expected_rate_hz"])
def test_refuses_a_quality_report_without_a_setting(two_runs, key):
    (a, ga, qa), _ = two_runs
    report = {k: v for k, v in qa.report.items() if k != key}
    with pytest.raises(ValueError, match=f"has no '{key}'"):
        feature_tables(a, ga, report)


def test_refuses_quality_columns_and_results(tmp_path, two_runs):
    (a, ga, qa), _ = two_runs
    pre, grid = read_preprocess_outputs(
        write_inputs(tmp_path, a, ga),
        native_columns=QUALITY.NATIVE_COLUMNS,
        grid_columns=QUALITY.GRID_COLUMNS,
    )
    native = a.native.drop(columns="segment_id")
    with pytest.raises(ValueError, match="native table has no .*segment_id"):
        feature_tables(dataclasses.replace(a, native=native), ga, qa.report)
    with pytest.raises(ValueError, match="grid table has no .*segment_id"):
        feature_tables(pre, grid, qa.report)
    with pytest.raises(TypeError, match="quality_report must be a mapping"):
        feature_tables(a, ga, qa)


def write_inputs(tmp_path, res, grid) -> dict[str, Path]:
    paths = {}
    tables = {
        "native": res.native,
        "runs": res.runs,
        "segments": res.segments,
        "grid": grid,
    }
    for key, table in tables.items():
        paths[key] = tmp_path / f"{key}.parquet"
        name = "acc_grid_5hz" if key == "grid" else f"acc_{key}"
        write_table(table, paths[key], name, res.report)
    return paths


def test_file_mode_and_join_keys(tmp_path, two_runs):
    # File mode equals memory mode: test_file_mode_equals_memory_mode.
    (a, ga, qa), (_, _, qb) = two_runs
    q5 = quality_tables(a, ga, epoch_ms=5_000)
    for tag, q in (("q10", qa), ("q5", q5), ("qb", qb)):
        write_table(
            q.epochs, tmp_path / f"{tag}.parquet", "acc_quality_epoch", q.report
        )
    footer = read_table_metadata(tmp_path / "q10.parquet")
    in_memory = feature_tables(a, ga, footer)
    write_table(
        in_memory.epochs, tmp_path / "f.parquet", "acc_feature_epoch", in_memory.report
    )
    back = read_table(tmp_path / "f.parquet")
    assert back.equals(in_memory.epochs)
    f_footer = read_table_metadata(tmp_path / "f.parquet")
    names = {"features": "acc_feature_epoch", "quality": "acc_quality_epoch"}
    check_same_run({"features": f_footer, "quality": footer}, names, JOIN_KEYS)
    q5_footer = read_table_metadata(tmp_path / "q5.parquet")
    with pytest.raises(ValueError, match="epoch_ms differs"):
        check_same_run({"features": f_footer, "quality": q5_footer}, names, JOIN_KEYS)
    qb_footer = read_table_metadata(tmp_path / "qb.parquet")  # equal row counts
    assert len(read_table(tmp_path / "qb.parquet")) == len(qa.epochs)
    with pytest.raises(ValueError, match="run_id differs"):
        check_same_run({"features": f_footer, "quality": qb_footer}, names, JOIN_KEYS)
    midpoint = quality_tables(a, ga, gap_carry="midpoint")
    with pytest.raises(ValueError, match="quality_config_hash differs"):
        check_same_run(
            {"features": f_footer, "quality": midpoint.report},
            {"features": None, "quality": None},
            JOIN_KEYS,
        )
    no_epoch = {k: v for k, v in f_footer.items() if k != "epoch_ms"}
    with pytest.raises(ValueError, match="epoch_ms"):
        check_same_run({"features": no_epoch, "quality": footer}, names, JOIN_KEYS)


@pytest.mark.parametrize("include", [False, True])
def test_file_mode_equals_memory_mode(tmp_path, include):
    # Gaps, a same-ms conflict, a zero and three segments on the anti-alias path.
    res = preprocess(mixed(50), window=(T0, T0 + 90_000))
    grid = grid_5hz(res.native, res.segments)
    q = quality_tables(res, grid, epoch_ms=6_000)
    write_table(q.epochs, tmp_path / "q.parquet", "acc_quality_epoch", q.report)
    pre, file_grid = read_preprocess_outputs(
        write_inputs(tmp_path, res, grid),
        native_columns=FEATURE_NATIVE_COLUMNS,
        grid_columns=FEATURE_GRID_COLUMNS,
    )
    footer = read_table_metadata(tmp_path / "q.parquet")
    from_files = feature_tables(pre, file_grid, footer, include_gap_filled=include)
    in_memory = feature_tables(res, grid, q.report, include_gap_filled=include)
    assert from_files.epochs.equals(in_memory.epochs)
    assert from_files.report == in_memory.report


# ------------------------------------------------------------------ 21 epochs
@pytest.mark.parametrize("rate", [5, 50])
def test_epoch_lengths(rate):
    # The same data at 5 and 10 s: counts and additive numerators (value x
    # n_used for means, value x pair_ms for jerk) of two 5 s epochs give
    # the 10 s value exactly; MAD and demeaned SMA are recomputed, not
    # aggregated (a 0.3 g step between the halves moves them).
    t = regular(rate, 60)
    xyz = walk(t) + np.outer(seconds(t) % 10 >= 5, [0.0, 0.0, 0.3])
    window = (T0, T0 + 60_000)
    tables = {
        e: run(rows(t, xyz), window=window, epoch_ms=e)[0] for e in (5_000, 10_000)
    }
    five, ten = tables[5_000], tables[10_000]
    half = (wide(five, "n_used").index - T0) // 10_000 * 10_000 + T0
    for column in ("n_used", "n_gap_filled", "pair_ms"):
        summed = wide(five, column).astype(float).groupby(half).sum(min_count=1)
        pd.testing.assert_frame_equal(summed, wide(ten, column).astype(float))
    v5, v10 = wide(five), wide(ten)
    weight = wide(five, "n_used").astype(float)
    weight[list(JERKS)] = wide(five, "pair_ms")[list(JERKS)].astype(float)
    pooled = (v5 * weight).groupby(half).sum() / weight.groupby(half).sum()
    for name in (*MEANS, *JERKS):
        ok = v10[name].notna()
        np.testing.assert_allclose(
            pooled.loc[ok, name], v10.loc[ok, name], rtol=1e-12, err_msg=name
        )
    for name in TWO_STEP:
        assert not np.allclose(pooled[name], v10[name], rtol=1e-6), name
    # 6 s epochs are their own call (test_matches_independent_reference).


# ------------------------------------------------------- 22 jerk aggregation
@pytest.mark.parametrize("jitter", ["alternating", "random"])
def test_jerk_time_weighting(jitter):
    # 100 Hz with timestamp jitter: the value is sum |da| / sum dt over the
    # normal pairs (0.75 P <= dt <= 1.25 P); all pairs enter the sensitivity.
    k = np.arange(1000)
    if jitter == "alternating":
        t = T0 + 10 * k + (k % 2)  # intervals 9 and 11 ms, all normal
    else:
        t = T0 + 10 * k + np.random.default_rng(5).integers(-3, 4, k.size)
    s = seconds(t)
    xyz = np.column_stack([0.2 * np.sin(2 * np.pi * 3 * s), 0 * s, 1 + 0 * s])
    f, _, res, _ = run(rows(t, xyz), window=(T0, T0 + 10_000))
    step = np.abs(np.diff(xyz[:, 0]))
    dt = np.diff(t)
    period = 1000 / res.segments["nominal_hz"].iloc[0]
    normal = (dt >= 0.75 * period) & (dt <= 1.25 * period)
    assert normal.all() == (jitter == "alternating")
    for name, keep in (("jerk_g_s", normal), ("jerk_all_pairs_g_s", slice(None))):
        value = step[keep].sum() / (dt[keep].sum() / 1000)
        assert cell(f, name, T0, "value") == pytest.approx(value, rel=1e-12)
        assert cell(f, name, T0, "pair_ms") == dt[keep].sum()
        assert cell(f, name, T0, "n_used") == dt[keep].size


def test_jerk_band_ties_are_normal():
    # One 5 Hz sample 50 ms late: pairs of 250 ms (1.25 P) and 150 ms
    # (0.75 P), both normal.
    t = regular(5, 30)
    t[75] += 50
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 30_000))
    assert wide(f, "n_used")["jerk_g_s"].sum() == t.size - 1


def test_jerk_under_timestamp_jitter():
    # True 100 Hz sampling stamped with +-3 ms jitter. All pairs, time
    # weighted: exact up to the end stamps (interior errors cancel in the
    # sum of dt). The primary drops the non-normal pairs, which breaks that
    # cancellation: its error has an SD of about 1.5 % over seeds, hence
    # 5 %. The pair-mean, computed here, is biased high (features.md, Jerk).
    k = np.arange(1000)
    true_t = T0 + 10 * k
    t = true_t + np.random.default_rng(5).integers(-3, 4, k.size)
    s = seconds(true_t)
    xyz = np.column_stack([0.2 * np.sin(2 * np.pi * 3 * s), 0 * s, 1 + 0 * s])
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 10_000))
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    truth = step.sum() / (np.diff(true_t).sum() / 1000)
    assert cell(f, "jerk_g_s", T0, "value") == pytest.approx(truth, rel=0.05)
    assert cell(f, "jerk_all_pairs_g_s", T0, "value") == pytest.approx(truth, rel=1e-3)
    pair_mean = np.mean(step / (np.diff(t) / 1000))
    assert pair_mean > 1.05 * truth


@pytest.mark.parametrize("exclude_batch", [True, False])
def test_jerk_with_batch_stamps(exclude_batch):
    # True 50 Hz samples stamped at arrival: bursts of 10 rows 1 ms apart,
    # every 200 ms (features.md, Jerk). Excluded by default (no_eligible_rows).
    # Kept (exclude_batch=False), the run reads the 5 Hz burst cadence, so
    # the only normal pairs are the 191 ms ones between bursts; the
    # all-pairs time-weighted value recovers the true 2.395 g/s while the
    # pair-mean reads 43.1 g/s.
    k = np.arange(1500)
    true_t = T0 + 20 * k
    t = T0 + k // 10 * 200 + k % 10
    s = seconds(true_t)
    xyz = np.column_stack([0.3 * np.sin(2 * np.pi * 2 * s), 0 * s, 1 + 0 * s])
    config = AccPreprocessConfig(exclude_batch=exclude_batch)
    f, _, res, _ = run(rows(t, xyz), window=(T0, T0 + 30_000), config=config)
    e = T0 + 10_000
    if exclude_batch:
        assert (res.native["invalid_reason"] == "batch_timing").all()
        for name in NAMES:
            assert_na(f, name, e, "no_eligible_rows")
        return
    assert res.segments["nominal_hz"].tolist() == [5.0]
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    truth = step.sum() / (np.diff(true_t).sum() / 1000)
    assert truth == pytest.approx(2.395, abs=1e-3)
    assert np.mean(step / (np.diff(t) / 1000)) == pytest.approx(43.1, abs=0.05)
    assert cell(f, "jerk_all_pairs_g_s", e, "value") == pytest.approx(truth, rel=1e-3)
    between = (np.diff(t) == 191) & (t[1:] // 10_000 * 10_000 == e)
    assert cell(f, "jerk_g_s", e, "n_used") == between.sum() == 50
    assert cell(f, "jerk_g_s", e, "value") == pytest.approx(
        step[between].sum() / (191 * 50 / 1000), rel=1e-12
    )


# ---------------------------------------- 23 ENMO calibration and truncation
@pytest.mark.parametrize(
    "a, enmo",
    [
        ((0.0, 0.0, 1.0), 0.0),
        ((0.0, 0.0, 0.99), 0.0),
        ((0.0, 0.0, 1.01), 10.0),
        ((0.05, 0.05, 1.05), 52.4),  # a 0.05 g offset per axis, flat
        ((0.65, 0.05, 0.85), 71.2),  # the same offset, tilted
    ],
)
def test_enmo_calibration(a, enmo):
    t = regular(5, 30)
    f, *_ = run(rows(t, np.tile(a, (t.size, 1))), window=(T0, T0 + 30_000))
    exact = 1000 * max(math.sqrt(sum(x * x for x in a)) - 1, 0)
    assert exact == pytest.approx(enmo, abs=0.05)
    for name in ("enmo_mg", "enmo_native_mg"):
        np.testing.assert_allclose(wide(f)[name], exact, atol=1e-9)


def test_enmo_truncates_per_sample():
    # z = 1 + 0.3 sin: per-sample truncation gives about A / pi = 95.5 mg;
    # truncating the epoch mean would give 0.
    t = regular(5, 30)
    xyz = bounce(t)
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 30_000))
    vm = pd.Series(xyz[:, 2]).groupby(t // 10_000 * 10_000)
    per_sample = vm.agg(lambda v: 1000 * np.mean(np.maximum(v - 1, 0)))
    assert (vm.mean() - 1 <= 1e-12).all()  # epoch-level truncation: 0
    for name in ("enmo_mg", "enmo_native_mg"):
        np.testing.assert_allclose(wide(f)[name], per_sample, rtol=1e-12)
    np.testing.assert_allclose(per_sample, 300 / np.pi, rtol=5e-3)


# -------------------------------------------- 24 historical compatibility
def lamp_cortex_pairs(t, xyz) -> pd.DataFrame:
    """LAMP-cortex ``acc_jerk`` pair rule, re-implemented (features.md, Jerk).

    Newest first (stable), a row whose timestamp equals the previous row's
    dropped, dt = (newer - older) / 1000 s kept when dt < 0.5 (strict),
    jerk = |a_newer - a_older| / dt, one record per pair.
    """
    df = pd.DataFrame({"timestamp": t, "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]})
    df = df.iloc[np.argsort(-df["timestamp"].to_numpy(), kind="stable")]
    df = df[df["timestamp"] != df["timestamp"].shift()]
    dt = (df["timestamp"].shift() - df["timestamp"]) / 1000
    jerk = np.sqrt(sum(((df[c].shift() - df[c]) / dt) ** 2 for c in "xyz"))
    out = pd.DataFrame(
        {"start": df["timestamp"], "end": df["timestamp"].shift(), "acc_jerk": jerk}
    )
    return out[dt < 0.5].dropna()


@pytest.mark.parametrize("rate", [5, 50])
def test_lamp_cortex_pairs(rate):
    # One sample missing at 5 Hz is a 400 ms pair: LAMP-cortex keeps it
    # (< 500 ms), the primary does not (2P is outside the band), all pairs
    # does. Pair values times dt add up to this package's numerators.
    t = regular(rate, 30)
    t = t[t != T0 + 15_000]
    xyz = walk(t)
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 30_000))
    lc = lamp_cortex_pairs(t, xyz)
    assert len(lc) == t.size - 1
    lc["k"] = lc["end"].astype(np.int64) // 10_000 * 10_000
    lc["dt"] = (lc["end"] - lc["start"]) / 1000
    by = lc.groupby("k")
    v, n = wide(f), wide(f, "n_used")
    np.testing.assert_array_equal(by.size(), n["jerk_all_pairs_g_s"])
    weighted = by[["acc_jerk", "dt"]].apply(
        lambda d: (d["acc_jerk"] * d["dt"]).sum() / d["dt"].sum()
    )
    np.testing.assert_allclose(weighted, v["jerk_all_pairs_g_s"], rtol=1e-12)
    # Epochs without the bridged pair: the LAMP pair-mean is the primary.
    normal = lc[lc["dt"] < 1.25 / rate].groupby("k")["acc_jerk"]
    np.testing.assert_array_equal(normal.size(), n["jerk_g_s"])
    same = [T0, T0 + 20_000]
    np.testing.assert_allclose(normal.mean()[same], v.loc[same, "jerk_g_s"], rtol=1e-12)
    assert (
        n.loc[T0 + 10_000, "jerk_all_pairs_g_s"] == n.loc[T0 + 10_000, "jerk_g_s"] + 1
    )


def filled_slot_epoch_mad(t, vm, win_s, period_ms=200) -> dict[int, float]:
    """Textbook epoch MAD over filled slots (features.md, MAD): spe = win_s *
    1000 // P slots per epoch, epoch e = k // spe of slot k, mad_mg = 1000
    nanmean(|V - nanmean V|)."""
    k = np.asarray(t) // period_ms
    spe = win_s * 1000 // period_ms
    e = k // spe
    out = {}
    for epoch in np.unique(e):
        v = np.asarray(vm)[e == epoch]
        out[int(epoch * win_s * 1000)] = 1000 * np.nanmean(np.abs(v - np.nanmean(v)))
    return out


@pytest.mark.parametrize("win_s", [5, 10])
def test_reference_epoch_mad_on_identical_arrays(win_s):
    # An epoch MAD that counts filled slots as samples, re-implemented from
    # its equation, equals mad_mg with include_gap_filled=True on the
    # package's own grid VM. No historical code is run.
    t = regular(5, 60)
    t = t[~np.isin(t, T0 + np.array([12_000, 12_200, 31_000]))]
    f, _, res, grid = run(
        rows(t, walk(t)),
        window=(T0, T0 + 60_000),
        epoch_ms=win_s * 1000,
        include_gap_filled=True,
    )
    g = used_slots(res, grid, include_gap_filled=True)
    assert g["is_gap_filled"].sum() == 3
    ref = pd.Series(filled_slot_epoch_mad(g["timestamp_ms"], g["vm"], win_s))
    np.testing.assert_allclose(wide(f)["mad_mg"], ref, rtol=1e-12)


# -------------------------------------------------------- 25 schema and footer
def test_footer(monkeypatch):
    t = regular(5, 30)
    window = (T0, T0 + 30_000)
    f, q, res, grid = run(rows(t, walk(t)), window=window)
    units = {
        "jerk_g_s": "g/s",
        "vm_mean_g": "g",
        "jerk_all_pairs_g_s": "g/s",
    }
    # Five primary features, MAD secondary, four sensitivity variants.
    roles = {
        "jerk_g_s": "primary",
        "vm_mean_g": "primary",
        "mad_mg": "secondary",
        "enmo_mg": "sensitivity",
        "hpfvm_mg": "primary",
        "sma_dynamic_mg": "primary",
        "jerk_all_pairs_g_s": "sensitivity",
        "mad_native_mg": "sensitivity",
        "enmo_native_mg": "primary",
        "sma_demeaned_mg": "sensitivity",
    }
    assert {name: role for name, (_, _, role) in FEATURES.items()} == roles
    for name, (unit, source, role) in FEATURES.items():
        assert unit == units.get(name, "mg")
        assert f.report["features"][name] == {
            "unit": unit,
            "input": source,
            "role": role,
        }
    assert f.report["feature_definitions_version"] == "2.0"
    assert f.report["feature_code_version"] == "accf-2.0"
    constants = f.report["feature_constants"]
    assert constants["hpfvm_settling_slots"] == 73
    assert constants["sma_settling_slots"] == 30
    assert (
        constants["hpfvm_sos"] == SCIPY_HP and constants["sma_gravity_sos"] == SCIPY_LP
    )
    # The stated designs describe the stored sections.
    assert (
        constants["hpfvm_design"],
        constants["hpfvm_order"],
        constants["hpfvm_cutoff_hz"],
    ) == ("butterworth_highpass", 4, 0.2)
    assert 2 * len(constants["hpfvm_sos"]) == 4
    assert 20 * np.log10(gain(constants["hpfvm_sos"], 0.2)) == pytest.approx(
        -3.0103, abs=1e-4
    )
    design = {k: v for k, v in constants.items() if k.startswith("sma_gravity_")}
    assert design == {
        "sma_gravity_sos": SCIPY_LP,
        "sma_gravity_design": "elliptic_lowpass",
        "sma_gravity_order": 3,
        "sma_gravity_passband_hz": 0.25,
        "sma_gravity_ripple_db": 0.01,
        "sma_gravity_stopband_db": 100.0,
    }
    assert f.report["epoch_ms"] == 10_000
    assert f.report["exclude_ambiguous_zero"] is True
    again = feature_tables(res, grid, q.report)
    assert again.report == f.report and again.epochs.equals(f.epochs)
    other = feature_tables(res, grid, q.report, include_gap_filled=True)
    assert other.report["feature_config_hash"] != f.report["feature_config_hash"]
    # Any constant change changes the hash (values here are unaffected).
    module = importlib.import_module("cortex2_engine.accelerometer.features")
    monkeypatch.setattr(module, "SETTLING_EPS", 2e-3)
    other = feature_tables(res, grid, q.report)
    assert other.report["feature_constants"]["settling_eps"] == 2e-3
    assert other.report["feature_config_hash"] != f.report["feature_config_hash"]
    # So does a role, a filter section or a stated design.
    monkeypatch.undo()
    for name, value in (
        ("LEGACY_FEATURES", {**FEATURES, "mad_mg": ("mg", "grid", "primary")}),
        ("SMA_GRAVITY_SOS", tuple(map(tuple, SCIPY_LP[::-1]))),
        ("SMA_GRAVITY_DESIGN", "other"),
        ("SMA_GRAVITY_ORDER", 4),
        ("SMA_GRAVITY_PASSBAND_HZ", 0.3),
        ("SMA_GRAVITY_RIPPLE_DB", 0.02),
        ("SMA_GRAVITY_STOPBAND_DB", 80.0),
        ("HPFVM_DESIGN", "other"),
    ):
        with monkeypatch.context() as m:
            m.setattr(module, name, value)
            other = feature_tables(res, grid, q.report)
        assert other.report["feature_config_hash"] != f.report["feature_config_hash"]


# ------------------------------------------------------------------ 26 memory
_MEMORY_CODE = textwrap.dedent(
    """
    import importlib, json, sys, tracemalloc
    import numpy as np, pandas as pd
    from cortex2_engine.accelerometer import (
        feature_tables, grid_5hz, preprocess, quality_tables)

    quality = importlib.import_module("cortex2_engine.accelerometer.quality")
    kind, n, epoch_ms = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    quality.CHUNK_ROWS = 1 << 12
    rng = np.random.default_rng(0)
    t0 = 1_700_000_400_000
    if kind == "dense":  # jittered 5 Hz
        t = np.unique(np.round(t0 + np.arange(n) * 200 + rng.uniform(-30, 30, n)))
        window = None
    else:  # 300-row 5 Hz bursts spread over 30 days
        k = n // 300
        t = (t0 + np.arange(k)[:, None] * (30 * 86_400_000 // k)
             + np.arange(300) * 200).ravel()
        window = (t0, t0 + 30 * 86_400_000)
    xyz = rng.normal(0, 0.05, (t.size, 3)) + [0, 0, 1]
    df = pd.DataFrame({"timestamp_ms": t.astype(np.int64), "x": xyz[:, 0],
                       "y": xyz[:, 1], "z": xyz[:, 2], "unit": "g"})
    res = preprocess(df, window=window)
    grid = grid_5hz(res.native, res.segments)
    report = quality_tables(res, grid, epoch_ms=epoch_ms).report
    del df, xyz, t
    tracemalloc.start()
    f = feature_tables(res, grid, report)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    size = int(f.epochs.memory_usage(deep=True).sum())
    print(json.dumps([len(res.native), len(f.epochs) // 10, peak, size]))
    """
)


def _feature_peak(kind: str, n: int, epoch_ms: int) -> list[int]:
    """Native rows, epochs, traced peak and output size, in a fresh process."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [sys.executable, "-c", _MEMORY_CODE, kind, str(n), str(epoch_ms)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.slow
def test_feature_memory():
    """Memory guard; the one large fixture (200,000 rows and a
    259,200-epoch, about 2.6M-row sparse output; slow).

    Why: memory that grows per row or per epoch is invisible on small
    inputs, so the slope needs records this long.
    """
    # evidence.md (Cost); the one test above 20,000 rows (in subprocesses).
    # Chunks of 2^12 rows keep the fixed chunk part below the per-epoch
    # part, so the slope between 100,000 and 200,000 dense 5 Hz rows (5 s
    # epochs) is the cost that grows with the record: under 32 B per row
    # (800 B per epoch, output included). On a sparse 30-day record
    # (259,200 epochs of 10 s) the work besides the output stays under
    # 400 B per epoch.
    n1, _, peak1, _ = _feature_peak("dense", 100_000, 5_000)
    n2, _, peak2, _ = _feature_peak("dense", 200_000, 5_000)
    per_row = (peak2 - peak1) / (n2 - n1)
    assert per_row < 32
    assert peak1 - per_row * n1 < 4 << 20
    _, n_epochs, peak, size = _feature_peak("sparse", 9_900, 10_000)
    assert n_epochs == 30 * 8_640
    assert size / n_epochs < 400  # the output table, about 37 B per row
    assert (peak - size) / n_epochs < 400


def test_select_intensity():
    from cortex2_engine.accelerometer import (
        acc_intensity_features,
        acc_missingness,
        iter_lamp_jerk_pairs,
    )

    t = regular(5, 30)
    t[9] += 75
    t[12] += 300
    t = np.delete(t, 13)
    xyz = walk(t)
    _, q, res, grid = run(rows(t, xyz))
    args = res, grid, q.report
    full = acc_intensity_features(*args)
    check_table(full.epochs, SCHEMA)
    for name in full.report["features"]:
        one = acc_intensity_features(*args, features=name)
        assert list(one.report["features"]) == [name]
        assert one.report["feature_config_hash"] != full.report["feature_config_hash"]
        expected = full.epochs[full.epochs.feature == name]
        pd.testing.assert_frame_equal(
            one.epochs, expected.reset_index(drop=True), check_categorical=False
        )
    ref = lamp_cortex_pairs(t, xyz)
    pairs = pd.concat(iter_lamp_jerk_pairs(res))
    np.testing.assert_allclose(pairs.acc_jerk, ref.acc_jerk.iloc[::-1])
    np.testing.assert_array_equal(pairs.end_ms, ref.end.iloc[::-1])
    missing = acc_missingness(q.epochs)
    assert (
        missing.n_supported + missing.n_gap_filled + missing.n_missing
        == missing.n_expected
    ).all()
    lamp = full.epochs[full.epochs.feature == "jerk_lamp_native_5hz"]
    np.testing.assert_allclose(
        lamp.value, ref.groupby(ref.end // 10000).acc_jerk.mean()
    )
    assert lamp.n_used.sum() == len(t) - 2  # exactly 500 ms excluded
    for bad in ([], "jerk", ["mad_uniform_5hz", "unknown"]):
        with pytest.raises(ValueError):
            acc_intensity_features(*args, features=bad)


def test_empty_epochs_and_gap_onsets():
    from cortex2_engine.accelerometer import acc_missingness

    t = np.r_[regular(5, 10), regular(5, 10) + 30000]
    _, q, _, _ = run(rows(t, walk(t)), window=(T0 - 10000, T0 + 40000))
    result = acc_missingness(q.epochs)
    assert list(result.state) == [
        "no_samples",
        "complete",
        "no_samples",
        "no_samples",
        "complete",
    ]
    assert result.empty_onset.tolist() == [False, False, True, False, False]
    assert result.coverage.tolist() == [0, 1, 0, 0, 1]
