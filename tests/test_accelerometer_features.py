"""Tests of the accelerometer features (``accelerometer/features.py``).

Every fixture is synthetic and seconds long (at most 9,000 rows; 50 and
100 Hz only for seconds) and goes through the real ``preprocess`` and
``quality_tables``; only the memory guard (section 26, marked slow) builds
200,000 rows, in a subprocess. Expected values come from closed forms, from
hand-counted readings or from references written here (pandas group-bys and
the historical pair equation, as stated in docs/accelerometer/features.md),
never from production helpers. Section numbers group the tests by topic.
Synthetic agreement does not establish empirical validity.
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

from cortex2_engine.accelerometer import (
    JOIN_KEYS,
    AccPreprocessConfig,
    acc_intensity_features,
    preprocess,
    quality_tables,
    read_preprocess_outputs,
)
from cortex2_engine.accelerometer.features import (
    FEATURE_NATIVE_COLUMNS,
    FEATURES,
    RETIRED_FEATURES,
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
JERKS = ("jerk_native_5hz", "jerk_all_pairs_native_5hz")
MAGNITUDES = ("vector_magnitude_native_5hz", "enmo_native_5hz", "mad_native_5hz")
RATES = (5, 10, 25, 50, 100)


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


def run(df, *, window=None, config=None, epoch_ms=10_000):
    """preprocess -> quality_tables -> acc_intensity_features, with invariants."""
    res = preprocess(df, config, window=window)
    q = quality_tables(res, epoch_ms=epoch_ms)
    before = copy.deepcopy((res.native, res.runs, res.segments, res.report))
    f = acc_intensity_features(res, q.report)
    after = (res.native, res.runs, res.segments, res.report)
    # Verify that the inputs remain unchanged.
    for old, new in zip(before, after, strict=True):
        if isinstance(old, pd.DataFrame):
            pd.testing.assert_frame_equal(old, new, check_exact=True)
        else:
            assert old == new
    check(f, q)
    return f, q, res


def by_id(f) -> pd.DataFrame:
    """The epoch table with stable measure ids for the rate-labelled names."""
    ids = dict(zip(f.report["features"], NAMES, strict=True))
    return f.epochs.assign(feature=f.epochs["feature"].astype(str).map(ids))


def check(f, q) -> None:
    """Check feature table invariants."""
    check_table(f.epochs, SCHEMA)
    ep = by_id(f)
    json.dumps(f.report, allow_nan=False)
    assert f.epochs.attrs == {RUN_ID_ATTR: q.report["run_id"]}
    assert {k: f.report[k] for k in JOIN_KEYS} == {k: q.report[k] for k in JOIN_KEYS}
    starts = q.epochs["epoch_start_ms"].to_numpy()
    # Feature-major order, every epoch of every feature.
    assert ep["feature"].astype(str).tolist() == [n for n in NAMES for _ in starts]
    assert np.array_equal(ep["epoch_start_ms"], np.tile(starts, len(NAMES)))
    na = ep["availability"] == "unavailable"
    assert np.array_equal(ep["value"].isna(), na)  # NaN exactly when unavailable
    assert np.array_equal(ep["reason"].isna(), ep["availability"] == "available")
    assert np.array_equal(
        ep["pair_ms"].isna(), ~ep["feature"].isin((*JERKS, "jerk_lamp_native_5hz"))
    )
    assert (ep.loc[~na, "n_used"] > 0).all()


def wide(f, column="value") -> pd.DataFrame:
    """One column per feature, indexed by epoch start."""
    return by_id(f).pivot(index="epoch_start_ms", columns="feature", values=column)[
        list(NAMES)
    ]


def cell(f, name, epoch_start, column):
    ep = by_id(f)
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


def reference(res, epoch_ms) -> pd.DataFrame:
    """Every feature per epoch from the definitions, by pandas group-bys."""
    nat = res.native[res.native["segment_id"] >= 0]
    a = nat[["x_g", "y_g", "z_g"]].to_numpy()
    t = nat["timestamp_ms"].to_numpy()
    seg = nat["segment_id"].to_numpy()
    vm = pd.Series(np.linalg.norm(a, axis=1))
    k = pd.Series(t // epoch_ms * epoch_ms)
    out = {
        "vector_magnitude_native_5hz": vm.groupby(k).mean(),
        "mad_native_5hz": vm.groupby(k).agg(
            lambda v: 1000 * np.mean(np.abs(v - v.mean())) if len(v) > 1 else np.nan
        ),
        "enmo_native_5hz": vm.groupby(k).agg(
            lambda v: 1000 * np.mean(np.clip(v - 1, 0, None))
        ),
    }
    pair = seg[1:] == seg[:-1]
    dt = np.diff(t)
    period = 1000 / res.segments["nominal_hz"].to_numpy()[seg[1:]]
    normal = pair & (dt >= 0.75 * period) & (dt <= 1.25 * period)
    step = np.linalg.norm(np.diff(a, axis=0), axis=1)
    for name, keep in (
        ("jerk_native_5hz", normal),
        ("jerk_all_pairs_native_5hz", pair),
    ):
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
    lamp = pair & (dt < 500)
    keys = pd.Series(t[1:][lamp] // epoch_ms * epoch_ms)
    out["jerk_lamp_native_5hz"] = (
        pd.Series(step[lamp] / (dt[lamp] / 1000)).groupby(keys).mean()
    )
    # MAD has no value in an epoch with a reading of a known other rate.
    rate = res.segments["nominal_hz"].to_numpy()[seg]
    refused = set(k[(rate < 4.5) | (rate > 5.5)])
    mad = out["mad_native_5hz"]
    out["mad_native_5hz"] = mad[~mad.index.isin(refused)]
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


@pytest.mark.parametrize("epoch_ms", [5_000, 6_000, 10_000])
@pytest.mark.parametrize("rate", [5, 50])
def test_matches_independent_reference(rate, epoch_ms):
    f, _, res = run(mixed(rate), window=(T0, T0 + 90_000), epoch_ms=epoch_ms)
    assert (res.native["value_source"] == "unresolved").sum() == 1
    assert res.native["is_ambiguous_zero"].sum() == 1
    assert len(res.segments) == 3  # the gap and the conflict split
    assert_matches(f, reference(res, epoch_ms))
    # The magnitude features use the same readings: every eligible one.
    n_used = wide(f, "n_used")
    same = [
        "vector_magnitude_native_5hz",
        "enmo_native_5hz",
        *(["mad_native_5hz"] if rate == 5 else []),
    ]
    assert n_used[same].nunique(axis=1).eq(1).all()
    assert (
        n_used["vector_magnitude_native_5hz"].sum()
        == (res.native["segment_id"] >= 0).sum()
    )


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
    assert (v[list(JERKS)] == 0).all(axis=None)
    np.testing.assert_allclose(v["vector_magnitude_native_5hz"], vm, rtol=1e-14)
    np.testing.assert_allclose(v["enmo_native_5hz"], max(vm - 1, 0) * 1000, atol=1e-9)
    # An observed zero is a value, not a missing one.
    if rate == 5:
        assert v["mad_native_5hz"].notna().all() and v["mad_native_5hz"].max() < 1e-9
        assert (by_id(f)["availability"] == "available").all()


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
    # whole periods of each 10 s epoch; 1.3 Hz sampled at 5 Hz visits 50
    # phases, so sample means are close to the continuous ones.
    amp, f_hz = 0.3, 1.3
    t = regular(rate, 30)
    f, *_ = run(rows(t, bounce(t, f_hz, amp)), window=(T0, T0 + 30_000))
    v = wide(f)
    if rate == 100:  # near the continuous limit: ENMO = A / pi
        np.testing.assert_allclose(v["enmo_native_5hz"], 1000 * amp / np.pi, rtol=1e-3)
    else:  # ENMO = MAD / 2 when the epoch mean VM is 1 g
        np.testing.assert_allclose(
            v["enmo_native_5hz"], v["mad_native_5hz"] / 2, rtol=1e-9
        )
        np.testing.assert_allclose(v["mad_native_5hz"], 2000 * amp / np.pi, rtol=5e-3)
    # Jerk: 4 f A H(f, fs), H = sinc(f / fs), the phase average.
    h = np.sinc(f_hz / rate)
    np.testing.assert_allclose(v["jerk_native_5hz"], 4 * f_hz * amp * h, rtol=0.01)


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
    np.testing.assert_allclose(v["jerk_native_5hz"], expected, rtol=1e-12, atol=1e-15)
    # Over the 10 s of the turn: pi / 20 g/s up to the chord (0.157073).
    pair_ms = wide(f, "pair_ms")["jerk_native_5hz"]
    assert pair_ms.sum() == 149 * 200
    assert (v["jerk_native_5hz"] * pair_ms / 1000).sum() / 10 == pytest.approx(
        np.pi / 20, rel=5e-5
    )
    for name in ("mad_native_5hz", "enmo_native_5hz"):
        assert v[name].dropna().abs().max() < 1e-9, name


@pytest.mark.parametrize("rate", RATES)
def test_horizontal_circle(rate):
    # a = (A cos wt, A sin wt, 1): |a| constant, so every VM feature reads
    # no movement; |delta a| = 2 A sin(pi f / fs) per step, so jerk is
    # 2 pi f A sinc(f / fs) exactly.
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
    np.testing.assert_allclose(v["vector_magnitude_native_5hz"], vm, rtol=1e-12)
    np.testing.assert_allclose(v["enmo_native_5hz"], 1000 * (vm - 1), rtol=1e-9)
    if rate == 5:
        assert v["mad_native_5hz"].max() < 1e-6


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
@pytest.mark.parametrize("u", [(1, 0, 1), (1, 1, 1)], ids=["45deg", "diagonal"])
def test_rotation_invariance(rate, u):
    # The same motion with the device turned: no feature depends on the axes.
    rot = rotation_to(u)
    assert np.allclose(rot @ rot.T, np.eye(3)) and np.isclose(np.linalg.det(rot), 1)
    assert np.allclose(rot @ [0, 0, 1], np.asarray(u) / np.linalg.norm(u))
    t = regular(rate, 40)
    xyz = bounce(t)
    window = (T0, T0 + 40_000)
    base = wide(run(rows(t, xyz), window=window)[0])
    turned = wide(run(rows(t, xyz @ rot.T), window=window)[0])
    np.testing.assert_allclose(turned, base, rtol=1e-9)


def test_signed_axis_permutations():
    # The 48 signed axis permutations leave every feature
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
    t = regular(5, 30)
    xyz = walk(t)
    window = (T0, T0 + 30_000)
    in_g = wide(run(rows(t, xyz), window=window)[0])
    other = wide(run(rows(t, xyz * scale, unit=unit), window=window)[0])
    np.testing.assert_allclose(other, in_g, rtol=1e-12, atol=1e-12)


# ------------------------------------------------------ 7 rate sensitivity


def test_mad_noise_floor():
    # A still device with white noise of SD sigma per axis: VM is about
    # 1 + noise_z, so MAD reads sigma sqrt(2 / pi). Tolerance: 4 SD over seeds.
    sigma = 0.01
    t = regular(5, 90)
    noise = np.random.default_rng(5).normal(0, sigma, (t.size, 3))
    f, *_ = run(rows(t, noise + [0, 0, 1]), window=(T0, T0 + 90_000))
    floor = 1000 * sigma * math.sqrt(2 / math.pi)
    assert wide(f)["mad_native_5hz"].mean() == pytest.approx(floor, rel=0.1)


def test_enmo_weighs_readings_not_time():
    # Every 10 s epoch: 5 s still at 50 Hz, then 5 s of 1.3 Hz motion at 5 Hz.
    # The 250 still rows dominate the 25 moving ones. MAD refuses the epoch.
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
    for start in (T0 + 10_000, T0 + 20_000):
        m = (t >= start) & (t < start + 10_000)
        excess = 1000 * np.maximum(z[m] - 1, 0)
        timed = np.average(excess, weights=np.where(moving[m], 200.0, 20.0))
        enmo = cell(f, "enmo_native_5hz", start, "value")
        assert enmo == pytest.approx(excess.mean(), rel=1e-12)
        assert enmo < 0.5 * timed
        assert cell(f, "mad_native_5hz", start, "reason") == "rate_not_supported"


@pytest.mark.parametrize(
    "still, moved, mad", [(25, 25, 100), (35, 15, 84), (30, 20, 96)]
)
def test_mad_weighs_readings_not_time(still, moved, mad):
    # Two states of equal duration, 1.0 g for 5 s and 1.2 g for 5 s, with
    # these reading counts. MAD = 1000 x 2 p (1 - p) x 0.2 with p the share of
    # readings in one state: 100, 84 and 96 mg. Time weights would give 100
    # each time. Nothing is resampled to even out the counts.
    t = np.r_[
        T0 + np.linspace(0, 4_900, still).round(),
        T0 + 5_000 + np.linspace(0, 4_900, moved).round(),
    ].astype(np.int64)
    # Whole epochs at 5 Hz around it establish the rate.
    around = [regular(5, 60, T0 - 60_000), t, regular(5, 60, T0 + 10_000)]
    z = [np.ones(300), np.r_[np.ones(still), np.full(moved, 1.2)], np.ones(300)]
    xyz = np.column_stack([np.zeros((600 + t.size, 2)), np.concatenate(z)])
    f, q, _ = run(rows(np.concatenate(around), xyz), window=(T0 - 60_000, T0 + 70_000))
    assert cell(f, "mad_native_5hz", T0, "value") == pytest.approx(mad, abs=1e-9)
    assert cell(f, "mad_native_5hz", T0, "n_used") == still + moved == 50
    # The value does not depend on the occupancy that eligibility looks at.
    slots = q.epochs.set_index("epoch_start_ms").loc[T0]
    bins = np.unique(t // 200).size
    assert slots["n_slots_occupied"] == bins and slots["n_slot_collisions"] == 50 - bins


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
    v, ms = wide(f)["jerk_native_5hz"], wide(f, "pair_ms")["jerk_native_5hz"]
    whole = (v * ms).sum() / ms.sum()  # additive numerators (section 21)
    assert whole == pytest.approx(4 / math.sqrt(math.pi) * sigma * rate, rel=0.1)


# ------------------------------------------------------- 8 missing data


def test_a_reading_stays_in_its_own_epoch():
    # The reading stamped 9.96 s is nearest to 10.0 s and stays before it.
    t = regular(5, 30)
    t[t == T0 + 10_000] = T0 + 9_960
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 30_000))
    n = wide(f, "n_used")
    for name in MAGNITUDES:
        assert n[name].tolist() == [51, 49, 50]


def test_a_lost_reading_changes_its_epoch_only():
    full = regular(5, 60)
    t = full[full != T0 + 30_200]
    window = (T0, T0 + 60_000)
    v, v0 = (wide(run(rows(x, walk(x)), window=window)[0]) for x in (t, full))
    other = v.index != T0 + 30_000
    pd.testing.assert_frame_equal(v[other], v0[other], check_exact=True)
    vm = np.linalg.norm(walk(t[t // 10_000 == (T0 + 30_000) // 10_000]), axis=1)
    mad = 1000 * np.mean(np.abs(vm - vm.mean()))
    assert v.loc[T0 + 30_000, "mad_native_5hz"] == pytest.approx(mad, rel=1e-12)
    # On its own the lost reading's bin is empty: no value, never zero.
    f, *_ = run(rows(t, walk(t)), window=window, epoch_ms=200)
    for name in NAMES:
        assert_na(f, name, T0 + 30_200, "no_rows")


# ------------------------------------------------- 9 short and long gaps
def test_one_second_hole_is_one_segment():
    # Readings at 29.8 s and 30.8 s, 1.000 s apart: one segment. The 1 s pair
    # is neither normal nor a LAMP pair but enters the all-pairs sensitivity.
    t = regular(5, 60)
    t = t[(t <= T0 + 29_800) | (t >= T0 + 30_800)]
    f, _, res = run(rows(t, walk(t)), window=(T0, T0 + 60_000))
    assert len(res.segments) == 1
    assert_matches(f, reference(res, 10_000))
    n = wide(f, "n_used").sum()
    assert (n["jerk_all_pairs_native_5hz"], n["jerk_native_5hz"]) == (
        t.size - 1,
        t.size - 2,
    )
    assert n["jerk_lamp_native_5hz"] == t.size - 2


def test_no_pair_across_a_split():
    # A 1.001 s gap splits the segment.
    t = np.r_[regular(5, 30), regular(5, 30, T0 + 30_801)]
    f, _, res = run(rows(t, walk(t)), window=(T0, T0 + 61_000))
    assert res.segments["split_reason"].astype(str).tolist() == ["start", "gap_gt_max"]
    assert_matches(f, reference(res, 10_000))
    assert wide(f, "n_used")["jerk_all_pairs_native_5hz"].sum() == len(t) - 2


@pytest.mark.parametrize("chunk", [None, 32, 110])
def test_many_short_segments(monkeypatch, chunk):
    # Segments of 1-90 readings split by 2 s gaps. The table must equal the
    # reference and be bit-identical across chunk sizes.
    lengths = (1, 2, 5, 29, 30, 31, 35, 72, 73, 74, 90, 3, 30, 74)
    starts = np.cumsum(np.r_[0, np.add(lengths[:-1], 10)]) * 200
    t = np.concatenate(
        [regular(5, n / 5, T0 + a) for n, a in zip(lengths, starts, strict=True)]
    )
    window = (T0, T0 + 140_000)
    whole, _, res = run(rows(t, walk(t)), window=window)
    assert len(res.segments) == len(lengths)
    assert_matches(whole, reference(res, 10_000))
    if chunk is not None:
        monkeypatch.setattr(QUALITY, "CHUNK_ROWS", chunk)
        parts, *_ = run(rows(t, walk(t)), window=window)
        assert parts.epochs.equals(whole.epochs)


def test_single_reading_epoch():
    # 51 readings: the epoch [10 s, 20 s) holds one.
    t = regular(5, 10.2)
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 20_000))
    e = T0 + 10_000
    assert_na(f, "mad_native_5hz", e, "too_few_samples")
    assert cell(f, "mad_native_5hz", e, "n_used") == 1
    assert status(f, "enmo_native_5hz", e) == ("available", None)
    assert status(f, "jerk_native_5hz", e) == ("available", None)
    assert cell(f, "jerk_native_5hz", e, "n_used") == 1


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
    f, _, res = run(
        pd.concat([rows(t, xyz), extra], ignore_index=True), window=(T0, T0 + 30_000)
    )
    nat = res.native.set_index("timestamp_ms")
    assert nat.loc[t[20], "value_source"] == "observed"
    assert nat.loc[t[40], "value_source"] == "unresolved"
    assert nat.loc[t[40], "invalid_reason"] == "source_ambiguous"
    assert np.isnan(nat.loc[t[40], "x_g"])
    assert list(res.segments["split_reason"].astype(str))[1] == "source_boundary"
    vm = np.linalg.norm(np.delete(xyz[:50], 40, axis=0), axis=1)
    assert cell(f, "vector_magnitude_native_5hz", T0, "value") == pytest.approx(
        vm.mean(), rel=1e-12
    )
    assert cell(f, "vector_magnitude_native_5hz", T0, "n_used") == 49
    assert cell(f, "mad_native_5hz", T0, "n_used") == 49
    for name in JERKS:  # 49 pairs less the two that touch the conflict row
        assert cell(f, name, T0, "n_used") == 47
        assert cell(f, name, T0, "pair_ms") == 47 * 200


def test_isolated_conflict_splits_and_stays_missing():
    # One same-ms conflict at 60 s of a 120 s 5 Hz record keeps its
    # diagnostics, splits the segment (source_boundary) and gives no value.
    t = regular(5, 120)
    xyz = walk(t)
    df = pd.concat([rows(t, xyz), rows(t[[300]], xyz[[300]] + [0.05, 0, 0])])
    f, q, res = run(df, window=(T0, T0 + 120_000))
    row = res.native.iloc[300]
    assert row["invalid_reason"] == "source_ambiguous" and row["n_merged"] == 2
    assert row["merge_spread_g"] == pytest.approx(0.05, rel=1e-6)
    assert (res.native["segment_id"] >= 0).sum() == 599
    assert res.segments["split_reason"].astype(str).tolist()[1] == "source_boundary"
    assert q.epochs["n_invalid_source_ambiguous"].sum() == 1
    assert cell(f, "mad_native_5hz", T0 + 60_000, "n_used") == 49


# ------------------------------------------------------- 11 ambiguous zero
def test_ambiguous_zero_only():
    t = regular(5, 40)
    xyz = walk(t)
    zeros = (seconds(t) >= 9) & (seconds(t) < 21)
    xyz[zeros] = 0.0
    f, _, res = run(rows(t, xyz), window=(T0, T0 + 40_000))
    assert res.native["is_ambiguous_zero"].sum() == zeros.sum()
    for name in NAMES:
        assert_na(f, name, T0 + 10_000, "ambiguous_zero_only")
    # Inclusion (a separate run): the zeros are eligible values.
    incl = AccPreprocessConfig(exclude_ambiguous_zero=False)
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 40_000), config=incl)
    assert cell(f, "vector_magnitude_native_5hz", T0 + 10_000, "value") == 0.0
    assert status(f, "vector_magnitude_native_5hz", T0 + 10_000) == ("available", None)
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
    assert status(f, "vector_magnitude_native_5hz", e) == ("available", None)
    assert cell(f, "vector_magnitude_native_5hz", e, "value") == pytest.approx(
        math.hypot(0.1, 1)
    )
    assert_na(f, "mad_native_5hz", e, "too_few_samples")
    assert_na(f, "jerk_all_pairs_native_5hz", e, "no_pairs")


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
    f, _, res = run(df, window=(T0, T0 + 30_000))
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
        (50, [5.0], (0.998, 1.0), None, (499, 497)),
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
        assert cell(f, "vector_magnitude_native_5hz", T0, "value") == pytest.approx(
            vm[i], abs=5e-4
        )
        if rate == 5:
            assert cell(f, "mad_native_5hz", T0, "value") == pytest.approx(
                mad[i], abs=5e-3
            )
        assert cell(f, "enmo_native_5hz", T0, "value") == 0
        assert cell(f, "jerk_native_5hz", T0, "n_used") == pairs[i]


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
def test_no_pair_across_a_boundary(build):
    df, window, split = build()
    f, _, res = run(df, window=window)
    assert res.segments["split_reason"].astype(str).tolist() == ["start", split]
    assert_matches(f, reference(res, 10_000))
    n = wide(f, "n_used").sum()
    # No pair across: one pair fewer than eligible rows in each segment.
    assert n["jerk_all_pairs_native_5hz"] == (res.segments["n_native"] - 1).sum()


# ------------------------------------------------------------ 13 rate classes
def test_rate_unknown():
    # Ten samples, no rate: native magnitudes and all-pairs jerk exist.
    t = regular(5, 2, T0 + 20_000)
    f, _, res = run(rows(t, walk(t)), window=(T0, T0 + 40_000))
    assert res.runs["rate_source"].astype(str).tolist() == ["none"]
    e = T0 + 20_000
    assert_na(f, "jerk_native_5hz", e, "rate_unknown")
    assert status(f, "jerk_all_pairs_native_5hz", e) == ("available", None)
    assert cell(f, "jerk_all_pairs_native_5hz", e, "n_used") == 9
    for name in ("vector_magnitude_native_5hz", "mad_native_5hz", "enmo_native_5hz"):
        assert status(f, name, e) == ("available", None)


@pytest.mark.parametrize(
    "rate, supported", [(4, False), (4.6, True), (5, True), (10, False), (50, False)]
)
def test_mad_is_not_defined_at_other_rates(rate, supported):
    # MAD weighs readings, so its value belongs to one sampling density. A
    # known rate outside 4.5-5.5 Hz gives a reason, not a number and not a
    # downsampled one. VM and ENMO keep their per-reading definition.
    t = regular(rate, 60)
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 60_000))
    for start in wide(f).index:
        if supported:
            assert status(f, "mad_native_5hz", start) == ("available", None)
        else:
            assert_na(f, "mad_native_5hz", start, "rate_not_supported")
            assert cell(f, "mad_native_5hz", start, "n_used") == 0
        for name in (
            "vector_magnitude_native_5hz",
            "enmo_native_5hz",
            "jerk_all_pairs_native_5hz",
        ):
            assert status(f, name, start) == ("available", None)


def test_mad_in_a_mixed_rate_epoch():
    # 5 Hz up to 65 s, 10 Hz after: the shared epoch has no MAD either.
    slow = regular(5, 65)
    t = np.r_[slow, regular(10, 65, int(slow[-1]) + 200)]
    f, _, res = run(rows(t, walk(t)), window=(T0, T0 + 130_000))
    assert res.segments["nominal_hz"].tolist() == [5, 10]
    ok = wide(f)["mad_native_5hz"].notna()
    assert ok.tolist() == [True] * 6 + [False] * 7
    assert_na(f, "mad_native_5hz", T0 + 60_000, "rate_not_supported")
    assert wide(f)["vector_magnitude_native_5hz"].notna().all()


def test_rate_uncertain_is_limited():
    # A 2 s burst between binned runs borrows its rate (level 4).
    t = np.r_[regular(5, 60), regular(5, 2, T0 + 70_000), regular(5, 60, T0 + 82_000)]
    f, _, res = run(rows(t, walk(t)), window=(T0, T0 + 142_000))
    assert res.runs["rate_source"].astype(str).tolist()[1] == "neighbour_segment"
    e = T0 + 70_000
    assert status(f, "jerk_native_5hz", e) == ("limited", "rate_uncertain")
    assert status(f, "jerk_all_pairs_native_5hz", e) == ("available", None)  # F8
    assert status(f, "vector_magnitude_native_5hz", e) == ("available", None)
    assert status(f, "mad_native_5hz", e) == ("available", None)


def test_rate_uncertain_needs_a_used_input():
    # Epoch [60 s, 70 s): a binned segment to 62 s, then (a 1.4 s gap) a
    # 17-interval burst with every other sample lost and a 1 s hole, which
    # borrows its rate. Its pairs are 400 ms (2P) or longer, never normal.
    burst = T0 + np.r_[63_400 + 400 * np.arange(15), 70_000, 70_400, 70_800]
    t = np.r_[regular(5, 62.2), burst, regular(5, 60, T0 + 72_000)]
    f, _, res = run(rows(t, walk(t)), window=(T0, T0 + 132_000))
    assert res.runs["rate_source"].astype(str).tolist() == [
        "run",
        "neighbour_segment",
        "run",
    ]
    e = T0 + 60_000
    # No normal pair of the burst: the jerk is not rate_uncertain.
    assert status(f, "jerk_native_5hz", e) == ("available", None)
    assert cell(f, "jerk_all_pairs_native_5hz", e, "n_used") == 11 + 14


# ------------------------------------------------- 14 empty and partial epochs
def test_empty_epochs_are_no_rows():
    t = np.r_[regular(5, 10), regular(5, 10, T0 + 35_000)]
    f, *_ = run(rows(t, walk(t)), window=(T0, T0 + 45_000))
    for name in NAMES:
        for start in (T0 + 10_000, T0 + 20_000):
            assert_na(f, name, start, "no_rows")
            assert cell(f, name, start, "n_used") == 0


def test_features_md_coverage_example():
    # Runs the coverage example of features.md (Relation to the quality
    # tables) as written. 60 s at 5 Hz with dropouts of 7 s (12-19 s) and
    # 9 s (41-50 s) and a 0.6 s hole (35.0-35.6 s): native ENMO is
    # available in every epoch; only the joined quality shows coverage.
    t = regular(5, 60)
    s = seconds(t)
    drop = ((s >= 12) & (s < 19)) | ((s > 35.1) & (s < 35.5)) | ((s >= 41) & (s < 50))
    _, q, res = run(rows(t[~drop], walk(t[~drop])), window=(T0, T0 + 60_000))
    # The example documents acc_intensity_features, whose names carry the rate.
    f = acc_intensity_features(res, q.report)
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
    columns += ["eligible_completeness", "slot_occupancy"]
    for start, availability, n, *shares in table:
        row = got.loc[T0 + int(start) * 1000, columns].tolist()
        assert row[:2] == [availability, int(n)]
        assert row[2:] == pytest.approx([float(x) for x in shares], abs=0.005)


# ------------------------------------------------------- 18 chunk invariance
@pytest.mark.parametrize("chunk", [32, 110, 260])
@pytest.mark.parametrize("epoch_ms", [5_000, 6_000, 10_000])
@pytest.mark.parametrize("rate", [5, 50])
def test_chunk_invariance(monkeypatch, rate, epoch_ms, chunk):
    # Chunks of 32 rows hold one epoch each; 110 and 260 rows hold several. Chunk
    # boundaries fall inside segments; the table must be bit-identical.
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
    assert cell(parts, "jerk_native_5hz", T0 + 5_000, "n_used") == 24
    assert cell(parts, "jerk_native_5hz", T0, "n_used") == 23


# --------------------------------------------------- 20 provenance mismatch
@pytest.fixture(scope="module")
def two_runs():
    """Two runs of equal shape (rows, segments) and other values."""
    t = regular(5, 60)
    out = []
    for scale in (1.0, 1.1):
        res = preprocess(rows(t, walk(t) * scale), window=(T0, T0 + 60_000))
        out.append((res, quality_tables(res)))
    assert len(out[0][0].native) == len(out[1][0].native)
    return out


def test_refuses_inputs_of_another_run(two_runs):
    (a, qa), (b, qb) = two_runs
    mixed_up = dataclasses.replace(a, segments=b.segments)
    with pytest.raises(ValueError, match="not from one preprocess run"):
        acc_intensity_features(mixed_up, qa.report)
    with pytest.raises(ValueError, match="differs"):
        acc_intensity_features(a, qb.report)
    with pytest.raises(ValueError, match="no run identity"):
        acc_intensity_features(a, {k: v for k, v in qa.report.items() if k != "run_id"})
    native = a.native.copy()
    native.attrs = {}
    with pytest.raises(ValueError, match="no run identity"):
        acc_intensity_features(dataclasses.replace(a, native=native), qa.report)


def test_refuses_restamped_tables_with_equal_row_counts(two_runs):
    # Tables of another run given this run's stamp (a file mix-up): equal
    # row counts never pass; the structure checks refuse them.
    (a, qa), _ = two_runs
    t = regular(5, 60)
    xyz = walk(t)
    xyz[100] = 0.0  # one excluded zero: same rows, other segment counts
    b = preprocess(rows(t, xyz), window=(T0, T0 + 60_000))
    assert len(b.native) == len(a.native)
    native = b.native.copy()
    native.attrs = dict(a.native.attrs)
    with pytest.raises(ValueError, match="do not belong together"):
        acc_intensity_features(dataclasses.replace(a, native=native), qa.report)
    # A report whose row count was edited keeps its run id; features (which
    # run no count pass of their own) still refuse it.
    report = copy.deepcopy(a.report)
    report["native"]["n_ms"] += 1
    with pytest.raises(ValueError, match="do not belong together"):
        acc_intensity_features(dataclasses.replace(a, report=report), qa.report)


def test_refuses_an_edited_quality_report(two_runs):
    (a, qa), _ = two_runs
    edited = {**qa.report, "epoch_ms": 5_000}  # hash no longer matches
    with pytest.raises(ValueError, match="quality_config_hash"):
        acc_intensity_features(a, edited)
    with pytest.raises(ValueError, match="epoch_ms"):
        acc_intensity_features(a, {**qa.report, "epoch_ms": 250})
    no_hash = {k: v for k, v in qa.report.items() if k != "quality_config_hash"}
    with pytest.raises(ValueError, match="quality_config_hash"):
        acc_intensity_features(a, no_hash)


@pytest.mark.parametrize("key", ["tz_name", "expected_rate_hz"])
def test_refuses_a_quality_report_without_a_setting(two_runs, key):
    (a, qa), _ = two_runs
    report = {k: v for k, v in qa.report.items() if k != key}
    with pytest.raises(ValueError, match=f"has no '{key}'"):
        acc_intensity_features(a, report)


def test_refuses_missing_columns_and_results(two_runs):
    (a, qa), _ = two_runs
    native = a.native.drop(columns="segment_id")
    with pytest.raises(ValueError, match="native table has no .*segment_id"):
        acc_intensity_features(dataclasses.replace(a, native=native), qa.report)
    with pytest.raises(TypeError, match="quality_report must be a mapping"):
        acc_intensity_features(a, qa)


def write_inputs(tmp_path, res) -> dict[str, Path]:
    paths = {}
    for key in ("native", "runs", "segments"):
        paths[key] = tmp_path / f"{key}.parquet"
        write_table(getattr(res, key), paths[key], f"acc_{key}", res.report)
    return paths


def test_file_mode_and_join_keys(tmp_path, two_runs):
    # File mode equals memory mode: test_file_mode_equals_memory_mode.
    (a, qa), (_, qb) = two_runs
    q5 = quality_tables(a, epoch_ms=5_000)
    for tag, q in (("q10", qa), ("q5", q5), ("qb", qb)):
        write_table(
            q.epochs, tmp_path / f"{tag}.parquet", "acc_quality_epoch", q.report
        )
    footer = read_table_metadata(tmp_path / "q10.parquet")
    in_memory = acc_intensity_features(a, footer)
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
    other = quality_tables(a, tz_name="UTC")
    with pytest.raises(ValueError, match="quality_config_hash differs"):
        check_same_run(
            {"features": f_footer, "quality": other.report},
            {"features": None, "quality": None},
            JOIN_KEYS,
        )
    no_epoch = {k: v for k, v in f_footer.items() if k != "epoch_ms"}
    with pytest.raises(ValueError, match="epoch_ms"):
        check_same_run({"features": no_epoch, "quality": footer}, names, JOIN_KEYS)


def test_file_mode_equals_memory_mode(tmp_path):
    # Gaps, a same-ms conflict, a zero and three segments.
    res = preprocess(mixed(5), window=(T0, T0 + 90_000))
    q = quality_tables(res, epoch_ms=6_000)
    write_table(q.epochs, tmp_path / "q.parquet", "acc_quality_epoch", q.report)
    paths = write_inputs(tmp_path, res)
    pre = read_preprocess_outputs(paths, native_columns=FEATURE_NATIVE_COLUMNS)
    footer = read_table_metadata(tmp_path / "q.parquet")
    from_files = acc_intensity_features(pre, footer)
    in_memory = acc_intensity_features(res, q.report)
    assert from_files.epochs.equals(in_memory.epochs)
    assert from_files.report == in_memory.report
    with pytest.raises(ValueError, match="5 Hz grid is retired"):
        read_preprocess_outputs({**paths, "grid": tmp_path / "grid.parquet"})


def test_outputs_of_the_grid_version_are_refused(two_runs):
    # A self-consistent result of an older code version: its identity holds,
    # and it may rest on another definition.
    from cortex2_engine.accelerometer.pipeline import run_identity

    (a, qa), _ = two_runs
    report = {**a.report, "code_version": "acc-1.5"}
    report["run_id"] = run_identity(report)
    old = dataclasses.replace(a, report=report)
    with pytest.raises(ValueError, match="made by acc-1.5"):
        acc_intensity_features(old, qa.report)
    with pytest.raises(ValueError, match="made by acc-1.5"):
        quality_tables(old)


# ------------------------------------------------------------------ 21 epochs
@pytest.mark.parametrize("rate", [5, 50])
def test_epoch_lengths(rate):
    # The same data at 5 and 10 s: counts and additive numerators (value x
    # n_used for means, value x pair_ms for jerk) of two 5 s epochs give
    # the 10 s value exactly; MAD is recomputed, not
    # aggregated (a 0.3 g step between the halves moves them).
    t = regular(rate, 60)
    xyz = walk(t) + np.outer(seconds(t) % 10 >= 5, [0.0, 0.0, 0.3])
    window = (T0, T0 + 60_000)
    tables = {
        e: run(rows(t, xyz), window=window, epoch_ms=e)[0] for e in (5_000, 10_000)
    }
    five, ten = tables[5_000], tables[10_000]
    half = (wide(five, "n_used").index - T0) // 10_000 * 10_000 + T0
    for column in ("n_used", "pair_ms"):
        summed = wide(five, column).astype(float).groupby(half).sum(min_count=1)
        pd.testing.assert_frame_equal(summed, wide(ten, column).astype(float))
    v5, v10 = wide(five), wide(ten)
    weight = wide(five, "n_used").astype(float)
    weight[list(JERKS)] = wide(five, "pair_ms")[list(JERKS)].astype(float)
    pooled = (v5 * weight).groupby(half).sum() / weight.groupby(half).sum()
    for name in (
        "vector_magnitude_native_5hz",
        "enmo_native_5hz",
        "jerk_lamp_native_5hz",
        *JERKS,
    ):
        ok = v10[name].notna()
        np.testing.assert_allclose(
            pooled.loc[ok, name], v10.loc[ok, name], rtol=1e-12, err_msg=name
        )
    if rate == 5:
        assert not np.allclose(
            pooled["mad_native_5hz"], v10["mad_native_5hz"], rtol=1e-6
        )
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
    f, _, res = run(rows(t, xyz), window=(T0, T0 + 10_000))
    step = np.abs(np.diff(xyz[:, 0]))
    dt = np.diff(t)
    period = 1000 / res.segments["nominal_hz"].iloc[0]
    normal = (dt >= 0.75 * period) & (dt <= 1.25 * period)
    assert normal.all() == (jitter == "alternating")
    for name, keep in (
        ("jerk_native_5hz", normal),
        ("jerk_all_pairs_native_5hz", slice(None)),
    ):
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
    assert wide(f, "n_used")["jerk_native_5hz"].sum() == t.size - 1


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
    assert cell(f, "jerk_native_5hz", T0, "value") == pytest.approx(truth, rel=0.05)
    assert cell(f, "jerk_all_pairs_native_5hz", T0, "value") == pytest.approx(
        truth, rel=1e-3
    )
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
    f, _, res = run(rows(t, xyz), window=(T0, T0 + 30_000), config=config)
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
    assert cell(f, "jerk_all_pairs_native_5hz", e, "value") == pytest.approx(
        truth, rel=1e-3
    )
    between = (np.diff(t) == 191) & (t[1:] // 10_000 * 10_000 == e)
    assert cell(f, "jerk_native_5hz", e, "n_used") == between.sum() == 50
    assert cell(f, "jerk_native_5hz", e, "value") == pytest.approx(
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
    np.testing.assert_allclose(wide(f)["enmo_native_5hz"], exact, atol=1e-9)


def test_enmo_truncates_per_sample():
    # z = 1 + 0.3 sin: per-sample truncation gives about A / pi = 95.5 mg;
    # truncating the epoch mean would give 0.
    t = regular(5, 30)
    xyz = bounce(t)
    f, *_ = run(rows(t, xyz), window=(T0, T0 + 30_000))
    vm = pd.Series(xyz[:, 2]).groupby(t // 10_000 * 10_000)
    per_sample = vm.agg(lambda v: 1000 * np.mean(np.maximum(v - 1, 0)))
    assert (vm.mean() - 1 <= 1e-12).all()  # epoch-level truncation: 0
    np.testing.assert_allclose(wide(f)["enmo_native_5hz"], per_sample, rtol=1e-12)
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
    np.testing.assert_array_equal(by.size(), n["jerk_all_pairs_native_5hz"])
    weighted = by[["acc_jerk", "dt"]].apply(
        lambda d: (d["acc_jerk"] * d["dt"]).sum() / d["dt"].sum()
    )
    np.testing.assert_allclose(weighted, v["jerk_all_pairs_native_5hz"], rtol=1e-12)
    # Epochs without the bridged pair: the LAMP pair-mean is the primary.
    normal = lc[lc["dt"] < 1.25 / rate].groupby("k")["acc_jerk"]
    np.testing.assert_array_equal(normal.size(), n["jerk_native_5hz"])
    same = [T0, T0 + 20_000]
    np.testing.assert_allclose(
        normal.mean()[same], v.loc[same, "jerk_native_5hz"], rtol=1e-12
    )
    assert (
        n.loc[T0 + 10_000, "jerk_all_pairs_native_5hz"]
        == n.loc[T0 + 10_000, "jerk_native_5hz"] + 1
    )


# -------------------------------------------------------- 25 schema and footer
def test_footer(monkeypatch):
    t = regular(5, 30)
    f, q, res = run(rows(t, walk(t)), window=(T0, T0 + 30_000))
    assert f.report["features"] == {
        name: {"unit": unit, "input": "native", "role": role}
        for name, unit, role in (
            ("jerk_lamp_native_5hz", "g/s", "historical"),
            ("jerk_native_5hz", "g/s", "primary"),
            ("vector_magnitude_native_5hz", "g", "primary"),
            ("jerk_all_pairs_native_5hz", "g/s", "sensitivity"),
            ("mad_native_5hz", "mg", "primary"),
            ("enmo_native_5hz", "mg", "primary"),
        )
    }
    assert f.report["feature_definitions_version"] == "3.0"
    assert f.report["feature_code_version"] == "accf-3.0"
    assert f.report["feature_constants"] == {
        "lamp_threshold_ms": 500,
        "jitter_tol_rel": 0.25,
        "mad_rate_min_hz": 4.5,
        "mad_rate_max_hz": 5.5,
    }
    assert f.report["epoch_ms"] == 10_000
    assert f.report["exclude_ambiguous_zero"] is True
    again = acc_intensity_features(res, q.report)
    assert again.report == f.report and again.epochs.equals(f.epochs)
    # Any constant or role change changes the hash.
    module = importlib.import_module("cortex2_engine.accelerometer.features")
    for name, value in (
        ("LAMP_THRESHOLD_MS", 501),
        ("MAD_RATE_MAX_HZ", 5.6),
        ("FEATURES", {**FEATURES, "mad_native_5hz": ("mg", "native", "secondary")}),
    ):
        with monkeypatch.context() as m:
            m.setattr(module, name, value)
            other = acc_intensity_features(res, q.report)
        assert other.report["feature_config_hash"] != f.report["feature_config_hash"]


def test_retired_selectors_are_refused(two_runs):
    # Never mapped to a native measure, alone or in a selection.
    (a, qa), _ = two_runs
    for name in (*RETIRED_FEATURES, "mad_50to5hz", "enmo_7.5to5hz"):
        for request in (name, ["enmo_native_5hz", name]):
            with pytest.raises(ValueError, match="retired.*interpolated"):
                acc_intensity_features(a, qa.report, features=request)
    with pytest.raises(TypeError, match="include_gap_filled"):
        acc_intensity_features(a, qa.report, include_gap_filled=True)


# ------------------------------------------------------------------ 26 memory
_MEMORY_CODE = textwrap.dedent(
    """
    import importlib, json, sys, tracemalloc
    import numpy as np, pandas as pd
    from cortex2_engine.accelerometer import (
        acc_intensity_features, preprocess, quality_tables)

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
    report = quality_tables(res, epoch_ms=epoch_ms).report
    del df, xyz, t
    tracemalloc.start()
    f = acc_intensity_features(res, report)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    size = int(f.epochs.memory_usage(deep=True).sum())
    print(json.dumps([len(res.native), len(f.epochs) // 6, peak, size]))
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
    259,200-epoch, about 1.6M-row sparse output; slow).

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
        acc_missingness,
        iter_lamp_jerk_pairs,
    )

    t = regular(5, 30)
    t[9] += 75
    t[12] += 300
    t = np.delete(t, 13)
    xyz = walk(t)
    _, q, res = run(rows(t, xyz))
    args = res, q.report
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
    occupied = q.epochs["n_slots_occupied"]
    assert (missing.n_slots_empty + occupied == q.epochs["n_slots_expected"]).all()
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
    _, q, _ = run(rows(t, walk(t)), window=(T0 - 10000, T0 + 40000))
    result = acc_missingness(q.epochs)
    assert list(result.state) == [
        "no_samples",
        "complete",
        "no_samples",
        "no_samples",
        "complete",
    ]
    assert result.empty_onset.tolist() == [False, False, True, False, False]
    assert result.slot_occupancy.tolist() == [0, 1, 0, 0, 1]
