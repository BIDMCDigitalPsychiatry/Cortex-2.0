"""Tests for the native table and signal segments (``pipeline.py``).

Every input is a small seeded synthetic signal built in memory; files go only
to ``tmp_path``. ``run`` traces every
native value to a delivered row and ``check`` asserts the shared invariants,
so each scenario below also tests them.
"""

from __future__ import annotations

import ast
import base64
import copy
import dataclasses
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from cortex2_engine.accelerometer import (
    AccPreprocessConfig,
    acc_intensity_features,
    bridges_missing,
    preprocess,
    quality_tables,
    sampling,
    timing,
)
from cortex2_engine.accelerometer import pipeline as pp
from cortex2_engine.accelerometer.sampling import (
    G_STANDARD,
    INVALID_REASONS,
    SAMPLING_CONSTANTS,
    VALUE_SOURCES,
)
from cortex2_engine.accelerometer.tables import (
    check_table,
    config_hash,
    read_table,
    read_table_metadata,
    write_table,
)
from cortex2_engine.canonical.schemas import load_schema

T0 = 1_700_000_400_000  # a multiple of 200 ms (and of 10 min)
DAY_MS = 86_400_000
AXES = ["x_g", "y_g", "z_g"]
SCHEMAS = {
    name: load_schema(name) for name in ("acc_native", "acc_segments", "acc_runs")
}
SOURCE_REASONS = ["multi_source", "source_ambiguous", "batch_timing"]


# ------------------------------------------------------------------- builders
def tone_xyz(t: np.ndarray, tones=((1.0, 0.3),)) -> np.ndarray:
    """x: the tones (Hz, g); y: 0.2 g; z: 1 g of gravity."""
    s = (t - T0) / 1000.0
    x = sum(amp * np.sin(2 * np.pi * f * s) for f, amp in tones)
    return np.column_stack((x, np.full(t.size, 0.2), np.ones(t.size)))


def rows(t, xyz=None, unit="g", **extra) -> pd.DataFrame:
    t = np.asarray(t, dtype=np.int64)
    xyz = tone_xyz(t) if xyz is None else xyz
    df = pd.DataFrame(
        {"timestamp_ms": t, "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}
    )
    if unit is not None:
        df["unit"] = unit
    return df.assign(**extra)


def times(rate, seconds=60.0, *, t0=T0, jitter=0.0, offset_ms=0.0, seed=0):
    """Sample times in whole ms; ``jitter`` is uniform, a share of the period."""
    period = 1000.0 / rate
    n = round(seconds * rate)
    noise = np.random.default_rng(seed).uniform(-jitter, jitter, n) * period
    return np.unique(np.round(t0 + offset_ms + np.arange(n) * period + noise)).astype(
        np.int64
    )


def run(df, config=None, **kwargs):
    res = preprocess(df, config, **kwargs)
    check(res)
    trace(df, res.native)
    return res


def trace(df, native) -> None:
    """Every native value is one delivered row at its own time, in g.

    The delivered rows are held in memory only. A documented unit conversion
    is the one change allowed, the same for the whole row.
    """
    delivered = {}
    for ms, *xyz in df[["timestamp_ms", "x", "y", "z"]].itertuples(index=False):
        delivered.setdefault(int(ms), []).append(np.array(xyz, dtype=float))
    known = native.dropna(subset=AXES)
    assert set(native["timestamp_ms"]) <= set(delivered)
    for ms, *xyz in known[["timestamp_ms", *AXES]].itertuples(index=False):
        assert any(
            np.allclose(row * scale, xyz, rtol=1e-12, atol=0)
            for row in delivered[ms]
            for scale in (1.0, 1 / G_STANDARD, 1e-3)
        ), ms


def check(res) -> None:
    """Asserts the schemas and the invariants of the three tables."""
    nat, seg = res.native, res.segments
    for name, table in (
        ("acc_native", nat),
        ("acc_segments", seg),
        ("acc_runs", res.runs),
    ):
        check_table(table, SCHEMAS[name])
    json.dumps(res.report, allow_nan=False)

    # Native: validity, eligibility, segments and merge provenance agree.
    assert (nat["is_valid"] == nat["invalid_reason"].isna()).all()
    zero, rep = nat["is_ambiguous_zero"], res.report
    eligible = nat["is_valid"] & ~(zero & rep["config"]["exclude_ambiguous_zero"])
    assert ((nat["segment_id"] >= 0) == eligible).all()  # shared eligibility check
    assert not zero[nat["n_merged"] > 1].any()
    assert rep["zero"]["n_ms"] == zero.sum()
    assert rep["zero"]["n_valid"] == (zero & nat["is_valid"]).sum()
    assert rep["native"]["n_valid"] == nat["is_valid"].sum()
    assert rep["native"]["n_feature_eligible"] == eligible.sum()
    assert np.isfinite(nat.loc[nat["is_valid"], AXES].to_numpy()).all()
    observed = nat["value_source"] == "observed"
    assert (nat.loc[~observed, "n_merged"] >= 2).all()
    assert (nat.loc[observed, "n_merged"] == 1).all()
    n_native = nat[eligible].groupby("segment_id").size()
    assert n_native.tolist() == seg["n_native"].tolist()
    # A segment never spans a row excluded for its source.
    excluded = nat.loc[nat["invalid_reason"].isin(SOURCE_REASONS), "timestamp_ms"]
    first = np.searchsorted(excluded.to_numpy(), seg["start_ms"].to_numpy())
    assert (first == np.searchsorted(excluded.to_numpy(), seg["end_ms"])).all()
    # No value is made: every row is a delivered millisecond.
    assert nat["timestamp_ms"].is_unique
    assert set(nat["value_source"].dropna()) <= set(VALUE_SOURCES)
    assert res.report["segments"]["n_segments"] == len(seg)


# ------------------------------------------------------------------- basics
@pytest.mark.parametrize(
    "dt_ms,expected", [(300, False), (301, True), (np.array([299, 300, 301]), None)]
)
def test_bridges_missing(dt_ms, expected):
    out = bridges_missing(dt_ms, 200.0, 1.5)
    if expected is None:
        assert out.tolist() == [False, False, True]
    else:
        assert out == expected


def test_vocabularies_and_constants():
    allowed = {name: s.get("allowed", {}) for name, s in SCHEMAS.items()}
    assert tuple(allowed["acc_native"]["value_source"]) == VALUE_SOURCES
    assert tuple(allowed["acc_native"]["invalid_reason"]) == INVALID_REASONS
    assert tuple(allowed["acc_segments"]["split_reason"]) == pp.SEGMENT_SPLITS
    assert dict(SAMPLING_CONSTANTS) == dict(pp.PREPROCESS_CONSTANTS)
    # Merged by name, so no name may be shared (one would silently win).
    own = {name.lower() for name in sampling._RECORDED_CONSTANTS}
    assert not own & timing.TIMING_CONSTANTS.keys()
    report = preprocess(rows(times(5))).report
    assert report["constants"] == pp.PREPROCESS_CONSTANTS
    assert report["config_hash"] == config_hash(
        {"config": AccPreprocessConfig().to_dict(), "constants": report["constants"]}
    )


@pytest.mark.parametrize(
    "module,constants",
    [
        (sampling, SAMPLING_CONSTANTS),
        (timing, SAMPLING_CONSTANTS),
    ],
    ids=["sampling", "timing"],
)
def test_every_provisional_constant_is_recorded(module, constants):
    # A threshold missing from the record would change outputs without
    # changing the configuration hash.
    source = inspect.getsource(module)
    names = re.findall(r"^([A-Z][A-Z0-9_]+) = .*\[PROVISIONAL", source, re.MULTILINE)
    assert len(names) >= 2
    for name in names:
        assert constants[name.lower()] == pytest.approx(getattr(module, name)), name
    json.dumps(dict(constants), allow_nan=False)


def test_report_constants_are_a_copy():
    # Editing one run's report changes neither the hash nor the behaviour of
    # the next run (the platform unit is read from the same constants).
    df = rows(times(5, 120), np.tile([0.0, 0.0, 1.0], (600, 1)), unit=None)
    meta = {"os_name": "ios"}
    first = preprocess(df, device_metadata=meta).report
    expected = copy.deepcopy(first)
    assert first["units"]["days"][0]["unit_source"] == "platform_confirmed"
    first["constants"]["platform_units"]["ios"] = "m_s2"
    first["constants"]["rate_bins_hz"] = [7.0]
    assert preprocess(df, device_metadata=meta).report == expected


# ------------------------------------------------------------------- rates
@pytest.mark.parametrize("jitter", [0.0, 0.1])
@pytest.mark.parametrize("rate", [5, 10, 20, 25, 50, 100])
def test_native_rates(rate, jitter):
    # At every rate the native table is the delivered rows, no more, no fewer.
    t = times(rate, jitter=jitter, seed=rate)
    res = run(rows(t))
    assert res.native["timestamp_ms"].tolist() == t.tolist()
    assert len(res.segments) == 1 and res.segments["nominal_hz"][0] == rate


@pytest.mark.parametrize("hz", [4.49, 4.5, 5.5, 5.51])
def test_declared_rate_of_a_short_record(hz):
    # Too few samples for a measured rate: the declared rate is the nominal.
    res = run(rows(times(5, 3)).assign(sampling_hz=hz))
    assert res.segments["nominal_hz"].tolist() == [hz]


@pytest.mark.parametrize(
    "t,nominal_hz",
    [
        (times(1000 / 60, 60, jitter=0.05), 1000 / 60),
        (times(1000 / 137, 120, jitter=0.05), 1000 / 137),
        # Halfway between the 5 and 10 Hz bins the moving label flips; a
        # steady unbinned rate is still one run and one segment.
        (
            T0 + np.r_[0, np.cumsum(np.repeat([149, 151, 149], 1200))],
            1000 / 149,
        ),
    ],
    ids=["16.7Hz", "7.3Hz", "6.7Hz"],
)
def test_off_bin_rates_are_one_run(t, nominal_hz):
    res = run(rows(t))
    seg = res.segments.iloc[0]
    assert len(res.segments) == len(res.runs) == 1
    assert res.runs["rate_fit"].iloc[0] == "off_bin"
    assert seg["nominal_hz"] == pytest.approx(nominal_hz, rel=0.01)
    assert len(res.native) == len(t)


@pytest.mark.parametrize("rate", [5, 10, 25, 50, 100])
@pytest.mark.parametrize("gap_ms", [1000, 1001])
def test_gap_rule(rate, gap_ms):
    first = times(rate)
    t = np.r_[first, times(rate, t0=int(first[-1]) + gap_ms)]
    res = run(rows(t))
    splits = ["start"] if gap_ms == 1000 else ["start", "gap_gt_max"]
    assert res.segments["split_reason"].tolist() == splits
    # A gap holds no row, whether or not it splits: missing, never zero.
    inside = res.native["timestamp_ms"].between(
        first[-1], first[-1] + gap_ms, "neither"
    )
    assert not inside.any() and len(res.native) == t.size


# ------------------------------------------------------------------- missing samples
def missing_per_interval(dt_ms, period_ms):
    """Samples missing in each interval: dt / P - 1, rounded half down.

    Exact for jitter up to P / 4; at least 1 exactly where ``bridges_missing``
    holds.
    """
    return np.maximum(np.ceil(np.asarray(dt_ms) / period_ms - 1.5), 0).astype(int)


def shortfall(res, rate=None) -> float:
    """Expected minus valid native samples over the segments with a rate, at
    their nominal rate or, if given, at the true ``rate``."""
    seg = res.segments.dropna(subset=["nominal_hz"])
    f = seg["nominal_hz"] if rate is None else rate
    covered_ms = seg["end_ms"] - seg["start_ms"] + 1000.0 / f
    return float((covered_ms * f / 1000 - seg["n_native"]).sum())


@pytest.mark.parametrize("period", [200, 40, 10])
def test_missing_count_ties(period):
    # 1.5 P is no missing sample and 2.5 P one: the half-way ties round down,
    # in line with bridges_missing (dt > 1.5 P).
    dt = period * np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    assert missing_per_interval(dt, period).tolist() == [0, 0, 1, 1, 2, 2]
    assert missing_per_interval(dt + 1, period).tolist() == [0, 1, 1, 2, 2, 3]
    for d in (dt, dt + 1):
        counted = missing_per_interval(d, period) > 0
        assert np.array_equal(counted, bridges_missing(d, float(period), 1.5))


def jittered(rate, seed, *, jitter_ms, keep=1.0):
    """60 s of nominal sample times plus uniform whole-ms jitter, with loss.

    Returns the delivered times and the number of samples lost.
    """
    period = 1000 // rate
    n = 60 * rate
    rng = np.random.default_rng([rate, seed])
    t = T0 + period * np.arange(n) + rng.integers(-jitter_ms, jitter_ms + 1, n)
    kept = rng.random(n) < keep
    kept[[0, -1]] = True
    return t[kept], int(n - kept.sum())


@pytest.mark.parametrize("rate", [5, 10, 25, 50, 100])
@pytest.mark.parametrize("seed", range(5))
def test_jitter_up_to_a_quarter_period_is_never_missing(rate, seed):
    # J = floor(P / 4): adjacent samples are at most P + 2 J <= 1.5 P apart,
    # so at the true period no interval bridges a missing sample, and the
    # shortfall at the true rate is within 2 J / P <= 0.5 of 0. Such jitter
    # puts about a quarter of the intervals off the period grid, so the run
    # is irregular and its nominal rate is the measured one, within 0.5 %.
    # At that rate an interval of exactly 1.5 P can bridge, so a few slots
    # can be gap-filled with nothing lost, and the stored shortfall carries
    # the rate error (known limit, docs/accelerometer/preprocessing.md,
    # section 7).
    t, _ = jittered(rate, seed, jitter_ms=1000 // rate // 4)
    res = run(rows(t))
    (nominal,) = res.segments["nominal_hz"]
    assert abs(nominal / rate - 1) <= 0.005
    assert not bridges_missing(np.diff(t), 1000 / rate, 1.5).any()
    assert abs(shortfall(res, rate)) <= 0.5


@pytest.mark.parametrize("rate", [5, 50, 100])
@pytest.mark.parametrize("seed", range(3))
def test_interval_count_equals_shortfall(rate, seed):
    # J < P / 4 at the nominal clock: an interval around k lost samples lies
    # strictly between (k + 0.5) P and (k + 1.5) P, so the per-interval
    # counts sum to the samples lost, and so does the rounded shortfall at
    # the true rate (the end jitter, at most 2 J, stays under P / 2). The
    # stored shortfall equals it while the run is binned; an irregular run
    # (here 5 and 100 Hz) carries its rate error into it.
    t, lost = jittered(rate, seed, jitter_ms=(1000 // rate - 1) // 4, keep=0.95)
    res = run(rows(t))
    assert len(res.segments) == 1 and lost > 0
    assert missing_per_interval(np.diff(t), 1000 / rate).sum() == lost
    assert abs(shortfall(res, rate) - lost) < 0.5
    if res.runs["rate_fit"].iloc[0] == "binned":
        assert shortfall(res) == shortfall(res, rate)


def _late(rng, n, period):
    """2 % of samples 0.5-0.95 P late, the rest within 1 ms."""
    late = rng.random(n) < 0.02
    return rng.uniform(-1, 1, n) + late * rng.uniform(0.5, 0.95, n) * period


def _stall(rng, n, period):
    """0.5 % of samples start a 2-4 sample stall that ends on time, the
    held samples arriving together max(3 ms, P / 4) apart."""
    e = rng.uniform(-1, 1, n)
    for i in np.flatnonzero(rng.random(n) < 0.005):
        k = int(rng.integers(2, 5))
        if i + k < n:
            e[i + 1 : i + k + 1] = (np.arange(1, k + 1) - k) * max(3, period / 4) + (
                np.arange(k, 0, -1) - 1
            ) * period
    return e


def _half_period(rng, n, period):
    """Uniform jitter up to +-P/2."""
    return rng.uniform(-0.5, 0.5, n) * period


@pytest.mark.parametrize("rate", [50, 100])
@pytest.mark.parametrize(
    "timing", [_half_period, _late, _stall], ids=["half_period_jitter", "late", "stall"]
)
@pytest.mark.parametrize("loss", [0.0, 0.01, 0.05])
def test_shortfall_is_jitter_invariant(rate, timing, loss):
    # Timing faults that break the per-interval count leave the shortfall at
    # the true rate within 2 samples of the samples lost, over 60 s. Late
    # delivery and stalls leave the run binned, so that is the stored
    # shortfall. Jitter up to +-P/2 makes the run irregular: its measured
    # rate enters the stored shortfall in full (known limit,
    # docs/accelerometer/preprocessing.md, section 7). Batch exclusion is off
    # so that every delivered sample counts.
    period = 1000 / rate
    n = 60 * rate
    rng = np.random.default_rng(rate)
    t = np.round(T0 + np.arange(n) * period + timing(rng, n, period))
    kept = rng.random(n) >= loss
    kept[[0, -1]] = True
    t = np.unique(t[kept]).astype(np.int64)
    res = run(rows(t), AccPreprocessConfig(exclude_batch=False))
    assert len(res.segments) == 1
    assert abs(shortfall(res, rate) - (n - t.size)) <= 2
    fit = res.runs["rate_fit"].astype(str).tolist()
    assert fit == ["irregular" if timing is _half_period else "binned"]
    if fit == ["binned"]:
        assert shortfall(res) == shortfall(res, rate)


def _empty():
    return rows(np.empty(0, dtype=np.int64), np.empty((0, 3)))


@pytest.mark.parametrize(
    "build,n_native",
    [
        (_empty, []),
        (lambda: rows([T0]), [1]),
        (lambda: rows(times(5), np.full((300, 3), np.nan)), []),
        (
            lambda: rows(
                times(5, 120), np.random.default_rng(0).normal(0, 1, (600, 3)), None
            ),
            [],
        ),
        (lambda: rows(np.r_[times(50), T0 + 61_010 + 20 * np.arange(5)]), [3000, 5]),
        (lambda: rows(np.r_[times(50), T0 + 61_200]), [3000, 1]),
    ],
    ids=["empty", "one_row", "all_nan", "unit_unknown", "fragment", "one_row_fragment"],
)
def test_degenerate_inputs(build, n_native):
    res = run(build(), window=(T0, T0 + DAY_MS))
    assert res.segments["n_native"].tolist() == n_native


def test_empty_input_needs_a_window():
    with pytest.raises(ValueError, match="explicit window"):
        preprocess(_empty())


def _segments_of(t) -> pd.DataFrame:
    return preprocess(rows(t)).segments


def _ends_moved(t: np.ndarray) -> np.ndarray:
    """``t`` with its first time 1 ms later and its last 1 ms earlier."""
    return t + np.r_[1, np.zeros(t.size - 2, dtype=np.int64), -1]


@pytest.mark.parametrize(
    "make",
    [
        lambda a: (a.native, _segments_of(times(5, t0=T0 + 3_600_000))),
        lambda a: (
            a.native,
            _segments_of(np.r_[times(5, 30), times(5, 30, t0=T0 + 40_000)]),
        ),
        lambda a: (a.native, _segments_of(times(50))),
        lambda a: (a.native, _segments_of(times(5) + 40)),
        lambda a: (a.native.drop(index=150).reset_index(drop=True), a.segments),
        lambda a: (a.native, a.segments.iloc[:0]),
        lambda a: (preprocess(rows(_ends_moved(times(5)))).native, a.segments),
    ],
    ids=[
        "time",
        "segmentation",
        "rate",
        "shifted",
        "row_removed",
        "no_segments",
        "boundary_moved",
    ],
)
def test_tables_from_different_calls_are_refused(make):
    own = preprocess(rows(times(5)))
    native, segments = make(own)

    def verify():
        pp.check_preprocess_outputs(
            dataclasses.replace(own, native=native, segments=segments)
        )

    if native.attrs != segments.attrs:  # two runs: the run id refuses first
        with pytest.raises(ValueError, match="not from one preprocess run"):
            verify()
        native, segments = native.copy(), segments.copy()
        native.attrs = segments.attrs = dict(own.native.attrs)  # a forged label
    with pytest.raises(ValueError, match="do not belong together"):
        verify()


# ------------------------------------------------------------------- validity
@pytest.mark.parametrize(
    "changed,xyz,reason",
    [
        ([151], (np.nan, 0.2, 1.0), "non_finite"),
        ([151, 152], (np.nan, 0.2, 1.0), "non_finite"),
        ([151], (16.0, 0.2, 1.0), None),  # at the range limit: valid
        # 1 s of zeros: valid, but left out of features one by one by
        # default; the 1,400 ms gap they leave splits (the gap rule, not
        # their duration).
        (range(151, 157), (0.0, 0.0, 0.0), None),
    ],
)
def test_value_invalid_rows_stay_missing_and_are_not_boundaries(changed, xyz, reason):
    df = rows(times(5))
    df.loc[list(changed), ["x", "y", "z"]] = xyz
    raw = df[["x", "y", "z"]].to_numpy(dtype=float)
    res = run(df)
    tau = T0 + 151 * 200
    native = res.native.set_index("timestamp_ms").loc[tau]
    np.testing.assert_array_equal(native[AXES].to_numpy(dtype=float), raw[151])
    assert native["invalid_reason"] == reason if reason else native["is_valid"]
    if len(changed) == 6:
        assert native["is_ambiguous_zero"] and native["segment_id"] == -1
        assert res.segments["split_reason"].tolist() == ["start", "gap_gt_max"]
        return
    assert len(res.segments) == 1  # a masked row alone is not a boundary
    # No value stands in for a masked row, and no other row moves.
    assert res.segments["n_native"][0] == len(df) - (len(changed) if reason else 0)
    keep = ~res.native["timestamp_ms"].isin(T0 + 200 * np.array(list(changed)))
    np.testing.assert_array_equal(
        res.native.loc[keep, AXES].to_numpy(), raw[keep.to_numpy()]
    )


@pytest.mark.parametrize("rate", [5, 50])
@pytest.mark.parametrize(
    "value,unit",
    [((0.3, -0.2, 0.95), "g"), ((0.0, 0.0, G_STANDARD), None), ((0.0, 0.0, 0.0), "g")],
)
def test_constant_signal(rate, value, unit):
    # A constant is never judged by how long it lasts; 120 s is longer than
    # any duration rule this package ever had. Every constant is valid. A
    # non-zero constant is eligible, also undeclared in m/s^2 (the unit is
    # detected from the constant). A constant zero is an ambiguous zero row by
    # row: by default not eligible (no segment); included, zeros as observed.
    t = times(rate, 120)
    df = rows(t, np.tile(value, (t.size, 1)), unit=unit)
    res = run(df)
    assert res.native["invalid_reason"].isna().all()
    if any(value):
        assert res.report["zero"]["n_ms"] == 0
        expected = np.asarray(value) / (G_STANDARD if unit is None else 1.0)
        np.testing.assert_allclose(
            res.native[AXES].to_numpy() - expected, 0, atol=1e-12
        )
    else:
        assert res.native["is_ambiguous_zero"].all()
        assert (res.native[AXES].to_numpy() == 0).all()
        assert len(res.segments) == 0
        assert res.report["zero"]["n_ms"] == res.report["zero"]["n_valid"] == t.size
        res = run(df, AccPreprocessConfig(exclude_ambiguous_zero=False))
        assert res.segments["n_native"].tolist() == [t.size]
        assert (res.native[AXES].to_numpy() == 0).all()


def _midnight_records():
    mid = (T0 // DAY_MS + 1) * DAY_MS
    t = times(5, 240, t0=mid - 120_000)
    xyz = tone_xyz(t)
    after = t >= mid
    xyz[after] *= G_STANDARD
    df = rows(t, xyz, unit=np.where(after, "m/s^2", "g"))
    return df, ["start", "unit_change"]


def _batch_records():
    # A sub-second exclusion: the batch rows split the segment.
    t = times(5, 120)
    t_b = int(t[300]) + 50
    df = pd.concat([rows(t), rows([t_b, t_b + 1, t_b + 2])], ignore_index=True)
    return df, ["start", "source_boundary"]


def _second_device(rng, jitter_ms):
    """5 Hz for 20 min plus a second clock (201 ms, 0.5 % slow) for 300 s."""
    a = times(5, 1200)
    b = T0 + 400_037 + np.arange(1500) * 201.0 + rng.normal(0, jitter_ms, 1500)
    b = np.round(b).astype(np.int64)
    df = pd.concat([rows(a), rows(b)])
    return df.sort_values("timestamp_ms", kind="stable", ignore_index=True), b


def _multi_source_records():
    # A second device (another clock) for 300 s inside 20 min: the excluded
    # stretch is longer than max_gap_ms, so the gap rule names the split.
    # Timestamp SD 1 ms: no valid row is left inside the second device in
    # 1,000 draws. At SD 3 ms a few draws leave a short stretch between two
    # flagged ones (test_second_device_leftover_rows below).
    df, _ = _second_device(np.random.default_rng(4), 1.0)
    return df, ["start", "gap_gt_max"]


def _rate_change_records():
    slow = times(5, 120)
    t = np.r_[slow, times(10, 120, t0=int(slow[-1]) + 200)]
    return rows(t), ["start", "rate_change"]


def _gap_records():
    first = times(5, 120)
    t = np.r_[first, times(5, 120, t0=int(first[-1]) + 1500)]
    return rows(t), ["start", "gap_gt_max"]


@pytest.mark.parametrize(
    "build",
    [
        _gap_records,
        _rate_change_records,
        _midnight_records,
        _batch_records,
        _multi_source_records,
    ],
)
def test_segment_breaks(build):
    df, splits = build()
    res = run(df)
    assert res.segments["split_reason"].tolist() == splits
    # Units are converted once: the same physical signal in g on both sides.
    valid = res.native[res.native["is_valid"]]
    expected = tone_xyz(valid["timestamp_ms"].to_numpy())
    np.testing.assert_allclose(valid[AXES], expected, rtol=1e-12, atol=1e-12)


def test_second_device_leftover_rows():
    # Known limit (preprocessing.md, section 2): rows between the flagged
    # rate-unstable span at a second device's start (or end) and its flagged
    # rate run can be too few to test and stay valid, as a short segment of
    # their own. With timestamp SD 3 ms, 5 of 1,000 draws of this record left
    # such rows inside the second device, at most 21. The device itself is
    # flagged, and the segments outside it split as in test_segment_breaks.
    df, b = _second_device(np.random.default_rng(4), 3.0)
    res = run(df)
    nat = res.native
    inside = nat["timestamp_ms"].between(b.min(), b.max())
    assert nat.loc[inside, "is_valid"].sum() <= 40
    assert (
        nat.loc[inside & ~nat["is_valid"], "invalid_reason"] == "multi_source"
    ).all()
    splits = res.segments["split_reason"].tolist()
    assert splits[0] == "start" and set(splits[1:]) == {"gap_gt_max"}
    seg = res.segments.set_index("segment_id")
    first, last = seg.iloc[0], seg.iloc[-1]
    assert first["end_ms"] < b.min() and last["start_ms"] > b.max()
    # Every other segment is a leftover inside the second device.
    for _, s in seg.iloc[1:-1].iterrows():
        assert b.min() <= s["start_ms"] <= s["end_ms"] <= b.max()


def test_batch_rows_kept_without_exclusion():
    df, _ = _batch_records()
    res = run(df, AccPreprocessConfig(exclude_batch=False))
    assert res.segments["split_reason"].tolist() == ["start"]
    assert res.native["is_batch"].sum() == 3 and res.native["is_valid"].all()


def test_rate_unstable_span_is_local():
    # A 10 s burst at 10 Hz inside 30 min of 5 Hz is absorbed into the 5 Hz
    # run. One sample missing 10 min later stays missing.
    a = times(5, 900)
    burst = times(10, 10, t0=int(a[-1]) + 100)
    b = times(5, 900, t0=int(burst[-1]) + 200)
    tau = int(b[0]) + 600_000
    res = run(rows(np.r_[a, burst, b[b != tau]]))
    assert res.runs["rate_unstable"].tolist() == [True]
    assert res.segments["nominal_hz"].tolist() == [5.0]
    assert tau not in set(res.native["timestamp_ms"])


# ------------------------------------------------------------------- invariance
@pytest.mark.parametrize("unit,scale", [("g", 1.0), ("m_s2", G_STANDARD), ("mg", 1e3)])
def test_units_converted_once_and_idempotent(unit, scale):
    t = times(50)
    xyz = tone_xyz(t, ((1.0, 0.3), (2.2, 0.2)))
    res = run(rows(t, xyz * scale, unit=unit))
    np.testing.assert_allclose(res.native[AXES], xyz, rtol=1e-12, atol=0)
    # The g output, declared g, runs through unchanged, bit for bit.
    nat = res.native
    again = rows(nat["timestamp_ms"], nat[AXES].to_numpy(), unit="g")
    res2 = run(again)
    pd.testing.assert_frame_equal(res2.native, nat, check_exact=True)


@pytest.mark.parametrize("rate", [5, 50])
def test_axis_frame_is_kept(rate):
    t = times(rate, jitter=0.05)
    xyz = tone_xyz(t, ((1.3, 0.4),))
    xyz[:, 1] += 0.3 * np.cos(2 * np.pi * 0.6 * (t - T0) / 1000)
    upright = run(rows(t, xyz)).native
    turned = run(rows(t, np.column_stack((-xyz[:, 2], xyz[:, 0], xyz[:, 1])))).native
    np.testing.assert_array_equal(turned["x_g"], -upright["z_g"])
    np.testing.assert_array_equal(turned["y_g"], upright["x_g"])
    np.testing.assert_array_equal(turned["z_g"], upright["y_g"])


def _mixed_record() -> pd.DataFrame:
    """5 Hz and 50 Hz pieces split by long gaps, with exact copies and one
    same-millisecond conflict in each of the first two pieces."""
    pieces, t0 = [], T0
    for rate, seconds in ((5, 90), (50, 70), (5, 80), (50, 65)):
        pieces.append(times(rate, seconds, t0=t0, jitter=0.1, seed=rate + seconds))
        t0 = int(pieces[-1][-1]) + 1500
    df = rows(np.concatenate(pieces))
    conflict = df.iloc[[100, 1000]].assign(x=lambda d: d["x"] + 0.5)
    return pd.concat([df, df.iloc[::97], conflict], ignore_index=True)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_invariant_to_row_order(seed):
    df = _mixed_record()
    res = run(df)
    # Each conflict splits its piece (source_boundary).
    assert res.segments["nominal_hz"].tolist() == [5, 5, 50, 50, 5, 50]
    # A same-ms conflict row is unresolved and belongs to no segment.
    conflict = res.native.loc[res.native["value_source"] == "unresolved"]
    assert len(conflict) == 2 and (conflict["segment_id"] == -1).all()
    res2 = run(df.sample(frac=1.0, random_state=seed))
    pd.testing.assert_frame_equal(res2.native, res.native, check_exact=True)
    pd.testing.assert_frame_equal(res2.segments, res.segments, check_exact=True)


def test_tables_round_trip_through_parquet(tmp_path):
    res = run(_mixed_record())
    footer = res.report
    tables = {
        "acc_native": res.native,
        "acc_segments": res.segments,
        "acc_runs": res.runs,
    }
    back = {}
    for name, table in tables.items():
        path = tmp_path / f"{name}.parquet"
        write_table(table, path, name, footer)
        assert read_table_metadata(path)["config_hash"] == footer["config_hash"]
        back[name] = read_table(path)
        check_table(back[name], SCHEMAS[name])
        pd.testing.assert_frame_equal(back[name], table, check_exact=True)


FULL_METADATA = {
    "manufacturer": "Acme",
    "model": "X1",
    "os_name": "android",
    "os_version": "14",
    "app_version": "2.3.4",
    "sensor_name": "lsm6",
    "axis_frame": "device",
    "declared_sampling_hz": 50.0,
    "declared_range_g": 8.0,
    "declared_unit": "m/s^2",
    "declared_resolution": 0.001,
    "metadata_source": "acquisition_log",
}


@pytest.mark.parametrize("meta", [None, FULL_METADATA], ids=["none", "full"])
def test_stored_metadata(tmp_path, meta):
    # The report written as the footer keeps the run's provenance whole:
    # window, configuration, constants, hash, units and device metadata.
    t = times(50)
    res = preprocess(rows(t, tone_xyz(t) * G_STANDARD, unit=None), device_metadata=meta)
    path = tmp_path / "acc_native.parquet"
    write_table(res.native, path, "acc_native", res.report)
    footer = read_table_metadata(path)
    stored = json.loads(json.dumps(res.report))  # tuples become lists
    version = SCHEMAS["acc_native"]["version"]
    assert footer == {**stored, "table": "acc_native", "schema_version": version}
    assert footer["device_metadata"] == (
        meta or dict.fromkeys(sampling.DEVICE_METADATA_KEYS)
    )
    assert footer["config_hash"] == config_hash(
        {"config": footer["config"], "constants": footer["constants"]}
    )


_ID_WORDS = re.compile(
    "participant|subject|patient|user|study|device|email|phone|source_file|"
    "record_id|episode",
    re.IGNORECASE,
)


@pytest.mark.parametrize("name", [*sorted(SCHEMAS), "acc_feature_epoch"])
def test_public_schemas_hold_no_identifier_column(name):
    # The quality schemas have their own, stricter check (test_quality_schemas).
    schema = load_schema(name)
    columns = [*schema["required"], *schema["optional"], *schema.get("derived", {})]
    assert [c for c in columns if _ID_WORDS.search(c)] == []


def test_identifiers_never_reach_the_outputs(tmp_path):
    # No identifier or source path reaches any of the eight tables, their
    # reports or their Parquet footers (the custom key and ARROW:schema).
    ids = {
        "participant_id": "PX-SENTINEL",
        "source_participant_id": "SX-SENTINEL",
        "device_id": "DX-SENTINEL",
        "study_id": "ST-SENTINEL",
        "source_file": "/data/PX-SENTINEL/acc.csv",
    }
    res = run(rows(times(5), **ids))
    q = quality_tables(res, tz_name="UTC")  # so every table has rows
    f = acc_intensity_features(res, q.report)
    outputs = {
        "acc_native": (res.native, res.report),
        "acc_runs": (res.runs, res.report),
        "acc_segments": (res.segments, res.report),
        "acc_quality_epoch": (q.epochs, q.report),
        "acc_quality_day": (q.days, q.report),
        "acc_quality_hist": (q.histograms, q.report),
        "acc_quality_record": (q.record, q.report),
        "acc_feature_epoch": (f.epochs, f.report),
    }
    for name, (table, report) in outputs.items():
        path = tmp_path / f"{name}.parquet"
        write_table(table, path, name, report)
        footer = pq.read_metadata(path).metadata
        blobs = [
            path.read_bytes(),
            *footer.values(),
            base64.b64decode(footer[b"ARROW:schema"]),
            read_table(path).to_csv().encode(),
            json.dumps(report).encode(),
        ]
        for blob in blobs:
            assert b"SENTINEL" not in blob and b"/data/" not in blob, name


def test_imports_only_declared_dependencies():
    # Every module the package reaches imports only the standard library and
    # the dependencies declared in pyproject.toml (by import name).
    pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    block = re.search(
        r"^dependencies = \[(.*?)\]", pyproject, re.MULTILINE | re.DOTALL
    )[1]
    names = re.findall(r'"([A-Za-z0-9_.-]+)', block)
    declared = {{"PyYAML": "yaml"}.get(name, name.lower()) for name in names}
    found, seen, todo = set(), set(), ["cortex2_engine.accelerometer"]
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        origin = importlib.util.find_spec(module).origin
        for node in ast.walk(ast.parse(Path(origin).read_text())):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imported = [node.module]
            else:
                continue
            for name in imported:
                parts = name.split(".")
                if parts[0] == "cortex2_engine":
                    todo += [".".join(parts[:i]) for i in range(1, len(parts) + 1)]
                elif parts[0] not in sys.stdlib_module_names | {"__future__"}:
                    found.add(parts[0])
    assert "cortex2_engine.accelerometer.pipeline" in seen
    assert found <= declared, found - declared


def test_the_package_does_not_use_scipy():
    # Its filters went with the reconstructed grid.
    package = Path(importlib.util.find_spec("cortex2_engine.accelerometer").origin)
    imports = []
    for path in sorted(package.parent.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imports += [(path.name, a.name, None) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imports += [(path.name, node.module, a.name) for a in node.names]
    found = [i for i in imports if i[1].split(".")[0] == "scipy"]
    assert found == []


def test_runs_without_other_packages():
    # preprocess and write_table run with other common numeric or
    # CLI packages blocked, the unused declared ones included.
    code = textwrap.dedent(
        """
        import pathlib, sys, tempfile
        for name in ("scipy", "sklearn", "matplotlib", "numba", "polars",
                     "statsmodels", "pydantic", "typer"):
            sys.modules[name] = None
        import numpy as np, pandas as pd
        from cortex2_engine.accelerometer import preprocess
        from cortex2_engine.accelerometer.tables import write_table
        t = 1_700_000_400_000 + np.arange(3000, dtype=np.int64) * 20
        x = np.sin(2 * np.pi * (t - t[0]) / 1000.0)
        df = pd.DataFrame({"timestamp_ms": t, "x": x, "y": 0.2, "z": 1.0, "unit": "g"})
        res = preprocess(df)
        assert len(res.native) == 3000
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "native.parquet"
            write_table(res.native, path, "acc_native", res.report)
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


# ------------------------------------------------------------------- memory
_MEMORY_CODE = textwrap.dedent(
    """
    import json, sys, tracemalloc
    import numpy as np, pandas as pd
    from cortex2_engine.accelerometer import preprocess, timing

    rate, n = float(sys.argv[1]), int(sys.argv[2])
    # A small moving-window sort block, so the per-row steps, which set the
    # peak of long records, also set it here.
    timing.RATE_SORT_BLOCK = 20_000
    period = 1000 / rate
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.15, 0.15, n) * period
    t = np.unique(np.round(1_700_000_400_000 + np.arange(n) * period + jitter))
    xyz = rng.normal(0, 0.05, (t.size, 3)) + [0, 0, 1]
    df = pd.DataFrame({"timestamp_ms": t.astype(np.int64), "x": xyz[:, 0],
                       "y": xyz[:, 1], "z": xyz[:, 2], "unit": "g"})
    del jitter, xyz
    tracemalloc.start()
    res = preprocess(df)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(json.dumps([t.size, peak]))
    """
)


def _traced_peaks(rate_hz: int, n: int) -> list[int]:
    """Rows and preprocess peak, in a fresh process."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [sys.executable, "-c", _MEMORY_CODE, str(rate_hz), str(n)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("rate_hz", [5, 50])
def test_memory_per_row(rate_hz):
    # Memory guard on jittered rows at 5 and 50 Hz. The
    # traced peak of preprocess is a cost per in-window row (about 104 B)
    # plus a fixed block (the bounded moving-window sort). The sort block is
    # shrunk here, so that, as in records of millions of rows, the per-row
    # steps set the peak; two sizes separate the two parts.
    n1, peak1 = _traced_peaks(rate_hz, 100_000)
    n2, peak2 = _traced_peaks(rate_hz, 300_000)
    per_row = (peak2 - peak1) / (n2 - n1)
    assert per_row < 125
    assert peak1 - per_row * n1 < 16 << 20
