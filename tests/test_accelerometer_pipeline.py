"""Tests for the native table, signal segments and 5 Hz grid (``pipeline.py``).

Every input is a small seeded synthetic signal built in memory; files go only
to ``tmp_path``. ``check`` asserts the provenance invariants on
every result, so each scenario below also tests them.
"""

from __future__ import annotations

import ast
import base64
import copy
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
    bridges_missing,
    feature_tables,
    grid_5hz,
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
    name: load_schema(name)
    for name in ("acc_native", "acc_grid_5hz", "acc_segments", "acc_runs")
}
SOURCE_REASONS = ["multi_source", "source_ambiguous", "batch_timing"]
# 55 dB below the input amplitude.
STOP_55DB = 10 ** (-55 / 20)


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
    return res, check(res)


def check(res) -> pd.DataFrame:
    """Builds the grid and asserts the schemas and provenance invariants."""
    nat, seg = res.native, res.segments
    nat_before, seg_before = copy.deepcopy(nat), copy.deepcopy(seg)
    grid = grid_5hz(nat, seg)
    # The derived step never changes the observed tables.
    pd.testing.assert_frame_equal(nat, nat_before, check_exact=True)
    pd.testing.assert_frame_equal(seg, seg_before, check_exact=True)
    for name, table in (
        ("acc_native", nat),
        ("acc_grid_5hz", grid),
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

    # Grid: slots inside segments, never NaN, lineage exact.
    assert (grid["timestamp_ms"] % 200 == 0).all()
    assert np.isfinite(grid[AXES].to_numpy()).all()
    has_rows = seg[seg["n_grid_rows"] > 0]
    assert (
        grid.groupby("segment_id").size().tolist() == has_rows["n_grid_rows"].tolist()
    )
    assert (
        grid.groupby("segment_id")["timestamp_ms"].min()
        == has_rows.set_index("segment_id")["grid_start_ms"]
    ).all()
    sample = grid["value_source"] == "native_sample"
    assert (sample == grid["native_dt_ms"].notna()).all()
    assert not grid.loc[sample, "is_gap_filled"].any()
    src_ms = grid.loc[sample, "timestamp_ms"] + grid.loc[sample, "native_dt_ms"]
    assert src_ms.is_unique  # no native sample fills two slots
    src = nat.set_index("timestamp_ms").loc[src_ms.astype(np.int64)]
    assert (src["segment_id"] >= 0).all()
    assert (src["segment_id"].to_numpy() == grid.loc[sample, "segment_id"]).all()
    assert np.array_equal(src[AXES].to_numpy(), grid.loc[sample, AXES].to_numpy())
    on_slot_path = seg.loc[seg["grid_path"] == "slot", "n_native"].sum()
    assert res.report["segments"]["n_native_unassigned"] == on_slot_path - sample.sum()

    # Gap-filled: a filled slot is gap-filled iff its eligible-sample bracket
    # (t_left <= tau <= t_right, both 0 ms apart on a sample) bridges a
    # missing sample, also on filter edges.
    valid_t = nat.loc[eligible, "timestamp_ms"].to_numpy()
    meta = seg.set_index("segment_id").loc[grid["segment_id"]]
    tau = grid["timestamp_ms"].to_numpy()
    filled = (~sample).to_numpy()
    left = np.searchsorted(valid_t, tau[filled], "right") - 1
    right = np.searchsorted(valid_t, tau[filled], "left")
    expected = bridges_missing(
        valid_t[right] - valid_t[left],
        1000.0 / meta["nominal_hz"].to_numpy()[filled],
        meta["support_period_factor"].to_numpy()[filled],
    )
    assert np.array_equal(grid["is_gap_filled"].to_numpy()[filled], expected)

    # Filter weight: on aa rows only, and positive only when a bridging
    # interval of valid samples overlaps the slot's filter support.
    aa = (grid["value_source"] == "aa_filtered").to_numpy()
    weight = grid["filter_gap_weight"].to_numpy()
    assert np.isnan(weight[~aa]).all() and not np.isnan(weight[aa]).any()
    sid = nat.loc[eligible, "segment_id"].to_numpy()
    hole = (np.diff(sid) == 0) & bridges_missing(
        np.diff(valid_t),
        1000.0 / seg["nominal_hz"].to_numpy()[sid[1:]],
        seg["support_period_factor"].to_numpy()[sid[1:]],
    )
    starts, ends = valid_t[:-1][hole], valid_t[1:][hole]
    edge = meta["edge_ms"].to_numpy()
    overlap = np.searchsorted(starts, tau + edge, "left") - np.searchsorted(
        ends, tau - edge, "right"
    )
    assert (overlap[aa & (weight > 0)] > 0).all()

    # Segments: why a segment has no grid rows.
    why = seg["grid_unavailable_reason"].astype(object)
    nominal = seg["nominal_hz"].to_numpy()
    expected_why = np.select(
        [
            np.isnan(nominal),
            seg["grid_path"].to_numpy(dtype=object) == "none",
            seg["n_grid_rows"].to_numpy() == 0,
        ],
        ["rate_unknown", "rate_below_slot_band", "empty_span"],
        None,
    )
    assert why.where(why.notna(), None).tolist() == expected_why.tolist()
    assert (nominal[why == "rate_below_slot_band"] < pp.SLOT_PATH_MIN_HZ).all()

    # Validity: only filter edges are invalid.
    edge = meta["edge_ms"].to_numpy()
    in_edge = (tau - meta["start_ms"].to_numpy() < edge) | (
        meta["end_ms"].to_numpy() - tau < edge
    )
    assert np.array_equal(grid["is_valid"].to_numpy(), ~in_edge)
    slot = meta["grid_path"].to_numpy() == "slot"
    assert (grid.loc[slot, "value_source"] != "aa_filtered").all()
    assert (grid.loc[~slot, "value_source"] == "aa_filtered").all()
    return grid


def amplitude(grid, f_hz) -> float:
    """Least-squares amplitude of an f_hz sinusoid in the valid grid x axis."""
    g = grid[grid["is_valid"]]
    s = (g["timestamp_ms"].to_numpy() - T0) / 1000.0
    basis = np.column_stack(
        (np.sin(2 * np.pi * f_hz * s), np.cos(2 * np.pi * f_hz * s), np.ones(s.size))
    )
    coef = np.linalg.lstsq(basis, g["x_g"].to_numpy(), rcond=None)[0]
    return float(np.hypot(coef[0], coef[1]))


def at(grid, t_ms) -> pd.Series:
    return grid.set_index("timestamp_ms").loc[t_ms]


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
    assert tuple(allowed["acc_grid_5hz"]["value_source"]) == pp.GRID_VALUE_SOURCES
    assert tuple(allowed["acc_segments"]["grid_path"]) == pp.GRID_PATHS
    assert tuple(allowed["acc_segments"]["split_reason"]) == pp.SEGMENT_SPLITS
    assert (
        tuple(allowed["acc_segments"]["grid_unavailable_reason"]) == pp.GRID_UNAVAILABLE
    )
    assert SAMPLING_CONSTANTS.items() <= pp.PREPROCESS_CONSTANTS.items()
    # Merged by name, so no name may be shared (one would silently win).
    own = {name.lower() for name in sampling._RECORDED_CONSTANTS}
    assert not own & timing.TIMING_CONSTANTS.keys()
    assert not SAMPLING_CONSTANTS.keys() & {n.lower() for n in pp._GRID_CONSTANTS}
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
        (pp, pp.PREPROCESS_CONSTANTS),
    ],
    ids=["sampling", "timing", "pipeline"],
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
@pytest.mark.parametrize(
    "rate,path,q,edge_ms",
    [
        (5, "slot", None, None),
        (10, "aa", 2, 3700.0),
        (20, "aa", 4, 3650.0),
        (25, "aa", 5, 3640.0),
        (50, "aa", 10, 3640.0),
        (100, "aa", 20, 3630.0),
    ],
)
def test_native_rates(rate, path, q, edge_ms, jitter):
    res, grid = run(rows(times(rate, jitter=jitter, seed=rate)))
    seg = res.segments.iloc[0]
    assert len(res.segments) == 1 and seg["nominal_hz"] == rate
    assert seg["grid_path"] == path
    assert seg["q"] == q if q else pd.isna(seg["q"])
    assert seg["edge_ms"] == edge_ms if edge_ms else np.isnan(seg["edge_ms"])
    assert np.all(np.diff(grid["timestamp_ms"]) == 200)
    assert not grid["is_gap_filled"].any()
    if path == "slot":
        # Each slot holds its nearest sample, or lies between two.
        assert grid["timestamp_ms"].iloc[0] == (seg["start_ms"] + 100) // 200 * 200
        assert grid["timestamp_ms"].iloc[-1] == (seg["end_ms"] + 100) // 200 * 200
    else:
        # Never outside the observed samples, so nothing is extrapolated.
        assert grid["timestamp_ms"].iloc[0] == -(-seg["start_ms"] // 200) * 200
        assert grid["timestamp_ms"].iloc[-1] == seg["end_ms"] // 200 * 200


@pytest.mark.parametrize(
    "hz,path,q",
    [(4.49, "none", None), (4.5, "slot", None), (5.5, "slot", None), (5.51, "aa", 2)],
)
def test_slot_band_edges(hz, path, q):
    # Too few samples for a measured rate: the declared rate is the nominal.
    res, _ = run(rows(times(5, 3)).assign(sampling_hz=hz))
    seg = res.segments.iloc[0]
    assert (seg["nominal_hz"], seg["grid_path"]) == (hz, path)
    assert seg["q"] == q if q else pd.isna(seg["q"])


@pytest.mark.parametrize(
    "t,nominal_hz,q",
    [
        (times(1000 / 60, 60, jitter=0.05), 1000 / 60, 4),
        (times(1000 / 137, 120, jitter=0.05), 1000 / 137, 2),
        # Halfway between the 5 and 10 Hz bins the moving label flips; a
        # steady unbinned rate is still one run and one segment.
        (
            T0 + np.r_[0, np.cumsum(np.repeat([149, 151, 149], 1200))],
            1000 / 149,
            2,
        ),
    ],
    ids=["16.7Hz", "7.3Hz", "6.7Hz"],
)
def test_off_bin_rates_never_upsampled(t, nominal_hz, q):
    res, grid = run(rows(t))
    seg = res.segments.iloc[0]
    assert len(res.segments) == len(res.runs) == 1
    assert res.runs["rate_fit"].iloc[0] == "off_bin"
    assert seg["nominal_hz"] == pytest.approx(nominal_hz, rel=0.01)
    assert (seg["grid_path"], seg["q"]) == ("aa", q)
    assert 5 * seg["q"] >= seg["nominal_hz"]
    assert not grid["is_gap_filled"].any()


@pytest.mark.parametrize(
    "rate,jitter_ms", [(5.0, 0), (5.0, 30), (4.95, 10), (4.95, 30), (5.05, 30)]
)
def test_slot_path_moves_native_values_unchanged(rate, jitter_ms):
    # A 2.4 Hz tone, near the 2.5 Hz Nyquist: there is no filter at 5 Hz.
    t = times(rate, jitter=jitter_ms * rate / 1000, seed=7)
    res, grid = run(rows(t, tone_xyz(t, ((2.4, 0.5),))))
    assert res.segments["grid_path"].tolist() == ["slot"]
    n_sample = int((grid["value_source"] == "native_sample").sum())
    assert n_sample + (grid["value_source"] == "interpolated").sum() == len(grid)
    assert not grid["is_gap_filled"].any()  # no sample is missing
    if jitter_ms == 0:
        assert n_sample == len(grid) == len(res.native)
        assert np.array_equal(grid[AXES].to_numpy(), res.native[AXES].to_numpy())
    else:
        assert 0.9 * len(res.native) < n_sample <= len(res.native)


@pytest.mark.parametrize(
    "rate,seconds",
    [(5, 60), (10, 60), (25, 60), (50, 60), (50, 60.02), (100, 60)],
)
@pytest.mark.parametrize("gap_ms", [1000, 1001])
def test_gap_rule(rate, seconds, gap_ms):
    # 50 Hz for 60.02 s ends on a slot, which is then supported: its bracket is
    # the sample itself, as on the slot path.
    first = times(rate, seconds)
    t = np.r_[first, times(rate, t0=int(first[-1]) + gap_ms)]
    res, grid = run(rows(t))
    t_a, t_b = int(first[-1]), int(first[-1]) + gap_ms
    inside = grid[(grid["timestamp_ms"] > t_a) & (grid["timestamp_ms"] < t_b)]
    if gap_ms == 1000:
        assert res.segments["split_reason"].tolist() == ["start"]
        # Only the slots strictly inside the gap are gap-filled.
        filled = grid.loc[grid["is_gap_filled"], "timestamp_ms"]
        assert filled.tolist() == list(range(t_a // 200 * 200 + 200, t_b, 200))
        if rate == 5:
            # Exactly linear between the bracketing samples, never zero.
            xyz_a, xyz_b = tone_xyz(np.array([t_a, t_b]))
            w = ((inside["timestamp_ms"] - t_a) / gap_ms).to_numpy()[:, None]
            expected = xyz_a + w * (xyz_b - xyz_a)
            np.testing.assert_allclose(inside[AXES], expected, rtol=0, atol=1e-12)
            assert (inside["value_source"] == "interpolated").all()
    else:
        assert res.segments["split_reason"].tolist() == ["start", "gap_gt_max"]
        # No row in the gap: missing, never zero.
        mid = grid["timestamp_ms"].between(t_a + 101, t_b - 101)
        assert not mid.any() and not grid["is_gap_filled"].any()


@pytest.mark.parametrize(
    "rate,bracket_ms",
    [(5, 300), (5, 301), (10, 150), (10, 151), (25, 60), (25, 61)]
    + [(50, 30), (50, 31), (100, 15), (100, 16)],
)
def test_support_boundary(rate, bracket_ms):
    # Slot tau loses its own sample and the next one moves earlier, so tau's
    # bracket is exactly bracket_ms. 1.5 periods are supported, 1 ms more not.
    period = 1000 // rate
    t = times(rate)
    tau = T0 + 30_000
    t_r = tau - period + bracket_ms
    t = np.sort(np.r_[t[(t != tau) & (t != tau + period)], t_r])
    _, grid = run(rows(t))
    gap_filled = bracket_ms > 1.5 * period
    slot = at(grid, tau)
    assert bool(slot["is_gap_filled"]) is gap_filled
    assert grid["is_gap_filled"].sum() == gap_filled  # edge rows included
    if rate == 5:
        xyz_l, xyz_r = tone_xyz(np.array([tau - period, t_r]))
        w = period / bracket_ms
        expected = xyz_l + w * (xyz_r - xyz_l)
        np.testing.assert_allclose(slot[AXES].to_numpy(float), expected, atol=1e-12)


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
    res, _ = run(rows(t))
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
    res, _ = run(rows(t))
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
    res, _ = run(rows(t), AccPreprocessConfig(exclude_batch=False))
    assert len(res.segments) == 1
    assert abs(shortfall(res, rate) - (n - t.size)) <= 2
    fit = res.runs["rate_fit"].astype(str).tolist()
    assert fit == ["irregular" if timing is _half_period else "binned"]
    if fit == ["binned"]:
        assert shortfall(res) == shortfall(res, rate)


@pytest.mark.parametrize("late_ms,gap_filled", [(100, False), (101, True), (120, True)])
def test_late_sample_on_the_slot_path(late_ms, gap_filled):
    # A sample delivered more than P / 2 late leaves an interval above 1.5 P:
    # the slot it left is labelled gap-filled though nothing is missing, the
    # late sample goes unassigned (its nearest slot has its own sample) and
    # the shortfall stays 0.
    t = times(5)
    tau = T0 + 30_000
    t[t == tau] += late_ms
    res, grid = run(rows(t))
    assert bool(at(grid, tau)["is_gap_filled"]) is gap_filled
    assert grid["is_gap_filled"].sum() == gap_filled
    assert (grid["value_source"] == "native_sample").sum() == t.size - 1
    assert shortfall(res) == 0


@pytest.mark.parametrize(
    "t,reason",
    [
        (times(2, 120), "rate_below_slot_band"),
        (times(5, 3), "rate_unknown"),  # too few intervals for a rate
    ],
)
def test_no_grid_below_the_slot_band_or_without_a_rate(t, reason):
    res, grid = run(rows(t, unit="g"))
    assert res.segments["grid_path"].tolist() == ["none"]
    assert len(grid) == 0 and res.native["is_valid"].all()
    assert res.segments["grid_unavailable_reason"].tolist() == [reason]
    assert res.report["segments"][f"n_native_{reason}"] == len(t)


def _empty():
    return rows(np.empty(0, dtype=np.int64), np.empty((0, 3)))


@pytest.mark.parametrize(
    "build,n_grid_rows,paths,why",
    [
        (_empty, [], [], []),
        (lambda: rows([T0]), [0], ["none"], ["rate_unknown"]),
        (lambda: rows(times(5), np.full((300, 3), np.nan)), [], [], []),
        (
            lambda: rows(
                times(5, 120), np.random.default_rng(0).normal(0, 1, (600, 3)), None
            ),
            [],
            [],
            [],
        ),
        # A fragment between two slots has an empty filtered span ...
        (
            lambda: rows(np.r_[times(50), T0 + 61_010 + 20 * np.arange(5)]),
            [300, 0],
            ["aa", "aa"],
            [None, "empty_span"],
        ),
        # ... and a one-sample fragment on a slot has one invalid slot.
        (
            lambda: rows(np.r_[times(50), T0 + 61_200]),
            [300, 1],
            ["aa", "aa"],
            [None, None],
        ),
    ],
    ids=["empty", "one_row", "all_nan", "unit_unknown", "between_slots", "on_slot"],
)
def test_degenerate_inputs(build, n_grid_rows, paths, why):
    res, grid = run(build(), window=(T0, T0 + DAY_MS))
    seg = res.segments
    assert seg["n_grid_rows"].tolist() == n_grid_rows
    assert seg["grid_path"].tolist() == paths
    assert seg["grid_start_ms"].isna().tolist() == [n == 0 for n in n_grid_rows]
    reason = seg["grid_unavailable_reason"].astype(object)
    assert reason.where(reason.notna(), None).tolist() == why
    if n_grid_rows[1:] == [1]:
        # An invalid filter edge on a sample: not gap-filled.
        last = grid.iloc[-1]
        assert not last["is_gap_filled"] and not last["is_valid"]


def test_empty_input_needs_a_window():
    with pytest.raises(ValueError, match="explicit window"):
        preprocess(_empty())


# ------------------------------------------------------------------- anti-alias
def fold(f_hz: float) -> float:
    """Frequency at which a tone of f_hz appears on the 5 Hz grid."""
    return abs(f_hz - 5.0 * round(f_hz / 5.0))


@pytest.mark.parametrize(
    "rate,f_hz",
    [
        (rate, f_hz)
        for rate in (10, 25, 50, 100)
        for f_hz in (1.0, 1.8, 2.0, 2.25, 2.6, 3.0, 3.6, 4.9, 7.2, 0.47 * rate)
        if f_hz < rate / 2
    ],
)
def test_anti_alias_filter_response(rate, f_hz):
    # Samples on the working grid: this is the filter's own response. Pass
    # band to 2.0 Hz, half amplitude at the 2.25 Hz transition midpoint, and
    # stop band from 2.5 Hz to near the native Nyquist rate: 55 dB below
    # 3.5 Hz, 60 dB above (at least 76 dB at the tones tested here; the taps'
    # worst case from 3.6 Hz up is 72 dB).
    t = times(rate)
    _, grid = run(rows(t, tone_xyz(t, ((f_hz, 1.0),))))
    if f_hz <= pp.AA_PASS_HZ:
        assert amplitude(grid, f_hz) == pytest.approx(1.0, abs=0.002)
    elif f_hz < pp.AA_STOP_HZ:
        assert amplitude(grid, f_hz) == pytest.approx(0.5, abs=0.005)
    else:
        limit = STOP_55DB if f_hz < 3.5 else 10 ** (-60 / 20)
        assert amplitude(grid, fold(f_hz)) < limit


@pytest.mark.parametrize("q", [2, 3, 4, 5, 10, 20])
def test_fir_taps_stop_band_per_q(q):
    # The taps alone, on uniform samples, over the whole stop band 2.5 Hz ..
    # fs / 2. Kaiser's formula under-delivers at q = 2 (59.3 dB); from q = 3
    # the 60 dB target holds. Pass band (<= 2.0 Hz) within 0.15 %.
    h = pp._fir_taps(q)
    n_fft = 1 << 16
    f = np.fft.rfftfreq(n_fft, d=pp.SLOT_MS / q / 1000)
    gain = np.abs(np.fft.rfft(h, n_fft))
    stop_db = -20 * np.log10(gain[f >= pp.AA_STOP_HZ].max())
    assert stop_db >= (59.0 if q == 2 else 60.0)
    assert np.abs(gain[f <= pp.AA_PASS_HZ] - 1).max() <= 0.0015
    assert h.sum() == pytest.approx(1.0, abs=1e-12)  # DC gain
    # Exactly at the 2.25 Hz transition midpoint (no FFT bin lies on it).
    lag_s = (np.arange(h.size) - h.size // 2) * pp.SLOT_MS / q / 1000
    assert h @ np.cos(2 * np.pi * 2.25 * lag_s) == pytest.approx(0.5, abs=0.001)
    assert h.size == 2 * pp._edge_ms(q) * q / pp.SLOT_MS + 1


@pytest.mark.parametrize("q", [2, 3, 4, 5, 10, 13, 20, 40])
def test_fir_taps_equal_the_scipy_design(q):
    # The NumPy taps are Kaiser's design as scipy.signal.kaiserord and firwin
    # make it; kept in NumPy so grid outputs do not move with SciPy.
    from scipy import signal

    fs = 1000.0 / pp.SLOT_MS * q
    width = (pp.AA_STOP_HZ - pp.AA_PASS_HZ) / (fs / 2)
    n, beta = signal.kaiserord(pp.AA_ATTEN_DB, width)
    ref = signal.firwin(
        n | 1,
        (pp.AA_PASS_HZ + pp.AA_STOP_HZ) / 2,
        window=("kaiser", beta),
        fs=fs,
    )
    np.testing.assert_allclose(pp._fir_taps(q), ref, rtol=0, atol=1e-15)


@pytest.mark.parametrize("f_hz", [2.6, 3.0])
def test_plain_decimation_aliases(f_hz):
    # Keeping the native samples on slots folds the whole tone below 2.5 Hz;
    # the anti-alias path from the same samples removes it.
    t = times(50)
    res, grid = run(rows(t, tone_xyz(t, ((f_hz, 1.0),))))
    on_slot = res.native[res.native["timestamp_ms"] % 200 == 0]
    assert amplitude(on_slot, 5.0 - f_hz) > 0.99
    assert amplitude(grid, 5.0 - f_hz) < STOP_55DB


# Residual of a 3.0 Hz tone on jittered samples, as a share of its amplitude.
# Linear interpolation of irregular samples, not the filter, sets this floor.
# Measured maxima 0.10, 0.0096, 0.0021, 0.0005.
STOP_FLOOR = {10: 0.15, 25: 0.015, 50: 0.004, 100: 0.001}


@pytest.mark.parametrize("rate", [10, 25, 50, 100])
@pytest.mark.parametrize("jitter", [0.10, 0.25])
@pytest.mark.parametrize("f_hz", [1.0, 1.8, 3.0])
def test_anti_alias_end_to_end(rate, jitter, f_hz):
    t = times(rate, jitter=jitter, offset_ms=37 % (1000 / rate), seed=rate)
    _, grid = run(rows(t, tone_xyz(t, ((f_hz, 1.0),))))
    if f_hz < 2.5:
        # Linear interpolation midway between samples keeps cos(pi f / rate)
        # of the amplitude; the filter adds at most 0.06 %.
        assert np.cos(np.pi * f_hz / rate) <= amplitude(grid, f_hz) <= 1.002
    else:
        assert amplitude(grid, 5.0 - f_hz) <= STOP_FLOOR[rate]


@pytest.mark.parametrize("rate", [10, 25, 50, 100])
def test_working_values_stay_within_their_bracket(rate, monkeypatch):
    # A filter that passes the working sample at each slot shows the working
    # values: on a square wave with jittered and batch-stamped timestamps
    # (every fifth triple 1 ms apart, kept), each lies within the range of its
    # two bracketing samples. Cubic interpolation would not.
    real = pp._fir_taps

    def delta(q):
        h = np.zeros(real(q).size)
        h[h.size // 2] = 1.0
        return h

    monkeypatch.setattr(pp, "_fir_taps", delta)
    t = times(rate, jitter=0.1, seed=rate)
    last = np.arange(2, t.size, 15)
    t[last - 2], t[last - 1] = t[last] - 2, t[last] - 1
    t = np.unique(t)
    xyz = np.where((t // 700 % 2 == 0)[:, None], [1.5, -0.5, 1.0], [-1.0, 0.5, 0.2])
    res, grid = run(rows(t, xyz), AccPreprocessConfig(exclude_batch=False))
    assert res.native["is_valid"].all() and res.native["is_batch"].any()
    tau = grid["timestamp_ms"].to_numpy()
    left = np.searchsorted(t, tau, "right") - 1
    right = np.searchsorted(t, tau, "left")
    for k, axis in enumerate(AXES):
        lo = np.minimum(xyz[left, k], xyz[right, k]) - 1e-12
        hi = np.maximum(xyz[left, k], xyz[right, k]) + 1e-12
        assert ((grid[axis] >= lo) & (grid[axis] <= hi)).all()


@pytest.mark.parametrize(
    "xyz", [(np.nan, 0.2, 1.0), (40.0, 0.2, 1.0), (0.0, 0.0, 0.0), None]
)
def test_anti_alias_missing_data(xyz):
    # 50 Hz, 30 s, with 15 samples (300 ms) at 15 s invalid or (None) lost.
    # Invalid values never enter the grid: it equals the grid with those rows
    # removed. Slots with no filter weight on the gap equal the full-data
    # grid; those strictly inside it are gap-filled, and the weight falls off
    # with distance from the gap.
    t = times(50, 30)
    hole = (t > T0 + 15_000) & (t < T0 + 15_320)
    _, full = run(rows(t))
    df = rows(t)
    if xyz is None:
        df = df[~hole]
    else:
        df.loc[hole, ["x", "y", "z"]] = xyz
    res, grid = run(df)
    _, removed = run(rows(t[~hole]))
    pd.testing.assert_frame_equal(grid, removed, check_exact=True)
    assert len(res.segments) == 1 and grid["timestamp_ms"].equals(full["timestamp_ms"])
    weight = grid["filter_gap_weight"].to_numpy()
    clean = weight == 0
    np.testing.assert_array_equal(grid.loc[clean, AXES], full.loc[clean, AXES])
    assert not np.array_equal(grid[AXES], full[AXES])
    tau = grid["timestamp_ms"].to_numpy()
    inside = (tau > T0 + 15_000) & (tau < T0 + 15_320)
    assert np.array_equal(grid["is_gap_filled"].to_numpy(), inside)
    edge_ms = res.segments["edge_ms"][0]
    near = (tau > T0 + 15_000 - edge_ms) & (tau < T0 + 15_320 + edge_ms)
    assert (weight[near] > 0).all() and (weight[~near] == 0).all()
    assert weight[inside].max() == weight.max() < 1


# Seeds 0, 7 and 9 put the 100-400 ms stream on each grid path.
@pytest.mark.parametrize("seed", [0, 7, 9])
@pytest.mark.parametrize("low,high", [(80, 160), (100, 400)])
def test_irregular_sampling_through_the_grid(low, high, seed):
    # Intervals uniform in [low, high) ms over 60 s, no loss: an aperiodic
    # stream, one run without a bin, whose grid path follows its nominal
    # rate, the measured one. 80-160 ms reads about 8.3 Hz and is filtered;
    # it is irregular, or in a few draws just regular enough to be off_bin.
    # A flat interval density has no single centred period, so 100-400 ms
    # (mean 4 Hz) reads 3.5-6.4 Hz by draw: no grid, the 5 Hz slot path or
    # the filter. Intervals above 1.5 P are labelled gap-filled though
    # nothing is lost.
    dt = np.random.default_rng(seed).integers(low, high, 600)
    t = T0 + np.r_[0, np.cumsum(dt)]
    t = t[t < T0 + 60_000]
    res, grid = run(rows(t, tone_xyz(t, ((1.0, 1.0),))))
    seg = res.segments
    nominal = res.runs["rate_nominal_hz"].iloc[0]
    bridged = bool((np.diff(t) > 1.5 * 1000 / nominal).any())
    fit = res.runs["rate_fit"].astype(str).tolist()
    assert fit == ["irregular"] or (low == 80 and fit == ["off_bin"])
    assert np.isnan(res.runs["rate_bin_hz"].iloc[0])
    assert nominal == res.runs["rate_measured_hz"].iloc[0]
    assert seg["nominal_hz"].tolist() == [nominal]
    if nominal < pp.SLOT_PATH_MIN_HZ:
        assert seg["grid_path"].tolist() == ["none"] and len(grid) == 0
        assert seg["grid_unavailable_reason"].tolist() == ["rate_below_slot_band"]
    elif nominal <= pp.SLOT_PATH_MAX_HZ:
        assert seg["grid_path"].tolist() == ["slot"]
        assert grid["is_gap_filled"].any() and bridged
        assert shortfall(res) > 0  # inflated: nothing is lost
    else:
        assert seg["grid_path"].tolist() == ["aa"] and seg["q"].tolist() == [2]
        # Every bridging interval here is longer than a slot, so holds one.
        assert grid["is_gap_filled"].any() == bridged
        assert (grid["filter_gap_weight"] > 0).any() == bridged
    if low == 80:
        assert seg["grid_path"].tolist() == ["aa"] and not bridged
        # As on jittered samples: linear interpolation keeps at least
        # cos(pi f / rate) of a tone.
        assert np.cos(np.pi / nominal) <= amplitude(grid, 1.0) <= 1.002


@pytest.mark.parametrize("rate", [10, 25, 50, 100])
def test_filter_edges(rate):
    # Segment A (60 s), a 1,001 ms gap, segment B (6 s, shorter than two edges).
    first = times(rate)
    second = times(rate, 6, t0=int(first[-1]) + 1001)
    t = np.r_[first, second]
    _, grid = run(rows(t))
    a, b = (grid[grid["segment_id"] == s] for s in (0, 1))
    # ``check`` pins the edge rule; here: invalid at both ends only, with values.
    assert not a["is_valid"].iloc[[0, -1]].any() and a["is_valid"].iloc[19:-19].all()
    assert len(b) > 0 and not b["is_valid"].any()
    # Other data after the gap leave segment A's grid unchanged.
    xyz = tone_xyz(t)
    xyz[first.size :] = tone_xyz(second, ((0.4, 2.0),))
    _, other = run(rows(t, xyz))
    pd.testing.assert_frame_equal(a, other[other["segment_id"] == 0], check_exact=True)


def test_segments_built_with_other_filter_constants_are_refused(monkeypatch):
    res = preprocess(rows(times(50)))
    monkeypatch.setattr(pp, "AA_ATTEN_DB", 50.0)
    pp._fir_taps.cache_clear()
    try:
        with pytest.raises(ValueError, match="other filter constants"):
            grid_5hz(res.native, res.segments)
    finally:
        monkeypatch.undo()
        pp._fir_taps.cache_clear()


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
def test_grid_refuses_tables_from_different_calls(make):
    native, segments = make(preprocess(rows(times(5))))
    if native.attrs != segments.attrs:  # two runs: the run id refuses first
        with pytest.raises(ValueError, match="not from one preprocess run"):
            grid_5hz(native, segments)
        native = native.copy()
        native.attrs = dict(segments.attrs)  # a forged label
    with pytest.raises(ValueError, match="do not belong together"):
        grid_5hz(native, segments)


@pytest.mark.parametrize("q", [2, 10])
def test_cached_fir_taps_cannot_be_modified(q):
    h = pp._fir_taps(q)
    before = h.copy()
    assert pp._fir_taps(q) is h and not h.flags.writeable
    with pytest.raises(ValueError):
        h[0] = 1.0
    with pytest.raises(ValueError):
        h.setflags(write=True)
    np.testing.assert_array_equal(pp._fir_taps(q), before)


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
def test_value_invalid_rows_are_bridged_not_boundaries(changed, xyz, reason):
    df = rows(times(5))
    df.loc[list(changed), ["x", "y", "z"]] = xyz
    raw = df[["x", "y", "z"]].to_numpy(dtype=float)
    res, grid = run(df)
    tau = T0 + 151 * 200
    native = res.native.set_index("timestamp_ms").loc[tau]
    np.testing.assert_array_equal(native[AXES].to_numpy(dtype=float), raw[151])
    assert native["invalid_reason"] == reason if reason else native["is_valid"]
    if len(changed) == 6:
        assert native["is_ambiguous_zero"] and native["segment_id"] == -1
        assert res.segments["split_reason"].tolist() == ["start", "gap_gt_max"]
        assert tau not in set(grid["timestamp_ms"])
        return
    assert len(res.segments) == 1  # a masked row alone is not a boundary
    slot = at(grid, tau)
    if reason is None:
        assert slot["value_source"] == "native_sample"
        return
    # Linear between the valid neighbours (rows 150 and the next valid one),
    # never zero, and gap-filled.
    nxt = max(changed) + 1
    w = 1 / (nxt - 150)
    expected = raw[150] + w * (raw[nxt] - raw[150])
    np.testing.assert_allclose(slot[AXES].to_numpy(float), expected, atol=1e-12)
    assert slot["value_source"] == "interpolated"
    assert slot["is_gap_filled"]


@pytest.mark.parametrize("rate", [5, 50])
@pytest.mark.parametrize(
    "value,unit",
    [((0.3, -0.2, 0.95), "g"), ((0.0, 0.0, G_STANDARD), None), ((0.0, 0.0, 0.0), "g")],
)
def test_constant_signal(rate, value, unit):
    # A constant is never judged by how long it lasts; 120 s is longer than
    # any duration rule this package ever had. Every constant is valid. A
    # non-zero constant is eligible, also undeclared in m/s^2 (the unit is
    # detected from the constant), and passes the grid unchanged (DC gain
    # 1). A constant zero is an ambiguous zero row by row: by default not
    # eligible (no segment, no grid row); included, a grid of zeros.
    t = times(rate, 120)
    df = rows(t, np.tile(value, (t.size, 1)), unit=unit)
    res, grid = run(df)
    assert res.native["invalid_reason"].isna().all()
    if any(value):
        assert len(grid) == 600  # 120 s of slots
        assert res.report["zero"]["n_ms"] == 0
        expected = np.asarray(value) / (G_STANDARD if unit is None else 1.0)
        np.testing.assert_allclose(grid[AXES].to_numpy() - expected, 0, atol=1e-12)
    else:
        assert res.native["is_ambiguous_zero"].all()
        assert (res.native[AXES].to_numpy() == 0).all()
        assert len(res.segments) == 0 and len(grid) == 0
        assert res.report["zero"]["n_ms"] == res.report["zero"]["n_valid"] == t.size
        res, grid = run(df, AccPreprocessConfig(exclude_ambiguous_zero=False))
        assert len(grid) == 600 and (grid[AXES].to_numpy() == 0).all()


def _midnight_records():
    mid = (T0 // DAY_MS + 1) * DAY_MS
    t = times(5, 240, t0=mid - 120_000)
    xyz = tone_xyz(t)
    after = t >= mid
    xyz[after] *= G_STANDARD
    df = rows(t, xyz, unit=np.where(after, "m/s^2", "g"))
    return df, ["start", "unit_change"], ["slot", "slot"]


def _batch_records():
    # A sub-second exclusion: the batch rows split the segment.
    t = times(5, 120)
    t_b = int(t[300]) + 50
    df = pd.concat([rows(t), rows([t_b, t_b + 1, t_b + 2])], ignore_index=True)
    return df, ["start", "source_boundary"], ["slot", "slot"]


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
    return df, ["start", "gap_gt_max"], ["slot", "slot"]


def _rate_change_records():
    slow = times(5, 120)
    t = np.r_[slow, times(10, 120, t0=int(slow[-1]) + 200)]
    return rows(t), ["start", "rate_change"], ["slot", "aa"]


def _gap_records():
    first = times(5, 120)
    t = np.r_[first, times(5, 120, t0=int(first[-1]) + 1500)]
    return rows(t), ["start", "gap_gt_max"], ["slot", "slot"]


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
    df, splits, paths = build()
    res, grid = run(df)
    assert res.segments["split_reason"].tolist() == splits
    assert res.segments["grid_path"].tolist() == paths
    # Units are converted once: the same physical signal in g on both sides.
    valid = res.native[res.native["is_valid"]]
    expected = tone_xyz(valid["timestamp_ms"].to_numpy())
    np.testing.assert_allclose(valid[AXES], expected, rtol=1e-12, atol=1e-12)
    assert np.all(np.diff(grid["timestamp_ms"]) > 0)
    # No grid slot inside an excluded stretch.
    excluded = res.native.loc[
        res.native["invalid_reason"].isin(SOURCE_REASONS), "timestamp_ms"
    ]
    if len(excluded):
        inside = grid["timestamp_ms"].between(excluded.min(), excluded.max())
        assert not inside.any()


def test_second_device_leftover_rows():
    # Known limit (preprocessing.md, section 2): rows between the flagged
    # rate-unstable span at a second device's start (or end) and its flagged
    # rate run can be too few to test and stay valid, as a short segment of
    # their own. With timestamp SD 3 ms, 5 of 1,000 draws of this record left
    # such rows inside the second device, at most 21. The device itself is
    # flagged, and the segments outside it split as in test_segment_breaks.
    df, b = _second_device(np.random.default_rng(4), 3.0)
    res, _ = run(df)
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
    df, _, _ = _batch_records()
    res, _ = run(df, AccPreprocessConfig(exclude_batch=False))
    assert res.segments["split_reason"].tolist() == ["start"]
    assert res.native["is_batch"].sum() == 3 and res.native["is_valid"].all()


def test_shared_slot_stays_with_the_earlier_segment():
    # Batch rows at tau + 93..95 split two segments whose end and start
    # samples (tau + 90, tau + 99) are both nearest to slot tau.
    tau = T0 + 60_000
    t = times(5, 120)
    t = np.sort(np.r_[t[t != tau], tau + 90, tau + 99])
    df = pd.concat([rows(t), rows([tau + 93, tau + 94, tau + 95])], ignore_index=True)
    res, grid = run(df)
    assert res.segments["split_reason"].tolist() == ["start", "source_boundary"]
    first, second = (grid[grid["segment_id"] == s] for s in (0, 1))
    assert first["timestamp_ms"].iloc[-1] == tau == second["timestamp_ms"].iloc[0] - 200
    assert at(grid, tau)["native_dt_ms"] == 90  # tau + 99 is left unassigned
    assert res.report["segments"]["n_native_unassigned"] == 1


def test_rate_unstable_span_is_local():
    # A 10 s burst at 10 Hz inside 30 min of 5 Hz is absorbed into the 5 Hz
    # run. One sample missing 10 min later is labelled as anywhere else: a
    # 400 ms bracket bridges a missing sample at 5 Hz.
    a = times(5, 900)
    burst = times(10, 10, t0=int(a[-1]) + 100)
    b = times(5, 900, t0=int(burst[-1]) + 200)
    tau = int(b[0]) + 600_000
    res, grid = run(rows(np.r_[a, burst, b[b != tau]]))
    assert res.runs["rate_unstable"].tolist() == [True]
    assert res.segments["nominal_hz"].tolist() == [5.0]
    slot = at(grid, tau)
    assert slot["value_source"] == "interpolated"
    assert slot["is_gap_filled"]
    assert grid["is_gap_filled"].sum() == 1


@pytest.mark.parametrize(
    "drop,add,dt_at_tau,dt_after",
    [
        ([0], [-50, 50], -50, 0),  # equidistant: the earlier sample wins
        ([0, 200], [100], None, -100),  # +100 ms belongs to the later slot
    ],
)
def test_slot_ties(drop, add, dt_at_tau, dt_after):
    tau = T0 + 60_000
    t = times(5, 120)
    t = np.sort(np.r_[t[~np.isin(t, tau + np.array(drop))], tau + np.array(add)])
    _, grid = run(rows(t))
    slot, after = at(grid, tau), at(grid, tau + 200)
    if dt_at_tau is None:
        assert slot["value_source"] == "interpolated"
        assert not slot["is_gap_filled"]  # a 300 ms bracket
    else:
        assert slot["native_dt_ms"] == dt_at_tau
    assert after["native_dt_ms"] == dt_after


# ------------------------------------------------------------------- invariance
@pytest.mark.parametrize("unit,scale", [("g", 1.0), ("m_s2", G_STANDARD), ("mg", 1e3)])
def test_units_converted_once_and_idempotent(unit, scale):
    t = times(50)
    xyz = tone_xyz(t, ((1.0, 0.3), (2.2, 0.2)))
    res, grid = run(rows(t, xyz * scale, unit=unit))
    np.testing.assert_allclose(res.native[AXES], xyz, rtol=1e-12, atol=0)
    # The g output, declared g, runs through unchanged, bit for bit.
    nat = res.native
    again = rows(nat["timestamp_ms"], nat[AXES].to_numpy(), unit="g")
    res2, grid2 = run(again)
    pd.testing.assert_frame_equal(res2.native, nat, check_exact=True)
    pd.testing.assert_frame_equal(grid2, grid, check_exact=True)


@pytest.mark.parametrize("rate", [5, 50])
def test_axis_frame_is_kept(rate):
    t = times(rate, jitter=0.05)
    xyz = tone_xyz(t, ((1.3, 0.4),))
    xyz[:, 1] += 0.3 * np.cos(2 * np.pi * 0.6 * (t - T0) / 1000)
    _, grid = run(rows(t, xyz))
    _, turned = run(rows(t, np.column_stack((-xyz[:, 2], xyz[:, 0], xyz[:, 1]))))
    np.testing.assert_array_equal(turned["x_g"], -grid["z_g"])
    np.testing.assert_array_equal(turned["y_g"], grid["x_g"])
    np.testing.assert_array_equal(turned["z_g"], grid["y_g"])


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
def test_invariant_to_row_order_chunks_and_blocks(seed, monkeypatch):
    df = _mixed_record()
    res, grid = run(df)
    # Each conflict splits its piece (source_boundary).
    paths = ["slot", "slot", "aa", "aa", "slot", "aa"]
    assert res.segments["grid_path"].tolist() == paths
    # A same-ms conflict row is unresolved and no grid slot comes from it.
    conflict = res.native.loc[res.native["value_source"] == "unresolved"]
    assert len(conflict) == 2
    sample = grid[grid["value_source"] == "native_sample"]
    linked = set(sample["timestamp_ms"] + sample["native_dt_ms"])
    assert not linked & set(conflict["timestamp_ms"])
    # Any row order; slot-path blocks of one row, so every segment is cut;
    # FIR blocks of a few slots.
    monkeypatch.setattr(pp, "GRID_CHUNK_ROWS", 1)
    monkeypatch.setattr(pp, "FIR_BLOCK_BYTES", 24 * 365 * (1 + 30 * seed))
    res2, grid2 = run(df.sample(frac=1.0, random_state=seed))
    pd.testing.assert_frame_equal(res2.native, res.native, check_exact=True)
    pd.testing.assert_frame_equal(res2.segments, res.segments, check_exact=True)
    pd.testing.assert_frame_equal(grid2, grid, check_exact=False, rtol=0, atol=1e-12)
    slot = grid["value_source"] != "aa_filtered"
    pd.testing.assert_frame_equal(grid2[slot], grid[slot], check_exact=True)


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 50])
def test_slot_path_seams_with_missing_samples(chunk, monkeypatch):
    # Slot-path blocks carry the rows of their last slot into the next block
    # and fill the empty slots up to it; with samples missing, many empty
    # slots lie across block boundaries. Every block size gives the same grid.
    pieces, t0 = [], T0
    for seconds in (90, 80):
        t = times(5, seconds, t0=t0, jitter=0.2, seed=seconds)
        pieces.append(t[(np.arange(t.size) % 9) != 4])
        t0 = int(t[-1]) + 1500
    df = rows(np.concatenate(pieces))
    res, grid = run(df)
    assert (res.segments["grid_path"] == "slot").all()
    assert (grid["value_source"] == "interpolated").sum() > 50
    monkeypatch.setattr(pp, "GRID_CHUNK_ROWS", chunk)
    _, grid2 = run(df.sample(frac=1.0, random_state=chunk))
    pd.testing.assert_frame_equal(grid2, grid, check_exact=True)


def test_tables_round_trip_through_parquet(tmp_path):
    res, grid = run(_mixed_record())
    footer = res.report
    tables = {
        "acc_native": res.native,
        "acc_grid_5hz": grid,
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
    # The grid built from the files equals the grid built in memory.
    rebuilt = grid_5hz(back["acc_native"], back["acc_segments"])
    pd.testing.assert_frame_equal(rebuilt, grid, check_exact=True)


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
    # No identifier or source path reaches any of the nine tables, their
    # reports or their Parquet footers (the custom key and ARROW:schema).
    ids = {
        "participant_id": "PX-SENTINEL",
        "source_participant_id": "SX-SENTINEL",
        "device_id": "DX-SENTINEL",
        "study_id": "ST-SENTINEL",
        "source_file": "/data/PX-SENTINEL/acc.csv",
    }
    res, grid = run(rows(times(5), **ids))
    q = quality_tables(res, grid, tz_name="UTC")  # so every table has rows
    f = feature_tables(res, grid, q.report)
    outputs = {
        "acc_native": (res.native, res.report),
        "acc_runs": (res.runs, res.report),
        "acc_segments": (res.segments, res.report),
        "acc_grid_5hz": (grid, res.report),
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


def test_scipy_only_in_features():
    # Within the accelerometer package SciPy is imported only by features.py,
    # and only as ``from scipy.signal import sosfilt``.
    package = Path(importlib.util.find_spec("cortex2_engine.accelerometer").origin)
    imports = []
    for path in sorted(package.parent.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imports += [(path.name, a.name, None) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                imports += [(path.name, node.module, a.name) for a in node.names]
    found = [i for i in imports if i[1].split(".")[0] == "scipy"]
    assert found == [("features.py", "scipy.signal", "sosfilt")]


def test_runs_without_other_packages():
    # preprocess, grid_5hz and write_table run with other common numeric or
    # CLI packages blocked, the unused declared ones included (SciPy is a
    # dependency of the features module, which the package imports).
    code = textwrap.dedent(
        """
        import pathlib, sys, tempfile
        for name in ("sklearn", "matplotlib", "numba", "polars",
                     "statsmodels", "pydantic", "typer"):
            sys.modules[name] = None
        import numpy as np, pandas as pd
        from cortex2_engine.accelerometer import grid_5hz, preprocess
        from cortex2_engine.accelerometer.tables import write_table
        t = 1_700_000_400_000 + np.arange(3000, dtype=np.int64) * 20
        x = np.sin(2 * np.pi * (t - t[0]) / 1000.0)
        df = pd.DataFrame({"timestamp_ms": t, "x": x, "y": 0.2, "z": 1.0, "unit": "g"})
        res = preprocess(df)
        grid = grid_5hz(res.native, res.segments)
        assert (grid["value_source"] == "aa_filtered").all() and len(grid) == 300
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "grid.parquet"
            write_table(grid, path, "acc_grid_5hz", res.report)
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
    from cortex2_engine.accelerometer import grid_5hz, preprocess, timing
    from cortex2_engine.accelerometer import pipeline as pp

    rate, n, chunk = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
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
    del df
    pp.GRID_CHUNK_ROWS = chunk
    tracemalloc.start()
    grid = grid_5hz(res.native, res.segments)
    grid_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(json.dumps([t.size, peak, len(grid), grid_peak]))
    """
)


def _traced_peaks(rate_hz: int, n: int, chunk: int) -> list[int]:
    """Rows, preprocess peak, grid rows and grid peak, in a fresh process."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [sys.executable, "-c", _MEMORY_CODE, str(rate_hz), str(n), str(chunk)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("rate_hz", [5, 50])
def test_memory_per_row(rate_hz):
    # Memory guard on jittered rows at 5 Hz (slot path) and 50 Hz (FIR). The
    # traced peak of preprocess is a cost per in-window row (about 104 B)
    # plus a fixed block (the bounded moving-window sort). The sort block is
    # shrunk here, so that, as in records of millions of rows, the per-row
    # steps set the peak; two sizes separate the two parts.
    chunk = 1 << 15
    n1, peak1, _, _ = _traced_peaks(rate_hz, 100_000, chunk)
    n2, peak2, n_grid, grid_peak = _traced_peaks(rate_hz, 300_000, chunk)
    per_row = (peak2 - peak1) / (n2 - n1)
    assert per_row < 125
    assert peak1 - per_row * n1 < 16 << 20
    if rate_hz == 5:
        # Slot path: the output columns (41 B per slot) plus temporaries
        # bounded by the slot chunk.
        assert grid_peak < 45 * n_grid + 200 * chunk
    else:
        # FIR path: per-slot arrays (output, brackets, support) plus one
        # block's working buffer; the strided window view is never allocated.
        assert grid_peak < 100 * n_grid + (4 << 20)
