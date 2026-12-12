"""Second devices: known limits of the current behaviour (preprocessing.md, section 2).

These tests record the current behaviour with second devices: cases that are
not detected or only partly detected, side effects of detection, and detected
controls. Update the expected results if detection behaviour changes. These
limits are documented in docs/accelerometer/preprocessing.md, section 2, and
quality.md, Limitations. Synthetic and seeded, under 20k rows each; the
expected outcomes were consistent across 30 synthetic seeds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cortex2_engine.accelerometer import (
    feature_tables,
    grid_5hz,
    preprocess,
    quality_tables,
)

T0 = 1_700_000_400_000  # a multiple of 10 min


def _device(
    rate,
    start_s,
    seconds,
    rng,
    *,
    offset_ms=0.0,
    scale=1.0,
    jitter_ms=1.0,
    walk=True,
    gravity_axis=2,
):
    """Times (int ms) and values (g): gravity on one axis, plus 1 Hz movement."""
    p = 1000.0 / rate * scale
    n = int(seconds * 1000.0 / p)
    t = T0 + start_s * 1000.0 + offset_ms + np.arange(n) * p
    t = np.round(t + rng.normal(0, jitter_ms, n)).astype(np.int64)
    xyz = np.zeros((n, 3))
    xyz[:, gravity_axis] = 1.0
    if walk:
        s = (t - T0) / 1000.0
        xyz[:, 0] += 0.3 * np.sin(2 * np.pi * s)
        xyz[:, 2] += 0.2 * np.sin(2 * np.pi * s + 0.7)
    return t, xyz + rng.normal(0, 0.003, (n, 3))


def _rows(*devices) -> pd.DataFrame:
    t = np.concatenate([d[0] for d in devices])
    v = np.concatenate([d[1] for d in devices])
    o = np.argsort(t, kind="stable")
    return pd.DataFrame(
        {"timestamp_ms": t[o], "x": v[o, 0], "y": v[o, 1], "z": v[o, 2], "unit": "g"}
    )


def _run(df, seconds):
    res = preprocess(df, window=(T0, T0 + seconds * 1000))
    grid = grid_5hz(res.native, res.segments)
    return res, grid, quality_tables(res, grid)


def _sum(q, col) -> float:
    return float(q.epochs[col].sum())


def _completeness(q) -> float:
    """native_completeness_rate_known: valid binned rows over Xm (NaN if none)."""
    xm = _sum(q, "native_expected_measured")
    return _sum(q, "n_native_valid_binned") / xm if xm else float("nan")


def _n_multi(res) -> int:
    return int((res.native["invalid_reason"] == "multi_source").sum())


@pytest.mark.parametrize("fast", [20, 50])
def test_slow_device_inside_fast_device_is_not_flagged(fast):
    # The lag test looks at lags up to MS_MAX_LAG (4), so a 5 Hz device
    # inside one 4x or more faster repeats over more rows than it can see
    # (mechanism inferred). Ratio 2 (5 + 10 Hz) is flagged; 5 + 20 and
    # 5 + 50 are not.
    rng = np.random.default_rng(fast)
    a = _device(5, 0, 30, rng)
    b = _device(fast, 0, 30, rng, offset_ms=7, scale=1.0003, walk=False, gravity_axis=0)
    res, _, q = _run(_rows(a, b), 30)
    assert _n_multi(res) == 0
    assert res.native["is_valid"].all()
    if fast == 50:
        assert res.runs["rate_bin_hz"].tolist() == [50.0]
        # The only symptom in the quality tables: completeness above 1.
        assert 1.05 < _completeness(q) < 1.15
    else:
        assert res.runs["rate_fit"].astype(str).tolist() == ["irregular"]
    # Control: a 2:1 rate ratio is detected.
    rng = np.random.default_rng(10)
    a = _device(5, 0, 120, rng)
    b = _device(10, 0, 120, rng, offset_ms=7, scale=1.0003, walk=False, gravity_axis=0)
    res, _, _ = _run(_rows(a, b), 120)
    assert (res.native["invalid_reason"] == "multi_source").all()


@pytest.mark.parametrize(("rate", "seconds"), [(5, 300), (50, 60)])
@pytest.mark.parametrize("fraction", [0.1, 0.25, 0.4])
def test_same_rate_offset_devices_are_flagged(rate, seconds, fraction):
    # Two devices of one rate a fixed share of a period apart, away from 0
    # and P/2: both are flagged multi_source throughout.
    rng = np.random.default_rng([rate, round(fraction * 100)])
    jitter = 1.0 if rate == 5 else 0.3
    offset = fraction * 1000 / rate
    a = _device(rate, 0, seconds, rng, jitter_ms=jitter)
    b = _device(rate, 0, seconds, rng, offset_ms=offset, jitter_ms=jitter, walk=False)
    res, _, _ = _run(_rows(a, b), seconds)
    assert _n_multi(res) >= 0.99 * len(res.native)


def test_same_phase_devices_shared_ms_left_unresolved():
    # Two devices of one rate on the same phase (timestamp SD 0.5 ms each)
    # share about half their milliseconds; the rest sit 1-2 ms apart, which
    # no lag pattern reads as two clocks, so nothing is multi_source. Shared
    # milliseconds are never averaged: they are source_ambiguous, which
    # splits the record into hundreds of segments, so completeness reads
    # about 1 (0.92-1.02) and the filter features never settle. The unshared
    # rows of both devices stay valid (documented limitation); the symptom
    # is a high same_ms_conflict_share in the quality footer.
    rng = np.random.default_rng([5, 0])
    a = _device(5, 0, 300, rng, jitter_ms=0.5)
    b = _device(5, 0, 300, rng, jitter_ms=0.5, walk=False)
    res, grid, q = _run(_rows(a, b), 300)
    assert _n_multi(res) == 0
    assert set(res.native["value_source"].astype(str)) == {"observed", "unresolved"}
    ambiguous = int((res.native["invalid_reason"] == "source_ambiguous").sum())
    assert ambiguous > 600
    assert q.report["n_native_same_ms_conflict"] == ambiguous
    assert q.report["same_ms_conflict_share"] == ambiguous / len(res.native) > 0.3
    assert len(res.segments) > 300
    assert 0.9 < _completeness(q) < 1.05
    ep = feature_tables(res, grid, q.report).epochs
    for name in ("hpfvm_mg", "sma_dynamic_mg"):
        e = ep[ep["feature"] == name]
        assert e["value"].isna().all() and (e["reason"] == "filter_settling").all()


def test_conflict_inside_multi_source_counts_in_the_footer():
    # A same-ms conflict inside a detected two-device stretch is unresolved
    # but multi_source (which outranks source_ambiguous); the footer counts
    # every unresolved millisecond, so it reads 1 with no source_ambiguous row.
    rng = np.random.default_rng(10)
    a = _device(5, 0, 120, rng)
    b = _device(10, 0, 120, rng, offset_ms=7, scale=1.0003, walk=False, gravity_axis=0)
    df = _rows(a, b)
    extra = df.iloc[[300]].assign(x=df["x"].iloc[300] + 0.5)
    res, _, q = _run(pd.concat([df, extra], ignore_index=True), 120)
    assert _n_multi(res) == len(res.native)
    assert (res.native["value_source"] == "unresolved").sum() == 1
    assert q.report["n_native_same_ms_conflict"] == 1


@pytest.mark.parametrize(
    "rate,seconds,start_s,length_s",
    [(5, 600, 240, 5), (50, 120, 30.0037, 60)],
)
def test_short_second_device_is_left_valid(rate, seconds, start_s, length_s):
    # A second device shorter than a rate run (MIN_RATE_RUN_MS) or a testable
    # span is never tested: a 5 s burst at 5 Hz, or 60 s at 50 Hz. Its rows
    # stay valid, except, at 50 Hz, the milliseconds the two devices share:
    # those are unresolved (source_ambiguous, under 5 %). The run that
    # absorbed it becomes rate_unstable, so the whole
    # record leaves the rate-known measure (observed-rate share about 0).
    rng = np.random.default_rng([rate, 5])
    a = _device(rate, 0, seconds, rng, jitter_ms=1.0 if rate == 5 else 0.0)
    b = _device(
        rate,
        start_s,
        length_s,
        rng,
        offset_ms=37 if rate == 5 else 0.0,
        scale=1.005,
        jitter_ms=1.0 if rate == 5 else 0.3,
        walk=False,
        gravity_axis=0,
    )
    res, _, q = _run(_rows(a, b), seconds)
    assert _n_multi(res) == 0
    invalid = res.native.loc[~res.native["is_valid"], "invalid_reason"]
    assert (invalid == "source_ambiguous").all()
    assert len(invalid) < 0.05 * len(res.native) and (rate == 50 or invalid.empty)
    assert res.runs["rate_unstable"].all()
    assert _sum(q, "ms_run_binned") == 0
    assert np.isnan(_completeness(q))
    assert _sum(q, "ms_run_uncertain") > 0.999 * seconds * 1000


def test_half_period_pair_reads_as_double_rate_and_grid_mixes_orientations():
    # Two 5 Hz devices half a period apart read as one 10 Hz device. The
    # doubled expected rate hides the extra rows from completeness; only the
    # value review flag shows it. The anti-alias grid averages the two
    # devices' axes, so grid VM reads about 0.71 g for two devices at 90 deg.
    rng = np.random.default_rng(100)
    a = _device(5, 0, 300, rng, jitter_ms=0.0)
    b = _device(
        5, 0, 300, rng, offset_ms=100, jitter_ms=0.0, walk=False, gravity_axis=0
    )
    res, grid, q = _run(_rows(a, b), 300)
    assert _n_multi(res) == 0
    assert res.runs["rate_bin_hz"].tolist() == [10.0]
    assert res.runs["value_pattern_unexplained"].all()
    assert abs(_completeness(q) - 1.0) < 0.01
    g = grid[grid["is_valid"]][["x_g", "y_g", "z_g"]].to_numpy()
    assert 0.65 < np.sqrt((g**2).sum(1)).mean() < 0.77


def test_second_device_start_edge_at_50hz():
    # At a detected 50 Hz second device the first ~0.3 s of it stays valid,
    # in the first device's segment (28 rows in each of 30 draws of this
    # record). Its grid slots are filter edges, but native rows alternate
    # between the devices. A 60 s second device at 50 Hz is not detected at
    # all (test_short_second_device_is_left_valid).
    rng = np.random.default_rng([50, 3, 0])
    a = _device(50, 0, 180, rng, jitter_ms=0.0)
    b = _device(
        50, 60.0037, 90, rng, scale=1.005, jitter_ms=0.3, walk=False, gravity_axis=0
    )
    res, _, _ = _run(_rows(a, b), 180)
    nat = res.native
    t = nat["timestamp_ms"]
    inside = t.between(b[0].min(), b[0].max())
    left = nat[inside & nat["is_valid"]]
    assert 0 < len(left) <= 40
    assert (left["timestamp_ms"] < b[0].min() + 500).all()
    invalid = nat.loc[inside & ~nat["is_valid"], "invalid_reason"]
    assert (invalid == "multi_source").all()
    assert (nat.loc[inside, "invalid_reason"] == "multi_source").mean() > 0.99


def test_detected_second_device_also_excludes_seconds_of_the_first():
    # A detected 5 Hz second device (another clock, 201 ms, timestamp SD
    # 1 ms): its whole span is multi_source, and so are about 3 s of the
    # first device after it ends and one row before it starts (mechanism
    # inferred). Those seconds leave both the native denominator
    # (multi-source time) and canonical coverage (window-based slots).
    rng = np.random.default_rng([5, 10, 0])
    a = _device(5, 0, 1200, rng, jitter_ms=0.0)
    b = _device(
        5, 400.037, 300, rng, scale=1.005, jitter_ms=1.0, walk=False, gravity_axis=0
    )
    res, _, q = _run(_rows(a, b), 1200)
    nat = res.native
    t, multi = nat["timestamp_ms"], nat["invalid_reason"] == "multi_source"
    b0, b1 = b[0].min(), b[0].max()
    assert multi[t.between(b0, b1)].all()
    assert 2_500 <= t[multi & (t > b1)].max() - b1 <= 4_000
    assert b0 - t[multi & (t < b0)].min() <= 100
    assert abs(_completeness(q) - 1.0) < 0.002
    multi_share = _sum(q, "ms_multi_source") / 1_200_000
    supported = _sum(q, "n_grid_slot_assigned") + _sum(q, "n_grid_interp_supported")
    coverage = supported / _sum(q, "n_grid_expected")
    assert abs(coverage - (1 - multi_share)) < 0.002
