"""Tests of accelerometer data quality (``accelerometer/quality.py``).

Every fixture is synthetic (at most 10k rows, except the memory guard's
subprocess records) and goes through the real
``preprocess`` and ``grid_5hz``. Calendar tests use targeted timestamps.
``gap_carry="midpoint"`` pins the midpoint carry as the labelled
sensitivity; the default is no carry.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib
import itertools
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

from cortex2_engine.accelerometer import (
    AccPreprocessConfig,
    day_starts_utc_ms,
    grid_5hz,
    preprocess,
    quality_tables,
    read_preprocess_outputs,
)
from cortex2_engine.accelerometer.sampling import INVALID_REASONS, UNIT_MIN_STILL_BLOCKS
from cortex2_engine.accelerometer.tables import check_table, write_table
from cortex2_engine.canonical.schemas import load_schema

T0 = 1_700_000_400_000  # a multiple of 10 min (2023-11-14 22:20 UTC)
HOUR = 3_600_000
NAMES = tuple(f"acc_quality_{t}" for t in ("epoch", "day", "hist", "record"))
SCHEMAS = {name: load_schema(name) for name in NAMES}
QUALITY = importlib.import_module("cortex2_engine.accelerometer.quality")
SAMPLING = importlib.import_module("cortex2_engine.accelerometer.sampling")
STATES = [
    f"ms_{s}"
    for s in (
        "multi_source",
        "run_binned",
        "run_uncertain",
        "run_rate_unknown",
        "gap_carried",
        "gap_carried_uncertain",
        "gap_rate_unknown",
    )
]
ROWS = [c.replace("ms_", "n_native_rows_") for c in STATES]
GAP_POLICIES = ("none", "midpoint")
GRID = [
    "n_grid_slot_assigned",
    "n_grid_interp_supported",
    "n_grid_interp_gap_filled",
    "n_grid_filtered_supported",
    "n_grid_filtered_gap_filled",
    "n_grid_filter_edge",
]


# ------------------------------------------------------------------- builders
def rows(t, xyz=None, unit="g") -> pd.DataFrame:
    t = np.asarray(t, dtype=np.int64)
    xyz = np.tile([0.0, 0.2, 1.0], (t.size, 1)) if xyz is None else xyz
    df = pd.DataFrame({"timestamp_ms": t, "x": xyz[:, 0], "y": xyz[:, 1]})
    df["z"] = xyz[:, 2]
    if unit is not None:
        df["unit"] = unit
    return df


def regular(rate, seconds, t0=T0) -> np.ndarray:
    return np.round(t0 + np.arange(round(seconds * rate)) * 1000 / rate).astype(
        np.int64
    )


def irregular(seconds, t0, seed=1) -> np.ndarray:
    """Intervals uniform in 100-400 ms: an ``irregular`` run."""
    steps = np.random.default_rng(seed).integers(100, 401, round(seconds * 4))
    return t0 + np.r_[0, np.cumsum(steps)][: steps.size]


def second_device() -> pd.DataFrame:
    """5 Hz for 20 min plus a second clock (201 ms) for 300 s: multi-source."""
    rng = np.random.default_rng(4)
    b = T0 + 400_037 + np.arange(1500) * 201.0 + rng.normal(0, 1.0, 1500)
    df = pd.concat([rows(regular(5, 1200)), rows(np.round(b).astype(np.int64))])
    return df.sort_values("timestamp_ms", kind="stable", ignore_index=True)


def quality(df, *, window=None, config=None, meta=None, **kwargs):
    """Runs preprocess, grid_5hz and quality_tables, checking the invariants."""
    res = preprocess(df, config, window=window, device_metadata=meta)
    grid = grid_5hz(res.native, res.segments)
    before = copy.deepcopy((res.native, res.runs, res.segments, res.report, grid))
    q = quality_tables(res, grid, **kwargs)
    after = (res.native, res.runs, res.segments, res.report, grid)
    # Verify that the inputs remain unchanged.
    for old, new in zip(before, after, strict=True):
        if isinstance(old, pd.DataFrame):
            pd.testing.assert_frame_equal(old, new, check_exact=True)
        else:
            assert old == new
    check(q, res, grid)
    return q, res, grid


def check(q, res, grid) -> None:
    """Check quality result invariants."""
    for name, table in zip(
        NAMES, (q.epochs, q.days, q.histograms, q.record), strict=True
    ):
        check_table(table, SCHEMAS[name])
    json.dumps(q.report, allow_nan=False)
    ep, rep = q.epochs, q.report
    ws, we, e_ms = rep["window_start_ms"], rep["window_end_ms"], rep["epoch_ms"]
    start = ep["epoch_start_ms"].to_numpy()
    length = np.minimum(start + e_ms, we) - np.maximum(start, ws)
    # The seven states partition the window in every epoch.
    assert np.array_equal(ep[STATES].sum(axis=1).to_numpy(), length)
    assert ep[STATES].to_numpy().sum() == we - ws
    assert ep[ROWS].to_numpy().sum() == len(res.native)
    # Days are exact unions of epochs (when days are computed).
    if len(q.days):
        days = q.days
        assert days["day_start_utc_ms"].iloc[0] <= ws < days["day_end_utc_ms"].iloc[0]
        assert days["day_start_utc_ms"].iloc[-1] < we <= days["day_end_utc_ms"].iloc[-1]
        for col in ep.columns[1:]:
            if ep[col].dtype.kind == "f":
                assert np.isclose(days[col].sum(), ep[col].sum(), rtol=1e-12)
            else:
                assert days[col].sum() == ep[col].sum(), col
        assert_days_clipped(q, res)
    else:
        assert rep["daily_status"] == "deferred_unknown_timezone"
    # Footer: policy, the hole/silence line and the same-ms conflict count.
    assert rep["gap_carry"] in QUALITY.GAP_CARRY
    assert rep["max_gap_ms"] == res.report["config"]["max_gap_ms"]
    assert rep["max_gap_ms_is_default"] is (rep["max_gap_ms"] == 1_000)
    conflict = int((res.native["n_merged"] >= 2).sum())
    assert conflict == int((res.native["value_source"] == "unresolved").sum())
    assert rep["n_native_same_ms_conflict"] == conflict
    if len(res.native):
        assert rep["same_ms_conflict_share"] == conflict / len(res.native)
    if rep["gap_carry"] == "none":
        for col in ("ms_gap_carried", "ms_gap_carried_uncertain"):
            assert (ep[col] == 0).all(), col
            assert (ep[col.replace("ms_", "n_native_rows_")] == 0).all(), col
        assert (ep["native_expected_gap_x1000"] == 0).all()
    # Rows and reasons agree with the preprocess report.
    words = dict(res.report["native"]["invalid_reason"])
    assert {r: int(ep[f"n_invalid_{r}"].sum()) for r in INVALID_REASONS} == words
    assert ep["n_native_batch"].sum() == res.report["batch"]["n_ms"]
    classes = ep.filter(like="n_invalid_binned_").sum(axis=1)
    assert (
        classes == ep["n_native_rows_run_binned"] - ep["n_native_valid_binned"]
    ).all()
    # Eligibility is counted from segment_id >= 0, inside the valid rows.
    zero = res.report["zero"]
    assert ep["n_native_ambiguous_zero"].sum() == zero["n_valid"]
    assert (
        rep["exclude_ambiguous_zero"] == res.report["config"]["exclude_ambiguous_zero"]
    )
    eb, eu = ep["n_native_eligible_binned"], ep["n_native_eligible_uncertain"]
    assert (eb <= ep["n_native_valid_binned"]).all()
    assert (eu <= ep["n_native_valid_uncertain"]).all()
    assert eb.sum() + eu.sum() <= (res.native["segment_id"] >= 0).sum()
    # Grid: provenance categories plus missing are the expected slots.
    present = ep[GRID].sum(axis=1)
    missing = ep["n_grid_expected"] - present
    assert (missing >= ep["n_grid_unavailable"]).all()
    assert (
        ep["n_grid_filtered_supported_weighted"] <= ep["n_grid_filtered_supported"]
    ).all()
    inside = grid["timestamp_ms"].between(ws, we - 1)
    assert present.sum() == inside.sum()
    assert q.record["n_grid_rows_outside_window"].iloc[0] == (~inside).sum()
    assert ep["n_grid_expected"].sum() == -(-we // 200) - -(-ws // 200)
    # Histograms add up to the epoch and record counts.
    hist = q.histograms.groupby("histogram", observed=False)["n"].sum()
    assert hist["valid_interval_ms"] == ep["n_valid_intervals"].sum()
    assert hist["segment_gap_ms"] == q.record["n_segment_gaps"].iloc[0]


def assert_days_clipped(q, res) -> None:
    """Each day, counted independently of the epochs.

    Day sums equal epoch sums even when an epoch is put in the wrong day, so
    each day is also checked against its own clipped length, its own native
    rows and its own slot count.
    """
    ws, we = q.report["window_start_ms"], q.report["window_end_ms"]
    a = np.maximum(q.days["day_start_utc_ms"].to_numpy(), ws)
    b = np.minimum(q.days["day_end_utc_ms"].to_numpy(), we)
    assert q.days[STATES].sum(axis=1).tolist() == (b - a).tolist()
    t = res.native["timestamp_ms"].to_numpy()
    n_rows = np.searchsorted(t, b, "left") - np.searchsorted(t, a, "left")
    assert q.days[ROWS].sum(axis=1).tolist() == n_rows.tolist()
    slots = -(-b // 200) - -(-a // 200)
    assert q.days["n_grid_expected"].tolist() == slots.tolist()


def total(q, col) -> float:
    return q.epochs[col].sum()


def measures(q) -> dict[str, float]:
    """Record-level derived measures (acc_quality_epoch ``derived:``); NA is NaN."""
    e = q.epochs.sum()

    def na(a, b):
        return a / b if b else np.nan

    w = sum(e[s] for s in STATES)
    xm, xu = e["native_expected_measured"], e["native_expected_uncertain"]
    xr = e["native_expected_run_x1000"] / 1000
    xg = e["native_expected_gap_x1000"] / 1000
    vb, eb = e["n_native_valid_binned"], e["n_native_eligible_binned"]
    n_valid = e[ROWS].sum() - sum(e[f"n_invalid_{r}"] for r in INVALID_REASONS)
    f, prov = q.report["expected_rate_hz"], q.report["expected_rate_provenance"]
    verified = prov.startswith("verified")
    midpoint = q.report["gap_carry"] == "midpoint"
    protocol = na(n_valid, w * f / 1000) if f else np.nan
    n_eligible = n_valid
    if q.report["exclude_ambiguous_zero"]:
        n_eligible -= e["n_native_ambiguous_zero"]
    protocol_eligible = na(n_eligible, w * f / 1000) if f else np.nan
    supported = e[["n_grid_slot_assigned", "n_grid_interp_supported"]].sum()
    supported += e["n_grid_filtered_supported"]
    observed = na(e["ms_run_binned"], w)
    unknown = e["ms_run_rate_unknown"] + e["ms_gap_rate_unknown"]
    carried_share = na(e["ms_run_binned"] + e["ms_gap_carried"], w)
    return {
        "native_completeness_rate_known": na(vb, xm),
        "feature_eligible_completeness_rate_known": na(eb, xm),
        "native_completeness_rate_bin": na(vb, xr),
        "native_completeness_verified": protocol if verified else np.nan,
        "native_completeness_assumed": protocol if prov == "assumed" else np.nan,
        "feature_eligible_completeness_verified": (
            protocol_eligible if verified else np.nan
        ),
        "feature_eligible_completeness_assumed": (
            protocol_eligible if prov == "assumed" else np.nan
        ),
        "native_completeness_rate_uncertain": na(e["n_native_valid_uncertain"], xu),
        "canonical_coverage": na(supported, e["n_grid_expected"]),
        "observed_rate_share": observed,
        "rate_known_share": 1.0 if verified else observed,
        "ms_rate_unobserved": w - e["ms_run_binned"],
        "ms_rate_unknown": 0 if verified else unknown,
        "ms_rate_uncertain": e["ms_run_uncertain"] + e["ms_gap_carried_uncertain"],
        "ms_silence": e[STATES[4:]].sum(),
        "shortfall_clock": xr - xm,
        "native_completeness_midpoint_carry": na(vb, xr + xg) if midpoint else np.nan,
        "rate_known_share_midpoint_carry": carried_share if midpoint else np.nan,
    }


def expected(q) -> float:
    """Xr + Xg of the record, in samples (Xg is 0 with no carry)."""
    return (
        total(q, "native_expected_run_x1000") + total(q, "native_expected_gap_x1000")
    ) / 1000


# ------------------------------------------------------------------- tests
def all_states_record() -> pd.DataFrame:
    """Multi-source, binned, irregular and rate-unknown runs, with gaps."""
    df = second_device()
    t_irr = irregular(60, T0 + 1_230_000)
    t_unknown = regular(5, 2, T0 + 1_300_000 + 2 * HOUR)  # 10 rows, no rate
    return pd.concat([df, rows(t_irr), rows(t_unknown)], ignore_index=True)


@pytest.mark.parametrize("gap_carry", ["none", "midpoint"])
def test_time_states_partition_window(gap_carry):
    df = all_states_record()
    window = (T0 - 60_000, T0 + 1_320_000 + 2 * HOUR)
    q, res, _ = quality(df, window=window, tz_name="UTC", gap_carry=gap_carry)
    fits = res.runs["rate_fit"].astype(str).tolist()
    assert {"binned", "irregular", "too_short"} <= set(fits)
    assert (res.runs["rate_source"] == "none").sum() == 1
    totals = q.epochs[STATES].sum()
    carried = ["ms_gap_carried", "ms_gap_carried_uncertain"]
    if gap_carry == "none":
        assert (totals[carried] == 0).all()
        totals = totals.drop(carried)
    assert (totals > 0).all(), totals[totals == 0]
    assert (
        q.days[STATES].sum(axis=1).tolist()
        == (
            np.minimum(q.days["day_end_utc_ms"], window[1])
            - np.maximum(q.days["day_start_utc_ms"], window[0])
        ).tolist()
    )


def test_empty_epoch_keeps_expected():
    # 5 Hz with a 30 s hole from 20 s to 50 s (quality.md section 4). With no carry
    # the empty epochs keep their window-based denominators (grid slots, and
    # time x f under an external rate); the conditional native measure is
    # NA there, never 0.
    t = regular(5, 120)
    t = t[(t < T0 + 20_000) | (t >= T0 + 50_000)]
    assumed = {"expected_rate_hz": 5, "expected_rate_provenance": "assumed"}
    q, _, _ = quality(rows(t), window=(T0, T0 + 120_000), tz_name="UTC", **assumed)
    hole = q.epochs.iloc[2:5]
    # The second run's support starts 100 ms before its first sample.
    assert hole["native_expected_run_x1000"].tolist() == [0, 0, 500]
    assert hole["native_expected_measured"].tolist() == [0, 0, 0.5]
    assert hole["n_native_valid_binned"].tolist() == [0, 0, 0]
    # Measure 1 per epoch: NA with no run time, but 0 in the epoch that holds
    # only the 100 ms support sliver before the run's first sample
    # (quality.md, Limitations).
    per_epoch = hole["n_native_valid_binned"] / hole["native_expected_measured"]
    np.testing.assert_array_equal(per_epoch.to_numpy(), [np.nan, np.nan, 0.0])
    assert hole["n_grid_expected"].tolist() == [50, 50, 50]
    assert (hole[STATES].sum(axis=1) * 5 / 1000).tolist() == [50, 50, 50]
    day = q.days.iloc[0]
    assert day["n_grid_expected"] == 600
    assert day[STATES].sum() * 5 / 1000 == 600  # the assumed-rate denominator
    # Run supports [0, 19.9 s) and [49.9 s, 119.9 s); the rest is silence.
    assert day["native_expected_measured"] == (19_900 + 70_000) * 5 / 1000
    m = measures(q)
    assert m["native_completeness_assumed"] == 450 / 600
    assert m["native_completeness_rate_known"] == 450 / 449.5
    assert np.isnan(m["native_completeness_verified"])

    # Sensitivity: the midpoint carry fills the hole at the bin.
    q, _, _ = quality(
        rows(t), window=(T0, T0 + 120_000), tz_name="UTC", gap_carry="midpoint"
    )
    ep = q.epochs
    hole = ep.iloc[2:5]
    native = hole["native_expected_run_x1000"] + hole["native_expected_gap_x1000"]
    assert native.tolist() == [50_000, 50_000, 50_000]
    assert hole["n_native_valid_binned"].tolist() == [0, 0, 0]
    assert hole["n_grid_expected"].tolist() == [50, 50, 50]
    assert hole[GRID].to_numpy().sum() == 0
    # The empty epochs stay in the day denominator: 120 s at 5 Hz.
    day = q.days.iloc[0]
    assert (
        day["native_expected_run_x1000"] + day["native_expected_gap_x1000"] == 600_000
    )
    assert day["n_grid_expected"] == 600


def test_rate_unknown_is_na_not_zero():
    # Ten samples: a too_short run with no binned run to borrow from.
    t = regular(5, 2, T0 + 20_000)
    q, res, _ = quality(rows(t), window=(T0, T0 + 60_000))
    assert res.runs["rate_source"].astype(str).tolist() == ["none"]
    assert total(q, "ms_run_rate_unknown") == 9 * 200 + 1
    assert total(q, "ms_gap_rate_unknown") == 60_000 - (9 * 200 + 1)
    assert expected(q) == 0  # completeness is NA (0 / 0), never 0
    assert total(q, "native_expected_uncertain") == 0
    assert total(q, "n_native_rows_run_rate_unknown") == 10
    assert total(q, "n_grid_unavailable") == 10  # no grid, the slots shown
    assert q.days.empty  # no zone: days deferred

    # Rows but no run at all (all values NaN): the window is gap_rate_unknown.
    nan = rows(regular(5, 10, T0 + 20_000), np.full((50, 3), np.nan))
    q, res, _ = quality(nan, window=(T0, T0 + 60_000))
    assert res.runs.empty
    assert total(q, "ms_gap_rate_unknown") == 60_000
    assert total(q, "n_native_rows_gap_rate_unknown") == 50
    assert expected(q) == 0


def _gap_case(case: str):
    """Records for the carry rule; the window ends where the last support does."""
    a = regular(5, 60)
    if case == "same_bin":
        return rows(np.r_[a, regular(5, 60, T0 + 90_000)]), (T0, T0 + 149_900)
    if case == "different_bins":
        return rows(np.r_[a, regular(10, 60, T0 + 90_000)]), (T0, T0 + 149_950)
    if case == "too_short_between":
        t = np.r_[a, regular(5, 2, T0 + 70_000), regular(5, 60, T0 + 82_000)]
        return rows(t), (T0, T0 + 141_900)
    if case == "irregular_between":
        t = np.r_[a, irregular(60, T0 + 70_000), regular(5, 60, T0 + 140_000)]
        return rows(t), (T0, T0 + 199_900)
    return rows(a), (T0 - 20_000, T0 + 80_000)  # record ends


@pytest.mark.parametrize(
    "case",
    ["same_bin", "different_bins", "too_short_between", "irregular_between", "ends"],
)
def test_gap_carry_rule(case):
    # The midpoint carry, kept bit for bit as the labelled sensitivity.
    df, window = _gap_case(case)
    q, res, _ = quality(df, window=window, gap_carry="midpoint")
    s = q.epochs[STATES].sum()
    gap_x1000 = total(q, "native_expected_gap_x1000")
    assert s["ms_gap_rate_unknown"] == s["ms_multi_source"] == 0
    if case == "same_bin":
        # Run supports end 100 ms past the samples: [59.9 s, 89.9 s) carried.
        assert s["ms_gap_carried"] == 30_000 and gap_x1000 == 30_000 * 5
    elif case == "different_bins":
        # [59.9 s, 89.95 s) split at 74.925 s: each half at its own bin.
        assert s["ms_gap_carried"] == 30_050
        assert gap_x1000 == 15_025 * 5 + 15_025 * 10
    elif case == "too_short_between":
        assert res.runs["rate_fit"].astype(str).tolist()[1] == "too_short"
        assert res.runs["rate_source"].astype(str).tolist()[1] == "neighbour_segment"
        # The burst keeps its own time as uncertain; each gap beside it is
        # split, half carried at the bin, half at the burst's rate.
        assert s["ms_run_uncertain"] == 2_000
        assert s["ms_gap_carried"] == s["ms_gap_carried_uncertain"] == 10_000
        assert gap_x1000 == 10_000 * 5
        assert total(q, "native_expected_uncertain") == pytest.approx(12_000 * 5 / 1000)
    elif case == "irregular_between":
        assert res.runs["rate_fit"].astype(str).tolist()[1] == "irregular"
        assert s["ms_run_uncertain"] > 0
        # Two gaps, each split at its midpoint: the halves differ by <= 1 ms.
        assert abs(s["ms_gap_carried"] - s["ms_gap_carried_uncertain"]) <= 2
    else:
        # Silence at the window ends is carried from the one run beside it.
        assert s["ms_gap_carried"] == 19_900 + 20_100
        assert gap_x1000 == 40_000 * 5


def test_stray_sample_in_long_silence():
    # Two 60 s runs 20 h apart. Under the midpoint sensitivity they are
    # carried end to end, and one stray sample at 10 h (a too_short run with
    # no rate) takes the half of the silence on each side out of the carried
    # denominator: the share halves and the carried completeness about
    # doubles (the stray-sample effect, quality.md section 3). With no carry
    # the stray sample changes no measure but the rate-unknown time it
    # occupies.
    t = np.r_[regular(5, 60), regular(5, 60, T0 + 20 * HOUR)]
    window = (T0, T0 + 20 * HOUR + 60_000)
    m = {}
    for policy, stray in itertools.product(("midpoint", "none"), (0, 1)):
        times = np.sort(np.r_[t, [T0 + 10 * HOUR] * stray])
        q, res, _ = quality(rows(times), window=window, gap_carry=policy)
        m[policy, stray] = measures(q)
    assert res.runs["rate_source"].astype(str).tolist() == ["run", "none", "run"]
    s = q.epochs[STATES].sum()
    assert s["ms_gap_rate_unknown"] == 35_970_100 + 35_969_999
    share = [m["midpoint", k]["rate_known_share_midpoint_carry"] for k in (0, 1)]
    carried = [m["midpoint", k]["native_completeness_midpoint_carry"] for k in (0, 1)]
    assert share[0] == 1 and share[1] == pytest.approx(0.5008, abs=1e-4)
    assert carried[1] / carried[0] == pytest.approx(1 / share[1])
    a, b = m["none", 0], m["none", 1]
    for key, value in a.items():
        if key not in ("ms_silence", "native_completeness_rate_uncertain"):
            assert value == b[key] or np.isnan(value) and np.isnan(b[key]), key
    assert a["ms_silence"] - b["ms_silence"] == 1  # the stray sample's 1 ms


def test_max_gap_continuity():
    def hole(dt_ms, policy="midpoint"):
        a = regular(5, 60)
        b = regular(5, 60, int(a[-1]) + dt_ms)
        return quality(
            rows(np.r_[a, b]), window=(T0, int(b[-1]) + 100), gap_carry=policy
        )

    # No carry: a hole up to max_gap_ms is inside its run and counted at the
    # run's observed rate (level 3); one ms more is silence, and the
    # rate-known denominator drops by about (gap - P) x f samples (a jump).
    n1, n2 = (measures(hole(dt, "none")[0]) for dt in (1_000, 1_001))
    assert n1["native_completeness_rate_known"] == pytest.approx(600 / 603.5)
    assert n2["native_completeness_rate_known"] == pytest.approx(600 / 599.5)
    assert n1["ms_silence"] == 0 and n2["ms_silence"] == 801
    assert n1["observed_rate_share"] == 1 > n2["observed_rate_share"]

    q1, r1, _ = hole(1_000)  # bridged: one run
    q2, r2, _ = hole(1_001)  # split: two runs
    assert len(r1.runs) == 1 and len(r2.runs) == 2
    short1 = expected(q1) - total(q1, "n_native_valid_binned")
    short2 = expected(q2) - total(q2, "n_native_valid_binned")
    assert short1 == pytest.approx(3.5) and short2 == pytest.approx(3.505)
    assert abs(short1 - short2) < 1
    assert total(q1, "ms_gap_carried") == 0 and total(q2, "ms_gap_carried") == 801
    assert total(q1, "n_intervals_bridging_missing") == 1
    assert total(q2, "n_intervals_bridging_missing") == 0
    assert q2.record["n_segment_gaps"].iloc[0] == 1


def _parts(q) -> dict[str, float]:
    xr = total(q, "native_expected_run_x1000") / 1000
    xm = total(q, "native_expected_measured")
    rows_b = total(q, "n_native_rows_run_binned")
    return {
        "clock": xr - xm,
        "delivery": xm - rows_b,
        "invalid": rows_b - total(q, "n_native_valid_binned"),
        "gap": total(q, "native_expected_gap_x1000") / 1000,
        "xr": xr,
        "xm": xm,
    }


@pytest.mark.parametrize("case", ["clock", "loss", "out_of_range"])
def test_shortfall_parts(case):
    if case == "clock":
        t = np.round(T0 + np.arange(594) * 1000 / 4.95).astype(np.int64)
        df = rows(t)
    elif case == "loss":
        t = regular(5, 120)
        keep = np.random.default_rng(2).random(t.size) >= 0.10
        keep[[0, -1]] = True
        df = rows(t[keep])
    else:
        df = rows(regular(5, 120))
        df.loc[100:104, "x"] = 40.0
    q, res, _ = quality(df, window=(T0, int(df["timestamp_ms"].max()) + 100))
    assert res.runs["rate_fit"].astype(str).tolist() == ["binned"]
    p = _parts(q)
    shortfall = expected(q) - total(q, "n_native_valid_binned")
    assert p["clock"] + p["delivery"] + p["invalid"] + p["gap"] == pytest.approx(
        shortfall
    )
    if case == "clock":
        assert p["clock"] / p["xr"] == pytest.approx(0.01, abs=0.001)
        assert abs(p["delivery"]) < 1
    elif case == "loss":
        assert p["clock"] == pytest.approx(0, abs=1e-9)
        assert p["delivery"] / p["xm"] == pytest.approx(0.10, abs=0.03)
    else:
        assert p["invalid"] == 5
        assert total(q, "n_invalid_binned_confirmed_invalid") == 5


@pytest.mark.parametrize("rate", [5, 25, 100])
def test_expected_exact_and_additive(rate):
    # The run support ends half a period after the last sample. With no
    # carry the rest of the window is rate-unknown; under the midpoint
    # sensitivity it is carried, so every epoch expects exactly 10 s x rate.
    cols = ["native_expected_run_x1000", "native_expected_gap_x1000"]
    half = 500 // rate
    for policy in GAP_POLICIES:
        q, _, _ = quality(
            rows(regular(rate, 60)),
            window=(T0, T0 + 60_000),
            tz_name="Europe/London",
            gap_carry=policy,
        )
        native = q.epochs[cols].sum(axis=1)
        assert native.sum() == q.days[cols].to_numpy().sum()
        assert q.epochs[cols[0]].sum() == (60_000 - half) * rate
        if policy == "midpoint":
            assert (native == 10_000 * rate).all()  # every 10 s epoch, exactly
            assert native.sum() == 60_000 * rate
        else:
            assert q.epochs[cols[1]].sum() == 0
            assert total(q, "ms_gap_rate_unknown") == half


@pytest.mark.parametrize("hole", [200, 401])
def test_rate_change_straddle_is_the_sum_of_its_parts(hole):
    # The supports touch (200 ms) or leave a 251 ms hole (401 ms) inside one
    # recording segment: either way the runs meet at the midpoint, rounded
    # up so both end samples stay in their runs, and nothing is carried.
    slow = regular(5, 120)
    t = np.r_[slow, regular(10, 120, int(slow[-1]) + hole)]
    we = int(t[-1]) + 50
    q, res, _ = quality(rows(t), window=(T0, we))
    assert res.runs["rate_bin_hz"].tolist() == [5.0, 10.0]
    assert res.runs["recording_segment_id"].nunique() == 1
    end0, start1 = res.runs["end_ms"].iloc[0], res.runs["start_ms"].iloc[1]
    m = (end0 + start1 + 1) // 2  # where the two supports meet
    k = (m - T0) // 10_000
    e0 = T0 + k * 10_000
    want = (m - e0) * 5 + (e0 + 10_000 - m) * 10
    assert q.epochs["native_expected_run_x1000"].iloc[k] == want
    assert total(q, "native_expected_run_x1000") == (m - T0) * 5 + (we - m) * 10
    assert total(q, "ms_run_binned") == we - T0
    assert total(q, "ms_gap_carried") == 0


def test_uncertain_never_pooled():
    t = irregular(60, T0)
    q, res, _ = quality(rows(t), window=(T0, int(t[-1]) + 1))
    assert res.runs["rate_fit"].astype(str).tolist() == ["irregular"]
    for col in (
        "ms_run_binned",
        "ms_gap_carried",
        "native_expected_run_x1000",
        "native_expected_gap_x1000",
        "native_expected_measured",
        "n_native_valid_binned",
        "n_native_rows_run_binned",
    ):
        assert total(q, col) == 0, col
    assert total(q, "native_expected_uncertain") > 0
    assert total(q, "n_native_valid_uncertain") == len(t)


def test_unstable_binned_run_is_uncertain():
    # A 10 s burst at 10 Hz inside 30 min of 5 Hz: one binned run with
    # rate_unstable, so uncertain.
    a = regular(5, 900)
    burst = regular(10, 10, int(a[-1]) + 100)
    t = np.r_[a, burst, regular(5, 900, int(burst[-1]) + 200)]
    q, res, _ = quality(rows(t), window=(T0, int(t[-1]) + 100))
    assert res.runs[["rate_fit", "rate_unstable"]].astype(str).values.tolist() == [
        ["binned", "True"]
    ]
    s = q.epochs[STATES].sum()
    assert s["ms_run_binned"] == 0 and s["ms_run_uncertain"] == s.sum()
    assert total(q, "native_expected_run_x1000") == 0
    assert total(q, "native_expected_uncertain") == pytest.approx(s.sum() * 5 / 1000)


def test_rows_off_timeline_in_carried_gap():
    # 30 s of non-finite rows between two binned runs: the rows lie in carried
    # gap time and count towards recording completeness, not validity.
    df = rows(regular(5, 120))
    df.loc[200:349, ["x", "y", "z"]] = np.nan
    q, _, _ = quality(df, window=(T0, T0 + 120_000))
    # No carry: the rows lie in rate-unknown silence and leave the
    # rate-known denominator, but stay counted.
    assert total(q, "ms_gap_rate_unknown") == 30_100  # [39.9 s, 70.0 s)
    assert total(q, "n_native_rows_gap_rate_unknown") == 150
    assert measures(q)["native_completeness_rate_known"] == 450 / 449.5
    q, _, _ = quality(df, window=(T0, T0 + 120_000), gap_carry="midpoint")
    assert total(q, "ms_gap_carried") == 30_100
    assert total(q, "n_native_rows_gap_carried") == 150
    assert total(q, "n_native_rows_gap_rate_unknown") == 0
    rows_b = total(q, "n_native_rows_run_binned")
    assert rows_b == total(q, "n_native_valid_binned") == 450
    assert (rows_b + total(q, "n_native_rows_gap_carried")) / expected(q) == 1


def test_rows_off_timeline_in_uncertain_carried_gap():
    # The same between two irregular runs: carried at their estimated rate,
    # rows counted in the uncertain carried state, never in the binned one.
    t = irregular(200, T0)
    df = rows(t)
    off = (t >= T0 + 90_000) & (t < T0 + 110_000)
    df.loc[off, ["x", "y", "z"]] = np.nan
    q, _, _ = quality(df, window=(T0, int(t[-1]) + 1))
    assert total(q, "n_native_rows_gap_rate_unknown") == off.sum()
    q, res, _ = quality(df, window=(T0, int(t[-1]) + 1), gap_carry="midpoint")
    assert set(res.runs["rate_fit"].astype(str)) == {"irregular"}
    assert total(q, "n_native_rows_gap_carried_uncertain") == off.sum()
    assert total(q, "ms_gap_carried_uncertain") > 0
    assert total(q, "ms_gap_carried") == total(q, "n_native_rows_gap_carried") == 0


def test_invalid_class_split():
    # Each binned invalid row lands in its own invalid_class column. An
    # ambiguous zero is valid: in no invalid class, only out of eligibility.
    df = rows(regular(5, 60))
    df.loc[30, ["x", "y", "z"]] = 0.0  # ambiguous zero: valid, not eligible
    df.loc[60, "x"] = 40.0  # out_of_range: confirmed invalid
    q, _, _ = quality(df)
    got = {c: total(q, c) for c in q.epochs.columns if "n_invalid_binned_" in c}
    assert got == {
        "n_invalid_binned_source": 0,
        "n_invalid_binned_unavailable": 0,
        "n_invalid_binned_confirmed_invalid": 1,
    }
    vb, eb = total(q, "n_native_valid_binned"), total(q, "n_native_eligible_binned")
    assert vb - eb == total(q, "n_native_ambiguous_zero") == 1


@pytest.mark.parametrize("period", [200, 40, 10])
def test_missing_sample_interval_ties(period):
    t = regular(1000 // period, 30)
    tie = int(np.searchsorted(t, T0 + 20_000))
    late = int(np.searchsorted(t, T0 + 10_000))
    t[tie] += period // 2  # an interval of exactly 1.5 P: not missing
    t[late] += period // 2 + 1  # 1.5 P + 1 ms: missing, across the 10 s edge
    q, _, grid = quality(rows(t), window=(T0, T0 + 30_000))
    ep = q.epochs
    # One bin per ms: 1.5 P and 1.5 P + 1 land in their own bins.
    hist = q.histograms.query("histogram == 'valid_interval_ms'")
    n = dict(zip(hist["bin"], hist["n"], strict=True))
    half = period // 2
    assert {k: n[k] for k in (half - 1, half, 3 * half, 3 * half + 1)} == {
        half - 1: 1,
        half: 1,
        3 * half: 1,
        3 * half + 1: 1,
    }
    assert ep["n_intervals_bridging_missing"].tolist() == [0, 1, 0]
    assert ep["ms_intervals_bridging_missing"].sum() == period * 3 // 2 + 1
    # Inclusion: a gap-filled slot lies in an epoch with a bridging interval.
    filled = ep["n_grid_interp_gap_filled"] + ep["n_grid_filtered_gap_filled"]
    assert filled.sum() >= 1
    assert (ep.loc[filled > 0, "n_intervals_bridging_missing"] > 0).all()
    assert grid.loc[grid["is_gap_filled"], "timestamp_ms"].tolist() == [T0 + 10_000]


def test_grid_partition():
    # Slot path (5 Hz), then the anti-alias path (50 Hz) in one recording
    # segment: the epoch at the change holds both kinds of rows.
    slow = regular(5, 120, T0 + 50)  # off the slots: the inferred window
    fast = regular(50, 120, int(slow[-1]) + 200)
    fast = fast[(fast < fast[3000]) | (fast >= fast[3000] + 600)]  # a 600 ms hole
    t = np.r_[slow, fast]
    q, res, grid = quality(rows(t))
    assert res.segments["grid_path"].astype(str).tolist() == ["slot", "aa"]
    ep = q.epochs
    mixed = (ep["n_grid_slot_assigned"] > 0) & (
        ep["n_grid_filtered_supported"] + ep["n_grid_filter_edge"] > 0
    )
    assert mixed.sum() == 1
    assert q.record["n_grid_rows_outside_window"].iloc[0] == 1  # slot rounding
    # Weighted: supported filtered rows with a weight > 0.
    aa = grid["value_source"] == "aa_filtered"
    w = grid["filter_gap_weight"].astype(np.float64)
    supported_w = aa & grid["is_valid"] & ~grid["is_gap_filled"] & (w > 0)
    assert total(q, "n_grid_filtered_supported_weighted") == supported_w.sum() > 0
    # The weight sum is over category 6 only, never the filter edges: a 5 to
    # 10 Hz record has edge rows with a weight > 0.
    q6, _, g6 = quality(rows(np.r_[regular(5, 30), regular(10, 30, T0 + 30_000)]))
    for qq, gg in ((q, grid), (q6, g6)):
        aa = gg["value_source"] == "aa_filtered"
        w = gg["filter_gap_weight"].astype(np.float64)
        assert total(qq, "filter_gap_weight_sum") == pytest.approx(
            w[aa & gg["is_valid"]].sum()
        )
    assert w[aa & ~g6["is_valid"]].sum() > 0
    # Deleting native rows only lowers canonical coverage.
    supported = ["n_grid_slot_assigned", "n_grid_interp_supported"]
    supported += ["n_grid_filtered_supported"]
    drop = np.random.default_rng(5).choice(t.size - 2, 40, replace=False) + 1
    q2, _, _ = quality(rows(np.delete(t, drop)), window=(int(t[0]), int(t[-1]) + 1))
    assert (q2.epochs[supported].sum(axis=1) <= ep[supported].sum(axis=1)).all()
    assert q2.epochs[supported].to_numpy().sum() < ep[supported].to_numpy().sum()


def test_grid_unavailable_segment():
    # 2 Hz (below the slot band) and ten samples with no rate: no grid.
    slow = regular(2, 60)
    burst = regular(5, 2, int(slow[-1]) + 10_000)
    q, res, grid = quality(rows(np.r_[slow, burst]))
    why = res.segments["grid_unavailable_reason"].astype(str).tolist()
    assert why == ["rate_below_slot_band", "rate_unknown"]
    assert grid.empty
    seg = res.segments
    slots = (seg["end_ms"] // 200 - -(-seg["start_ms"] // 200) + 1).sum()
    assert total(q, "n_grid_unavailable") == slots
    assert total(q, "n_native_rows_run_uncertain") == slow.size
    assert total(q, "n_native_rows_run_rate_unknown") == burst.size


def test_multi_source_state():
    q, res, _ = quality(second_device(), tz_name="UTC", gap_carry="midpoint")
    ep = q.epochs
    full = ep["ms_multi_source"] == 10_000
    assert full.sum() >= 25  # most of the 300 s overlap
    inside = ep[full]
    for col in ("native_expected_run_x1000", "native_expected_gap_x1000", *GRID):
        assert (inside[col] == 0).all(), col
    assert (inside["n_native_rows_multi_source"] > 0).all()
    assert (
        total(q, "n_invalid_multi_source")
        == (res.report["native"]["invalid_reason"]["multi_source"])
    )
    assert (inside["n_grid_expected"] == 50).all()  # all missing
    # Multi-source time is the union of [start_ms, end_ms + 1) of the events.
    ws = res.report["window_start_ms"]
    cover = np.zeros(res.report["window_end_ms"] - ws, bool)
    for e in res.report["events"]:
        if e["event_type"] == "multi_source_window":
            cover[e["start_ms"] - ws : e["end_ms"] - ws + 1] = True
    assert total(q, "ms_multi_source") == cover.sum()
    # Silence beside it is split: the half next to multi-source time (50 and
    # 49 ms at the two ends, 21 ms between events) is gap_rate_unknown with no
    # expected count; the half next to a binned run is carried.
    assert total(q, "ms_gap_rate_unknown") == 120
    assert total(q, "ms_gap_carried") == 100
    assert total(q, "native_expected_gap_x1000") == 100 * 5
    # No carry: all 220 ms of silence is rate-unknown.
    q, _, _ = quality(second_device(), tz_name="UTC")
    assert total(q, "ms_gap_rate_unknown") == 220


def _reason_records():
    t = regular(5, 120)
    df = rows(t)
    df.loc[10, "x"] = np.nan  # non_finite
    df.loc[20, "x"] = 40.0  # out_of_range
    df.loc[30, ["x", "y", "z"]] = 0.0  # ambiguous zero: valid, no reason
    tb = int(t[300]) + 50  # a batch burst, one millisecond in conflict
    burst = rows([tb, tb + 1, tb + 2, tb])
    burst.loc[3, "x"] = 0.5
    yield pd.concat([df, burst], ignore_index=True)
    yield second_device()  # multi_source
    conflict = rows(t)
    conflict.loc[:50, "unit"] = "m/s^2"
    yield conflict  # unit_conflict
    moving = rows(t, np.random.default_rng(3).normal(0, 0.5, (t.size, 3)), None)
    yield moving  # unit_unknown


def test_invalid_reason_counts():
    seen = set()
    for df in _reason_records():
        q, res, _ = quality(df)  # check(): sums equal the report
        counts = res.report["native"]["invalid_reason"]
        seen |= {r for r, n in counts.items() if n}
        assert total(q, "n_native_batch") == res.report["batch"]["n_ms"]
    assert seen == set(INVALID_REASONS)

    # An epoch of out-of-range values: valid completeness 0, recording 1.
    df = rows(regular(5, 60))
    df.loc[100:149, "x"] = 40.0  # 20-30 s
    q, _, _ = quality(df, window=(T0, T0 + 60_000))
    e = q.epochs.iloc[2]
    x = (e["native_expected_run_x1000"] + e["native_expected_gap_x1000"]) / 1000
    assert e["n_native_valid_binned"] / x == 0
    assert (e["n_native_rows_run_binned"] + e["n_native_rows_gap_carried"]) / x == 1


def test_mismatched_inputs_refused():
    res = preprocess(rows(regular(5, 60)))
    other = preprocess(rows(regular(5, 60, T0 + 1_000)))
    grid = grid_5hz(res.native, res.segments)
    other_grid = grid_5hz(other.native, other.segments)
    swaps = [
        (dataclasses.replace(res, native=other.native), grid),
        (dataclasses.replace(res, runs=preprocess(rows(regular(10, 60))).runs), grid),
        (dataclasses.replace(res, report=other.report | {"native": {"n_ms": 1}}), grid),
        (res, other_grid),
        (res, grid.iloc[:-1]),
    ]
    # The report of a same-length record with another invalid reason, and a
    # run rate that disagrees with its segments.
    out_of_range = rows(regular(5, 60))
    out_of_range.loc[100, "x"] = 40.0
    swaps.append(
        (dataclasses.replace(res, report=preprocess(out_of_range).report), grid)
    )
    runs = res.runs.assign(rate_nominal_hz=res.runs["rate_nominal_hz"] * 2)
    swaps.append((dataclasses.replace(res, runs=runs), grid))
    runs = res.runs.assign(n_observed=res.runs["n_observed"] + 1)  # timeline rows
    swaps.append((dataclasses.replace(res, runs=runs), grid))
    # Forged counts that keep the run id, a segment naming no run, and a
    # stamped grid row outside every segment span.
    for part, key in (("native", "n_ms"), ("segments", "n_segments")):
        report = copy.deepcopy(res.report)
        report[part][key] += 1
        swaps.append((dataclasses.replace(res, report=report), grid))
    segments = res.segments.assign(rate_run_id=len(res.runs))
    swaps.append((dataclasses.replace(res, segments=segments), grid))
    extra = grid.iloc[[-1]].assign(timestamp_ms=grid["timestamp_ms"].iloc[-1] + 1_000)
    swaps.append((res, pd.concat([grid, extra], ignore_index=True)))
    for pre, g in swaps:
        with pytest.raises(
            ValueError, match="belong together|match|one preprocess run"
        ):
            quality_tables(pre, g)


# ----------------------------------------------------- gap policy sensitivity
def test_gap_policies_differ_only_in_silence():
    # No carry moves carried silence (time and the rows in it) into
    # gap_rate_unknown and changes nothing else; an assumed rate changes no
    # table, only the derived measures and the footer.
    cases = [(all_states_record(), None), (second_device(), None)]
    cases += [_gap_case(c) for c in ("too_short_between", "irregular_between", "ends")]
    carried = ["gap_carried", "gap_carried_uncertain", "gap_rate_unknown"]
    moved = [f"{p}_{s}" for p in ("ms", "n_native_rows") for s in carried]
    moved += ["native_expected_gap_x1000", "native_expected_uncertain"]
    for df, window in cases:
        res = preprocess(df, window=window)
        grid = grid_5hz(res.native, res.segments)
        mid = quality_tables(res, grid, tz_name="UTC", gap_carry="midpoint")
        none = quality_tables(res, grid, tz_name="UTC")
        assumed = quality_tables(
            res,
            grid,
            tz_name="UTC",
            expected_rate_hz=5,
            expected_rate_provenance="assumed",
        )
        for a, b in ((mid.epochs, none.epochs), (mid.days, none.days)):
            same = [c for c in a.columns if c not in moved]
            pd.testing.assert_frame_equal(a[same], b[same], check_exact=True)
            for prefix in ("ms", "n_native_rows"):
                cols = [f"{prefix}_{s}" for s in carried]
                assert (a[cols].sum(axis=1) == b[cols[-1]]).all()
            uncertain = b["native_expected_uncertain"] - a["native_expected_uncertain"]
            assert (uncertain <= 1e-9).all()
        for x, y in ((mid.histograms, none.histograms), (mid.record, none.record)):
            pd.testing.assert_frame_equal(x, y, check_exact=True)
        for x, y in zip(
            (none.epochs, none.days, none.histograms, none.record),
            (assumed.epochs, assumed.days, assumed.histograms, assumed.record),
            strict=True,
        ):
            pd.testing.assert_frame_equal(x, y, check_exact=True)
        hashes = {q.report["quality_config_hash"] for q in (mid, none, assumed)}
        assert len(hashes) == 3


def _policy_fixture(name: str):
    """Rate-policy fixtures A-I (quality.md section 4): rows and window."""

    def lossy(t0):  # 60 s at 5 Hz, every tenth sample lost
        t = regular(5, 60, t0)
        return t[np.arange(t.size) % 10 != 9]

    a, b = lossy(T0), lossy(T0 + 60_000 + 2 * HOUR)
    window = (T0, T0 + 120_000 + 2 * HOUR)
    if name == "A":  # two runs, 2 h of silence between them
        return rows(np.r_[a, b]), window
    if name == "B":  # A plus one stray sample
        return rows(np.r_[a, T0 + 60_000 + HOUR, b]), window
    if name == "C":  # A plus a 60 s irregular run
        return rows(np.r_[a, irregular(60, T0 + 60_000 + HOUR), b]), window
    if name == "D":  # A with 30 min of leading silence
        return rows(np.r_[a, b]), (T0 - HOUR // 2, window[1])
    if name in ("E1000", "E1001"):  # one hole at or just past max_gap_ms
        first = regular(5, 60)
        second = regular(5, 60, int(first[-1]) + int(name[1:]))
        return rows(np.r_[first, second]), (T0, int(second[-1]) + 100)
    if name == "F":  # 10 Hz runs, under an assumed 5 Hz
        t = np.r_[regular(10, 60), regular(10, 60, T0 + 60_000 + 2 * HOUR)]
        return rows(t), window
    if name == "G":  # the window is the run
        return rows(regular(5, 60)), (T0, T0 + 60_000)
    if name == "H":  # 30 s of non-finite rows inside 120 s
        df = rows(regular(5, 120))
        df.loc[200:349, ["x", "y", "z"]] = np.nan
        return df, (T0, T0 + 120_000)
    # I: a slow clock (4.95 Hz) inside the 5 Hz bin
    return rows(np.round(T0 + np.arange(594) * 1000 / 4.95).astype(np.int64)), (
        T0,
        T0 + 120_000,
    )


# Reference values of the three policies, not ranked (quality.md section 4):
# P (no carry) native_completeness_rate_known and observed_rate_share; M
# (midpoint) native_completeness_midpoint_carry and its share; A (assumed
# 5 Hz) native_completeness_assumed. By hand (support = run +- 100 ms,
# clipped to W; measured rate 5 Hz):
# A: Vb = 2 x 270 = 540; supports 59.7 s + 59.8 s, Xm = 597.5, P = 0.9038;
#    share 119.5 s / 7,320 s = 0.0163; M = A = 540 / (7,320 x 5) = 0.0148.
# E1000: one run over W = 120.7 s, 600 / 603.5 = 0.9942. E1001: two runs,
#    59.9 s + 60.0 s, 600 / 599.5 = 1.0008, share 119.9 / 120.701 = 0.9934.
# G: 300 / (59.9 x 5) = 1.0017, share 59.9 / 60 = 0.9983; M = A = 300 / 300.
# H: 450 / ((39.9 + 50.0) x 5) = 1.0011, share 89.9 / 120 = 0.7492;
#    M = A = 450 / 600 = 0.75.
POLICY_VALUES = {
    "A": (0.9038, 0.0163, 0.0148, 1.0, 0.0148),
    "B": (0.9038, 0.0163, 0.0290, 0.5082, 0.0148),
    "C": (0.9038, 0.0163, 0.0293, 0.5040, 0.0213),
    "D": (0.9030, 0.0131, 0.0118, 1.0, 0.0118),
    "E1000": (0.9942, 1.0, 0.9942, 1.0, 0.9942),
    "E1001": (1.0008, 0.9934, 0.9942, 1.0, 0.9942),
    "F": (1.0004, 0.0164, 0.0164, 1.0, 0.0328),
    "G": (1.0017, 0.9983, 1.0, 1.0, 1.0),
    "H": (1.0011, 0.7492, 0.75, 1.0, 0.75),
    "I": (1.0008, 0.9991, 0.99, 1.0, 0.99),
}


@pytest.mark.parametrize("name", list(POLICY_VALUES))
def test_rate_policy_fixtures(name):
    df, window = _policy_fixture(name)
    assumed = {"expected_rate_hz": 5, "expected_rate_provenance": "assumed"}
    m = {
        policy: measures(quality(df, window=window, **kwargs)[0])
        for policy, kwargs in (
            ("P", {}),
            ("M", {"gap_carry": "midpoint"}),
            ("A", assumed),
        )
    }
    got = (
        m["P"]["native_completeness_rate_known"],
        m["P"]["observed_rate_share"],
        m["M"]["native_completeness_midpoint_carry"],
        m["M"]["rate_known_share_midpoint_carry"],
        m["A"]["native_completeness_assumed"],
    )
    assert got == pytest.approx(POLICY_VALUES[name], abs=5e-5)
    # What does not depend on the policy.
    for key in ("canonical_coverage", "ms_silence", "native_completeness_rate_known"):
        assert m["P"][key] == m["M"][key] == m["A"][key], key
    assert m["P"]["rate_known_share"] == m["A"]["rate_known_share"]
    assert np.isnan(m["P"]["native_completeness_midpoint_carry"])
    assert np.isnan(m["P"]["native_completeness_assumed"])
    if name == "I":  # the bin hides a slow clock; the observed rate does not
        assert m["P"]["native_completeness_rate_bin"] == pytest.approx(0.9908, abs=5e-5)
        assert m["P"]["shortfall_clock"] == pytest.approx(5.9355, abs=5e-5)


def test_footer_gap_line_and_same_ms_conflict():
    # max_gap_ms, whether it is the default, and the same-ms
    # conflicts are in the footer; here (no multi-source time) they are the
    # source_ambiguous rows.
    df = rows(regular(5, 60))
    extra = rows(df["timestamp_ms"].iloc[[10, 20, 30]])
    extra["x"] = 0.05  # distinct values at three shared milliseconds
    df = pd.concat([df, extra], ignore_index=True)
    q, res, _ = quality(df)
    assert (q.report["max_gap_ms"], q.report["max_gap_ms_is_default"]) == (1_000, True)
    assert q.report["n_native_same_ms_conflict"] == 3
    assert q.report["same_ms_conflict_share"] == 3 / len(res.native)
    assert q.epochs["n_invalid_source_ambiguous"].sum() == 3
    q, _, _ = quality(df, config=AccPreprocessConfig(max_gap_ms=2_000))
    assert (q.report["max_gap_ms"], q.report["max_gap_ms_is_default"]) == (2_000, False)
    # No native row in the window: the share is undefined, never 0.
    q, _, _ = quality(df, window=(T0 + 120_000, T0 + 180_000))
    assert q.report["n_native_same_ms_conflict"] == 0
    assert q.report["same_ms_conflict_share"] is None


def _orientations(offset_x=0.02, scale=1 / 1.01, noise=0.001):
    """Six still orientations, 10 s each (two 5 s blocks) at 5 Hz."""
    axes = np.repeat(np.r_[np.eye(3), -np.eye(3)], 50, axis=0)
    xyz = axes * scale + [offset_x, 0.0, 0.0]
    xyz += np.random.default_rng(6).normal(0, noise, xyz.shape)
    return rows(regular(5, 60), xyz)


def test_calibration():
    q, _, _ = quality(_orientations())
    r = q.record.iloc[0]
    assert r["cal_n_still_blocks"] == 12 and bool(r["cal_sphere_covered"])
    assert r["cal_offset_x_mg"] == pytest.approx(20, abs=1)
    assert r["cal_offset_y_mg"] == pytest.approx(0, abs=1)
    assert r["cal_offset_z_mg"] == pytest.approx(0, abs=1)
    assert r["cal_gain"] == pytest.approx(1.01, abs=1e-3)
    assert r["cal_rms_after_mg"] < 1 < r["cal_rms_before_mg"]

    # Flat, or only the three positive orientations: not covered, no fit.
    rng = np.random.default_rng(6)
    positive = np.repeat(np.eye(3), 100, axis=0) / 1.01 + rng.normal(0, 0.001, (300, 3))
    for xyz in (None, positive):
        flat, _, _ = quality(rows(regular(5, 60), xyz))
        r = flat.record.iloc[0]
        covered = r["cal_sphere_covered"]
        assert r["cal_n_still_blocks"] == 12 and pd.notna(covered) and not covered
        assert np.isnan(r[["cal_offset_x_mg", "cal_gain"]].astype(float)).all()

    # Covered, but fewer than UNIT_MIN_STILL_BLOCKS still blocks: no fit.
    six = np.repeat(np.r_[np.eye(3), -np.eye(3)], 25, axis=0) / 1.01
    few, _, _ = quality(rows(regular(5, 30), six + rng.normal(0, 0.001, (150, 3))))
    r = few.record.iloc[0]
    assert r["cal_n_still_blocks"] == 6 < UNIT_MIN_STILL_BLOCKS
    assert bool(r["cal_sphere_covered"]) and np.isnan(r["cal_gain"])

    noisy = np.random.default_rng(3).normal(0, 0.5, (300, 3)) + [0, 0, 1]
    moving, _, _ = quality(rows(regular(5, 60), noisy))
    r = moving.record.iloc[0]
    assert r["cal_n_full_blocks"] == 12 and r["cal_n_still_blocks"] == 0
    assert np.isnan(r["cal_vm_error_median_mg"])
    assert pd.isna(r["cal_sphere_covered"])  # unavailable, not "not covered"
    # Still blocks are record-level only: no epoch or day column holds them.
    for name in ("acc_quality_epoch", "acc_quality_day"):
        assert not [c for c in SCHEMAS[name]["required"] if "still" in c or "cal" in c]


def test_calibration_slow_rotation_bias():
    # Documents behaviour, not a fix (quality.md section 7): a 5 s block that
    # turns slowly through 45 degrees passes the VM-SD still test, and its
    # mean vector is shorter than 1 g (about -26 mg). A perfect sensor with
    # such blocks among static ones reads a higher RMS; the median holds.
    rng = np.random.default_rng(7)
    static = np.repeat(np.r_[np.eye(3), -np.eye(3)], 250, axis=0)  # 10 blocks each
    turns = []
    for k in range(30):  # 30 blocks, each turning 45 degrees about one axis
        th = rng.uniform(0, 2 * np.pi) + np.deg2rad(45) * np.arange(25) / 24
        v = np.zeros((25, 3))
        v[:, k % 3], v[:, (k + 1) % 3] = np.cos(th), np.sin(th)
        turns.append(v)
    out = {}
    for name, xyz in (
        ("static", static),
        ("rotating", np.concatenate([static, *turns])),
    ):
        xyz = xyz + rng.normal(0, 0.001, xyz.shape)
        q, _, _ = quality(rows(regular(5, len(xyz) / 5), xyz))
        out[name] = q.record.iloc[0]
    assert out["static"]["cal_n_still_blocks"] == 60
    assert out["rotating"]["cal_n_still_blocks"] == 90
    rms = [out[k]["cal_rms_before_mg"] for k in ("static", "rotating")]
    assert rms[0] < 1 and rms[1] > 10
    median = [out[k]["cal_vm_error_median_mg"] for k in ("static", "rotating")]
    assert abs(median[1] - median[0]) < 1


def test_quality_schemas():
    # Inputs unchanged and check_table: in quality(); here the vocabulary.
    banned = (
        "participant|subject|patient|user|study|device_id|email|phone|"
        "source_file|record_id|episode|still|wear|sleep|score|malfunction"
    )
    # Eligibility is decided once, in preprocessing; quality only counts
    # it, in these columns.
    counted = {
        "is_feature_eligible",
        "n_native_eligible_binned",
        "n_native_eligible_uncertain",
        "n_native_eligible",
        "feature_eligible_completeness_rate_known",
        "feature_eligible_completeness_rate_bin",
        "feature_eligible_completeness_verified",
        "feature_eligible_completeness_assumed",
        "feature_eligible_completeness_rate_uncertain",
        "sample_shortfall_eligible",
    }
    for name, schema in SCHEMAS.items():
        columns = [*schema["required"], *schema["optional"], *schema.get("derived", {})]
        found = pd.Series(columns).str.contains(banned, case=False)
        assert name == "acc_quality_record" or not found.any(), name
        if name == "acc_quality_record":  # only the cal_ still-block counts
            assert set(pd.Series(columns)[found]) == {"cal_n_still_blocks"}
        assert {c for c in columns if "eligib" in c} <= counted, name
    # The seven headline measures (quality.md) are derived.
    derived = SCHEMAS["acc_quality_epoch"]["derived"]
    for name in (
        "native_completeness_rate_known",
        "native_completeness_verified",
        "native_completeness_assumed",
        "canonical_coverage",
        "rate_known_share",
        "ms_rate_unknown",
        "ms_grid_missing",
    ):
        assert name in derived, name
    # An exact zero is valid: no schema has an invalid reason or a
    # validity class for it.
    for name in (*NAMES, "acc_native", "acc_runs", "acc_segments", "acc_grid_5hz"):
        text = json.dumps(load_schema(name))
        assert "zero_ambiguous" not in text and "ambiguous_value" not in text, name


def test_expected_rate_provenance():
    # A silent epoch (20-30 s). An external rate enters only with its
    # provenance (and a reference when verified); device metadata is never
    # read for it. The measure it gives is named by the provenance.
    t = regular(5, 60)
    df = rows(t[(t < T0 + 20_000) | (t >= T0 + 30_000)])
    window = (T0, T0 + 60_000)
    meta = {"declared_sampling_hz": 5}
    ref = {"expected_rate_reference": "synthetic protocol v1"}
    cases = [
        ({}, None, "none"),
        (
            {"expected_rate_hz": 5, "expected_rate_provenance": "assumed"},
            5.0,
            "assumed",
        ),
        (
            {"expected_rate_hz": 10, "expected_rate_provenance": "verified_protocol"}
            | ref,
            10.0,
            "verified_protocol",
        ),
        (
            {"expected_rate_hz": 5, "expected_rate_provenance": "verified_device"}
            | ref,
            5.0,
            "verified_device",
        ),
    ]
    invalid = [f"n_invalid_{r}" for r in INVALID_REASONS]
    hashes = set()
    for kwargs, rate, provenance in cases:
        q, _, _ = quality(df, window=window, meta=meta, **kwargs)
        assert q.report["expected_rate_hz"] == rate
        assert q.report["expected_rate_provenance"] == provenance
        assert q.report["expected_rate_reference"] == kwargs.get(
            "expected_rate_reference"
        )
        hashes.add(q.report["quality_config_hash"])
        m = measures(q)
        verified, assumed = (
            m["native_completeness_verified"],
            m["native_completeness_assumed"],
        )
        if rate is None:  # the declared 5 Hz in the metadata is not used
            assert np.isnan(verified) and np.isnan(assumed)
            assert m["rate_known_share"] == m["observed_rate_share"]
            continue
        # n_native_valid / (ms_in_window x f / 1000) per epoch: 50 / 50 at
        # 5 Hz, 50 / 100 at 10 Hz; 0 when silent.
        ep = q.epochs
        n_valid = ep[ROWS].sum(axis=1) - ep[invalid].sum(axis=1)
        per_epoch = n_valid / (ep[STATES].sum(axis=1) * rate / 1000)
        assert per_epoch.tolist() == [5 / rate] * 2 + [0] + [5 / rate] * 3
        assert (verified, assumed)[provenance == "assumed"] == 250 / (60 * rate)
        assert np.isnan((verified, assumed)[provenance != "assumed"])
        # A verified rate covers the window (levels 1-2); the observed share
        # (level 3) is reported beside it either way.
        if provenance == "assumed":
            assert m["rate_known_share"] == m["observed_rate_share"] < 1
        else:
            assert m["rate_known_share"] == 1 > m["observed_rate_share"]
            assert m["ms_rate_unknown"] == 0
    assert len(hashes) == len(cases)


def test_declared_rate_reaches_grid_measures():
    # A documented limitation (quality.md, Limitations): a 2 s burst at 5 Hz
    # is too_short. With no metadata it has no rate; with a declared 5 Hz it
    # takes that level-4 rate, which puts its slots on the grid and its time
    # in uncertain rather than rate-unknown time. Measures 1-3 and the
    # rate-known share do not change.
    df, window = rows(regular(5, 2, T0 + 300_000)), (T0, T0 + 600_000)
    got = {}
    for meta in (None, {"declared_sampling_hz": 5.0}):
        q, res, _ = quality(df, window=window, meta=meta)
        source = res.runs["rate_source"].astype(str).tolist()
        got[source[0]] = (measures(q), q.epochs.sum())
    (none, e_none), (declared, e_declared) = got["none"], got["declared"]
    assert (e_none["n_grid_unavailable"], e_declared["n_grid_unavailable"]) == (10, 0)
    assert none["canonical_coverage"] == 0
    assert declared["canonical_coverage"] == 10 / 3_000
    assert (none["ms_rate_unknown"], declared["ms_rate_unknown"]) == (600_000, 598_000)
    for key in ("native_completeness_rate_known", "rate_known_share"):
        assert none[key] == declared[key] or np.isnan([none[key], declared[key]]).all()


def test_quality_config_hash_covers_every_setting(monkeypatch):
    # Every quality setting and the quality code version enter the hash; the
    # preprocess code version is carried, not replaced.
    res = preprocess(rows(regular(5, 60)), window=(T0, T0 + 60_000))
    grid = grid_5hz(res.native, res.segments)
    base = {
        "epoch_ms": 10_000,
        "tz_name": "UTC",
        "day_boundary_local": "04:00",
        "expected_rate_hz": 5,
        "expected_rate_provenance": "verified_protocol",
        "expected_rate_reference": "protocol v1",
        "gap_carry": "none",
    }
    variants = [
        {},
        {"epoch_ms": 5_000},
        {"tz_name": "Europe/London"},
        {"tz_name": None},
        {"day_boundary_local": "03:00"},
        {"expected_rate_hz": 10},
        {"expected_rate_provenance": "verified_device"},
        {"expected_rate_reference": "protocol v2"},
        {"gap_carry": "midpoint"},
    ]
    hashes = [
        quality_tables(res, grid, **(base | v)).report["quality_config_hash"]
        for v in variants
    ]
    assert len(set(hashes)) == len(variants)
    q = quality_tables(res, grid, **base)
    assert q.report["code_version"] == res.report["code_version"]
    assert q.report["quality_code_version"] == QUALITY.QUALITY_CODE_VERSION
    monkeypatch.setattr(QUALITY, "QUALITY_CODE_VERSION", "accq-test")
    later = quality_tables(res, grid, **base).report
    assert later["quality_code_version"] == "accq-test"
    assert later["code_version"] == res.report["code_version"]
    assert later["quality_config_hash"] != q.report["quality_config_hash"]


def test_feature_eligible_measures():
    # 10-20 s of exact zeros in a 60 s record at 5 Hz under an assumed 5 Hz:
    # the acquisition measures count them, the eligible variants do not.
    # Run support [0, 59.9 s): Xm = 299.5.
    xyz = np.tile([0.0, 0.2, 1.0], (300, 1))
    xyz[50:100] = 0.0
    df = rows(regular(5, 60), xyz)
    assumed = {"expected_rate_hz": 5, "expected_rate_provenance": "assumed"}
    window = (T0, T0 + 60_000)
    for exclude, n_eligible in ((True, 250), (False, 300)):
        config = AccPreprocessConfig(exclude_ambiguous_zero=exclude)
        m = measures(quality(df, window=window, config=config, **assumed)[0])
        assert m["native_completeness_rate_known"] == 300 / 299.5
        assert m["feature_eligible_completeness_rate_known"] == n_eligible / 299.5
        assert m["native_completeness_assumed"] == 300 / 300
        assert m["feature_eligible_completeness_assumed"] == n_eligible / 300
        assert np.isnan(m["feature_eligible_completeness_verified"])
    ref = {"expected_rate_reference": "protocol v1"}
    verified = {"expected_rate_hz": 5, "expected_rate_provenance": "verified_device"}
    m = measures(quality(df, window=window, **verified, **ref)[0])
    assert m["feature_eligible_completeness_verified"] == 250 / 300
    assert np.isnan(m["feature_eligible_completeness_assumed"])


# Columns the pinned reference digests do not cover.
_NOT_IN_REFERENCE = (
    "n_native_eligible_binned",
    "n_native_eligible_uncertain",
    "n_native_ambiguous_zero",
)


def _reference_digest(q) -> str:
    """SHA-256 (16 hex) of the epoch, day and record tables as CSV, without
    the columns the digests do not cover, floats rounded to 6 decimals."""
    h = hashlib.sha256()
    for table in (q.epochs, q.days, q.record):
        part = table.drop(columns=[c for c in _NOT_IN_REFERENCE if c in table])
        h.update(part.round(6).to_csv(index=False).encode())
    return h.hexdigest()[:16]


@pytest.mark.parametrize(
    ("case", "digest"),
    [
        ("all_states", "258fda5e716dd6c8"),
        ("too_short_between", "67eaee429783a168"),
        ("irregular_between", "c6750972a96fd857"),
        ("ends", "c81418ffa0e69fda"),
    ],
)
def test_midpoint_reproduces_reference_digests(case, digest):
    # Reference digests of the midpoint carry on these fixtures: the
    # midpoint sensitivity reproduces them bit for bit in every column they
    # cover.
    if case == "all_states":
        df, window = all_states_record(), (T0 - 60_000, T0 + 1_320_000 + 2 * HOUR)
    else:
        df, window = _gap_case(case)
    q, _, _ = quality(df, window=window, tz_name="UTC", gap_carry="midpoint")
    assert _reference_digest(q) == digest


# ------------------------------------------------------------------- days
def ms(text: str) -> int:
    """UTC epoch ms of an ISO time read as UTC."""
    return pd.Timestamp(text, tz="UTC").value // 1_000_000


# Rule-A days: zone, boundary, then the UTC start of each local day and the
# end of the last. Ids name the local dates.
DST_DAYS = {
    "NY_0400_2023-03-11_23h": (
        "America/New_York",
        "04:00",
        ["2023-03-11T09:00", "2023-03-12T08:00", "2023-03-13T08:00"],
        [23, 24],
    ),
    "NY_0400_2023-11-04_25h": (
        "America/New_York",
        "04:00",
        ["2023-11-04T08:00", "2023-11-05T09:00", "2023-11-06T09:00"],
        [25, 24],
    ),
    "NY_0230_2024-03-09_and_10": (
        "America/New_York",
        "02:30",
        ["2024-03-09T07:30", "2024-03-10T07:00", "2024-03-11T06:30"],
        [23.5, 23.5],
    ),
    "NY_0130_2023-11-05_25h": (
        "America/New_York",
        "01:30",
        ["2023-11-05T05:30", "2023-11-06T06:30"],
        [25],
    ),
    "LordHowe_0400_2024-04-06_24.5h": (
        "Australia/Lord_Howe",
        "04:00",
        ["2024-04-05T17:00", "2024-04-06T17:30"],
        [24.5],
    ),
    "LordHowe_0400_2024-10-05_23.5h": (
        "Australia/Lord_Howe",
        "04:00",
        ["2024-10-04T17:30", "2024-10-05T17:00"],
        [23.5],
    ),
    # 02:15 is skipped on 2024-10-06 (02:00 -> 02:30): that day starts at the
    # transition, 15:30 UTC (from zoneinfo; pandas shift_forward would give
    # 16:00).
    "LordHowe_0215_2024-10-05_and_06_23.75h": (
        "Australia/Lord_Howe",
        "02:15",
        ["2024-10-04T15:45", "2024-10-05T15:30", "2024-10-06T15:15"],
        [23.75, 23.75],
    ),
    "Apia_0400_2011-12-29_and_30": (
        "Pacific/Apia",
        "04:00",
        ["2011-12-29T14:00", "2011-12-30T10:00", "2011-12-30T14:00"],
        [20, 4],
    ),
}


@pytest.mark.parametrize("case", list(DST_DAYS))
def test_day_rule_dst(case):
    tz, boundary, utc, hours = DST_DAYS[case]
    bounds = np.array([ms(u) for u in utc])
    assert (np.diff(bounds) / HOUR).tolist() == hours
    # 10 s at 5 Hz an hour into each day; the window is exactly the days.
    t = np.concatenate([regular(5, 10, int(b) + HOUR) for b in bounds[:-1]])
    window = (int(bounds[0]), int(bounds[-1]))
    q, _, _ = quality(rows(t), window=window, tz_name=tz, day_boundary_local=boundary)
    days = q.days
    assert days["day_start_utc_ms"].tolist() == bounds[:-1].tolist()
    assert days["day_end_utc_ms"].tolist() == bounds[1:].tolist()
    length = np.diff(bounds)
    # Real day length: epochs (8,280 for 23 h, 9,000 for 25 h), slots, states.
    day_of_epoch = np.searchsorted(bounds, q.epochs["epoch_start_ms"], "right") - 1
    assert np.bincount(day_of_epoch).tolist() == (length // 10_000).tolist()
    assert days["n_grid_expected"].tolist() == (length // 200).tolist()
    assert days[STATES].sum(axis=1).tolist() == length.tolist()


# Feature epoch lengths: zone, boundary and a date with a transition (or
# none) in the middle of a three-day window.
EXACT_DAYS = {
    "Kathmandu_+0545": ("Asia/Kathmandu", "04:00", "2024-03-10"),
    "Kolkata_+0530": ("Asia/Kolkata", "04:00", "2024-03-10"),
    "St_Johns_dst_start": ("America/St_Johns", "04:00", "2024-03-10"),
    "Adelaide_dst_end": ("Australia/Adelaide", "04:00", "2024-04-07"),
    "Lord_Howe_dst_start_0215": ("Australia/Lord_Howe", "02:15", "2024-10-06"),
    "New_York_dst_start_0230": ("America/New_York", "02:30", "2024-03-10"),
    "New_York_dst_end": ("America/New_York", "04:00", "2024-11-03"),
}


@pytest.mark.parametrize("epoch_ms", [5_000, 6_000, 10_000])
@pytest.mark.parametrize("case", list(EXACT_DAYS))
def test_days_exact_at_minute_divisor_epochs(case, epoch_ms):
    # A window that starts and ends inside an epoch and inside a day, with
    # 10 s of 5 Hz rows across each local day start: every day holds its own
    # clipped length, rows and slots (check(), assert_days_clipped), and
    # each day start inside the window is an epoch edge.
    tz, boundary, date = EXACT_DAYS[case]
    mid = ms(f"{date}T12:00")
    ws, we = mid - 36 * HOUR + 1_234, mid + 36 * HOUR - 1_234
    starts = day_starts_utc_ms(ws, we - 1, tz, boundary)
    inner = starts[(starts > ws) & (starts < we)]
    assert inner.size >= 2
    t = np.concatenate([regular(5, 10, int(s) - 5_000) for s in inner])
    q, _, _ = quality(
        rows(t),
        window=(ws, we),
        tz_name=tz,
        day_boundary_local=boundary,
        epoch_ms=epoch_ms,
    )
    assert q.days["day_start_utc_ms"].tolist() == starts[:-1].tolist()
    assert np.isin(inner, q.epochs["epoch_start_ms"]).all()
    lengths = q.days[STATES].sum(axis=1)
    assert (
        lengths.iloc[0] < np.diff(starts)[0] and lengths.iloc[-1] < np.diff(starts)[-1]
    )
    assert q.epochs[STATES].sum(axis=1).iloc[[0, -1]].lt(epoch_ms).all()
    per_day = q.days[ROWS].sum(axis=1).tolist()
    assert per_day[1:-1] == [50] * (len(per_day) - 2)  # 25 rows each side


@pytest.mark.parametrize(
    "tz,epoch_ms",
    [
        ("UTC", 7_000),
        ("Asia/Kathmandu", 1_800_000),
        ("Asia/Kathmandu", 3_600_000),
        ("Asia/Kolkata", 3_600_000),
    ],
)
def test_day_start_off_epoch_grid_raises(tz, epoch_ms):
    # A day start inside the window off the epoch grid would put an epoch in
    # two days: refused with the remedy, never computed.
    ws = ms("2024-03-09T12:00")
    res = preprocess(rows(regular(5, 10, ws)), window=(ws, ws + 7 * 24 * HOUR))
    grid = grid_5hz(res.native, res.segments)
    with pytest.raises(ValueError, match="epoch grid.*divides 60,000"):
        quality_tables(res, grid, tz_name=tz, epoch_ms=epoch_ms)


def test_off_grid_start_outside_window_is_allowed():
    # Lord Howe, 02:15: days start at 15:45, 15:30 (the skipped boundary)
    # and 15:15 UTC. Only starts strictly inside the window are checked, so
    # a window between them, or starting or ending on one, is accepted at
    # 30 min and 1 h epochs. 15:30 is off the 1 h grid.
    for (a, b), epoch_ms, first_day in (
        (("2024-10-05T15:30", "2024-10-06T15:00"), 1_800_000, "2024-10-05T15:30"),
        (("2024-10-05T16:00", "2024-10-06T15:00"), 3_600_000, "2024-10-05T15:30"),
        (("2024-10-05T15:30", "2024-10-06T15:00"), 3_600_000, "2024-10-05T15:30"),
        (("2024-10-04T16:00", "2024-10-05T15:30"), 3_600_000, "2024-10-04T15:45"),
    ):
        ws, we = ms(a), ms(b)
        q, _, _ = quality(
            rows(regular(5, 10, ws)),
            window=(ws, we),
            tz_name="Australia/Lord_Howe",
            day_boundary_local="02:15",
            epoch_ms=epoch_ms,
        )
        assert q.days["day_start_utc_ms"].tolist() == [ms(first_day)]
        assert q.days[STATES].sum(axis=1).tolist() == [we - ws]


def test_whole_skipped_day_raises():
    # Apia skipped 2011-12-30: with a 00:00 boundary that day has zero length.
    t = regular(5, 10, ms("2011-12-30T09:00"))
    res = preprocess(rows(t), window=(ms("2011-12-29T12:00"), ms("2011-12-31T12:00")))
    grid = grid_5hz(res.native, res.segments)
    with pytest.raises(ValueError, match="zero length"):
        quality_tables(res, grid, tz_name="Pacific/Apia", day_boundary_local="00:00")


# Reference rule-A days, given as literals rather than computed by the code
# under test: zone, boundary, the UTC start of the first local day and the
# lengths in hours of consecutive days.
REFERENCE_DAYS = [
    ("America/New_York", "04:00", "2023-11-03T08:00", [24, 25, 24, 24]),
    ("America/New_York", "04:00", "2024-03-08T09:00", [24, 23, 24, 24]),
    ("America/New_York", "00:00", "2023-11-04T04:00", [24, 25]),
    ("America/New_York", "00:00", "2024-03-09T05:00", [24, 23]),
    ("America/New_York", "02:00", "2024-03-09T07:00", [24, 23, 24]),
    ("America/New_York", "02:30", "2024-03-09T07:30", [23.5, 23.5, 24]),
    ("America/New_York", "01:30", "2023-11-04T05:30", [24, 25, 24]),
    ("America/New_York", "01:00", "2023-11-04T05:00", [24, 25, 24]),
    ("Asia/Kolkata", "04:00", "2024-03-08T22:30", [24, 24, 24]),
    ("Australia/Lord_Howe", "04:00", "2024-04-05T17:00", [24.5, 24]),
    ("Australia/Lord_Howe", "04:00", "2024-10-04T17:30", [23.5, 24]),
    ("Australia/Lord_Howe", "02:00", "2024-10-04T15:30", [24, 23.5]),
    ("America/Havana", "00:00", "2024-03-09T05:00", [24, 23, 24]),
    ("Asia/Kathmandu", "04:00", "2024-03-09T22:15", [24]),
    ("Pacific/Apia", "04:00", "2011-12-29T14:00", [20, 4, 24]),
]


@pytest.mark.parametrize("tz,boundary,first,hours", REFERENCE_DAYS)
def test_day_starts_match_reference_values(tz, boundary, first, hours):
    starts = (ms(first) + np.r_[0, np.cumsum(hours)] * HOUR).astype(np.int64)
    starts = starts.tolist()
    # From the first instant of the first day to the last of the last day,
    # and the day holding each start alone (last_ms is inclusive).
    got = day_starts_utc_ms(starts[0], starts[-1] - 1, tz, boundary)
    assert got.tolist() == starts
    for a, b in itertools.pairwise(starts):
        assert day_starts_utc_ms(a, a, tz, boundary).tolist() == [a, b]
        assert day_starts_utc_ms(b - 1, b - 1, tz, boundary).tolist() == [a, b]


def test_arguments_refused():
    res = preprocess(rows(regular(5, 60)))
    grid = grid_5hz(res.native, res.segments)
    assumed = {"expected_rate_provenance": "assumed"}
    ref = {"expected_rate_reference": "protocol v1"}
    # Each case has one defect, so its own check must raise it.
    bad = [
        ({"epoch_ms": 250}, "epoch_ms must be"),
        ({"epoch_ms": 0}, "epoch_ms must be"),
        ({"epoch_ms": 10_000.0}, "epoch_ms must be"),
        ({"epoch_ms": QUALITY.MAX_EPOCH_MS + 200}, "epoch_ms must be"),
        ({"day_boundary_local": "4:00"}, "HH:MM"),
        ({"day_boundary_local": "04:00:30"}, "HH:MM"),
        ({"day_boundary_local": "24:00"}, "HH:MM"),
        ({"tz_name": "Not/A_Zone"}, "invalid IANA timezone"),
        ({"expected_rate_hz": 0} | assumed, "number > 0"),
        ({"expected_rate_hz": -5} | assumed, "number > 0"),
        ({"expected_rate_hz": True} | assumed, "number > 0"),
        ({"expected_rate_hz": 5}, "needs expected_rate_provenance"),
        (assumed, "need expected_rate_hz"),
        (ref, "need expected_rate_hz"),
        (
            {"expected_rate_hz": 5, "expected_rate_provenance": "declared"} | ref,
            "needs expected_rate_provenance",
        ),
        (
            {"expected_rate_hz": 5, "expected_rate_provenance": "verified_protocol"},
            "needs expected_rate_reference",
        ),
        (
            {
                "expected_rate_hz": 5,
                "expected_rate_provenance": "verified_device",
                "expected_rate_reference": " ",
            },
            "non-empty string",
        ),
        ({"gap_carry": "carry"}, "gap_carry must be"),
        ({"gap_carry": None}, "gap_carry must be"),
    ]
    for kwargs, message in bad:
        with pytest.raises(ValueError, match=message):
            quality_tables(res, grid, **kwargs)
    with pytest.raises(TypeError):
        quality_tables(res, grid, tz_name=5)
    # Order (docstring): arguments before the run checks, the zone after.
    other = preprocess(rows(regular(5, 60, T0 + 1_000)))
    other_grid = grid_5hz(other.native, other.segments)
    for kwargs, message in bad:
        expected = "run_id differs" if "tz_name" in kwargs else message
        with pytest.raises(ValueError, match=expected):
            quality_tables(res, other_grid, **kwargs)
    # Lord Howe days start on the half hour in winter (+10:30): a day start
    # inside the window is not on a 1 h epoch grid.
    june = preprocess(
        rows(regular(5, 60, ms("2024-06-01T00:00"))),
        window=(ms("2024-06-01T00:00"), ms("2024-06-02T00:00")),
    )
    june_grid = grid_5hz(june.native, june.segments)
    with pytest.raises(ValueError, match="epoch grid"):
        quality_tables(
            june, june_grid, tz_name="Australia/Lord_Howe", epoch_ms=3_600_000
        )
    # No zone: no day rows, daily status deferred, histograms with no day.
    q, _, _ = quality(rows(regular(5, 60)), tz_name=None)
    assert q.days.empty and q.report["daily_status"] == "deferred_unknown_timezone"
    assert q.histograms["day_start_utc_ms"].isna().all()


def test_window_edges():
    # Explicit window from 10:00 New York time to a day start (04:00): the
    # first day is partial and keeps its clipped length; no day follows the
    # window end.
    ws, we = ms("2023-11-14T15:00"), ms("2023-11-16T09:00")
    day = [ms("2023-11-14T09:00"), ms("2023-11-15T09:00"), we]
    t = regular(5, 60, ws + HOUR)
    q, _, _ = quality(rows(t), window=(ws, we), tz_name="America/New_York")
    days = q.days
    assert days["day_start_utc_ms"].tolist() == day[:2]
    assert days["day_end_utc_ms"].tolist() == day[1:]
    in_window = [day[1] - ws, 24 * HOUR]
    assert days[STATES].sum(axis=1).tolist() == in_window
    assert days["n_grid_expected"].tolist() == [x // 200 for x in in_window]
    # Inferred window [first, last + 1): it clips the run's half-cells, so
    # completeness reads under 1 sample high; the first sample (50 ms past a
    # slot) wins a slot before the window.
    t = regular(5, 60, T0 + 50)
    q, res, _ = quality(rows(t))
    assert res.report["window_source"] == "inferred"
    assert (res.report["window_start_ms"], res.report["window_end_ms"]) == (
        t[0],
        t[-1] + 1,
    )
    shortfall = expected(q) - total(q, "n_native_valid_binned")
    assert -1 < shortfall < 0
    assert q.record["n_grid_rows_outside_window"].iloc[0] == 1


def test_histograms():
    edges = QUALITY.SEGMENT_GAP_EDGES_MS
    assert edges.dtype == np.int64 and edges.size == 780
    assert (np.diff(edges) > 0).all() and edges[0] == 1 and edges[-1] == 10**9
    # Gaps of 1,023 ms (an edge) and 1,022 ms (one below it), across a day
    # start (04:00 UTC); with tz None the same counts have no day.
    k = int(np.searchsorted(edges, 1023))
    assert edges[k] == 1023
    a = regular(5, 20, ms("2023-11-15T03:59:30"))
    b = regular(5, 20, int(a[-1]) + 1023)
    c = regular(5, 20, int(b[-1]) + 1022)
    df = rows(np.r_[a, b, c])
    by_day, _, _ = quality(df, tz_name="UTC")
    record, res, _ = quality(df)
    gaps = record.histograms.query("histogram == 'segment_gap_ms'")
    assert gaps["bin"].tolist() == [k - 1, k] and gaps["n"].tolist() == [1, 1]
    intervals = record.histograms.query("histogram == 'valid_interval_ms'")
    assert intervals["bin"].tolist() == [200]
    assert intervals["n"].tolist() == [len(res.native) - 3]
    # Days sum to the record.
    assert by_day.histograms["day_start_utc_ms"].nunique() == 2
    summed = by_day.histograms.groupby(["histogram", "bin"], observed=True)["n"].sum()
    alone = record.histograms.set_index(["histogram", "bin"])["n"]
    pd.testing.assert_series_equal(summed, alone, check_index_type=False)


def test_day_attribution_and_longest():
    # UTC days start at 04:00 (d1, d2). 5 Hz runs straddle d1 (an interval
    # from d1 - 100 ms to d1 + 100 ms) and end 500 ms before d2, resuming
    # 1,000 ms after it (a 1,500 ms segment gap across d2).
    d1, d2 = ms("2023-11-15T04:00"), ms("2023-11-16T04:00")
    x = regular(5, 20, d1 - 10_100)
    y = regular(5, 20, d2 - 20_300)
    z = regular(5, 20, d2 + 1_000)
    window = (d1 - 60_000, int(z[-1]) + 1)
    q, _, _ = quality(rows(np.r_[x, y, z]), window=window, tz_name="UTC")
    days = q.days
    assert days["day_start_utc_ms"].tolist() == [d1 - 86_400_000, d1, d2]
    # An interval goes to the day of its later row; a gap to the day its
    # later segment starts.
    hist = q.histograms.query("histogram == 'valid_interval_ms'")
    assert hist["n"].tolist() == days["n_valid_intervals"].tolist() == [50, 148, 99]
    assert days["n_segment_gaps"].tolist() == [0, 1, 1]
    # Longest stretch with no valid row, clipped to each day: the window start
    # to x; x to y; the 1,000 ms part of the gap after d2.
    silence = int(y[0] - x[-1])
    assert days["longest_no_valid_ms"].tolist() == [49_900, silence, 1_000]
    assert q.record["longest_no_valid_ms"].iloc[0] == silence
    q, _, _ = quality(rows(np.r_[x, y, z]), window=window)  # deferred: unclipped
    assert q.record["longest_no_valid_ms"].iloc[0] == silence


def _assert_same(a, b) -> None:
    for x, y in zip(
        (a.epochs, a.days, a.histograms, a.record),
        (b.epochs, b.days, b.histograms, b.record),
        strict=True,
    ):
        pd.testing.assert_frame_equal(x, y, check_exact=False, rtol=1e-12)
    assert a.report == b.report


def test_chunk_invariance(monkeypatch):
    # 7-row chunks spanning at most 2 epochs: intervals, the last valid row
    # and calibration blocks cross many chunk boundaries. With 7 s unit blocks the
    # native chunk boundaries move with UNIT_BLOCK_MS.
    london = {"tz_name": "Europe/London", "epoch_ms": 1_000}
    cases = [
        (all_states_record(), {"tz_name": "UTC"}, 5_000),
        (_orientations(), {"epoch_ms": 200}, 5_000),
        (_orientations(), {}, 7_000),
        (next(_reason_records()), london, 5_000),
    ]
    for df, kwargs, block_ms in cases:
        res = preprocess(df)
        grid = grid_5hz(res.native, res.segments)
        with monkeypatch.context() as m:
            m.setattr(SAMPLING, "UNIT_BLOCK_MS", block_ms)
            m.setattr(QUALITY, "UNIT_BLOCK_MS", block_ms)
            whole = quality_tables(res, grid, **kwargs)
            m.setattr(QUALITY, "CHUNK_ROWS", 7)
            m.setattr(QUALITY, "CHUNK_EPOCHS", 2)
            chunked = quality_tables(res, grid, **kwargs)
        _assert_same(whole, chunked)


def test_file_mode_equals_memory_mode(tmp_path):
    res = preprocess(all_states_record())
    grid = grid_5hz(res.native, res.segments)
    paths = {}
    for key, table, schema in (
        ("native", res.native, "acc_native"),
        ("runs", res.runs, "acc_runs"),
        ("segments", res.segments, "acc_segments"),
        ("grid", grid, "acc_grid_5hz"),
    ):
        paths[key] = tmp_path / f"{key}.parquet"
        write_table(table, paths[key], schema, res.report)
    pre, file_grid = read_preprocess_outputs(
        paths,
        native_columns=QUALITY.NATIVE_COLUMNS,
        grid_columns=QUALITY.GRID_COLUMNS,
    )
    assert list(pre.native.columns) == list(QUALITY.NATIVE_COLUMNS)
    _assert_same(
        quality_tables(res, grid, tz_name="UTC"),
        quality_tables(pre, file_grid, tz_name="UTC"),
    )


# ------------------------------------------------------------------- memory
_MEMORY_CODE = textwrap.dedent(
    """
    import importlib, json, sys, tracemalloc
    import numpy as np, pandas as pd
    from cortex2_engine.accelerometer import grid_5hz, preprocess, quality_tables

    quality = importlib.import_module("cortex2_engine.accelerometer.quality")
    quality.CHUNK_ROWS = 1 << 14
    kind, n = sys.argv[1], int(sys.argv[2])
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
    del df, xyz, t
    tracemalloc.start()
    q = quality_tables(res, grid, tz_name="America/New_York")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(json.dumps([len(res.native), len(q.epochs), peak]))
    """
)


def _quality_peak(kind: str, n: int) -> list[int]:
    """Native rows, epochs and the traced peak of quality_tables, in a fresh process."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [sys.executable, "-c", _MEMORY_CODE, kind, str(n)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_quality_memory_per_row():
    # Two dense sizes separate the cost per native row (5 Hz, 10 s epochs:
    # mostly the epoch table, 50 rows per epoch) from the fixed part; the
    # row passes work in chunks of 2^14 rows. A sparse 30-day record (9,900
    # rows, 259,200 epochs) bounds the cost per epoch.
    n1, _, peak1 = _quality_peak("dense", 100_000)
    n2, _, peak2 = _quality_peak("dense", 300_000)
    per_row = (peak2 - peak1) / (n2 - n1)
    assert per_row < 8
    assert peak1 - per_row * n1 < 160 << 20
    _, n_epochs, peak = _quality_peak("sparse", 9_900)
    assert n_epochs == 30 * 8_640
    assert peak / n_epochs < 640
