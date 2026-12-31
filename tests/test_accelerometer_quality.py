"""Tests of accelerometer data quality (``accelerometer/quality.py``).

Every fixture is synthetic (at most 10k rows, except the memory guard's
subprocess records) and goes through the real
``preprocess``. Calendar tests use targeted timestamps. Occupancy and
supported pairs are recounted from the native rows in every scenario
(``check_evidence``).
"""

from __future__ import annotations

import copy
import dataclasses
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
    acc_missingness,
    day_starts_utc_ms,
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
        "gap_rate_unknown",
    )
]
ROWS = [c.replace("ms_", "n_native_rows_") for c in STATES]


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
    """Runs preprocess and quality_tables, checking the invariants."""
    res = preprocess(df, config, window=window, device_metadata=meta)
    before = copy.deepcopy((res.native, res.runs, res.segments, res.report))
    q = quality_tables(res, **kwargs)
    after = (res.native, res.runs, res.segments, res.report)
    # Verify that the inputs remain unchanged.
    for old, new in zip(before, after, strict=True):
        if isinstance(old, pd.DataFrame):
            pd.testing.assert_frame_equal(old, new, check_exact=True)
        else:
            assert old == new
    check(q, res)
    return q, res


def check(q, res) -> None:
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
    # The five states partition the window in every epoch.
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
    # Footer: the hole/silence line and the same-ms conflict count.
    assert rep["max_gap_ms"] == res.report["config"]["max_gap_ms"]
    assert rep["max_gap_ms_is_default"] is (rep["max_gap_ms"] == 1_000)
    conflict = int((res.native["n_merged"] >= 2).sum())
    assert conflict == int((res.native["value_source"] == "unresolved").sum())
    assert rep["n_native_same_ms_conflict"] == conflict
    if len(res.native):
        assert rep["same_ms_conflict_share"] == conflict / len(res.native)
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
    check_evidence(q, res)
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
    slots = np.maximum(b // 200 - -(-a // 200), 0)
    assert q.days["n_slots_expected"].tolist() == slots.tolist()


def check_evidence(q, res) -> None:
    """Occupancy and supported pairs, recounted row by row in plain Python."""
    ws, we, e_ms = (
        q.report[k] for k in ("window_start_ms", "window_end_ms", "epoch_ms")
    )
    starts = q.epochs["epoch_start_ms"].tolist()
    count = {s: dict.fromkeys(("n", "cut", "pairs", "ms"), 0) for s in starts}
    bins = {s: set() for s in starts}
    nat = res.native[res.native["segment_id"] >= 0]
    rate = dict(
        zip(res.segments["segment_id"], res.segments["nominal_hz"], strict=True)
    )
    before = None
    for t, segment in zip(nat["timestamp_ms"], nat["segment_id"], strict=True):
        t, own = int(t), int(t) // e_ms * e_ms
        count[own]["n"] += 1
        slot = t // 200 * 200
        if slot >= max(own, ws) and slot + 200 <= min(own + e_ms, we):
            bins[own].add(slot)
        else:
            count[own]["cut"] += 1
        if before and before[1] == segment and 4.5 <= rate[segment] <= 5.5:
            a = before[0]
            if 150 <= t - a <= 250:
                count[own]["pairs"] += 1
                for s in range(a // e_ms * e_ms, t, e_ms):
                    count[s]["ms"] += min(t, s + e_ms) - max(a, s)
        before = (t, segment)
    ep = q.epochs
    assert ep["n_native_eligible"].tolist() == [count[s]["n"] for s in starts]
    assert ep["n_slots_occupied"].tolist() == [len(bins[s]) for s in starts]
    assert ep["n_eligible_cut_slot"].tolist() == [count[s]["cut"] for s in starts]
    assert ep["n_supported_pairs"].tolist() == [count[s]["pairs"] for s in starts]
    assert ep["supported_pair_ms"].tolist() == [count[s]["ms"] for s in starts]
    parts = ep["n_slots_occupied"] + ep["n_slot_collisions"] + ep["n_eligible_cut_slot"]
    assert (parts == ep["n_native_eligible"]).all()
    assert (ep["n_slots_occupied"] <= ep["n_slots_expected"]).all()
    assert (ep["supported_pair_ms"] <= ep[STATES].sum(axis=1)).all()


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
    vb, eb = e["n_native_valid_binned"], e["n_native_eligible_binned"]
    n_valid = e[ROWS].sum() - sum(e[f"n_invalid_{r}"] for r in INVALID_REASONS)
    f, prov = q.report["expected_rate_hz"], q.report["expected_rate_provenance"]
    verified = prov.startswith("verified")
    protocol = na(n_valid, w * f / 1000) if f else np.nan
    n_eligible = n_valid
    if q.report["exclude_ambiguous_zero"]:
        n_eligible -= e["n_native_ambiguous_zero"]
    protocol_eligible = na(n_eligible, w * f / 1000) if f else np.nan
    observed = na(e["ms_run_binned"], w)
    unknown = e["ms_run_rate_unknown"] + e["ms_gap_rate_unknown"]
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
        "slot_occupancy": na(e["n_slots_occupied"], e["n_slots_expected"]),
        "observed_rate_share": observed,
        "rate_known_share": 1.0 if verified else observed,
        "ms_rate_unobserved": w - e["ms_run_binned"],
        "ms_rate_unknown": 0 if verified else unknown,
        "ms_rate_uncertain": e["ms_run_uncertain"],
        "ms_silence": e["ms_gap_rate_unknown"],
        "shortfall_clock": xr - xm,
    }


def expected(q) -> float:
    """Expected native samples of the binned runs."""
    return total(q, "native_expected_run_x1000") / 1000


# ------------------------------------------------------------------- tests
def all_states_record() -> pd.DataFrame:
    """Multi-source, binned, irregular and rate-unknown runs, with gaps."""
    df = second_device()
    t_irr = irregular(60, T0 + 1_230_000)
    t_unknown = regular(5, 2, T0 + 1_300_000 + 2 * HOUR)  # 10 rows, no rate
    return pd.concat([df, rows(t_irr), rows(t_unknown)], ignore_index=True)


def test_time_states_partition_window():
    df = all_states_record()
    window = (T0 - 60_000, T0 + 1_320_000 + 2 * HOUR)
    q, res = quality(df, window=window, tz_name="UTC")
    fits = res.runs["rate_fit"].astype(str).tolist()
    assert {"binned", "irregular", "too_short"} <= set(fits)
    assert (res.runs["rate_source"] == "none").sum() == 1
    totals = q.epochs[STATES].sum()
    assert (totals > 0).all(), totals[totals == 0]
    assert (
        q.days[STATES].sum(axis=1).tolist()
        == (
            np.minimum(q.days["day_end_utc_ms"], window[1])
            - np.maximum(q.days["day_start_utc_ms"], window[0])
        ).tolist()
    )


def test_empty_epoch_keeps_expected():
    # 5 Hz with a 30 s hole from 20 s to 50 s (quality.md section 4). The
    # empty epochs keep their window-based denominators (bins, and
    # time x f under an external rate); the conditional native measure is
    # NA there, never 0.
    t = regular(5, 120)
    t = t[(t < T0 + 20_000) | (t >= T0 + 50_000)]
    assumed = {"expected_rate_hz": 5, "expected_rate_provenance": "assumed"}
    q, _ = quality(rows(t), window=(T0, T0 + 120_000), tz_name="UTC", **assumed)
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
    assert hole["n_slots_expected"].tolist() == [50, 50, 50]
    assert (hole[STATES].sum(axis=1) * 5 / 1000).tolist() == [50, 50, 50]
    assert hole["n_slots_occupied"].tolist() == [0, 0, 0]
    day = q.days.iloc[0]
    assert day["n_slots_expected"] == 600
    assert day[STATES].sum() * 5 / 1000 == 600  # the assumed-rate denominator
    # Run supports [0, 19.9 s) and [49.9 s, 119.9 s); the rest is silence.
    assert day["native_expected_measured"] == (19_900 + 70_000) * 5 / 1000
    m = measures(q)
    assert m["native_completeness_assumed"] == 450 / 600
    assert m["native_completeness_rate_known"] == 450 / 449.5
    assert np.isnan(m["native_completeness_verified"])


def test_rate_unknown_is_na_not_zero():
    # Ten samples: a too_short run with no binned run to borrow from.
    t = regular(5, 2, T0 + 20_000)
    q, res = quality(rows(t), window=(T0, T0 + 60_000))
    assert res.runs["rate_source"].astype(str).tolist() == ["none"]
    assert total(q, "ms_run_rate_unknown") == 9 * 200 + 1
    assert total(q, "ms_gap_rate_unknown") == 60_000 - (9 * 200 + 1)
    assert expected(q) == 0  # completeness is NA (0 / 0), never 0
    assert total(q, "native_expected_uncertain") == 0
    assert total(q, "n_native_rows_run_rate_unknown") == 10
    assert total(q, "n_slots_occupied") == 10  # seen, whatever the rate
    assert total(q, "supported_pair_ms") == 0  # no 5 Hz period established
    assert q.days.empty  # no zone: days deferred

    # Rows but no run at all (all values NaN): the window is gap_rate_unknown.
    nan = rows(regular(5, 10, T0 + 20_000), np.full((50, 3), np.nan))
    q, res = quality(nan, window=(T0, T0 + 60_000))
    assert res.runs.empty
    assert total(q, "ms_gap_rate_unknown") == 60_000
    assert total(q, "n_native_rows_gap_rate_unknown") == 50
    assert expected(q) == 0


def _gap_case(case: str):
    """Records with silence; the window ends where the last support does."""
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
def test_silence_carries_no_rate(case):
    # Whatever lies beside a silence, no expected sample is put into it.
    df, window = _gap_case(case)
    q, res = quality(df, window=window)
    s = q.epochs[STATES].sum()
    silence = {
        "same_bin": 30_000,  # run supports end 100 ms past the samples
        "different_bins": 30_050,
        "too_short_between": 20_000,
        "ends": 19_900 + 20_100,
    }
    if case in silence:
        assert s["ms_gap_rate_unknown"] == silence[case]
    if case == "too_short_between":
        assert res.runs["rate_source"].astype(str).tolist()[1] == "neighbour_segment"
        assert s["ms_run_uncertain"] == 2_000
        assert total(q, "native_expected_uncertain") == pytest.approx(10)
    if case == "irregular_between":
        assert res.runs["rate_fit"].astype(str).tolist()[1] == "irregular"
        assert s["ms_run_uncertain"] > 0


def test_stray_sample_in_long_silence():
    # Two 60 s runs 20 h apart, with and without one stray sample at 10 h (a
    # too_short run with no rate). It changes no measure but the rate-unknown
    # time and the bin it occupies.
    t = np.r_[regular(5, 60), regular(5, 60, T0 + 20 * HOUR)]
    window = (T0, T0 + 20 * HOUR + 60_000)
    m, slots = [], []
    for stray in (0, 1):
        times = np.sort(np.r_[t, [T0 + 10 * HOUR] * stray])
        q, res = quality(rows(times), window=window)
        m.append(measures(q))
        slots.append(total(q, "n_slots_occupied"))
    assert res.runs["rate_source"].astype(str).tolist() == ["run", "none", "run"]
    assert slots == [600, 601]
    for key, value in m[0].items():
        if key not in ("ms_silence", "slot_occupancy"):
            assert value == m[1][key] or np.isnan(value) and np.isnan(m[1][key]), key
    assert m[0]["ms_silence"] - m[1]["ms_silence"] == 1  # the stray sample's 1 ms


def test_max_gap_continuity():
    def hole(dt_ms):
        a = regular(5, 60)
        b = regular(5, 60, int(a[-1]) + dt_ms)
        return quality(rows(np.r_[a, b]), window=(T0, int(b[-1]) + 100))

    # A hole up to max_gap_ms is inside its run and counted at the
    # run's observed rate (level 3); one ms more is silence, and the
    # rate-known denominator drops by about (gap - P) x f samples (a jump).
    n1, n2 = (measures(hole(dt)[0]) for dt in (1_000, 1_001))
    assert n1["native_completeness_rate_known"] == pytest.approx(600 / 603.5)
    assert n2["native_completeness_rate_known"] == pytest.approx(600 / 599.5)
    assert n1["ms_silence"] == 0 and n2["ms_silence"] == 801
    assert n1["observed_rate_share"] == 1 > n2["observed_rate_share"]

    q1, r1 = hole(1_000)  # bridged: one run
    q2, r2 = hole(1_001)  # split: two runs
    assert len(r1.runs) == 1 and len(r2.runs) == 2
    assert total(q1, "n_intervals_bridging_missing") == 1
    assert total(q2, "n_intervals_bridging_missing") == 0
    assert q2.record["n_segment_gaps"].iloc[0] == 1
    # Neither hole is supported time, whichever side of max_gap_ms it is on.
    for q in (q1, q2):
        assert total(q, "supported_pair_ms") == 2 * 299 * 200


def _parts(q) -> dict[str, float]:
    xr = total(q, "native_expected_run_x1000") / 1000
    xm = total(q, "native_expected_measured")
    rows_b = total(q, "n_native_rows_run_binned")
    return {
        "clock": xr - xm,
        "delivery": xm - rows_b,
        "invalid": rows_b - total(q, "n_native_valid_binned"),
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
    q, res = quality(df, window=(T0, int(df["timestamp_ms"].max()) + 100))
    assert res.runs["rate_fit"].astype(str).tolist() == ["binned"]
    p = _parts(q)
    shortfall = expected(q) - total(q, "n_native_valid_binned")
    assert p["clock"] + p["delivery"] + p["invalid"] == pytest.approx(shortfall)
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
    # The run support ends half a period after the last sample; the rest of
    # the window is rate-unknown.
    half = 500 // rate
    q, _ = quality(
        rows(regular(rate, 60)), window=(T0, T0 + 60_000), tz_name="Europe/London"
    )
    native = q.epochs["native_expected_run_x1000"]
    assert native.sum() == q.days["native_expected_run_x1000"].sum()
    assert native.tolist() == [10_000 * rate] * 5 + [(10_000 - half) * rate]
    assert total(q, "ms_gap_rate_unknown") == half


@pytest.mark.parametrize("hole", [200, 401])
def test_rate_change_straddle_is_the_sum_of_its_parts(hole):
    # The supports touch (200 ms) or leave a 251 ms hole (401 ms) inside one
    # recording segment: either way the runs meet at the midpoint, rounded
    # up so both end samples stay in their runs.
    slow = regular(5, 120)
    t = np.r_[slow, regular(10, 120, int(slow[-1]) + hole)]
    we = int(t[-1]) + 50
    q, res = quality(rows(t), window=(T0, we))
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


def test_uncertain_never_pooled():
    t = irregular(60, T0)
    q, res = quality(rows(t), window=(T0, int(t[-1]) + 1))
    assert res.runs["rate_fit"].astype(str).tolist() == ["irregular"]
    for col in (
        "ms_run_binned",
        "native_expected_run_x1000",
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
    q, res = quality(rows(t), window=(T0, int(t[-1]) + 100))
    assert res.runs[["rate_fit", "rate_unstable"]].astype(str).values.tolist() == [
        ["binned", "True"]
    ]
    s = q.epochs[STATES].sum()
    assert s["ms_run_binned"] == 0 and s["ms_run_uncertain"] == s.sum()
    assert total(q, "native_expected_run_x1000") == 0
    assert total(q, "native_expected_uncertain") == pytest.approx(s.sum() * 5 / 1000)


def test_rows_off_timeline_in_silence():
    # 30 s of non-finite rows between two binned runs: the rows lie in
    # rate-unknown silence and leave the rate-known denominator, but stay
    # counted.
    df = rows(regular(5, 120))
    df.loc[200:349, ["x", "y", "z"]] = np.nan
    q, _ = quality(df, window=(T0, T0 + 120_000))
    assert total(q, "ms_gap_rate_unknown") == 30_100  # [39.9 s, 70.0 s)
    assert total(q, "n_native_rows_gap_rate_unknown") == 150
    assert measures(q)["native_completeness_rate_known"] == 450 / 449.5
    assert total(q, "n_native_rows_run_binned") == 450


def test_rows_off_timeline_beside_irregular_runs():
    t = irregular(200, T0)
    df = rows(t)
    off = (t >= T0 + 90_000) & (t < T0 + 110_000)
    df.loc[off, ["x", "y", "z"]] = np.nan
    q, res = quality(df, window=(T0, int(t[-1]) + 1))
    assert set(res.runs["rate_fit"].astype(str)) == {"irregular"}
    assert total(q, "n_native_rows_gap_rate_unknown") == off.sum()


def test_an_irregular_5_hz_run_has_supported_time():
    # Jitter of up to 45 ms on a complete recording: the measured rate is
    # 5.0005 Hz, not the 5 Hz bin. Its 150-250 ms pairs still count.
    k = np.arange(3000)
    jitter = np.random.default_rng(45).integers(-45, 46, k.size)
    t = T0 + 100 + 200 * k + jitter
    q, res = quality(rows(t), window=(T0, T0 + 600_000))
    assert res.runs["rate_fit"].astype(str).tolist() == ["irregular"]
    assert res.segments["nominal_hz"][0] == pytest.approx(5, abs=0.01)
    dt = np.diff(t)
    assert total(q, "supported_pair_ms") == dt[(dt >= 150) & (dt <= 250)].sum() > 0


def test_invalid_class_split():
    # Each binned invalid row lands in its own invalid_class column. An
    # ambiguous zero is valid: in no invalid class, only out of eligibility.
    df = rows(regular(5, 60))
    df.loc[30, ["x", "y", "z"]] = 0.0  # ambiguous zero: valid, not eligible
    df.loc[60, "x"] = 40.0  # out_of_range: confirmed invalid
    q, _ = quality(df)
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
    q, _ = quality(rows(t), window=(T0, T0 + 30_000))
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


def evidence(t_ms, *, declared=5.0, window=None, epoch_ms=10_000, **kwargs):
    """Quality epochs of a short recording whose 5 Hz rate is declared."""
    df = rows(T0 + np.asarray(t_ms)).assign(sampling_hz=declared)
    return quality(df, window=window, epoch_ms=epoch_ms, **kwargs)


def test_occupancy_and_supported_time_by_hand():
    # Readings at 0, 200, 400, 600, 1000 and 1200 ms in a 1,400 ms window of an
    # established 5 Hz recording. Bins 0-5 and 6 hold readings at 0, 1, 2, 3, 5
    # and 6: six of seven. The 400 ms interval is not one 5 Hz period, so four
    # pairs of 200 ms are supported: 800 ms. Nothing is added at 800 ms or at
    # the window ends.
    q, res = evidence([0, 200, 400, 600, 1000, 1200], window=(T0, T0 + 1_400))
    assert res.segments["nominal_hz"].tolist() == [5.0]
    assert len(res.native) == 6
    e = q.epochs.iloc[0]
    assert (e["n_slots_occupied"], e["n_slots_expected"]) == (6, 7)
    assert (e["n_supported_pairs"], e["supported_pair_ms"]) == (4, 800)
    assert (e["n_slot_collisions"], e["n_eligible_cut_slot"]) == (0, 0)


@pytest.mark.parametrize(
    "dt, supported", [(149, 0), (150, 1), (200, 1), (250, 1), (251, 0), (400, 0)]
)
def test_supported_interval_bounds(dt, supported):
    q, _ = evidence([0, 200, 200 + dt], window=(T0, T0 + 1_000))
    assert total(q, "n_supported_pairs") == 1 + supported
    assert total(q, "supported_pair_ms") == 200 + supported * dt


def test_a_supported_pair_is_divided_at_the_epoch_edge():
    # 9,900 -> 10,050 -> 10,250: 100 ms in the first epoch, 50 + 200 in the
    # second. The pair is counted once, at its later reading.
    q, _ = evidence([9_700, 9_900, 10_050, 10_250], window=(T0, T0 + 20_000))
    assert q.epochs["supported_pair_ms"].tolist() == [300, 250]
    assert q.epochs["n_supported_pairs"].tolist() == [1, 2]
    # Exact boundaries: a reading on the edge belongs to the later epoch.
    q, _ = evidence([9_800, 10_000, 10_200], window=(T0, T0 + 20_000))
    assert q.epochs["n_native_eligible"].tolist() == [1, 2]
    assert q.epochs["supported_pair_ms"].tolist() == [200, 200]


def test_jitter_at_a_bin_edge_costs_occupancy_not_support():
    # A complete 5 Hz recording whose readings fall on the bin edges, 8 ms
    # early and late in turn: two readings share a bin and the next one stays
    # empty. Half the bins are empty although no reading is missing. The same
    # recording 100 ms later fills them all. Occupancy depends on this phase;
    # supported pair time does not.
    k = np.arange(300)
    jitter = np.where(k % 2, -8, 8)
    for shift, occupied in ((0, 25), (100, 50)):
        q, _ = quality(rows(T0 + 200 * k + jitter + shift), window=(T0, T0 + 60_000))
        e = q.epochs.iloc[2]
        assert (e["n_native_eligible"], e["n_slots_occupied"]) == (50, occupied)
        assert e["n_slot_collisions"] == 50 - occupied
        assert e["supported_pair_ms"] == 10_000


def test_partial_epochs_count_whole_bins():
    # Window from 3,150 ms to 34,950 ms. The first epoch holds the whole bins
    # from 3,200 ms (34); the last ends with the bin before 34,800 ms (24).
    # Readings in the cut bins are kept and counted apart.
    t = T0 + 50 + 200 * np.arange(200)
    q, _ = quality(rows(t), window=(T0 + 3_150, T0 + 34_950))
    e = q.epochs
    assert e["n_slots_expected"].tolist() == [34, 50, 50, 24]
    assert e["n_slots_occupied"].tolist() == [34, 50, 50, 24]
    assert e["n_eligible_cut_slot"].tolist() == [0, 0, 0, 1]
    # A window inside one bin has no whole bin: no denominator, with a state.
    q, _ = quality(rows([T0 + 50]), window=(T0 + 10, T0 + 150))
    m = acc_missingness(q.epochs).iloc[0]
    assert m["state"] == "no_whole_slot" and np.isnan(m["slot_occupancy"])
    assert total(q, "n_native_eligible") == total(q, "n_eligible_cut_slot") == 1


def test_mixed_rates_support_the_5_hz_part_only():
    slow = regular(5, 120)
    fast = regular(10, 120, int(slow[-1]) + 200)
    q, res = quality(rows(np.r_[slow, fast]), window=(T0, T0 + 240_000))
    assert res.segments["nominal_hz"].tolist() == [5, 10]
    # 600 readings and the first faster one, 200 ms after the last of them.
    assert total(q, "supported_pair_ms") == 600 * 200
    # Bins at 10 Hz are occupied once each; the other readings are collisions.
    e = q.epochs.iloc[20]
    assert (e["n_slots_occupied"], e["n_slot_collisions"]) == (50, 50)


@pytest.mark.parametrize("case", ["unique", "copy", "conflict"])
def test_deleting_one_delivered_row(case):
    # What one deletion may change, for the three kinds of delivered row.
    t = regular(5, 60)
    df = rows(t)
    if case == "copy":
        df = pd.concat([df, df.iloc[[100]]], ignore_index=True)
    if case == "conflict":
        other = df.iloc[[100]].assign(x=0.5)
        df = pd.concat([df, other], ignore_index=True)
    window = (T0, T0 + 60_000)
    q1, r1 = quality(df, window=window)
    q2, r2 = quality(df.drop(index=100), window=window)
    columns = ["n_native_eligible", "n_slots_occupied"]
    columns += ["n_supported_pairs", "supported_pair_ms"]
    change = (q2.epochs[columns].sum() - q1.epochs[columns].sum()).tolist()
    values = [r.native.set_index("timestamp_ms")["x_g"].get(t[100]) for r in (r1, r2)]
    if case == "unique":
        # One reading, its bin and the two pairs it was part of. No pair is
        # formed over the hole.
        assert change == [-1, -1, -2, -400] and values == [0.0, None]
    elif case == "copy":
        assert change == [0, 0, 0, 0] and values == [0.0, 0.0]
    else:
        # The other delivered reading is no longer in conflict and counts.
        assert change == [1, 1, 2, 400]
        assert np.isnan(values[0]) and values[1] == 0.5


def test_zeros_and_units_in_the_evidence():
    # A zero on one axis is a reading. An all-zero vector is flagged, counted
    # and left out by default. g and m/s2 give the same evidence.
    t = regular(5, 60)
    xyz = np.tile([0.0, 0.0, 1.0], (t.size, 1))
    xyz[100:105] = 0.0
    window = (T0, T0 + 60_000)
    q, _ = quality(rows(t, xyz), window=window)
    q_si, _ = quality(rows(t, xyz * 9.80665, unit="m/s^2"), window=window)
    pd.testing.assert_frame_equal(q.epochs, q_si.epochs)
    assert total(q, "n_native_ambiguous_zero") == 5
    assert total(q, "n_native_eligible") == total(q, "n_slots_occupied") == 295
    kept = AccPreprocessConfig(exclude_ambiguous_zero=False)
    q, _ = quality(rows(t, xyz), window=window, config=kept)
    assert total(q, "n_native_eligible") == 300


def test_missingness_states():
    # One epoch each: complete, partial, all-zero, out of range, no row.
    t = regular(5, 40)
    xyz = np.tile([0.0, 0.2, 1.0], (t.size, 1))
    xyz[100:150] = 0.0
    xyz[150:, 0] = 40.0
    df = rows(t, xyz).drop(index=[60, 61])
    q, _ = quality(df, window=(T0, T0 + 50_000))
    m = acc_missingness(q.epochs)
    assert m["state"].astype(str).tolist() == [
        "complete",
        "partial",
        "valid_not_eligible",
        "invalid_only",
        "no_samples",
    ]
    assert m["slot_occupancy"].tolist() == [1, 0.96, 0, 0, 0]
    assert m["n_slots_empty"].tolist() == [0, 2, 50, 50, 50]
    assert m["empty_onset"].tolist() == [False, False, True, False, False]


def test_multi_source_state():
    q, res = quality(second_device(), tz_name="UTC")
    ep = q.epochs
    full = ep["ms_multi_source"] == 10_000
    assert full.sum() >= 25  # most of the 300 s overlap
    inside = ep[full]
    for col in ("native_expected_run_x1000", "n_slots_occupied", "supported_pair_ms"):
        assert (inside[col] == 0).all(), col
    assert (inside["n_native_rows_multi_source"] > 0).all()
    assert (
        total(q, "n_invalid_multi_source")
        == (res.report["native"]["invalid_reason"]["multi_source"])
    )
    assert (inside["n_slots_expected"] == 50).all()  # all empty
    # Multi-source time is the union of [start_ms, end_ms + 1) of the events.
    ws = res.report["window_start_ms"]
    cover = np.zeros(res.report["window_end_ms"] - ws, bool)
    for e in res.report["events"]:
        if e["event_type"] == "multi_source_window":
            cover[e["start_ms"] - ws : e["end_ms"] - ws + 1] = True
    assert total(q, "ms_multi_source") == cover.sum()
    # The 220 ms of silence beside it is rate-unknown.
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
        q, res = quality(df)  # check(): sums equal the report
        counts = res.report["native"]["invalid_reason"]
        seen |= {r for r, n in counts.items() if n}
        assert total(q, "n_native_batch") == res.report["batch"]["n_ms"]
    assert seen == set(INVALID_REASONS)

    # An epoch of out-of-range values: valid completeness 0, recording 1.
    df = rows(regular(5, 60))
    df.loc[100:149, "x"] = 40.0  # 20-30 s
    q, _ = quality(df, window=(T0, T0 + 60_000))
    e = q.epochs.iloc[2]
    x = e["native_expected_run_x1000"] / 1000
    assert e["n_native_valid_binned"] / x == 0
    assert e["n_native_rows_run_binned"] / x == 1


def test_mismatched_inputs_refused():
    res = preprocess(rows(regular(5, 60)))
    other = preprocess(rows(regular(5, 60, T0 + 1_000)))
    swaps = [
        dataclasses.replace(res, native=other.native),
        dataclasses.replace(res, runs=preprocess(rows(regular(10, 60))).runs),
        dataclasses.replace(res, report=other.report | {"native": {"n_ms": 1}}),
    ]
    # The report of a same-length record with another invalid reason, and a
    # run rate that disagrees with its segments.
    out_of_range = rows(regular(5, 60))
    out_of_range.loc[100, "x"] = 40.0
    swaps.append(dataclasses.replace(res, report=preprocess(out_of_range).report))
    runs = res.runs.assign(rate_nominal_hz=res.runs["rate_nominal_hz"] * 2)
    swaps.append(dataclasses.replace(res, runs=runs))
    runs = res.runs.assign(n_observed=res.runs["n_observed"] + 1)  # timeline rows
    swaps.append(dataclasses.replace(res, runs=runs))
    # Forged counts that keep the run id, and a segment naming no run.
    for part, key in (("native", "n_ms"), ("segments", "n_segments")):
        report = copy.deepcopy(res.report)
        report[part][key] += 1
        swaps.append(dataclasses.replace(res, report=report))
    segments = res.segments.assign(rate_run_id=len(res.runs))
    swaps.append(dataclasses.replace(res, segments=segments))
    for pre in swaps:
        with pytest.raises(
            ValueError, match="belong together|match|one preprocess run"
        ):
            quality_tables(pre)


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


# Reference values (quality.md section 4): native_completeness_rate_known and
# observed_rate_share, then native_completeness_assumed under an assumed 5 Hz. By hand (support = run +- 100 ms,
# clipped to W; measured rate 5 Hz):
# A: Vb = 2 x 270 = 540; supports 59.7 s + 59.8 s, Xm = 597.5, P = 0.9038;
#    share 119.5 s / 7,320 s = 0.0163; A = 540 / (7,320 x 5) = 0.0148.
# E1000: one run over W = 120.7 s, 600 / 603.5 = 0.9942. E1001: two runs,
#    59.9 s + 60.0 s, 600 / 599.5 = 1.0008, share 119.9 / 120.701 = 0.9934.
# G: 300 / (59.9 x 5) = 1.0017, share 59.9 / 60 = 0.9983; A = 300 / 300.
# H: 450 / ((39.9 + 50.0) x 5) = 1.0011, share 89.9 / 120 = 0.7492;
#    A = 450 / 600 = 0.75.
POLICY_VALUES = {
    "A": (0.9038, 0.0163, 0.0148),
    "B": (0.9038, 0.0163, 0.0148),
    "C": (0.9038, 0.0163, 0.0213),
    "D": (0.9030, 0.0131, 0.0118),
    "E1000": (0.9942, 1.0, 0.9942),
    "E1001": (1.0008, 0.9934, 0.9942),
    "F": (1.0004, 0.0164, 0.0328),
    "G": (1.0017, 0.9983, 1.0),
    "H": (1.0011, 0.7492, 0.75),
    "I": (1.0008, 0.9991, 0.99),
}


@pytest.mark.parametrize("name", list(POLICY_VALUES))
def test_rate_policy_fixtures(name):
    df, window = _policy_fixture(name)
    assumed = {"expected_rate_hz": 5, "expected_rate_provenance": "assumed"}
    m = {
        policy: measures(quality(df, window=window, **kwargs)[0])
        for policy, kwargs in (
            ("P", {}),
            ("A", assumed),
        )
    }
    got = (
        m["P"]["native_completeness_rate_known"],
        m["P"]["observed_rate_share"],
        m["A"]["native_completeness_assumed"],
    )
    assert got == pytest.approx(POLICY_VALUES[name], abs=5e-5)
    # What does not depend on the policy.
    for key in ("slot_occupancy", "ms_silence", "native_completeness_rate_known"):
        assert m["P"][key] == m["A"][key], key
    assert m["P"]["rate_known_share"] == m["A"]["rate_known_share"]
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
    q, res = quality(df)
    assert (q.report["max_gap_ms"], q.report["max_gap_ms_is_default"]) == (1_000, True)
    assert q.report["n_native_same_ms_conflict"] == 3
    assert q.report["same_ms_conflict_share"] == 3 / len(res.native)
    assert q.epochs["n_invalid_source_ambiguous"].sum() == 3
    q, _ = quality(df, config=AccPreprocessConfig(max_gap_ms=2_000))
    assert (q.report["max_gap_ms"], q.report["max_gap_ms_is_default"]) == (2_000, False)
    # No native row in the window: the share is undefined, never 0.
    q, _ = quality(df, window=(T0 + 120_000, T0 + 180_000))
    assert q.report["n_native_same_ms_conflict"] == 0
    assert q.report["same_ms_conflict_share"] is None


def _orientations(offset_x=0.02, scale=1 / 1.01, noise=0.001):
    """Six still orientations, 10 s each (two 5 s blocks) at 5 Hz."""
    axes = np.repeat(np.r_[np.eye(3), -np.eye(3)], 50, axis=0)
    xyz = axes * scale + [offset_x, 0.0, 0.0]
    xyz += np.random.default_rng(6).normal(0, noise, xyz.shape)
    return rows(regular(5, 60), xyz)


def test_calibration():
    q, _ = quality(_orientations())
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
        flat, _ = quality(rows(regular(5, 60), xyz))
        r = flat.record.iloc[0]
        covered = r["cal_sphere_covered"]
        assert r["cal_n_still_blocks"] == 12 and pd.notna(covered) and not covered
        assert np.isnan(r[["cal_offset_x_mg", "cal_gain"]].astype(float)).all()

    # Covered, but fewer than UNIT_MIN_STILL_BLOCKS still blocks: no fit.
    six = np.repeat(np.r_[np.eye(3), -np.eye(3)], 25, axis=0) / 1.01
    few, _ = quality(rows(regular(5, 30), six + rng.normal(0, 0.001, (150, 3))))
    r = few.record.iloc[0]
    assert r["cal_n_still_blocks"] == 6 < UNIT_MIN_STILL_BLOCKS
    assert bool(r["cal_sphere_covered"]) and np.isnan(r["cal_gain"])

    noisy = np.random.default_rng(3).normal(0, 0.5, (300, 3)) + [0, 0, 1]
    moving, _ = quality(rows(regular(5, 60), noisy))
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
        q, _ = quality(rows(regular(5, len(xyz) / 5), xyz))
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
        "n_eligible_cut_slot",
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
        "slot_occupancy",
        "rate_known_share",
        "ms_rate_unknown",
        "supported_pair_share",
    ):
        assert name in derived, name
    # An exact zero is valid: no schema has an invalid reason or a
    # validity class for it.
    for name in (*NAMES, "acc_native", "acc_runs", "acc_segments"):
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
        q, _ = quality(df, window=window, meta=meta, **kwargs)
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


def test_quality_config_hash_covers_every_setting(monkeypatch):
    # Every quality setting and the quality code version enter the hash; the
    # preprocess code version is carried, not replaced.
    res = preprocess(rows(regular(5, 60)), window=(T0, T0 + 60_000))
    base = {
        "epoch_ms": 10_000,
        "tz_name": "UTC",
        "day_boundary_local": "04:00",
        "expected_rate_hz": 5,
        "expected_rate_provenance": "verified_protocol",
        "expected_rate_reference": "protocol v1",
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
    ]
    hashes = [
        quality_tables(res, **(base | v)).report["quality_config_hash"]
        for v in variants
    ]
    assert len(set(hashes)) == len(variants)
    q = quality_tables(res, **base)
    assert q.report["code_version"] == res.report["code_version"]
    assert q.report["quality_code_version"] == QUALITY.QUALITY_CODE_VERSION
    monkeypatch.setattr(QUALITY, "QUALITY_CODE_VERSION", "accq-test")
    later = quality_tables(res, **base).report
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
    q, _ = quality(rows(t), window=window, tz_name=tz, day_boundary_local=boundary)
    days = q.days
    assert days["day_start_utc_ms"].tolist() == bounds[:-1].tolist()
    assert days["day_end_utc_ms"].tolist() == bounds[1:].tolist()
    length = np.diff(bounds)
    # Real day length: epochs (8,280 for 23 h, 9,000 for 25 h), bins, states.
    day_of_epoch = np.searchsorted(bounds, q.epochs["epoch_start_ms"], "right") - 1
    assert np.bincount(day_of_epoch).tolist() == (length // 10_000).tolist()
    assert days["n_slots_expected"].tolist() == (length // 200).tolist()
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
    q, _ = quality(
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
    with pytest.raises(ValueError, match="epoch grid.*divides 60,000"):
        quality_tables(res, tz_name=tz, epoch_ms=epoch_ms)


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
        q, _ = quality(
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
    with pytest.raises(ValueError, match="zero length"):
        quality_tables(res, tz_name="Pacific/Apia", day_boundary_local="00:00")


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
    ]
    for kwargs, message in bad:
        with pytest.raises(ValueError, match=message):
            quality_tables(res, **kwargs)
    with pytest.raises(TypeError):
        quality_tables(res, tz_name=5)
    with pytest.raises(TypeError, match="gap_carry"):  # retired
        quality_tables(res, gap_carry="none")
    # Order (docstring): arguments before the run checks, the zone after.
    other = preprocess(rows(regular(5, 60, T0 + 1_000)))
    mixed = dataclasses.replace(res, segments=other.segments)
    for kwargs, message in bad:
        expected = "one preprocess run" if "tz_name" in kwargs else message
        with pytest.raises(ValueError, match=expected):
            quality_tables(mixed, **kwargs)
    # Lord Howe days start on the half hour in winter (+10:30): a day start
    # inside the window is not on a 1 h epoch grid.
    june = preprocess(
        rows(regular(5, 60, ms("2024-06-01T00:00"))),
        window=(ms("2024-06-01T00:00"), ms("2024-06-02T00:00")),
    )
    with pytest.raises(ValueError, match="epoch grid"):
        quality_tables(june, tz_name="Australia/Lord_Howe", epoch_ms=3_600_000)
    # No zone: no day rows, daily status deferred, histograms with no day.
    q, _ = quality(rows(regular(5, 60)), tz_name=None)
    assert q.days.empty and q.report["daily_status"] == "deferred_unknown_timezone"
    assert q.histograms["day_start_utc_ms"].isna().all()


def test_window_edges():
    # Explicit window from 10:00 New York time to a day start (04:00): the
    # first day is partial and keeps its clipped length; no day follows the
    # window end.
    ws, we = ms("2023-11-14T15:00"), ms("2023-11-16T09:00")
    day = [ms("2023-11-14T09:00"), ms("2023-11-15T09:00"), we]
    t = regular(5, 60, ws + HOUR)
    q, _ = quality(rows(t), window=(ws, we), tz_name="America/New_York")
    days = q.days
    assert days["day_start_utc_ms"].tolist() == day[:2]
    assert days["day_end_utc_ms"].tolist() == day[1:]
    in_window = [day[1] - ws, 24 * HOUR]
    assert days[STATES].sum(axis=1).tolist() == in_window
    assert days["n_slots_expected"].tolist() == [x // 200 for x in in_window]
    # Inferred window [first, last + 1): it clips the run's half-cells, so
    # completeness reads under 1 sample high.
    t = regular(5, 60, T0 + 50)
    q, res = quality(rows(t))
    assert res.report["window_source"] == "inferred"
    assert (res.report["window_start_ms"], res.report["window_end_ms"]) == (
        t[0],
        t[-1] + 1,
    )
    shortfall = expected(q) - total(q, "n_native_valid_binned")
    assert -1 < shortfall < 0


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
    by_day, _ = quality(df, tz_name="UTC")
    record, res = quality(df)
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
    q, _ = quality(rows(np.r_[x, y, z]), window=window, tz_name="UTC")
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
    q, _ = quality(rows(np.r_[x, y, z]), window=window)  # deferred: unclipped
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
        with monkeypatch.context() as m:
            m.setattr(SAMPLING, "UNIT_BLOCK_MS", block_ms)
            m.setattr(QUALITY, "UNIT_BLOCK_MS", block_ms)
            whole = quality_tables(res, **kwargs)
            m.setattr(QUALITY, "CHUNK_ROWS", 7)
            m.setattr(QUALITY, "CHUNK_EPOCHS", 2)
            chunked = quality_tables(res, **kwargs)
        _assert_same(whole, chunked)


def test_file_mode_equals_memory_mode(tmp_path):
    res = preprocess(all_states_record())
    paths = {}
    for key, table, schema in (
        ("native", res.native, "acc_native"),
        ("runs", res.runs, "acc_runs"),
        ("segments", res.segments, "acc_segments"),
    ):
        paths[key] = tmp_path / f"{key}.parquet"
        write_table(table, paths[key], schema, res.report)
    pre = read_preprocess_outputs(
        paths,
        native_columns=QUALITY.NATIVE_COLUMNS,
    )
    assert list(pre.native.columns) == list(QUALITY.NATIVE_COLUMNS)
    _assert_same(
        quality_tables(res, tz_name="UTC"),
        quality_tables(pre, tz_name="UTC"),
    )


# ------------------------------------------------------------------- memory
_MEMORY_CODE = textwrap.dedent(
    """
    import importlib, json, sys, tracemalloc
    import numpy as np, pandas as pd
    from cortex2_engine.accelerometer import preprocess, quality_tables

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
    del df, xyz, t
    tracemalloc.start()
    q = quality_tables(res, tz_name="America/New_York")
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
