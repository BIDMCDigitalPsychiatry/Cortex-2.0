"""Tests for the accelerometer row annotation (``accelerometer/sampling.py``).

Every input is a small synthetic signal built in code. The rules tested here
are described in ``docs/accelerometer/preprocessing.md``.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time

import numpy as np
import pandas as pd
import pytest

from cortex2_engine.accelerometer import sampling, timing
from cortex2_engine.accelerometer.sampling import (
    G_STANDARD,
    INVALID_REASONS,
    UNIT_DETECTED,
    UNIT_SOURCES,
    VALUE_SOURCES,
    AccPreprocessConfig,
    TimestampUnitError,
    annotate,
    full_record_unit,
)
from cortex2_engine.accelerometer.tables import check_table, config_hash
from cortex2_engine.accelerometer.timing import RATE_FITS, RATE_SOURCES, SPLIT_REASONS
from cortex2_engine.canonical.schemas import load_schema

T0 = 1_700_000_400_000  # a multiple of 600 000 ms (10 min) in November 2023
DAY_MS = 86_400_000
RUNS_SCHEMA = load_schema("acc_runs")


# ------------------------------------------------------------------- builders
def grid(rate: float, seconds: float, t0: int = T0) -> np.ndarray:
    """Exact sample times of a regular stream (integer ms)."""
    return np.round(t0 + np.arange(int(seconds * rate)) * 1000.0 / rate).astype(
        np.int64
    )


def jittered(rate, seconds, rng, jitter=0.02, drop=0.0, t0=T0) -> np.ndarray:
    period = 1000.0 / rate
    n = int(seconds * rate)
    t = np.round(t0 + np.arange(n) * period + rng.normal(0, jitter * period, n))
    t = t.astype(np.int64)
    if drop:
        keep = rng.random(n) >= drop
        keep[0] = keep[-1] = True
        t = t[keep]
    return np.sort(t)


def frame(t, rng=None, gravity=(0.0, 0.0, 1.0), noise=0.003, unit="g", **extra):
    """Rows at times ``t``. Declared in g by default, so that timing tests do
    not depend on unit detection (a lossy stream rarely fills a still block)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    t = np.asarray(t, dtype=np.int64)
    xyz = np.asarray(gravity) + rng.normal(0, noise, (t.size, 3))
    df = pd.DataFrame(
        {"timestamp_ms": t, "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}
    )
    if unit is not None:
        df["unit"] = unit
    for key, value in extra.items():
        df[key] = value
    return df


def still(
    rate=5, seconds=600, gravity=(0.0, 0.0, 1.0), t0=T0, seed=31, unit=None, **extra
):
    """A still record with no declared unit, for the unit tests."""
    scale = float(np.linalg.norm(gravity))
    rng = np.random.default_rng(seed)
    return frame(grid(rate, seconds, t0), rng, gravity, 0.003 * scale, unit, **extra)


def moving(seconds=600, unit=None, **extra):
    """A 5 Hz record with too little stillness to detect its unit."""
    return frame(
        grid(5, seconds), np.random.default_rng(3), noise=0.5, unit=unit, **extra
    )


def check_annotation(ann) -> None:
    """Check annotation invariants."""
    n = ann.timestamp_ms.size
    assert np.all(np.diff(ann.timestamp_ms) > 0)
    for name, dtype in (
        ("timestamp_ms", np.int64),
        ("x_g", np.float64),
        ("n_merged", np.int32),
        ("merge_spread_g", np.float32),
        ("value_source", np.int8),
        ("invalid_reason", np.int8),
        ("is_ambiguous_zero", np.bool_),
        ("is_batch", np.bool_),
        ("run_id", np.int32),
    ):
        arr = getattr(ann, name)
        assert arr.dtype == dtype and arr.shape == (n,), name
    valid = ann.invalid_reason < 0
    xyz = np.column_stack((ann.x_g, ann.y_g, ann.z_g))
    assert np.isfinite(xyz[valid]).all()
    assert (ann.run_id[valid] >= 0).all()
    assert (ann.n_merged >= 1).all()
    assert np.isnan(ann.merge_spread_g[ann.n_merged == 1]).all()
    assert (ann.n_merged[ann.value_source > 0] >= 2).all()
    assert np.isnan(xyz[ann.value_source == 2]).all()
    zero, rep = ann.is_ambiguous_zero, ann.report
    assert not zero[ann.n_merged > 1].any()
    assert rep["zero"]["n_ms"] == zero.sum()  # report count
    assert rep["zero"]["n_valid"] == (zero & valid).sum()
    excluded = rep["config"]["exclude_ambiguous_zero"]
    assert rep["native"]["n_feature_eligible"] == (valid & ~(zero & excluded)).sum()
    check_table(ann.runs, RUNS_SCHEMA)
    json.dumps(ann.report, allow_nan=False)
    assert ann.report["native"]["n_ms"] == n
    units = ann.report["units"]
    for day in (*units["days"], units["record_level"]):
        assert day["unit_detected"] in UNIT_DETECTED
    assert {d["unit_source"] for d in units["days"]} <= set(UNIT_SOURCES)


def run(df, config=None, **kwargs):
    ann = annotate(df, config, **kwargs)
    check_annotation(ann)
    return ann


def reasons(ann) -> pd.Series:
    """Validity status per distinct millisecond ("valid" or the reason)."""
    words = np.array((*INVALID_REASONS, "valid"), dtype=object)
    return pd.Series(words[ann.invalid_reason], index=ann.timestamp_ms)


def sources(ann) -> pd.Series:
    words = np.array(VALUE_SOURCES, dtype=object)
    return pd.Series(words[ann.value_source], index=ann.timestamp_ms)


def ms_tests(ann) -> pd.DataFrame:
    return pd.DataFrame(ann.timing_tests)


def day(ann, i=0) -> dict:
    return ann.report["units"]["days"][i]


# ------------------------------------------------------------------- config
def test_vocabularies_match_runs_yaml():
    allowed = RUNS_SCHEMA["allowed"]
    assert tuple(allowed["rate_fit"]) == RATE_FITS
    assert tuple(allowed["rate_source"]) == RATE_SOURCES
    assert tuple(allowed["split_reason"]) == SPLIT_REASONS
    counts = [c for c in RUNS_SCHEMA["required"] if c.startswith("n_timing_")]
    assert counts == [f"n_timing_{c}" for c in timing.TIMING_CLASSES]


@pytest.mark.parametrize(
    "field", [f.name for f in dataclasses.fields(AccPreprocessConfig)]
)
def test_config_hash_changes_with_every_field(field):
    base = AccPreprocessConfig()
    value = getattr(base, field)
    new = (not value) if isinstance(value, bool) else value * 2
    changed = dataclasses.replace(base, **{field: new})
    assert config_hash(changed.to_dict()) != config_hash(base.to_dict())


@pytest.mark.parametrize(
    "kwargs,error,message",
    [
        ({"max_gap_ms": 0}, ValueError, "positive whole"),
        ({"max_gap_ms": 1000.0}, ValueError, "positive whole"),
        ({"support_period_factor": 0.9}, ValueError, ">= 1"),
        ({"range_fallback_g": 0.0}, ValueError, "> 0"),
        ({"range_fallback_g": float("inf")}, ValueError, "> 0"),
        ({"exclude_batch": 1}, TypeError, "bool"),
        ({"exclude_ambiguous_zero": 0}, TypeError, "bool"),
        ({"exclude_ambiguous_zero": np.bool_(True)}, TypeError, "bool"),
    ],
)
def test_config_guards(kwargs, error, message):
    with pytest.raises(error, match=message):
        AccPreprocessConfig(**kwargs)


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_gap_ms", np.int64(1000)),
        ("support_period_factor", np.float32(1.5)),
        ("range_fallback_g", np.float64(16.0)),
        ("device_metadata", {"os_version": np.int64(17), "model": np.str_("m")}),
        ("device_metadata", {"declared_range_g": np.float32(8.0)}),
    ],
)
def test_numpy_scalars_become_plain_values(field, value):
    # NumPy scalars are accepted and stored as plain numbers, so the config
    # hash and the report stay JSON (and equal to plain-number input).
    if field == "device_metadata":
        rep = run(frame(grid(5, 30)), device_metadata=value).report
        plain = {k: v.item() for k, v in value.items()}
        assert {k: rep["device_metadata"][k] for k in value} == plain
        assert all(type(rep["device_metadata"][k]) is type(plain[k]) for k in value)
        json.dumps(rep, allow_nan=False)
        return
    cfg = AccPreprocessConfig(**{field: value})
    plain = AccPreprocessConfig(**{field: value.item()})
    assert cfg.to_dict() == plain.to_dict()
    assert type(getattr(cfg, field)) is type(value.item())
    assert config_hash(cfg.to_dict()) == config_hash(plain.to_dict())


# ------------------------------------------------------------------- input
@pytest.mark.parametrize(
    "make,error",
    [
        (
            lambda df: df.assign(timestamp_ms=df["timestamp_ms"] // 1000),
            TimestampUnitError,
        ),
        (
            lambda df: df.assign(timestamp_ms=df["timestamp_ms"] * 1000),
            TimestampUnitError,
        ),
        (
            lambda df: df.assign(timestamp_ms=df["timestamp_ms"].astype("float64")),
            TypeError,
        ),
        (
            lambda df: df.assign(
                timestamp_ms=df["timestamp_ms"].astype("Int64").mask(df.index == 3)
            ),
            ValueError,
        ),
        (lambda df: df.drop(columns="z"), ValueError),
        (lambda df: df.assign(participant_id=["a", "b"] * (len(df) // 2)), ValueError),
        (lambda df: df.assign(device_id=["a", "b"] * (len(df) // 2)), ValueError),
    ],
)
def test_input_errors(make, error):
    with pytest.raises(error):
        annotate(make(frame(grid(5, 30))))


@pytest.mark.parametrize(
    "meta",
    [
        {"imei": "x"},
        {"declared_range_g": 0},
        {"declared_sampling_hz": -5},
        {"declared_unit": "furlongs"},
        {"os_version": [17, 2]},
        {"app_version": float("nan")},
    ],
)
def test_device_metadata_errors(meta):
    with pytest.raises(ValueError, match="device_metadata"):
        annotate(frame(grid(5, 30)), device_metadata=meta)


def test_input_not_modified():
    df = frame(grid(5, 60)).sample(frac=1.0, random_state=1)
    before = df.copy(deep=True)
    run(df)
    pd.testing.assert_frame_equal(df, before)


def test_implausible_timestamps_counted():
    t = grid(5, 120)
    df = frame(np.r_[t, 1_200_000_000_000, 4_200_000_000_000])
    rows = run(df).report["rows"]
    assert (rows["n_invalid_timestamp"], rows["n_out_of_window"]) == (2, 0)
    assert rows["n_in_window"] == t.size
    # With an explicit window the window rule comes first.
    rows = run(df, window=(T0, T0 + 120_000)).report["rows"]
    assert (rows["n_invalid_timestamp"], rows["n_out_of_window"]) == (0, 2)


def test_window_half_open():
    ws, we = T0 + 10_000, T0 + 70_000
    ann = run(frame(grid(5, 120)), window=(ws, we))
    assert ann.timestamp_ms[0] == ws and ann.timestamp_ms[-1] == we - 200
    assert ann.report["rows"]["n_out_of_window"] == 300
    # Inferred: [first, last + 1).
    ann = run(frame(grid(5, 60)))
    assert ann.report["window_end_ms"] == int(grid(5, 60)[-1]) + 1


def test_inferred_window_guard():
    # One plausible but distant row (a clock reset a year earlier).
    df = frame(np.r_[T0 - 365 * DAY_MS, grid(5, 600)])
    with pytest.raises(ValueError, match="explicit window"):
        annotate(df)
    ann = run(df, window=(T0, T0 + 600_000))
    assert ann.report["rows"]["n_out_of_window"] == 1
    assert ann.report["window_source"] == "explicit"


# ------------------------------------------------------------------- groups
def test_non_finite_rows():
    df = frame(grid(5, 120))
    df.loc[10, "x"] = np.nan
    df.loc[11, "y"] = np.inf
    df.loc[12, "z"] = -np.inf
    ann = run(df)
    words = reasons(ann)
    assert (words.iloc[10:13] == "non_finite").all()
    assert (words.drop(words.index[10:13]) == "valid").all()


def _with_second_row(second, n_extra_ms=0):
    """A 5 Hz g record plus one more row at the time of sample 60."""
    df = frame(grid(5, 120))
    t60 = int(df.loc[60, "timestamp_ms"])
    first = df.loc[60, ["x", "y", "z"]].to_numpy(dtype=float)
    rows = [[t60, *second(first)]]
    rows += [[t60 + 1 + k, *first] for k in range(n_extra_ms)]
    extra = pd.DataFrame(rows, columns=["timestamp_ms", "x", "y", "z"])
    return pd.concat([df, extra], ignore_index=True), t60, first


@pytest.mark.parametrize(
    "case,second,n_extra_ms,source,reason,n_merged",
    [
        ("exact_copy", lambda v: v, 0, "observed", "valid", 1),
        (
            "distinct_values",
            lambda v: v + [0.5, 0, 0],
            0,
            "unresolved",
            "source_ambiguous",
            2,
        ),
        (
            "in_batch_run",
            lambda v: v + [0.5, 0, 0],
            1,
            "unresolved",
            "source_ambiguous",
            2,
        ),
        (
            "out_of_range_member",
            lambda v: [17.0, 0, 0],
            0,
            "unresolved",
            "source_ambiguous",
            2,
        ),
        (
            "zero_member",
            lambda v: [0.0, 0, 0],
            0,
            "unresolved",
            "source_ambiguous",
            2,
        ),
        ("non_finite_member", lambda v: [np.nan, 0, 0], 0, "observed", "valid", 1),
    ],
)
def test_same_millisecond_rows(case, second, n_extra_ms, source, reason, n_merged):
    df, t60, first = _with_second_row(second, n_extra_ms)
    ann = run(df)
    i = int(np.searchsorted(ann.timestamp_ms, t60))
    assert sources(ann).iloc[i] == source, case
    assert reasons(ann).iloc[i] == reason, case
    assert ann.n_merged[i] == n_merged
    value = np.array([ann.x_g[i], ann.y_g[i], ann.z_g[i]])
    if source == "observed":
        assert np.array_equal(value, first)  # bit-identical, no new value
    else:  # distinct values are never averaged
        assert np.isnan(value).all()
    if case == "distinct_values":
        assert ann.merge_spread_g[i] == np.float32(0.5)
    if case == "non_finite_member":
        assert ann.report["rows"]["n_non_finite_members_dropped"] == 1
    if case == "zero_member":
        # A zero member makes no exception: the other value is not taken as
        # the record's, whatever the inclusion setting.
        assert ann.report["zero"]["n_conflicts_with_zero_member"] == 1
        assert ann.report["zero"]["n_ms"] == 0  # a conflict row is never flagged
        assert not ann.is_ambiguous_zero[i]
        incl = run(df, AccPreprocessConfig(exclude_ambiguous_zero=False))
        assert sources(incl).iloc[i] == "unresolved" and incl.n_merged[i] == 2
        assert reasons(incl).iloc[i] == "source_ambiguous"
        assert ann.merge_spread_g[i] == incl.merge_spread_g[i]


def test_conflict_spread_is_in_g():
    # merge_spread_g is in g whatever the input unit.
    df = frame(grid(5, 120), gravity=(0.0, 0.0, G_STANDARD), unit="m_s2")
    extra = df.iloc[[60]].assign(x=df["x"].iloc[60] + 0.5)
    ann = run(pd.concat([df, extra], ignore_index=True))
    i = int(np.searchsorted(ann.timestamp_ms, df["timestamp_ms"].iloc[60]))
    assert ann.n_merged[i] == 2
    assert ann.merge_spread_g[i] == pytest.approx(0.5 / G_STANDARD, rel=1e-6)


def test_same_millisecond_merge_is_order_independent():
    # Three distinct values whose float sum depends on the order of addition:
    # the member mean (timing and unit input) and the spread must be
    # bit-identical however the rows arrive.
    df = frame(grid(5, 120))
    t = int(df.loc[60, "timestamp_ms"])
    extra = pd.DataFrame(
        {"timestamp_ms": [t, t, t], "x": [1e16, -1e16, 1.0], "y": 0.0, "z": 1.0}
    )
    df = pd.concat([df.drop(index=60), extra], ignore_index=True)
    base = run(df)
    for seed in (1, 2, 3):
        other = run(df.sample(frac=1.0, random_state=seed))
        for f in dataclasses.fields(base):
            a, b = getattr(base, f.name), getattr(other, f.name)
            if isinstance(a, np.ndarray):
                assert a.tobytes() == b.tobytes(), f.name
        pd.testing.assert_frame_equal(base.runs, other.runs)


@pytest.mark.parametrize("exclude", [True, False])
def test_batch_rows_flagged_and_excluded_by_default(exclude):
    # The middle batch value is out of range. Excluded, batch_timing outranks
    # its value fault; the report still counts the batch values that pass
    # every value check.
    df = frame(grid(5, 120))
    t_b = int(df["timestamp_ms"].iloc[80]) + 50
    burst = frame([t_b, t_b + 1, t_b + 2], np.random.default_rng(9))
    burst.loc[1, "x"] = 40.0
    ann = run(
        pd.concat([df, burst], ignore_index=True),
        AccPreprocessConfig(exclude_batch=exclude),
    )
    batch = ann.timestamp_ms[ann.is_batch]
    assert batch.tolist() == [t_b, t_b + 1, t_b + 2]
    words = reasons(ann)
    expected = ["batch_timing"] * 3 if exclude else ["valid", "out_of_range", "valid"]
    assert words[batch].tolist() == expected
    assert (words.drop(batch) == "valid").all()
    assert ann.report["batch"]["n_ms"] == 3
    assert ann.report["batch"]["n_ms_value_ok"] == 2
    assert ann.runs["n_batch_rows"].sum() == 3


def test_no_batch_at_100hz():
    rng = np.random.default_rng(11)
    for t in (grid(100, 120), jittered(100, 120, rng, jitter=0.05)):
        assert not run(frame(t, rng)).is_batch.any()


# ------------------------------------------------------------------- file order
def test_file_order_report():
    a = grid(5, 60)
    b = grid(5, 60, t0=T0 + 60_000)
    b_rows = np.r_[b[:100], b[100:125] - 5_000, b[125:]]  # one 5 s backward jump
    t = np.r_[a[::-1], b_rows]
    df = frame(t, source_file=["file-a"] * a.size + ["file-b"] * b_rows.size)
    report = run(df).report
    assert [f["file_order"] for f in report["file_order"]] == [
        "descending",
        "ascending",
    ]
    assert "file-a" not in json.dumps(report)  # no names, hashes only
    types = [e["event_type"] for e in report["events"]]
    assert types.count("clock_backstep") == 1 and types.count("file_descending") == 1


def test_clock_backstep_short_or_mixed_file():
    # One 5 s backward jump is a clock_backstep also when it alone is more
    # than 1% of a short file's steps, or when the file has tiny reorders.
    t = grid(5, 12)
    report = run(frame(np.r_[t[:30], t[30:] - 5_000], source_file="f")).report
    assert report["file_order"][0]["file_order"] == "mixed"
    assert [e["event_type"] for e in report["events"]].count("clock_backstep") == 1
    rng = np.random.default_rng(42)
    t = grid(5, 3600)
    swap = rng.choice(np.arange(1, t.size - 2), 360, replace=False)
    t[swap], t[swap + 1] = t[swap + 1].copy(), t[swap].copy()
    report = run(frame(np.r_[t[:9000], t[9000:] - 5_000], source_file="f")).report
    assert report["file_order"][0]["file_order"] == "mixed"
    assert [e["event_type"] for e in report["events"]].count("clock_backstep") == 1
    report = run(frame(grid(5, 60)[::-1], source_file="f")).report
    assert {e["event_type"] for e in report["events"]} == {"file_descending"}


def test_clock_backstep_events_are_bounded_per_file():
    # Shuffled rows (accepted input) make thousands of back-steps: the file
    # entry counts them all, the events list only the largest few per file.
    rng = np.random.default_rng(3)
    t = grid(5, 600)
    shuffled = rng.permutation(t)
    report = run(frame(shuffled, source_file="f")).report
    entry = report["file_order"][0]
    steps = np.diff(shuffled)
    big = steps[steps < -sampling.CLOCK_BACKSTEP_MS]
    assert entry["n_clock_backsteps"] == big.size > sampling.FILE_EVENTS_MAX
    jumps = [e for e in report["events"] if e["event_type"] == "clock_backstep"]
    assert len(jumps) == sampling.FILE_EVENTS_MAX
    listed = sorted(e["end_ms"] - e["start_ms"] for e in jumps)
    assert listed == sorted(-big)[-sampling.FILE_EVENTS_MAX :]


def test_file_overlap_events_are_bounded_per_file():
    # Fifteen cumulative exports: every file overlaps every other. Each file
    # entry counts its 14 partners; each file lists at most FILE_EVENTS_MAX
    # overlaps with the files that start after it, and the row counts in
    # the listed events are exact.
    t = grid(5, 150)
    n_files = 15
    parts = [t[: (k + 1) * 50] for k in range(n_files)]
    names = [f"export-{k}" for k, part in enumerate(parts) for _ in part]
    df = frame(np.concatenate(parts), source_file=names)
    report = run(df).report
    assert [f["n_overlapping_files"] for f in report["file_order"]] == [14] * 15
    overlaps = [e for e in report["events"] if e["event_type"] == "file_overlap"]
    cap = sampling.FILE_EVENTS_MAX
    assert len(overlaps) == sum(min(cap, n_files - 1 - i) for i in range(n_files))
    for e in overlaps:
        a, b = map(int, re.findall(r"#(\d+)", e["detail"]))
        n_a, n_b = map(int, re.findall(r"(\d+) and (\d+) rows", e["detail"])[0])
        for k, n in ((a, n_a), (b, n_b)):
            part = parts[k]
            assert n == ((part >= e["start_ms"]) & (part <= e["end_ms"])).sum()


def test_file_descending_needs_more_than_99_percent():
    t = grid(5, 30)[:101][::-1].copy()  # 100 backward steps
    t[[50, 51]] = t[[51, 50]]  # 99 backward, 1 forward: exactly 0.99
    rep = run(frame(t, source_file="f")).report["file_order"][0]
    assert (rep["n_backward_steps"], rep["file_order"]) == (99, "mixed")
    rep = run(frame(grid(5, 30)[:101][::-1], source_file="f")).report["file_order"][0]
    assert rep["file_order"] == "descending"


# ------------------------------------------------------------------- multi-source
def _two_clocks(rng, offset, period_b=200.0, n=3000):
    ta = T0 + np.round(np.arange(n) * 200.0 + rng.normal(0, 1.25, n))
    tb = T0 + offset + np.round(np.arange(n) * period_b + rng.normal(0, 1.25, n))
    return np.sort(np.r_[ta, tb].astype(np.int64))


def _all_multi_source(ann, share=0.95):
    words = reasons(ann)
    return (words == "valid").sum() == 0 and (words == "multi_source").mean() > share


def test_multi_source_detected():
    rng = np.random.default_rng(7)
    cases = {
        2: _two_clocks(rng, 50),
        3: np.sort(
            np.r_[_two_clocks(rng, 30), T0 + 110 + np.round(np.arange(3000) * 200.0)]
        ).astype(np.int64),
        "drift": _two_clocks(rng, 37, period_b=201.0),
    }
    for name, t in cases.items():
        ann = run(frame(t, rng))
        assert _all_multi_source(ann), name  # excluded, never merged
        flagged = ms_tests(ann).query("multi_source_suspected")
        assert (flagged["n_sources_est"] == (2 if name == "drift" else name)).any()
        assert "multi_source_window" in {e["event_type"] for e in ann.report["events"]}
        # The report (and so every footer) keeps the counts and the flagged
        # tests only; the full list stays in memory.
        ms = ann.report["multi_source"]
        assert set(ms) == {
            "n_tests",
            "n_tests_flagged",
            "n_stretches_excluded",
            "flagged_tests",
            "flagged_tests_truncated",
        }
        assert ms["n_tests"] == len(ann.timing_tests) >= len(flagged)
        assert ms["flagged_tests"] == [
            x for x in ann.timing_tests if x["multi_source_suspected"]
        ]
        assert ms["n_tests_flagged"] == len(flagged)
        assert not ms["flagged_tests_truncated"]


def test_flagged_tests_in_the_report_are_capped(monkeypatch):
    # A long record with a second device must not grow the footers: the
    # report keeps the earliest MS_REPORT_MAX_FLAGGED flagged tests and the
    # exact count; the multi_source_window events are never cut.
    rng = np.random.default_rng(7)
    df = frame(_two_clocks(rng, 50, n=9000), rng)  # three 10 min windows
    full = run(df)
    flagged = [x for x in full.timing_tests if x["multi_source_suspected"]]
    assert len(flagged) >= 2
    monkeypatch.setattr(sampling, "MS_REPORT_MAX_FLAGGED", 1)
    ann = run(df)
    ms = ann.report["multi_source"]
    assert ms["flagged_tests"] == flagged[:1]
    assert ms["flagged_tests_truncated"]
    assert ms["n_tests_flagged"] == len(flagged)
    assert ann.report["events"] == full.report["events"]
    assert np.array_equal(ann.invalid_reason, full.invalid_reason)


def test_multi_source_half_period_limit():
    # Two 5 Hz clocks exactly half a period apart look like one 10 Hz device.
    rng = np.random.default_rng(8)
    ann = run(frame(_two_clocks(rng, 100), rng))
    assert (reasons(ann) != "multi_source").all()
    assert ann.runs["rate_bin_hz"].tolist() == [10.0]


def test_multi_source_no_false_positive():
    # 120 s: two MIN_RATE_RUN_MS, so the timing test also runs on rate runs.
    rng = np.random.default_rng(12)
    for rate in (5, 10, 20, 25, 50, 100):
        for jitter, drop in ((0.02, 0.0), (0.05, 0.2), (0.02, 0.5)):
            ann = annotate(frame(jittered(rate, 120, rng, jitter, drop), rng))
            assert (reasons(ann) != "multi_source").all(), (rate, drop)


@pytest.mark.parametrize("rate", [5, 10, 25, 50, 100])
@pytest.mark.parametrize("seed", range(5))
def test_one_jittered_device_not_multi_source(rate, seed):
    # Timestamp jitter with SD up to 15 % of the period, Gaussian or uniform:
    # the lag-1 tolerance follows the jitter seen at lag L*. 60 s is enough;
    # 10-12 % jitter flagged every 5 Hz and 10 Hz seed before.
    period = 1000.0 / rate
    n = 60 * rate
    for case, sd in enumerate((0.10, 0.12, 0.15)):
        rng = np.random.default_rng([seed, rate, case])
        noise = {
            "gauss": rng.normal(0, sd * period, n),
            "uniform": rng.uniform(-1, 1, n) * np.sqrt(3) * sd * period,
        }
        for kind, jitter in noise.items():
            t = np.unique(np.round(T0 + np.arange(n) * period + jitter))
            ann = run(frame(t.astype(np.int64), rng))
            assert (reasons(ann) != "multi_source").all(), (kind, sd)
            _rates_hold(ann.runs, rate)


def test_value_test_not_decisive():
    rng = np.random.default_rng(13)
    # Two still devices in the same orientation: the timing test flags them.
    # Shifted 5 ms into the UTC window: a first sample jittered before T0
    # would be a one-row window, which has no value ratio.
    tests = ms_tests(run(frame(_two_clocks(rng, 50) + 5, rng)))
    assert tests["adj_vs_two_apart_ratio"].notna().all()
    assert tests["multi_source_suspected"].any()
    # One device moving near Nyquist gives a large value ratio, but timing
    # decides: no flag.
    rng = np.random.default_rng(14)
    df = frame(grid(5, 600), rng)
    df["x"] = np.where(np.arange(len(df)) % 2 == 0, 0.6, -0.6)
    ann = run(df)
    assert (reasons(ann) == "valid").all()
    assert ms_tests(ann)["adj_vs_two_apart_ratio"].max() > 3.0
    assert not ms_tests(ann)["multi_source_suspected"].any()
    assert ann.runs["adj_vs_two_apart_ratio"].iloc[0] > 3.0


# Strictly periodic loss from ONE device must not read as
# interleaving. Patterns are (block length, offsets removed in each block).
_LOSS_PATTERNS = {
    "every_2nd": (2, (0,)),
    "every_3rd": (3, (0,)),
    "every_5th": (5, (0,)),
    "two_of_five_apart": (5, (0, 2)),
    "two_of_five_adjacent": (5, (0, 1)),
}


def _periodic_loss(rate, seconds, block, offsets, rng, jitter):
    period = 1000.0 / rate
    n = int(seconds * rate)
    t = T0 + np.arange(n) * period + rng.normal(0, jitter * period, n)
    keep = ~np.isin(np.arange(n) % block, offsets)
    return np.round(t[keep]).astype(np.int64)


def _periodic_loss_holds(rate, block, offsets, jitter, seed) -> dict:
    rng = np.random.default_rng(seed)
    ann = run(frame(_periodic_loss(rate, 120, block, offsets, rng, jitter), rng))
    tests = ms_tests(ann)
    holds = {
        "all_valid": bool((reasons(ann) == "valid").all()),
        "not_suspected": not tests["multi_source_suspected"].any(),
    }
    if block >= 3:
        # The lag test fires; the single-device check explains it.
        holds["explained"] = bool(tests["single_device_loss"].all())
        holds["binned"] = ann.runs["rate_bin_hz"].tolist() == [float(rate)]
    else:
        # Every 2nd lost is a regular half-rate stream: the lag test is
        # negative, so the single-device check never runs.
        holds["not_run"] = not tests["single_device_loss"].any()
    return holds


# Known limit (preprocessing.md, section 2): losing 2 of 5, not adjacent, at 5 %
# jitter, the period check |med_lag - m core| <= RATE_TOL_REL core scales the
# core interval's error by m and can fail, so the device is flagged:
# 21 of 1,000 draws at 5 Hz, 3 of 1,000 at 10 Hz, none from 25 Hz up. These
# cases assert at least 15 of 20 seeds not flagged.
_LOSS_RATE_CASES = {(5, "two_of_five_apart", 0.05), (10, "two_of_five_apart", 0.05)}


@pytest.mark.parametrize("rate", [5, 10, 25, 50, 100])
@pytest.mark.parametrize("pattern", sorted(_LOSS_PATTERNS))
@pytest.mark.parametrize("jitter", [0.0, 0.05])
def test_single_device_periodic_loss_not_multi_source(rate, pattern, jitter):
    block, offsets = _LOSS_PATTERNS[pattern]
    seed = [rate, block, *offsets, int(jitter * 100)]
    if (rate, pattern, jitter) not in _LOSS_RATE_CASES:
        holds = _periodic_loss_holds(rate, block, offsets, jitter, seed)
        assert all(holds.values()), (rate, pattern, jitter, holds)
        return
    held = [
        all(_periodic_loss_holds(rate, block, offsets, jitter, [*seed, k]).values())
        for k in range(20)
    ]
    assert sum(held) >= 15, (rate, pattern, held)


def test_single_device_keeping_two_of_five_is_still_flagged(monkeypatch):
    # Documented limit: a device keeping only 2 of every 5 samples in a strict
    # pattern has the timing of two interleaved clocks.
    rng = np.random.default_rng(31)
    df = frame(_periodic_loss(5, 300, 5, (0, 1, 2), rng, 0.0), rng)
    assert (reasons(run(df)) == "multi_source").all()
    monkeypatch.setattr(timing, "MS_LOSS_MIN_KEPT_SHARE", 0.4)
    assert (reasons(run(df)) == "valid").all()


def _two_devices(rng, rate, offset_ms, seconds=600, drift=0.0, jitter_ms=1.0):
    """Two independent clocks of one rate; B is offset and may run slow."""
    period = 1000.0 / rate
    n = int(seconds * rate)
    ta = T0 + np.arange(n) * period + rng.normal(0, jitter_ms, n)
    tb = (
        T0
        + offset_ms
        + np.arange(n) * period * (1 + drift)
        + rng.normal(0, jitter_ms, n)
    )
    return np.sort(np.round(np.r_[ta, tb]).astype(np.int64))


@pytest.mark.parametrize("offset", [37, 60, 67, 133, 140])
@pytest.mark.parametrize("drift", [0.0, 2e-4, 5e-3])
def test_two_interleaved_5hz_devices_still_multi_source(offset, drift):
    # Offsets 67 and 133 ms pass the kept-share, period and fit checks as one
    # 15 Hz device keeping 2 of 3; only the rate-bin check rejects them.
    rng = np.random.default_rng(offset + int(drift * 1e5))
    ann = run(frame(_two_devices(rng, 5, offset, drift=drift), rng))
    assert _all_multi_source(ann), (offset, drift)
    tests = ms_tests(ann)
    assert (tests.query("multi_source_suspected")["n_sources_est"] == 2).any()
    assert not tests["single_device_loss"].any()


def test_two_5hz_devices_half_a_period_apart():
    # Offset exactly half a period: the merged times ARE one 10 Hz device. Only
    # the value test hints at it, with the devices in different orientations.
    rng = np.random.default_rng(100)
    df = frame(_two_devices(rng, 5, 100, jitter_ms=0.0), rng)
    df.loc[1::2, ["x", "z"]] = df.loc[1::2, ["z", "x"]].to_numpy()  # B on its side
    ann = run(df)
    assert (reasons(ann) == "valid").all()
    assert ann.runs["rate_bin_hz"].tolist() == [10.0]
    assert ann.runs["value_pattern_unexplained"].all()
    assert not ms_tests(ann)["single_device_loss"].any()
    # With independent drift the offset leaves 100 ms and the pair is caught.
    ann = run(frame(_two_devices(rng, 5, 100, drift=2e-4), rng))
    assert (reasons(ann) == "multi_source").mean() > 0.95


@pytest.mark.parametrize(
    "jitter_ms,caught_ms,missed_ms,n_seeds,min_missed",
    [(0.0, 17, 18, 1, 1), (2.0, 14, 16, 40, 32)],
)
def test_two_devices_near_half_a_period_band(
    jitter_ms, caught_ms, missed_ms, n_seeds, min_missed
):
    # Known limit, a band: two 25 Hz devices (P = 40 ms) whose offset lies
    # within the lag-1 tolerance of half a period read as one 50 Hz device.
    # That tolerance is 0.05 P without jitter and follows the jitter: the
    # band edge moves from 0.45 P to 0.40 P at timestamp SD 5 % of P. Under
    # jitter the edge is probabilistic: at 16 ms, 2,433 of 2,500 draws (97 %)
    # were all valid, the rest all or partly multi_source; at 14 ms all 2,500
    # were all multi_source. So 16 ms asserts a rate (at least 32 of 40).
    missed = 0
    for seed in range(n_seeds):
        rng = np.random.default_rng([int(10 * jitter_ms), seed])
        t = _two_devices(rng, 25, caught_ms, seconds=60, jitter_ms=jitter_ms)
        assert (reasons(run(frame(t, rng))) == "multi_source").all(), seed
        t = _two_devices(rng, 25, missed_ms, seconds=60, jitter_ms=jitter_ms)
        missed += (reasons(run(frame(t, rng))) == "valid").all()
    assert missed >= min_missed, (missed, n_seeds)


@pytest.mark.parametrize("offset", [3, 6, 7, 14])
@pytest.mark.parametrize("drift", [0.0, 2e-4])
def test_two_interleaved_50hz_devices_multi_source(offset, drift):
    rng = np.random.default_rng(500 + offset + int(drift * 1e4))
    t = _two_devices(rng, 50, offset, seconds=120, drift=drift, jitter_ms=0.3)
    ann = run(frame(t, rng))
    assert (reasons(ann) == "multi_source").mean() > 0.9, (offset, drift)
    assert not ms_tests(ann)["single_device_loss"].any()


def _two_rates(rng, offset_ms, fast, seconds=600, jitter_ms=1.0, drift=0.0):
    """A clock at ``fast`` Hz and an independent one at half that rate."""
    slow = fast / 2
    na, nb = int(seconds * fast), int(seconds * slow)
    ta = T0 + np.arange(na) * 1000.0 / fast + rng.normal(0, jitter_ms, na)
    tb = T0 + offset_ms + np.arange(nb) * 1000.0 / slow * (1 + drift)
    tb = tb + rng.normal(0, jitter_ms, nb)
    return np.sort(np.round(np.r_[ta, tb]).astype(np.int64))


@pytest.mark.parametrize(
    "fast,offset,seconds,jitter_ms",
    [
        (10, 40, 600, 1.0),
        (10, 45, 600, 1.0),
        (10, 55, 600, 1.0),
        (10, 60, 600, 1.0),
        (50, 9, 120, 0.3),
        (50, 11, 120, 0.3),
    ],
)
def test_two_devices_of_different_rates_multi_source(fast, offset, seconds, jitter_ms):
    # Near the R-clock midpoint the intervals fit 1, 1, 2 x P of a 4R device
    # keeping 3 of 4; only the phase-bias check keeps them multi_source.
    rng = np.random.default_rng(700 + fast + offset)
    ann = run(frame(_two_rates(rng, offset, fast, seconds, jitter_ms), rng))
    assert _all_multi_source(ann), (fast, offset)
    assert not ms_tests(ann)["single_device_loss"].any()


@pytest.mark.parametrize("fast,offset,seconds", [(10, 50, 600), (50, 10, 120)])
def test_two_devices_of_different_rates_timing_limit(fast, offset, seconds):
    # Documented limit: with the R clock exactly midway between two 2R samples
    # the merged times ARE a 4R device keeping 3 of 4. Shifted 5 ms into the
    # UTC window: a first sample jittered before T0 would be a one-row window,
    # which no lag test can read.
    rng = np.random.default_rng(800 + fast)
    t = _two_rates(rng, offset, fast, seconds, jitter_ms=0.3) + 5
    ann = run(frame(t, rng))
    assert (reasons(ann) == "valid").all()
    assert ann.runs["rate_bin_hz"].tolist() == [4.0 * fast / 2]
    assert ms_tests(ann)["single_device_loss"].all()
    runs = ann.runs.iloc[0]
    assert runs["n_timing_one_missing"] > 0.3 * runs["n_timing_normal"]
    # With clock drift the offset leaves the exact phase and is caught.
    rng = np.random.default_rng(900 + fast)
    t = _two_rates(rng, offset, fast, seconds, jitter_ms=0.3, drift=2e-4)
    assert (reasons(run(frame(t, rng))) == "multi_source").mean() > 0.9


def test_two_clocks_at_a_third_of_a_bin_rate_limit():
    # Two ~16.67 Hz clocks 20 ms apart ARE a 50 Hz device keeping 2 of 3;
    # 3 ms off that phase the bias is caught. Shifted 5 ms into the UTC
    # window, as in the test above.
    rate = 1000.0 / 60.0
    rng = np.random.default_rng(1600)
    t = _two_devices(rng, rate, 20, seconds=300, jitter_ms=0.3) + 5
    ann = run(frame(t, rng))
    assert (reasons(ann) == "valid").all()
    assert ann.runs["rate_bin_hz"].tolist() == [50.0]
    assert ms_tests(ann)["single_device_loss"].all()
    rng = np.random.default_rng(1700)
    ann = run(frame(_two_devices(rng, rate, 17, seconds=300, jitter_ms=0.3), rng))
    assert (reasons(ann) == "multi_source").mean() > 0.95
    assert not ms_tests(ann)["single_device_loss"].any()


def _three_devices(rng, offsets, rate=5, seconds=600, jitter_ms=1.0, drift=0.0):
    """Three independent clocks of one rate; clock i runs (1 + i x drift)."""
    period = 1000.0 / rate
    n = int(seconds * rate)
    parts = [
        T0 + off + np.arange(n) * period * (1 + i * drift) + rng.normal(0, jitter_ms, n)
        for i, off in enumerate(offsets)
    ]
    return np.sort(np.round(np.concatenate(parts)).astype(np.int64))


@pytest.mark.parametrize("offsets", [(0, 35, 80), (0, 40, 90), (0, 45, 140)])
def test_three_interleaved_5hz_devices_multi_source(offsets):
    rng = np.random.default_rng(sum(offsets))
    ann = run(frame(_three_devices(rng, offsets), rng))
    assert _all_multi_source(ann), offsets
    assert not ms_tests(ann)["single_device_loss"].any()


def test_three_5hz_devices_sub_period_lattice_limit():
    # Three 5 Hz clocks at 0, 50 and 100 ms ARE a 20 Hz device keeping 3 of 4.
    # Shifted 5 ms into the UTC window, as in the tests above.
    rng = np.random.default_rng(150)
    ann = run(frame(_three_devices(rng, (0, 50, 100)) + 5, rng))
    assert (reasons(ann) == "valid").all()
    assert ann.runs["rate_bin_hz"].tolist() == [20.0]
    assert ms_tests(ann)["single_device_loss"].all()
    rng = np.random.default_rng(151)
    ann = run(frame(_three_devices(rng, (0, 50, 100), drift=2e-4), rng))
    assert (reasons(ann) == "multi_source").mean() > 0.95


def test_single_device_loss_needs_period_consistency():
    # 397, 397, 206 ms fits 2, 2, 1 x 200 ms, but the core interval (206 ms)
    # disagrees with P = 200 ms: only the period check rejects it.
    cycle = np.tile(np.array([397, 397, 206]), 900)
    ann = run(frame(T0 + np.r_[0, np.cumsum(cycle)].astype(np.int64)))
    assert (reasons(ann) == "multi_source").all()
    assert not ms_tests(ann)["single_device_loss"].any()


def test_single_device_loss_needs_whole_multiple_fit():
    # One 5 Hz device keeping 3 of 4 with 30 ms timestamp jitter: too few
    # single intervals fit a whole multiple of P, so it stays flagged.
    rng = np.random.default_rng(2)
    n = 3000
    t = T0 + np.arange(n) * 200.0 + rng.normal(0, 30.0, n)
    ann = run(frame(np.sort(np.round(t[np.arange(n) % 4 != 0]).astype(np.int64)), rng))
    assert (reasons(ann) == "multi_source").all()
    assert not ms_tests(ann)["single_device_loss"].any()


def _interleaved(
    seconds_b, t0_b, rng, loss_a=0.0, loss_b=0.0, period_b=201.0, seconds_a=3600
):
    """Device A at 5 Hz from T0; device B (another clock, another orientation)."""

    def device(period, seconds, t0, loss):
        n = int(seconds * 1000 / period)
        t = np.round(t0 + np.arange(n) * period + rng.normal(0, 3, n))
        return t.astype(np.int64)[rng.random(n) >= loss]

    a = device(200.0, seconds_a, T0, loss_a)
    b = device(period_b, seconds_b, t0_b, loss_b)
    df = pd.concat([frame(a, rng), frame(b, rng, gravity=(1.0, 0.0, 0.0))])
    return df.sort_values("timestamp_ms", kind="stable").reset_index(drop=True), b


@pytest.mark.parametrize("seconds_b", [60, 150, 300, 420])
def test_multi_source_part_of_window(seconds_b):
    # A second device for part of a 10-minute window (420 s crosses a window
    # edge) dilutes the window test; the tests on rate runs and rate-unstable
    # spans catch it, and the rest of device A stays valid. Known limit: the
    # last seconds of B can stay valid (up to 24 s, in 0-9 % of 400 draws per
    # case; at least 96 % of B's span was flagged). Every earlier row of B's
    # span was flagged in all 1,600 draws.
    rng = np.random.default_rng(seconds_b)
    t0_b = T0 + (25 if seconds_b == 420 else 12) * 60_000 + 37
    df, b = _interleaved(seconds_b, t0_b, rng)
    ann = run(df)
    words = reasons(ann)
    span = (words.index >= b.min()) & (words.index <= b.max())
    flagged = words.isin(["multi_source", "source_ambiguous"])
    assert flagged[span].mean() >= 0.95
    assert flagged[span & (words.index < b.max() - 30_000)].all()
    assert (words[~span] == "valid").mean() >= 0.99
    assert "multi_source_window" in {e["event_type"] for e in ann.report["events"]}


@pytest.mark.parametrize("loss_a,loss_b", [(0.0, 0.2), (0.0, 0.5), (0.2, 0.2)])
def test_multi_source_with_loss(loss_a, loss_b):
    # Two interleaved 5 Hz devices for 20 min (two multi-source windows).
    # With 20% loss on one device the timing test excludes them; with more
    # loss it cannot (documented limit, docs/accelerometer/preprocessing.md 2),
    # but every run gets the review flag, also with the unit unknown.
    # Unchanged under the 1,000 ms gap rule. The limit is a rate: no row was
    # flagged in 200 of 200 draws at (0, 0.5) and 189 of 200 at (0.2, 0.2)
    # (at most 2.4 % of rows otherwise), so 7 of 10 draws must show it.

    def draw(seed):
        rng = np.random.default_rng([seed, int(100 * loss_a), int(100 * loss_b)])
        df, _ = _interleaved(1200, T0 + 60, rng, loss_a, loss_b, 200.7, seconds_a=1200)
        return run(df)

    if (loss_a, loss_b) == (0.0, 0.2):
        assert _all_multi_source(draw(0))
        return
    missed = 0
    for seed in range(10):
        ann = draw(seed)
        missed += bool((reasons(ann) != "multi_source").all())
        assert ann.runs["value_pattern_unexplained"].all()
        assert (ann.runs["adj_vs_two_apart_ratio"] >= 3.0).all()
    assert missed >= 7  # the documented limit


@pytest.mark.parametrize("offset,period_b", [(15, 200.5), (18, 200.5), (177, 199.5)])
def test_second_device_start_leaves_no_valid_rows(offset, period_b):
    # A 5 Hz device alone, then a second 5 Hz device whose offset drifts by
    # 0.5 ms a period. The rate-unstable span at its start and the rate run
    # after it are flagged; their boundary must not slide past the span, or
    # the rows between are left as a stretch too short to test. 65 s alone
    # and 120 s together: each part must exceed MIN_RATE_RUN_MS (60 s) to be
    # a rate run of its own. The seed is fixed for reproducibility: in these draws a
    # boundary placed at an irregular run's centred period would slide past
    # the span and leave 4, 9 and 7 rows valid. Other draws can still leave a
    # few rows by the documented second-device edge limit (about 8 in 1,000
    # for 177 ms, at most 21 rows), which test_second_device_leftover_rows
    # bounds.
    rng = np.random.default_rng(0)
    a = np.round(T0 + np.arange(925) * 200.0 + rng.normal(0, 0.5, 925))
    n_b = int(120_000 / period_b)
    b = np.round(
        T0 + 65_000 + offset + np.arange(n_b) * period_b + rng.normal(0, 0.5, n_b)
    )
    words = reasons(run(frame(np.unique(np.r_[a, b]).astype(np.int64), rng)))
    both = (words.index >= b.min()) & (words.index <= b.max())
    assert (words[both] == "multi_source").all()
    assert (words[words.index < b.min() - 1_000] == "valid").all()


def test_value_flag_needs_g_change_when_unit_known():
    # The unit-free value flag applies only while the unit is unknown: a still
    # g record never gets it, and neither does gravity-removed noise.
    for gravity in ((0.0, 0.0, 1.0), (0.0, 0.0, 0.003)):
        assert not run(still(gravity=gravity)).runs["value_pattern_unexplained"].any()


# ------------------------------------------------------------------- gaps
@pytest.mark.parametrize(
    "gap,n_segments,iv_class",
    [(1000, 1, "multi_missing"), (1001, 2, "break"), (1500, 2, "break")],
)
def test_gap_rule_1000_ms(gap, n_segments, iv_class):
    a = grid(5, 60)
    ann = run(frame(np.r_[a, a[-1] + gap + np.arange(300) * 200]))
    runs = ann.runs
    assert runs["recording_segment_id"].nunique() == n_segments
    assert runs[f"n_timing_{iv_class}"].sum() == 1
    expected = ["start"] if n_segments == 1 else ["start", "gap_gt_max"]
    assert runs["split_reason"].astype(str).tolist() == expected


def test_gap_rule_integer_ms_100hz():
    a = grid(100, 30)
    ann = run(frame(np.r_[a, a[-1] + 1001 + np.arange(3000) * 10]))
    assert ann.runs["recording_segment_id"].nunique() == 2
    assert set(ann.runs["rate_bin_hz"]) == {100.0}
    assert ann.runs["n_timing_break"].sum() == 1


# ------------------------------------------------------------------- rates
def _rates_hold(runs, rate):
    """Rate invariants of a stream whose true rate is ``rate``.

    No run of any fit carries a wrong bin, and only binned runs carry one, as
    their nominal rate. An irregular (or off_bin) run's nominal rate is its
    measured one, which under heavy loss can be far off
    (docs/accelerometer/preprocessing.md, section 3).
    """
    fit = runs["rate_fit"].astype(str)
    has_bin = runs["rate_bin_hz"].notna()
    assert (runs.loc[has_bin, "rate_bin_hz"] == rate).all()
    assert (fit[has_bin] == "binned").all() and has_bin[fit == "binned"].all()
    assert (runs.loc[has_bin, "rate_nominal_hz"] == rate).all()
    own = runs[fit.isin(["irregular", "off_bin"])]
    assert (own["rate_nominal_hz"] == own["rate_measured_hz"]).all()


@pytest.mark.parametrize("rate", [5, 10, 20, 25, 50, 100])
@pytest.mark.parametrize("seed", range(5))
def test_rate_bins(rate, seed):
    # 120 s: two MIN_RATE_RUN_MS (60 s), so a rate change could show.
    for case, (jitter, drop) in enumerate(((0.02, 0.0), (0.05, 0.2), (0.02, 0.5))):
        rng = np.random.default_rng([seed, rate, case])
        runs = run(frame(jittered(rate, 120, rng, jitter, drop), rng)).runs
        _rates_hold(runs, rate)
        # Every sample is at the true rate, except under 50 % loss at 5 and
        # 10 Hz. At 5 Hz the loss leaves gaps over 1,000 ms: the short
        # segments between them are too_short and borrow a neighbour's rate
        # (1.2 % of 20,000 draws below 1, lowest 0.757). At 10 Hz a lossy
        # stretch can form an irregular run at its own measured rate (11 of
        # 20,000 draws below 1, lowest 0.947). From 20 Hz up, and without
        # 50 % loss, every draw had all samples at the true rate.
        at_rate = runs.loc[runs["rate_nominal_hz"] == rate, "n_observed"].sum()
        min_share = {5: 0.7, 10: 0.9}.get(rate, 1.0) if drop == 0.5 else 1.0
        assert at_rate >= min_share * runs["n_observed"].sum(), (rate, case)


@pytest.mark.parametrize("seed", range(5))
def test_rate_off_bin_irregular(seed):
    # 60 s: one run of 1,000 intervals. Off a bin, a regular run keeps its
    # measured rate.
    rng = np.random.default_rng([seed, 0])
    runs = run(frame(jittered(1000 / 60, 60, rng))).runs
    assert runs["rate_fit"].astype(str).tolist() == ["off_bin"]
    assert np.isnan(runs["rate_bin_hz"].iloc[0])
    assert runs["rate_measured_hz"].iloc[0] == pytest.approx(16.67, abs=0.1)
    assert runs["rate_nominal_hz"].iloc[0] == runs["rate_measured_hz"].iloc[0]
    # Aperiodic intervals (uniform in [100, 400) ms, about 60 s): irregular,
    # never binned, with the measured rate as its nominal rate.
    rng = np.random.default_rng([seed, 1])
    t = T0 + np.cumsum(rng.integers(100, 400, 240)).astype(np.int64)
    runs = run(frame(t, rng)).runs
    assert runs["rate_fit"].astype(str).tolist() == ["irregular"]
    assert np.isnan(runs["rate_bin_hz"].iloc[0])
    assert runs["rate_nominal_hz"].iloc[0] == runs["rate_measured_hz"].iloc[0]
    assert 2.5 < runs["rate_measured_hz"].iloc[0] < 10.0


def test_rate_change_split():
    rng = np.random.default_rng(23)
    t = np.r_[
        jittered(5, 300, rng, 0.01), jittered(10, 300, rng, 0.01, t0=T0 + 300_000)
    ]
    ann = run(frame(t, rng))
    runs = ann.runs
    assert runs["rate_bin_hz"].tolist() == [5.0, 10.0]
    assert runs["split_reason"].astype(str).tolist() == ["start", "rate_change"]
    assert abs(int(runs["start_ms"].iloc[1]) - (T0 + 300_000)) <= 5_000
    assert [e["event_type"] for e in ann.report["events"]].count("rate_change") == 1
    # 50% random loss at one rate does not split on rate. Under the 1,000 ms
    # rule random gaps split a 5 Hz record into recording segments, and a
    # short one may get an off-bin estimate: no run is binned at a wrong rate.
    for rate in (5, 10):
        runs = run(frame(jittered(rate, 600, rng, 0.03, 0.5), rng)).runs
        assert "rate_change" not in set(runs["split_reason"].astype(str))
        _rates_hold(runs, rate)
        at_rate = runs.loc[runs["rate_nominal_hz"] == rate, "n_observed"].sum()
        assert at_rate >= 0.9 * runs["n_observed"].sum()


def test_rate_borrow_order():
    # Segment 0: 5 Hz for 60 s; segment 1: 3 s (too short), nearer segment
    # 2: 10 Hz for 60 s. The short segment borrows 10 Hz as a neighbour.
    a = grid(5, 60)
    b = grid(5, 3, t0=int(a[-1]) + 600_000)
    c = grid(10, 60, t0=int(b[-1]) + 100_000)
    runs = run(frame(np.r_[a, b, c])).runs
    assert runs["rate_fit"].astype(str).tolist() == ["binned", "too_short", "binned"]
    assert runs["rate_source"].astype(str).tolist() == [
        "run",
        "neighbour_segment",
        "run",
    ]
    assert runs["rate_nominal_hz"].tolist() == [5.0, 10.0, 10.0]
    # No binned neighbour within an hour: the declared rate is used.
    runs = run(frame(grid(5, 3), sampling_hz=5.0)).runs
    assert runs["rate_source"].astype(str).tolist() == ["declared"]
    assert runs["rate_nominal_hz"].tolist() == [5.0]
    # Nothing at all: no rate.
    runs = run(frame(grid(5, 3))).runs
    assert runs["rate_source"].astype(str).tolist() == ["none"]
    assert runs["rate_nominal_hz"].isna().all()


def test_declared_rate_mismatch():
    runs = run(frame(grid(5, 60), sampling_hz=10.0)).runs
    assert runs["rate_nominal_hz"].tolist() == [5.0]  # never overridden
    assert runs["declared_rate_hz"].tolist() == [10.0]
    assert runs["rate_matches_declared"].tolist() == [False]
    ok = run(frame(grid(5, 60)), device_metadata={"declared_sampling_hz": 5})
    assert ok.runs["rate_matches_declared"].tolist() == [True]


MULTIPLES = (1.0, 1.2, 1.3, 1.5, 1.7, 1.8, 2.0, 2.24, 2.3, 3.0)


@pytest.mark.parametrize("rate", [5, 10, 20, 25, 50, 100])
def test_interval_classes_all_rates(rate):
    # Probe intervals of 1.0-3.0 periods inside a regular stream; expected
    # classes: 2 normal, 4 ambiguous, 3 one_missing, 1 multi_missing.
    period = 1000.0 / rate
    t = list(grid(rate, 120))
    cur = t[-1]
    for m in MULTIPLES:
        cur += round(m * period)
        t.append(cur)
        for _ in range(30):
            cur += round(period)
            t.append(cur)
    ann = run(frame(np.array(t, dtype=np.int64)))
    assert len(ann.runs) == 1
    runs = ann.runs.iloc[0]
    assert runs["n_timing_one_missing"] == 3
    assert runs["n_timing_ambiguous"] == 4
    assert runs["n_timing_multi_missing"] == 1
    assert runs["n_timing_break"] == 0
    assert runs["n_timing_normal"] == len(t) - 1 - 8


@pytest.mark.parametrize("period", [200, 40])
def test_timing_classes_exact_ties(period):
    # Window edges are inclusive. A half-integer interval (2.5 P) is ambiguous,
    # so numpy's half-to-even rint never decides a class.
    probes = {
        0.75 * period - 1: "short",
        0.75 * period: "normal",
        1.25 * period: "normal",
        1.25 * period + 1: "ambiguous",
        1.75 * period: "one_missing",
        2.25 * period: "one_missing",
        2.5 * period: "ambiguous",
        2.75 * period: "multi_missing",
    }
    dt = np.r_[np.full(30, period), list(probes)]
    t = T0 + np.r_[0, np.cumsum(dt)].astype(np.int64)
    runs = [{}]
    nominal = np.array([1000.0 / period])
    run_of = np.zeros(t.size, dtype=np.int32)
    assert timing._count_intervals(t, run_of, runs, nominal, 1000) == 0
    expected = pd.Series(["normal"] * 30 + list(probes.values())).value_counts()
    assert {c: runs[0][f"n_{c}"] for c in timing.TIMING_CLASSES} == {
        c: int(expected.get(c, 0)) for c in timing.TIMING_CLASSES
    }


@pytest.mark.parametrize("jitter", [0.0, 0.02])
def test_rate_change_no_false_missing(jitter):
    # Complete 5 -> 10 -> 5 Hz data has no missing sample, so no one_missing
    # interval at the rate changes. 90 s per rate: each run must exceed
    # MIN_RATE_RUN_MS (60 s). A boundary may land one 5 Hz sample (200 ms
    # plus jitter) off: the 100 ms step into the second 5 Hz part fits both.
    rng = np.random.default_rng(43)
    parts, t0 = [], T0
    for rate in (5, 10, 5):
        t = (
            jittered(rate, 90, rng, jitter=jitter, t0=t0)
            if jitter
            else grid(rate, 90, t0)
        )
        parts.append(t)
        t0 = int(t[-1]) + int(1000 / rate)
    runs = run(frame(np.concatenate(parts), rng)).runs
    assert runs["rate_bin_hz"].tolist() == [5.0, 10.0, 5.0]
    assert runs["n_timing_one_missing"].sum() == 0
    assert abs(int(runs["start_ms"].iloc[1]) - int(parts[1][0])) <= 250
    assert abs(int(runs["start_ms"].iloc[2]) - int(parts[2][0])) <= 250


def test_rate_unstable_span_marked():
    # A 10 s stretch at 10 Hz inside 30 min of 5 Hz is a short candidate run
    # merged into the 5 Hz run: one rate-unstable span.
    a = grid(5, 900)
    burst = grid(10, 10, t0=int(a[-1]) + 100)
    b = grid(5, 900, t0=int(burst[-1]) + 200)
    ann = run(frame(np.r_[a, burst, b]))
    assert ann.runs["rate_bin_hz"].tolist() == [5.0]
    assert ann.runs["rate_unstable"].tolist() == [True]
    assert ann.report["rates"]["n_rate_unstable_spans"] == 1


def test_no_rate_intervals_unclassified():
    # 10 samples with no rate from any source have no timing class.
    ann = run(frame(grid(5, 2)))
    assert ann.runs["rate_source"].astype(str).tolist() == ["none"]
    assert ann.report["rates"]["n_timing_unclassified"] == 9
    assert (
        run(frame(grid(5, 2), sampling_hz=5.0)).report["rates"]["n_timing_unclassified"]
        == 0
    )


def test_value_ratio_finite():
    # A constant signal (0/0) and alternating values (x/0) give a finite ratio.
    t = grid(5, 120)
    const = pd.DataFrame({"timestamp_ms": t, "x": 0.0, "y": 0.0, "z": 1.0})
    ann = run(const)
    assert ann.runs["adj_vs_two_apart_ratio"].tolist() == [0.0]
    alt = const.assign(z=np.where(np.arange(len(t)) % 2 == 0, 1.0, 1.01))
    ann = run(alt)
    assert ann.runs["adj_vs_two_apart_ratio"].iloc[0] == pytest.approx(1.0)
    assert ms_tests(ann)["adj_vs_two_apart_ratio"].notna().all()


def _borrow_reference(runs):
    """The plain O(R²) borrow rule, to check the fast version."""

    def dist(a, b):
        return max(a["start_ms"] - b["end_ms"], b["start_ms"] - a["end_ms"], 0)

    def nearest(run_, others):
        return min(others, key=lambda o: (dist(run_, o), o["start_ms"]), default=None)

    out = []
    for r in runs:
        if r["fit"] != 3:  # too_short
            out.append((r["nominal"], r["source"]))
            continue
        chosen = nearest(r, [o for o in runs if o["seg"] == r["seg"] and o["fit"] != 3])
        if chosen is not None:
            out.append((chosen["nominal"], 0))
            continue
        others = [
            o
            for o in runs
            if o["seg"] != r["seg"]
            and o["fit"] == 0
            and dist(r, o) <= timing.RATE_BORROW_MAX_MS
        ]
        chosen = nearest(r, others)
        if chosen is not None:
            out.append((chosen["nominal"], 1))
        elif np.isfinite(r["declared"]):
            out.append((r["declared"], 2))
        else:
            out.append((np.nan, 3))
    return out


def _random_runs(rng, n):
    runs, t, seg = [], T0, 0
    for i in range(n):
        if rng.random() < 0.4:
            seg += 1
            t += int(rng.integers(2_000, 4_000_000))
        fit = int(rng.choice([0, 1, 2, 3], p=[0.3, 0.05, 0.05, 0.6]))
        dur = int(rng.integers(0, 120_000))
        runs.append(
            {
                "id": i,
                "seg": seg,
                "fit": fit,
                "start_ms": t,
                "end_ms": t + dur,
                "nominal": float(rng.choice([5.0, 10.0, 50.0])) if fit != 3 else np.nan,
                "source": 0 if fit != 3 else 3,
                "declared": 5.0 if rng.random() < 0.2 else np.nan,
            }
        )
        t += dur + int(rng.integers(1, 1_000))
    return runs


def test_rate_borrow_equal_to_plain_rule():
    # The borrow step must make the plain rule's choices.
    rng = np.random.default_rng(44)
    for _ in range(5):
        runs = _random_runs(rng, 400)
        expected = _borrow_reference(runs)
        timing._borrow_rates(runs)
        for r, (nominal, source) in zip(runs, expected, strict=True):
            assert r["source"] == source
            assert (np.isnan(r["nominal"]) and np.isnan(nominal)) or r[
                "nominal"
            ] == nominal


@pytest.mark.slow
def test_rate_borrow_scales_linearly():
    # Wall-clock guard, so slow only: 10 times the runs may take at most 30
    # times as long (a quadratic step would take 100 times).
    rng = np.random.default_rng(45)

    def seconds(n_runs):
        best = np.inf
        for _ in range(3):
            runs = _random_runs(rng, n_runs)
            start = time.perf_counter()
            timing._borrow_rates(runs)
            best = min(best, time.perf_counter() - start)
        return best

    assert seconds(20_000) < 30 * seconds(2_000)


def test_fragmented_record_many_too_short_runs():
    # 2,880 isolated 3-sample stretches: each a too_short run with no rate.
    starts = T0 + np.arange(2_880) * 30_000
    runs = run(frame((starts[:, None] + np.arange(3)[None, :] * 200).ravel())).runs
    assert len(runs) == 2_880
    assert (runs["rate_fit"].astype(str) == "too_short").all()
    assert (runs["rate_source"].astype(str) == "none").all()


def test_rolling_bin_labels_match_the_plain_core_estimate():
    # The vectorised moving label must equal the nearest bin of _core_period
    # on each centred window of valid intervals (-1 when none is valid).
    # Intervals include the <= 2 ms floor, ties and a fully invalid stretch.
    half = timing.RATE_WINDOW_INTERVALS // 2
    bins = np.asarray(timing.RATE_BINS_HZ)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        d = rng.choice([1, 2, 3, 9, 10, 11, 20, 40, 100, 200, 210, 400], 400)
        d[150:250] = rng.choice([1, 2], 100)
        labels = timing._rolling_bin_labels(d.astype(np.int64))
        for i, label in enumerate(labels.tolist()):
            w = d[max(0, i - half) : i + half + 1]
            v = w[w > timing.RATE_MIN_DT_MS].astype(np.float64)
            rate = 1000.0 / timing._core_period(v) if v.size else np.nan
            expected = int(np.argmin(np.abs(rate - bins) / bins)) if v.size else -1
            assert label == expected, (seed, i)


@pytest.mark.parametrize("rate", [5, 10, 20, 25, 50, 100])
@pytest.mark.parametrize("seed", range(5))
def test_rate_bins_70pct_loss(rate, seed):
    # 70% loss often drops 1,000 ms or more in a row (5 Hz: 0.7^5 = 17% of
    # intervals), so at low rates the record splits into short segments and
    # irregular runs, whose measured rate can be far off; no run carries a
    # wrong bin. From 50 Hz up every sample is in a binned run. At 20-25 Hz
    # the binned share varies too much by seed to assert (0-100 % over 1,000
    # draws). 60 s: at 45 s a 50 Hz stream occasionally reads irregular as a
    # whole (2 of 4,000 draws; 60 s: none of 4,000).
    for case, jitter in enumerate((0.02, 0.05)):
        rng = np.random.default_rng([seed, rate, case])
        runs = run(frame(jittered(rate, 60, rng, jitter, drop=0.7), rng)).runs
        _rates_hold(runs, rate)
        if rate >= 50:
            assert (runs["rate_fit"] == "binned").all(), jitter


def uniform_jitter(rate, half, loss, rng, seconds=60) -> np.ndarray:
    """Whole-ms times with uniform jitter up to +-half x P and random loss."""
    period = 1000.0 / rate
    n = seconds * rate
    t = T0 + np.arange(n) * period + rng.uniform(-half, half, n) * period
    return np.unique(np.round(t[rng.random(n) >= loss]).astype(np.int64))


@pytest.mark.parametrize("rate", [20, 25, 50, 100])
@pytest.mark.parametrize("half,loss", [(0.5, 0.0), (0.35, 0.3)])
def test_irregular_run_rate_unbiased_under_jitter(rate, half, loss):
    # Uniform timestamp jitter up to +-P/2 without loss, or up to +-0.35 P
    # with 30 % loss, makes the run irregular: it carries no bin, and from
    # 20 Hz up its measured rate is unbiased within 2 % (median and mean
    # over 100 seeds of 60 s). Single runs scatter more, and below 20 Hz or
    # at +-P/2 with 30 % loss period and loss cannot be separated (known
    # limit, docs/accelerometer/preprocessing.md, section 3).
    err = []
    for seed in range(100):
        rng = np.random.default_rng([seed, rate, int(100 * half), int(100 * loss)])
        runs = run(frame(uniform_jitter(rate, half, loss, rng), rng)).runs
        assert (runs["rate_fit"] == "irregular").all(), seed
        _rates_hold(runs, rate)
        err.extend(runs["rate_measured_hz"] / rate - 1)
    assert abs(np.median(err)) <= 0.02 and abs(np.mean(err)) <= 0.02


@pytest.mark.parametrize("half", [0.02, 0.15, 0.3])
@pytest.mark.parametrize("seed", range(5))
def test_merged_faster_stretch_keeps_majority_rate(seed, half):
    # 20 s at 10 Hz between two 60 s stretches at 5 Hz: shorter than
    # MIN_RATE_RUN_MS (60 s), so it merges into one unstable run. While the
    # majority (5 Hz by duration) is regular, it sets the rate. Uniform jitter
    # up to +-0.3 P makes it irregular: the whole run's measured rate then
    # stands, pulled up by the faster stretch, with no bin. Each 5 Hz stretch
    # must itself reach MIN_RATE_RUN_MS, hence 140 s.
    rng = np.random.default_rng([seed, int(100 * half)])
    t = np.r_[
        T0 + 5 + np.arange(300) * 200 + rng.uniform(-half, half, 300) * 200,
        T0 + 60_000 + np.arange(200) * 100 + rng.uniform(-half, half, 200) * 100,
        T0 + 80_000 + np.arange(300) * 200 + rng.uniform(-half, half, 300) * 200,
    ]
    runs = run(frame(np.unique(np.round(t).astype(np.int64)), rng)).runs
    assert runs["rate_unstable"].tolist() == [True]
    _rates_hold(runs, 5)
    if half < 0.3:
        assert runs["rate_fit"].astype(str).tolist() == ["binned"]
    else:
        assert runs["rate_fit"].astype(str).tolist() == ["irregular"]
        assert 5.0 < runs["rate_measured_hz"].iloc[0] < 10.0


# ------------------------------------------------------------------- units
@pytest.mark.parametrize(
    "seconds,moving_block,detected",
    [(50, None, "g"), (50, 3, "undetermined"), (45, None, "undetermined")],
)
def test_unit_needs_ten_still_full_blocks(seconds, moving_block, detected):
    # Exactly UNIT_MIN_STILL_BLOCKS (10) full 5 s blocks, all still, detect
    # the unit; with one of them moving (9 still), or with only 9 full
    # blocks, the day stays undetermined and its rows unit_unknown.
    assert sampling.UNIT_MIN_STILL_BLOCKS == 10 and sampling.UNIT_BLOCK_MS == 5_000
    df = still(seconds=seconds)
    if moving_block is not None:
        rows_ = (df["timestamp_ms"] - T0) // 5_000 == moving_block
        noise = np.random.default_rng(4).normal(0, 0.3, (int(rows_.sum()), 3))
        df.loc[rows_, ["x", "y", "z"]] += noise
    d = day(run(df))
    assert d["n_full_blocks"] == seconds // 5
    assert d["n_still_blocks"] == seconds // 5 - (moving_block is not None)
    assert d["unit_detected"] == detected


@pytest.mark.parametrize(
    "gravity,detected,resolved,scale",
    [
        ((0.0, 0.0, 1.0), "g", "g", 1.0),
        ((0.0, 0.0, G_STANDARD), "m_s2", "m_s2", 1.0 / G_STANDARD),
        ((0.0, 0.0, 1000.0), "mg", "mg", 1e-3),
        ((0.0, 0.0, 0.003), "gravity_removed_suspected", "unknown", None),
    ],
)
@pytest.mark.parametrize("rate", [5, 10, 100])
def test_units_detected_and_converted_once(rate, gravity, detected, resolved, scale):
    # 60 s: UNIT_MIN_STILL_BLOCKS (10) x UNIT_BLOCK_MS (5 s) of stillness at
    # any rate.
    df = still(rate=rate, seconds=60, gravity=gravity)
    ann = run(df)
    d = day(ann)
    assert (d["unit_detected"], d["unit_resolved"], d["scale_to_g"]) == (
        detected,
        resolved,
        scale,
    )
    if scale is None:
        assert (reasons(ann) == "unit_unknown").all()
        assert np.isnan(ann.z_g).all()
        return
    # One exact factor, applied once; the raw frame is untouched.
    assert np.array_equal(ann.z_g, df["z"].to_numpy() * scale)
    # Idempotence: the g output declared as g comes back bit-identical.
    again = pd.DataFrame(
        {"timestamp_ms": ann.timestamp_ms, "x": ann.x_g, "y": ann.y_g, "z": ann.z_g}
    )
    ann2 = run(again.assign(unit="g"))
    assert day(ann2)["unit_source"] == "declared_confirmed"
    for axis in ("x_g", "y_g", "z_g"):
        assert getattr(ann2, axis).tobytes() == getattr(ann, axis).tobytes()


@pytest.mark.parametrize(
    "make,declared,os_name,record_unit,expected",
    [
        (lambda: still(unit="g"), None, None, None, ("g", "declared_confirmed")),
        (
            lambda: still(gravity=(0, 0, G_STANDARD), unit="m/s^2"),
            None,
            None,
            None,
            ("m_s2", "declared_confirmed"),
        ),
        (
            lambda: still(gravity=(0, 0, 1000.0), unit="mg"),
            None,
            None,
            None,
            ("mg", "declared_confirmed"),
        ),
        (
            lambda: still(gravity=(0, 0, G_STANDARD), unit="g"),
            None,
            None,
            None,
            ("unknown", "conflict"),
        ),
        (lambda: still(), "g", None, None, ("g", "declared_confirmed")),
        (lambda: still(unit="g"), "m_s2", None, None, ("unknown", "conflict")),
        (lambda: still(unit="g"), None, "android", None, ("unknown", "conflict")),
        (lambda: still(), None, "iOS", None, ("g", "platform_confirmed")),
        (lambda: still(), None, "android", None, ("unknown", "conflict")),
        (lambda: still(), None, None, None, ("g", "detected")),
        (lambda: still(gravity=(0, 0, 1000.0)), None, None, None, ("mg", "detected")),
        (lambda: moving(unit="g"), None, None, None, ("g", "declared_unconfirmed")),
        (lambda: moving(), None, "ios", None, ("unknown", "none")),
        (lambda: moving(), None, "ios", "g", ("g", "record_level")),
        (lambda: moving(), None, "ios", "m_s2", ("unknown", "conflict")),
        (lambda: moving(), None, None, None, ("unknown", "none")),
    ],
)
def test_unit_hierarchy(make, declared, os_name, record_unit, expected):
    meta = {"declared_unit": declared, "os_name": os_name}
    ann = run(make(), device_metadata=meta, record_unit=record_unit)
    assert (day(ann)["unit_resolved"], day(ann)["unit_source"]) == expected
    if expected[1] == "conflict":
        assert (reasons(ann) == "unit_conflict").all()


def test_mixed_declared_units_in_one_day_conflict():
    # D7: flag conflicts rather than choosing silently (no majority vote).
    df = still(unit="g")
    df.loc[: len(df) // 10, "unit"] = "m/s^2"
    ann = run(df)
    assert day(ann)["unit_declared"] == "conflict"
    assert day(ann)["units_declared"] == ["g", "m_s2"]
    assert (reasons(ann) == "unit_conflict").all()


@pytest.mark.parametrize("gz", [1.0, 1.07, 9.5, 3.0, 1000.0])
def test_scale_never_estimated(gz):
    ann = run(still(gravity=(0.0, 0.0, gz)))
    for d in ann.report["units"]["days"]:
        assert d["scale_to_g"] in (None, 1.0, 1.0 / G_STANDARD, 1e-3)


def test_unit_change_event():
    next_day = (T0 // DAY_MS + 1) * DAY_MS
    df = pd.concat([still(), still(gravity=(0.0, 0.0, G_STANDARD), t0=next_day)])
    ann = run(df)
    assert [d["unit_resolved"] for d in ann.report["units"]["days"]] == ["g", "m_s2"]
    assert [e["event_type"] for e in ann.report["events"]].count("unit_change") == 1


# A short slice (45 s: nine 5 s blocks) cannot detect its own unit; the unit
# found on the full record stands in for its record-level detection.
SLICE_WINDOW = (T0, T0 + 50_000)


def _slice(**extra):
    return still(seconds=1800, **extra).iloc[:225]


def test_full_record_unit_is_the_record_level_detection():
    full = run(still(seconds=1800))
    assert full.report["units"]["record_level"]["unit_detected"] == "g"
    assert full_record_unit(full.report) == "g"


def test_record_unit_fills_only_undetermined_days():
    ann = run(_slice(), window=SLICE_WINDOW)
    assert (day(ann)["unit_resolved"], day(ann)["unit_source"]) == ("unknown", "none")
    ann = run(_slice(), window=SLICE_WINDOW, record_unit="g")
    assert (day(ann)["unit_resolved"], day(ann)["unit_source"]) == ("g", "record_level")
    assert ann.report["units"]["record_unit_supplied"] == "g"
    assert ann.report["units"]["record_level"]["unit_detected"] == "undetermined"
    # A day that detects its own unit keeps it.
    ann = run(still(seconds=1800), record_unit="m_s2")
    assert (day(ann)["unit_resolved"], day(ann)["unit_source"]) == ("g", "detected")
    # A declared unit still wins.
    ann = run(_slice(unit="g"), window=SLICE_WINDOW, record_unit="m_s2")
    assert (day(ann)["unit_resolved"], day(ann)["unit_source"]) == (
        "g",
        "declared_unconfirmed",
    )


def test_full_record_unit_refuses_when_it_cannot_tell():
    with pytest.raises(ValueError, match="no record-level unit"):
        full_record_unit(run(_slice(), window=SLICE_WINDOW).report)
    with pytest.raises(ValueError, match="supplied unit itself"):
        full_record_unit(run(_slice(), window=SLICE_WINDOW, record_unit="g").report)
    # Two UTC days, one in g and one in m/s²: no single unit.
    day2 = (T0 // DAY_MS + 1) * DAY_MS + 3_600_000
    mixed = pd.concat(
        [still(seconds=1800), still(seconds=1200, t0=day2, gravity=(0, 0, G_STANDARD))]
    )
    with pytest.raises(ValueError, match="no single unit|no record-level unit"):
        full_record_unit(run(mixed).report)


@pytest.mark.parametrize("bad", ["G", "", 1.0, "unknown"])
def test_record_unit_values(bad):
    with pytest.raises(ValueError, match="record_unit"):
        annotate(_slice(), window=SLICE_WINDOW, record_unit=bad)


# ------------------------------------------------------------------- range, zero
@pytest.mark.parametrize(
    "value,range_g,reason",
    [
        (15.9, None, "valid"),
        (16.0, None, "valid"),
        (16.1, None, "out_of_range"),
        (8.1, 8, "out_of_range"),
    ],
)
def test_range_mask_keeps_the_value(value, range_g, reason):
    df = still(unit="g")
    df.loc[300, "x"] = value
    ann = run(df, device_metadata={"declared_range_g": range_g})
    assert reasons(ann).iloc[300] == reason
    assert ann.x_g[300] == value  # masked, never altered
    assert (reasons(ann).drop(ann.timestamp_ms[300]) == "valid").all()
    expected = "device_metadata" if range_g else "config_fallback"
    assert ann.report["range"]["range_source"] == expected


def test_range_needs_a_unit():
    df = moving()
    df.loc[300, "x"] = 40.0
    assert reasons(run(df)).iloc[300] == "unit_unknown"


# One zero, 1 s of zeros and 30 % of the record: every exact zero is
# ambiguous and valid, whatever the run length (no rule judges zeros by
# duration).
@pytest.mark.parametrize("rows", [[40], range(100, 106), range(100, 1000)])
def test_zero_vectors_in_a_gravity_record(rows):
    df = still()
    df.loc[list(rows), ["x", "y", "z"]] = 0.0
    ann = run(df)
    assert (reasons(ann) == "valid").all()
    flagged = np.zeros(len(df), dtype=bool)
    flagged[list(rows)] = True
    assert np.array_equal(ann.is_ambiguous_zero, flagged)
    assert (ann.x_g[list(rows)] == 0).all()  # value kept
    # Zeros are left out of the still-block statistics, so they cannot turn
    # the day "gravity removed" and so validate themselves.
    assert day(ann)["unit_detected"] == "g"
    assert ann.report["zero"]["n_ms"] == ann.report["zero"]["n_valid"] == len(rows)


def test_zero_vectors_on_a_gravity_removed_day():
    # No unit resolves on a gravity-removed day (both apps record gravity), so
    # every row is unit_unknown. The zeros are still counted, before reason
    # precedence, with no exception for such days.
    df = still(gravity=(0.0, 0.0, 0.01))
    rows = [10, 500, *range(1000, 1020)]
    df.loc[rows, ["x", "y", "z"]] = 0.0
    ann = run(df)
    assert day(ann)["unit_detected"] == "gravity_removed_suspected"
    zero = ann.report["zero"]
    assert zero["n_ms"] == zero["n_on_gravity_removed_day"] == len(rows)
    assert (reasons(ann) == "unit_unknown").all()
    # Flagged although invalid by unit; none of them is valid.
    assert ann.is_ambiguous_zero[rows].all() and zero["n_valid"] == 0


def test_zero_counted_on_an_unknown_unit_day():
    df = moving()
    df.loc[[10, 50], ["x", "y", "z"]] = 0.0
    ann = run(df)
    assert (reasons(ann) == "unit_unknown").all()
    assert ann.report["zero"]["n_ms"] == 2


def test_low_magnitude_stays_valid():
    df = still()
    df.loc[[200, 201], ["x", "y", "z"]] = (0.03, 0.0, 0.04)  # 0.05 g, free fall
    assert (reasons(run(df)) == "valid").all()


# ------------------------------------------------------------------- report
def test_report_counts_and_provenance():
    df = frame(grid(5, 120))
    df = pd.concat([df, df.iloc[[5, 6]], frame([T0 - 10_000])], ignore_index=True)
    meta = {"model": "synthetic", "app_version": "1.0"}
    ann = run(df, window=(T0, T0 + 200_000), device_metadata=meta)
    rep = ann.report
    rows, native = rep["rows"], rep["native"]
    assert rows["n_input"] == rows["n_out_of_window"] + rows["n_in_window"]
    assert native["n_ms"] == rows["n_in_window"] - 2  # the two exact copies
    assert sum(native["value_source"].values()) == native["n_ms"]
    assert sum(native["invalid_reason"].values()) + native["n_valid"] == native["n_ms"]
    assert rep["device_metadata"]["model"] == "synthetic"
    assert rep["device_metadata"]["manufacturer"] is None
    assert rep["config"] == AccPreprocessConfig().to_dict()
