"""The shared processing modules on their own, without any sensor package.

The example stream is a made-up point sensor that reports at uneven times. It
is no light or GPS workflow: it only shows that nothing in the shared modules
needs 5 Hz, three axes, a certain day start or time that is covered.
"""

from __future__ import annotations

import ast
import dataclasses
import itertools
import json
import multiprocessing
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
import tracemalloc
from contextlib import nullcontext, suppress
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_accelerometer_study import (
    CHILD_BYTES,
    TREE_ALLOWANCE_BYTES,
    TREE_CHILD,
    check_tree_total,
    separate_rss_bytes,
)

from cortex2_engine.execution import memory, workers
from cortex2_engine.execution.memory import (
    MIB,
    MemoryBreachError,
    MemoryBudgetError,
    MemoryGuard,
    MemoryMeasurementError,
    PeakSampler,
)
from cortex2_engine.io import checkpoints, publication, source_files
from cortex2_engine.io.read_audit import ReadAudit
from cortex2_engine.io.source_files import (
    RawAccess,
    RawReadNotAllowed,
    SourceAudit,
    SourceLayout,
    SourceReadError,
    build_source_manifest,
    dated_rows,
    input_files,
    owned_chunks,
    read_source_rows,
    stale_sources,
)
from cortex2_engine.quality import common_fields
from cortex2_engine.quality.common_fields import (
    ACCOUNTING_FIELDS,
    WINDOW_FIELDS,
    account,
    account_words,
    common_windows,
    count_words,
    declared_availability,
)
from cortex2_engine.quality.source_availability import (
    classify_source_interval,
    source_interval_overlap,
)
from cortex2_engine.windows import intervals, pooling
from cortex2_engine.windows.intervals import (
    NOT_IDENTIFIABLE,
    SUPPORTED,
    TIMING_FIELDS,
    UNSUPPORTED,
    IntervalClass,
    IntervalPolicy,
    IntervalTally,
    bins_touched,
    classify,
    clip_bounds,
    consecutive_pairs,
    count_overlapping,
    longest_in_bins,
    point_policy,
    shared_over_bins,
)

SHARED = (
    memory,
    workers,
    checkpoints,
    publication,
    source_files,
    intervals,
    pooling,
    common_fields,
)
NO_KEYS = {"study_id": "s"}


# The modules know no sensor -------------------------------------------------------


@pytest.mark.parametrize("module", SHARED, ids=lambda m: m.__name__)
def test_a_shared_module_names_and_imports_no_sensor(module):
    code = Path(module.__file__).read_text()
    for node in ast.walk(ast.parse(code)):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for name in names:
            assert not re.search(r"accelerometer|gps|light|screen", name), name
    assert not re.search(r"accelerom|\bgps\b|\blight\b|5 ?hz|\baxes\b", code.lower())


def test_importing_the_shared_modules_loads_no_sensor_package():
    names = [m.__name__ for m in SHARED]
    script = (
        "import importlib, sys\n"
        f"[importlib.import_module(n) for n in {names!r}]\n"
        "print([m for m in sys.modules if m.startswith('cortex2_engine.accel')])"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"


# Intervals ------------------------------------------------------------------------


def steady(expected=200.0, version="t-1"):
    """150-250 ms is supported; above 1000 ms the recording is interrupted."""
    return IntervalPolicy(
        version,
        (
            IntervalClass("near", SUPPORTED),
            IntervalClass("off", UNSUPPORTED, "off_period"),
            IntervalClass("gap", UNSUPPORTED, "gap", True, False),
            IntervalClass("edge", UNSUPPORTED, "boundary", False, False),
        ),
        lambda p: np.select(
            [~p.same_key, p.elapsed_ms > 1000, abs(p.elapsed_ms - 200) <= 50],
            [3, 2, 0],
            1,
        ),
        expected,
    )


def test_the_reference_window_of_1400_ms():
    t = np.array([0, 200, 400, 600, 1000, 1200])
    pairs = consecutive_pairs(t, np.zeros(6, np.int64))
    assert pairs.elapsed_ms.tolist() == [200, 200, 200, 400, 200]
    found = classify(pairs, steady())
    good = found.flags("status") == SUPPORTED
    ones = np.ones(int(good.sum()), np.int64)
    edges = np.array([0, 1400])
    lo, hi = pairs.start_ms[good], pairs.end_ms[good]
    assert good.sum() == 4 and shared_over_bins(lo, hi, ones, edges).tolist() == [800]
    # Seven bins of 200 ms, six with an observation; none is added at 800 ms.
    bins = np.arange(0, 1601, 200)
    assert np.unique(t // 200).size == 6 and 800 not in pairs.end_ms
    assert shared_over_bins(lo, hi, ones, bins[:8]).tolist() == [
        200, 200, 200, 0, 0, 200, 0,
    ]  # fmt: skip
    records = found.records({"device_id": "d"})
    assert records[
        ["start_ms", "end_ms", "n_pairs", "interval_class"]
    ].values.tolist() == [
        [0, 600, 3, "near"],
        [600, 1000, 1, "off"],
        [1000, 1200, 1, "near"],
    ]
    assert records["reason"].isna().tolist() == [True, False, True]
    assert set(records["rule_version"]) == {"t-1"}


def test_a_boundary_is_never_paired_over():
    t = np.array([0, 200, 400, 600])
    pairs = consecutive_pairs(t, np.array([1, 1, 2, 2]))
    assert pairs.same_key.tolist() == [True, False, True]
    assert pairs.within().end_ms.tolist() == [200, 600]
    assert len(classify(pairs, steady()).records({})) == 3
    with pytest.raises(ValueError, match="time order"):
        consecutive_pairs(t[::-1], np.zeros(4))
    for few in (t[:0], t[:1]):  # A point by itself establishes no time.
        assert len(consecutive_pairs(few, few)) == 0


def test_a_long_gap_is_one_record_and_one_count():
    year = 365 * 86_400_000
    t = np.array([0, 200, year, year + 200])
    found = classify(consecutive_pairs(t, np.zeros(4)), steady())
    assert len(found.records({})) == 3
    tally = IntervalTally(0, year + 1000)
    tally.add(t, np.zeros(4), steady())
    assert len(tally._counts) == 2
    out = tally.summary()
    assert out["supported_ms"] == 400 and out["interruption_ms"] == year - 200
    assert (out["n_bouts"], out["longest_gap_ms"]) == (2, year - 200)


@pytest.mark.parametrize("size", [1, 2, 7, 1000])
def test_timing_does_not_depend_on_the_chunks(size):
    rng = np.random.default_rng(3)
    t = np.cumsum(
        rng.choice(
            [0, 180, 200, 230, 400, 5000], 2000, p=[0.01, 0.2, 0.5, 0.2, 0.08, 0.01]
        )
    )
    keys = np.repeat(np.arange(4), 500)
    whole, parts = (IntervalTally(-50, int(t[-1]) + 60) for _ in range(2))
    whole.add(t, keys, steady())
    for a in range(0, len(t), size):
        parts.add(t[a : a + size], keys[a : a + size], steady())
    assert parts.summary() == whole.summary() and parts.classes() == whole.classes()
    d = np.diff(t)
    inner = d[(np.diff(keys) == 0) & (d <= 1000)]
    out = whole.summary()
    q1, q2, q3 = np.quantile(d, [0.25, 0.5, 0.75])
    assert (out["interval_median_ms"], out["interval_iqr_ms"]) == (q2, q3 - q1)
    assert out["cadence_rate_hz"] == 1000 / np.median(inner)
    assert out["jitter_ms"] == np.subtract(*np.quantile(inner - 200, [0.75, 0.25]))
    assert out["rate_deviation"] == pytest.approx(out["cadence_rate_hz"] / 5 - 1)
    assert sum(c["n_intervals"] for c in whole.classes()) == len(d)
    assert sum(c["elapsed_ms"] for c in whole.classes()) == t[-1] - t[0]
    assert set(out) == set(TIMING_FIELDS)


def objects(*keys):
    out = np.empty(len(keys), dtype=object)
    out[:] = keys
    return out


@pytest.mark.parametrize(
    "keys, bouts",
    [
        (objects("0", "0", "A", "A", "A"), 2),
        (objects("001", "1", "1", "001", "001"), 3),  # leading zeros are a key
        (objects("A", "A", "a-long-key", "A", "A"), 3),
        (np.array(["1", "1", "123", "123", "12"]), 3),  # fixed-width text
        (objects("r", "r", "c", "-1", "-1"), 3),  # words numpy.r_ acts on
        (objects(1, 1, "1", "1", 1), 3),  # a number is not its text
        (np.array([7, 7, 8, 8, 8]), 2),
        (np.array([2**60, 2**60 + 1, 2**60 + 1, 5, 5]), 3),
        (np.array([0.5, 0.5, 0.25, 0.25, 0.25]), 2),
    ],
    ids=str,
)
def test_no_split_changes_a_bout_whatever_the_keys_are(keys, bouts):
    t = np.array([0, 200, 400, 400, 600])  # with a tie
    policy = point_policy(1000, "p")

    def tally(cuts):
        out = IntervalTally(0, 850)
        for a, b in itertools.pairwise([0, *cuts, 5]):
            out.add(t[a:b], keys[a:b], policy)  # a repeated cut: an empty chunk
        return out.summary(), out.classes()

    whole = tally([])
    assert whole[0]["n_bouts"] == bouts == whole[0]["n_interruptions"] + 1
    assert whole[0]["supported_ms"] is None and whole[0]["n_observations"] == 5
    assert np.isnan(whole[0]["expected_period_ms"])
    for n in range(1, 6):
        for cuts in itertools.combinations_with_replacement(range(6), n):
            np.testing.assert_equal(tally(cuts), whole)


def test_the_reviewed_split_keeps_its_boundary():
    t, keys = np.array([0, 200, 400, 600]), objects("0", "0", "A", "A")
    tally = IntervalTally(0, 850)
    for part in (slice(0, 2), slice(2, 4)):
        tally.add(t[part], keys[part], point_policy(1000, "p"))
    out = tally.summary()
    assert (out["n_bouts"], out["n_interruptions"]) == (2, 1)
    assert (out["n_cadence_intervals"], out["not_identifiable_ms"]) == (2, 400)


def test_a_cut_holds_for_any_key_and_a_refused_chunk_leaves_no_trace():
    policy = point_policy(1000, "p")
    tally = IntervalTally(0, 850)
    tally.add(np.array([0, 200]), objects("0", "0"), policy)
    before = tally.summary()
    for times, keys in (
        (np.array([100]), objects("0")),  # earlier than the last one
        (np.array([300, 400]), objects("0")),  # a key is missing
    ):
        with pytest.raises(ValueError, match="time order|one key"):
            tally.add(times, keys, policy)
    np.testing.assert_equal(tally.summary(), before)
    tally.cut()
    tally.add(np.array([400, 600]), objects("0", "0"), policy)
    assert (tally.summary()["n_bouts"], tally.summary()["bout_ms"]) == (2, 400)


def test_a_cut_between_blocks_forms_no_supported_pair():
    joined, cut = IntervalTally(0, 1000), IntervalTally(0, 1000)
    for tally in (joined, cut):
        tally.cut()  # before the first reading it changes nothing
        tally.add(np.array([0, 200]), np.zeros(2), steady())
        if tally is cut:
            tally.cut()
            tally.add(np.array([], dtype=np.int64), np.array([]), steady())
        tally.add(np.array([400, 600]), np.zeros(2), steady())
    assert joined.summary()["supported_ms"] == 600
    assert cut.summary()["supported_ms"] == 400
    with pytest.raises(ValueError, match="one interval policy"):
        cut.add(np.array([800]), np.zeros(1), steady(version="t-2"))


def test_no_observation_is_a_gap_as_long_as_the_period():
    tally = IntervalTally(0, 5000)
    with pytest.raises(ValueError, match="Nothing was added"):
        tally.summary()
    tally.add(np.array([], dtype=np.int64), np.array([]), steady())
    out = tally.summary()
    assert out["longest_gap_ms"] == 5000 and out["longest_gap_at_edge"]
    assert (out["n_observations"], out["n_bouts"], out["supported_ms"]) == (0, 0, 0)
    for name in ("interval_median_ms", "cadence_rate_hz", "bout_rate_hz", "jitter_ms"):
        assert np.isnan(out[name])


def test_time_is_divided_at_window_edges_and_counted_once():
    rng = np.random.default_rng(1)
    cuts = np.sort(rng.choice(5000, 200, replace=False))
    lo, hi = cuts[::2], cuts[1::2]
    edges = np.r_[0, np.sort(rng.choice(np.arange(1, 5000), 30, replace=False)), 5000]
    got = shared_over_bins(lo, hi, np.ones(100, np.int64), edges)
    covered = np.zeros(5000, bool)
    for a, b in zip(lo, hi, strict=True):
        covered[a:b] = True
    want = [covered[a:b].sum() for a, b in itertools.pairwise(edges)]
    assert got.tolist() == want and got.sum() == (hi - lo).sum()
    longest = np.zeros(30 + 1, np.int64)
    longest_in_bins(longest, lo, hi, edges)
    assert longest.tolist() == [
        max(
            (max(min(b, d) - max(a, c), 0) for a, b in zip(lo, hi, strict=True)),
            default=0,
        )
        for c, d in itertools.pairwise(edges)
    ]
    first, last = clip_bounds(np.array([-5, 3, 20]), np.array([2, 9, 30]), 0, 10)
    assert (first.tolist(), last.tolist()) == ([0, 3, 10], [2, 9, 10])


def test_overlaps_are_counted_without_listing_them():
    rng = np.random.default_rng(2)
    lo = rng.integers(0, 300, 60)
    hi = lo + rng.integers(0, 40, 60)
    want = sum(lo[i] <= hi[j] and lo[j] <= hi[i] for i in range(60) for j in range(i))
    assert count_overlapping(lo, hi) == want > 0
    assert count_overlapping(lo[:0], hi[:0]) == count_overlapping(lo[:1], hi[:1]) == 0
    touched = bins_touched(np.array([0, 35]), np.array([9, 40]), 0, 6, 10)
    assert touched.tolist() == [True, False, False, True, True, False]


def test_only_whole_bins_enter_a_window_with_equal_weight():
    slots = np.array([0, 10, 20, 40])
    a, b, inside, cut = pooling.whole_bins(slots, [0, 5, 12], [50, 45, 18], 10)
    assert (inside.tolist(), cut.tolist()) == ([5, 3, 0], [0, 2, 1])
    values = np.array([1.0, np.nan, 4.0, 7.0])
    mean, n = pooling.equal_bin_means(values, np.isfinite(values), a, b)
    assert n.tolist() == [3, 1, 0] and mean[:2].tolist() == [4.0, 4.0]
    assert np.isnan(mean[2])
    ratio = pooling.ratio(np.array([0, 0]), np.array([4, 0]))
    assert ratio[0] == 0 and np.isnan(ratio[1])


def window_cases(n):
    """Dense overlap, disjoint and empty windows, reversed and at the edges."""
    rng = np.random.default_rng(n)
    a, b = rng.integers(0, n + 1, (2, 300))
    cuts = np.unique(rng.integers(0, n + 1, 40))
    return {
        "same": (np.zeros(50, np.int64), np.full(50, n)),
        "any": (a, b),
        "disjoint": (cuts[:-1], cuts[1:]),
        "empty": (a, a),
        "edges": (np.array([0, n, 0, max(n - 1, 0)]), np.array([0, n, min(1, n), n])),
    }


@pytest.mark.parametrize("n", [0, 1, 9, 130, 8640])
@pytest.mark.parametrize("batch", [1, 7, 1 << 14])
def test_overlapping_windows_are_summed_each_on_its_own(monkeypatch, n, batch):
    monkeypatch.setattr(pooling, "WINDOWS_AT_ONCE", batch)
    rng = np.random.default_rng(9)
    values = rng.normal(size=n) * 10.0 ** rng.integers(-9, 9, n)
    values[rng.random(n) < 0.1] = -0.0
    use = rng.random(n) > 0.2
    for a, b in window_cases(n).values():
        # The reference reduces a copy of every window's own values.
        want = [np.add.reduceat(values[i:j], [0])[0] if j > i else 0.0
                for i, j in zip(a, b, strict=True)]  # fmt: skip
        got = pooling.range_sums(values, a, b)
        assert got.tobytes() == np.array(want, dtype=np.float64).tobytes()
        mean, count = pooling.equal_bin_means(values, use, a, np.maximum(a, b))
        for i, j, m, c in zip(a, b, mean, count, strict=True):
            assert c == use[i : max(i, j)].sum() and np.isnan(m) == (c == 0)


@pytest.mark.parametrize("n_windows", [200, 20_000])
def test_overlapping_windows_need_no_list_of_their_bins(n_windows):
    n = 8640
    values = np.random.default_rng(0).random(n)
    a = np.zeros(n_windows, np.int64)
    tracemalloc.start()
    try:
        pooling.equal_bin_means(values, values > 0.1, a, a + n)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= pooling.scratch_bytes(n, n_windows)
    assert pooling.scratch_bytes(n, n_windows) < n * n_windows * 8 / 20


# Common fields --------------------------------------------------------------------


def test_declared_availability_equals_the_scalar_rule():
    start = np.array([0, 5, 10, 20, 7])
    end = np.array([5, 15, 20, 30, 7])
    for low in (None, 5, 10):
        for high in (None, 10, 20):
            if low is not None and low == high:
                continue  # no interval at all, refused on reading the table
            boundary = {"source_start_ms": low, "source_end_ms": high}
            status, available = declared_availability(start, end, low, high)
            assert status[-1] == "not_applicable"  # an empty window
            assert status[:-1].tolist() == [
                classify_source_interval(
                    requested_start_ms=int(a), requested_end_ms=int(b), **boundary
                )
                for a, b in zip(start[:-1], end[:-1], strict=True)
            ]
            if low is None and high is None:
                assert available.isna().all()  # unknown, never guessed
                continue
            for a, b, got in zip(start, end, available, strict=True):
                if b > a:  # the scalar rule takes no empty interval
                    overlap = source_interval_overlap(
                        requested_start_ms=int(a), requested_end_ms=int(b), **boundary
                    )
                    assert got == overlap["overlap_ms"]


WITHIN = np.array(["within_declared_boundary"], dtype=object)


def windows_of(state="seen", **more):
    fields = {
        "requested_ms": np.array([1000]),
        "is_partial": np.array([False]),
        "source_status": np.array(["boundary_unknown"], dtype=object),
        "source_available_ms": pd.array([pd.NA], dtype="Int64"),
        "sensor_state": np.array([state], dtype=object),
        "state_categories": {"seen": "included", "lost": "no_source"},
        "n_measures": 1,
        "n_measures_computable": np.array([0]),
        "credits_time": True,
        **more,
    }
    return common_windows(**fields)


def test_a_missing_source_is_null_and_an_empty_one_is_zero():
    lost = windows_of("lost").iloc[0]
    for name in ("assessed_ms", "n_observed", "n_valid", "supported_ms", "bin_ms"):
        assert pd.isna(lost[name])
    assert lost["processing_status"] == "not_applicable"
    empty = windows_of(
        assessed_ms=[1000], n_observed=[0], n_valid=[0], supported_ms=[0]
    ).iloc[0]
    assert empty["n_observed"] == 0 and empty["valid_per_s"] == 0
    assert empty["support_status"] == "not_assessed"  # nothing to assess
    assert pd.isna(empty["n_bins_expected"]) and pd.isna(empty["bin_occupancy"])
    assert list(windows_of("lost").columns) == list(WINDOW_FIELDS)


@pytest.mark.parametrize(
    "wrong, error",
    [
        ({"assessed_ms": [1000], "n_observed": [1], "n_valid": [2]}, "observed"),
        ({"assessed_ms": [1001]}, "requested"),
        ({"assessed_ms": [500], "supported_ms": [600]}, "assessed"),
        ({"n_bins_expected": [5]}, "Expected bins"),
        ({"supported_ms": [5], "credits_time": False}, "supports no time"),
        ({"state": "new"}, "No common category"),
        ({"state_categories": {"seen": "fine"}}, "Unknown common categories"),
        # The reviewed cases.
        (
            {
                "assessed_ms": [1000],
                "source_available_ms": [300],
                "estimated_ms": [2100],
                "credits_time": False,
            },
            "estimated and requested",
        ),
        ({"assessed_ms": [1000], "supported_ms": [-5]}, "negative"),
        ({"n_measures_computable": np.array([2])}, "computable"),
        # Inside the request, but longer than the source is declared to be there.
        (
            {"source_available_ms": [300], "estimated_ms": [500]},
            "declared available",
        ),
        ({"source_available_ms": [1001]}, "available and requested"),
        *(
            ({name: [-1]}, "negative")
            for name in ("requested_ms", "assessed_ms", "source_available_ms")
        ),
        ({"n_measures_computable": [-1]}, "negative"),
        ({"n_measures": -1}, "at least 0"),
        ({"assessed_ms": [9], "n_observed": [-1]}, "negative"),
        ({"bin_ms": 0}, "bin width"),
        ({"bin_ms": -200}, "bin width"),
        ({"bin_ms": 0.5}, "bin width"),
        (
            {
                "assessed_ms": [1000],
                "bin_ms": 200,
                "n_bins_expected": [5],
                "n_bins_occupied": [6],
            },
            "occupied and expected",
        ),
        ({"assessed_ms": [9], "n_observed": [1.5]}, "whole numbers"),
        ({"assessed_ms": [9], "n_observed": [True]}, "whole numbers"),
        ({"assessed_ms": [9], "n_observed": [np.inf]}, "whole numbers"),
        ({"assessed_ms": [9, 9]}, "each window"),
        ({"assessed_ms": 9}, "each window"),
        ({"is_partial": np.array([False, True])}, "each window"),
        ({"source_status": np.array(["new"], dtype=object)}, "Unknown source"),
        ({"requested_ms": pd.array([None], "Int64")}, "never null"),
        ({"n_measures_computable": pd.array([None], "Int64")}, "never null"),
        ({"n_observed": [1]}, "null together"),
        ({"assessed_ms": [9], "n_observed": [None]}, "null together"),
        ({"assessed_ms": [9], "n_valid": [1]}, "null together"),
        ({"supported_ms": [5]}, "null together"),
        (
            {"bin_ms": 5, "n_bins_expected": [1], "n_bins_occupied": [1]},
            "null together",
        ),
        (
            {
                "assessed_ms": [9],
                "bin_ms": 5,
                "n_bins_expected": [1],
                "n_bins_occupied": [None],
            },
            "null together",
        ),
    ],
)
def test_contradictions_and_unmapped_words_are_refused(wrong, error):
    with pytest.raises(ValueError, match=error):
        if "source_available_ms" in wrong and "source_status" not in wrong:
            wrong = {**wrong, "source_status": WITHIN}
        windows_of(**wrong)


def declared(word):
    return np.array([word], dtype=object)


BINS = {"assessed_ms": [1000], "bin_ms": 200}


@pytest.mark.parametrize(
    "wrong, message",
    [
        (
            {"assessed_ms": [0], "n_observed": [1], "n_valid": [1]},
            "observed times need assessed time",
        ),
        (
            BINS
            | {"n_observed": [50], "n_valid": [50]}
            | {"n_bins_expected": [50], "n_bins_occupied": [20]},
            "expected bins do not fit",
        ),
        (
            BINS
            | {"n_observed": [30], "n_valid": [30]}
            | {"n_bins_expected": [6], "n_bins_occupied": [5]},
            "expected bins do not fit",
        ),
        (
            BINS
            | {"n_observed": [1], "n_valid": [1]}
            | {"n_bins_expected": [5], "n_bins_occupied": [2]},
            "occupied bins need an observed time",
        ),
        *(
            ({"source_status": declared(word), "source_available_ms": a}, message)
            for word, a, message in (
                ("outside_declared_start", [500], "outside the declared boundary"),
                ("outside_declared_end", [500], "outside the declared boundary"),
                ("outside_declared_start", [None], "gives an available time"),
                ("outside_declared_end", [None], "gives an available time"),
                ("within_declared_boundary", [None], "gives an available time"),
                ("boundary_unknown", [500], "unknown boundary gives none"),
                ("boundary_unknown", [0], "unknown boundary gives none"),
                ("not_applicable", [0], "window without length"),
            )
        ),
        *(
            (
                {
                    "source_status": declared(word),
                    "source_available_ms": [0],
                    "estimated_ms": [5],
                },
                "estimated and declared available",
            )
            for word in ("outside_declared_start", "outside_declared_end")
        ),
    ],
)
def test_figures_that_cannot_hold_together_are_refused(wrong, message):
    with pytest.raises(ValueError, match=message):
        windows_of(**wrong)


@pytest.mark.parametrize(
    "low, high",
    [
        (low, high)
        for low in (None, -50, 40, 100, 200)
        for high in (None, 0, 60, 100, 500)
        if low is None or high is None or low <= high
    ],
)
def test_every_declared_availability_is_consistent(low, high):
    """One open end, partial overlap, none, and windows without length."""
    start, end = np.array([0, 0, 50, 100, 100]), np.array([100, 0, 60, 100, 300])
    status, available = declared_availability(start, end, low, high)
    n = len(start)
    out = windows_of(
        requested_ms=end - start,
        is_partial=np.zeros(n, bool),
        source_status=status,
        source_available_ms=available,
        sensor_state=np.array(["seen"] * n, dtype=object),
        n_measures_computable=np.zeros(n, np.int64),
    )
    assert out["source_status"].tolist() == status.tolist()
    assert out["source_available_ms"].isna().all() == (low is None and high is None)


def test_support_can_lie_across_a_window_without_a_time_in_it():
    row = windows_of(
        assessed_ms=[100],
        n_observed=[0],
        n_valid=[0],
        bin_ms=200,
        n_bins_expected=[0],
        n_bins_occupied=[0],
        supported_ms=[100],
    ).iloc[0]
    assert (row["n_observed"], row["supported_ms"]) == (0, 100)
    assert row["support_status"] == SUPPORTED and pd.isna(row["bin_occupancy"])


def test_the_limits_themselves_are_valid():
    full = windows_of(
        assessed_ms=[1000],
        n_observed=[5],
        n_valid=[5],
        bin_ms=200,
        n_bins_expected=[5],
        n_bins_occupied=[5],
        supported_ms=[1000],
        source_available_ms=[1000],
        source_status=WITHIN,
        n_measures_computable=[1],
    ).iloc[0]
    assert full["support_status"] == SUPPORTED and full["bin_occupancy"] == 1
    # An estimate as long as the declared time, for a policy that supports none.
    light = windows_of(
        assessed_ms=[1000],
        n_observed=[3],
        n_valid=[3],
        source_available_ms=[300],
        source_status=WITHIN,
        estimated_ms=[300],
        credits_time=False,
    ).iloc[0]
    assert light["estimated_ms"] == 300 and pd.isna(light["supported_ms"])
    assert light["support_status"] == NOT_IDENTIFIABLE
    # Nothing is thrown away because a boundary says there should be nothing.
    late = windows_of(
        assessed_ms=[1000],
        n_observed=[4],
        n_valid=[4],
        supported_ms=[600],
        source_available_ms=[0],
        source_status=np.array(["outside_declared_end"], dtype=object),
    ).iloc[0]
    assert (late["n_observed"], late["supported_ms"]) == (4, 600)
    # A window cut to nothing, an unprocessed one and no measure at all.
    none = windows_of(requested_ms=np.array([0]), assessed_ms=[0], n_measures=0)
    assert none["processing_status"].tolist() == ["not_processed"]
    assert none["estimated_ms"].isna().all() and len(windows_of()) == 1


def test_an_account_adds_up_to_its_population():
    rows = account("rows", "rows", 5, [("included", "a", 3), ("duplicate", "b", 2)])
    assert [r["is_included"] for r in rows] == [True, False]
    assert set(rows[0]) == set(ACCOUNTING_FIELDS)
    with pytest.raises(RuntimeError, match="do not add up"):
        account("rows", "rows", 5, [("included", "a", 3), ("duplicate", "b", 3)])
    with pytest.raises(ValueError, match="Unknown common category"):
        account("rows", "rows", 1, [("lost", "a", 1)])


def test_nothing_observed_is_not_left_out_by_a_rule():
    words = pd.Series(["low", "ok", "low", "low"], dtype="category")
    group = pd.Series(["m", "m", "m", "n"])
    assert count_words(words, group) == {
        ("m",): {"low": 2, "ok": 1},
        ("n",): {"low": 1},
    }
    rows = account_words(
        "bins",
        "bins",
        {"low": 5, "ok": 1},
        6,
        {"low": "ineligible", "ok": "included"},
        unobserved={"low": 3},
    )
    assert [(r["category"], r["reason"], r["n"]) for r in rows] == [
        ("ineligible", "low", 2),
        ("no_observation", "low", 3),
        ("included", "ok", 1),
    ]
    with pytest.raises(ValueError, match="no word"):
        count_words(pd.Series(["a", None]))


# An irregular point stream, from its files to its report --------------------------

#: Limit above which this made-up sensor's recording counts as interrupted.
LIMIT_MS = 600_000


def scan_points(file):
    try:
        t = pd.to_numeric(pd.read_csv(file.location)["when"], errors="coerce").dropna()
    except (ValueError, KeyError) as error:
        facts = dict.fromkeys(source_files.SCAN_COLUMNS)
        return {**facts, "scan_status": "error", "scan_error": type(error).__name__}
    return {
        "scan_status": "ok",
        "scan_error": None,
        "n_rows": len(t),
        "n_valid_timestamps": len(t),
        "min_timestamp_ms": t.min() if len(t) else None,
        "max_timestamp_ms": t.max() if len(t) else None,
    }


POINTS = SourceLayout(
    stream="points",
    platform="synthetic",
    source_of=lambda path: path.name.split("_")[1],
    scan=scan_points,
    columns=(
        *("stream", "source_platform", "source_participant_id", "source_file"),
        *("filename", "size_bytes", "modified_ns", "source_priority"),
        *("file_state", "order_key", *source_files.SCAN_COLUMNS),
    ),
    scan_contract={"version": "1", "timestamp_column": "when", "unit": "ms"},
)


def point_files(folder, frames):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in frames.items():
        paths.append(folder / name)
        if isinstance(frame, str):
            paths[-1].write_text(frame)
        else:
            frame.to_csv(paths[-1], index=False)
    return paths


def read_points(records, start, end, size, access=None, policy="fail"):
    access = access or RawAccess(open_source=lambda p: BytesIO(Path(p).read_bytes()))
    audit = SourceAudit()

    def chunks(record):
        with access.stream(record["source_file"], "read") as raw:
            counted = source_files.CountedStream(raw)
            yield from pd.read_csv(counted, chunksize=size)
            counted.check_complete(record["size_bytes"])

    def convert(chunk, place):
        stamp = pd.to_numeric(chunk["when"], errors="coerce").to_numpy(np.float64)
        inside, t, counts = dated_rows(stamp, start, end)
        kept = chunk.loc[inside, ["level"]].assign(t=t, place=place)
        return kept, counts

    parts = read_source_rows(
        records,
        start,
        end,
        chunks=chunks,
        convert=convert,
        audit=audit,
        policy=policy,
        what="A point",
    )
    return pd.concat(list(parts), ignore_index=True), audit, access


@pytest.mark.parametrize("size", [1, 3, 100])
def test_an_irregular_point_stream_claims_no_covered_time(tmp_path, size):
    t = np.array([1000, 1400, 61_000, 300_000, 301_000, 2_000_000, 2_000_500])
    one = pd.DataFrame({"when": [*t[:4], None, -5], "level": 1.5})
    two = pd.DataFrame({"when": t[4:], "level": [2.0, np.nan, 0.0]})
    files = point_files(tmp_path, {"p_A_2.csv": two, "p_A_1.csv": one})
    records = build_source_manifest(POINTS, files)
    assert records["filename"].tolist() == ["p_A_1.csv", "p_A_2.csv"]
    rows, audit, access = read_points(records, 0, 3_600_000, size)
    assert rows["t"].tolist() == t.tolist() and access.n_reads == 2
    assert vars(audit.rows) == {
        "rows_read": 9,
        "rows_without_time": 1,
        "rows_outside_interval": 1,
        "rows_yielded": 7,
    }
    policy = point_policy(LIMIT_MS, "points-1")
    tally = IntervalTally(0, 3_600_000)
    for a in range(0, len(rows), size):
        part = rows["t"].to_numpy()[a : a + size]
        tally.add(part, np.zeros(len(part)), policy)
    out = tally.summary()
    # Real figures of observed times ...
    assert out["interval_median_ms"] == np.median(np.diff(t))
    assert (out["n_bouts"], out["longest_gap_ms"]) == (2, 1_699_000)
    assert out["not_identifiable_ms"] == 300_000 + 500
    # ... and none that would need a cadence or covered time.
    assert out["supported_ms"] is None and out["n_supported_intervals"] is None
    for name in ("expected_period_ms", "jitter_ms", "rate_deviation"):
        assert np.isnan(out[name])
    records = classify(consecutive_pairs(t, np.zeros(7)), policy).records({"k": "A"})
    assert set(records["support_status"]) == {NOT_IDENTIFIABLE, UNSUPPORTED}
    assert records["expected_period_ms"].isna().all()

    # Windows of ten minutes: observed counts, a genuine zero, and nulls.
    edges = np.arange(0, 3_600_001, 600_000)
    observed = np.histogram(rows["t"], edges)[0]
    valid = np.histogram(rows["t"][rows["level"].notna()], edges)[0]
    status, available = declared_availability(edges[:-1], edges[1:], None, 1_800_000)
    table = common_windows(
        requested_ms=np.diff(edges),
        is_partial=np.zeros(6, bool),
        source_status=status,
        source_available_ms=available,
        sensor_state=np.where(observed > 0, "seen", "silent").astype(object),
        state_categories={"seen": "included", "silent": "no_observation"},
        n_measures=1,
        n_measures_computable=(valid > 0).astype(int),
        assessed_ms=np.diff(edges),
        n_observed=observed,
        n_valid=valid,
        credits_time=policy.credits_time,
    )
    assert table["n_observed"].tolist() == [5, 0, 0, 2, 0, 0]
    assert table["n_valid"].tolist() == [5, 0, 0, 1, 0, 0]
    unknown = ["supported_ms", "estimated_ms", "bin_ms", "n_bins_expected"]
    unknown += ["n_bins_occupied", "bin_occupancy"]
    assert table[unknown].isna().all().all()
    assert table["support_status"].tolist() == [
        *(NOT_IDENTIFIABLE, "not_assessed", "not_assessed"),
        *(NOT_IDENTIFIABLE, "not_assessed", "not_assessed"),
    ]
    assert table["source_status"].tolist()[2:] == [
        "within_declared_boundary",
        *["outside_declared_end"] * 3,
    ]


def test_a_manifest_keeps_good_scans_and_names_what_changed(tmp_path):
    good = pd.DataFrame({"when": [1, 2], "level": 0.0})
    files = point_files(
        tmp_path,
        {
            "p_A_1.csv": good,
            "p_A_10.csv": good,
            "p_B_1.csv": "x\n1\n",
            "p_C_1.csv": good[:0],
        },
    )
    seen = []
    layout = SourceLayout(
        **{**vars(POINTS), "scan": lambda f: seen.append(f.location) or scan_points(f)}
    )
    saved = build_source_manifest(layout, files)
    assert saved["file_state"].tolist() == [
        "readable",
        "readable",
        "unreadable",
        "empty",
    ]
    assert len(seen) == 4 and not stale_sources(layout, files, "ABC", saved)
    again = build_source_manifest(layout, files, existing=saved)
    assert len(seen) == 5  # only the failed scan is tried again
    pd.testing.assert_frame_equal(again, saved)
    os.utime(files[0], ns=(1, 1))
    assert set(stale_sources(layout, files, "ABC", saved)) == {"A"}
    assert set(stale_sources(layout, files[:3], "ABC", saved)) == {"A", "C"}


def scan_ms(file):
    """The same files, read as seconds: other bounds from the same bytes."""
    found = scan_points(file)
    return {
        **found,
        "min_timestamp_ms": found["min_timestamp_ms"] * 1000,
        "max_timestamp_ms": found["max_timestamp_ms"] * 1000,
    }


SECONDS = {"version": "1", "timestamp_column": "when", "unit": "s"}


@dataclasses.dataclass(frozen=True)
class Tagged(source_files.SourceFile):
    tag: str = "a"

    def facts(self):
        return {"tag": self.tag}


@pytest.mark.parametrize(
    "change, scans, reason",
    [
        ({}, 0, None),
        ({"stream": "s2", "platform": "p2", "scan": scan_ms,
          "scan_contract": SECONDS}, 1, "another stream"),
        ({"stream": "s2"}, 1, "another stream"),
        ({"platform": "p2"}, 1, "another stream"),
        ({"scan": scan_ms, "scan_contract": SECONDS}, 1, "way of scanning"),
        ({"scan_contract": None}, 1, "no scan contract"),
        ({"source_of": lambda path: "B"}, 1, None),
        (
            {
                "scan_columns": {"more": "object"},
                "columns": (*POINTS.columns, "more"),
            },
            1,
            "earlier version",
        ),
        ({"order_of": lambda name: 7}, 0, "source order"),
    ],
)  # fmt: skip
def test_a_scan_is_reused_only_for_the_same_source_and_contract(
    tmp_path, change, scans, reason
):
    files = point_files(
        tmp_path, {"p_A_1.csv": pd.DataFrame({"when": [100, 200], "level": 0.0})}
    )
    saved = build_source_manifest(POINTS, files)
    assert saved["min_timestamp_ms"].tolist() == [100]
    path = tmp_path / "saved.parquet"
    saved.to_parquet(path)
    saved = pd.read_parquet(path)  # the identity holds through storage
    layout, seen = dataclasses.replace(POINTS, **change), []

    def scan(file):
        seen.append(1)
        return {**scan_points(file), "more": None, **layout.scan(file)}

    counted = dataclasses.replace(layout, scan=scan)
    warm = build_source_manifest(counted, files, existing=saved)
    assert len(seen) == scans
    pd.testing.assert_frame_equal(warm, build_source_manifest(counted, files))
    stale = stale_sources(layout, files, ["A"], saved)
    if "source_of" in change:
        assert stale_sources(layout, files, ["B"], saved) == {
            "B": "a source file was added"
        }
        assert stale == {"A": "a source file was removed"}
    else:
        assert list(stale) == ([] if reason is None else ["A"])
        assert reason is None or reason in stale["A"]
    # A stage that rests on the file is asked for under the same conditions.
    old, new = (input_files(m, 0, 10**9, name_of=str) for m in (saved, warm))
    assert (old == new) == (
        not {"stream", "platform", "scan_contract", "scan_columns", "order_of"}
        & set(change)
    )


def test_file_facts_place_and_ambiguity_are_part_of_the_identity(tmp_path):
    (path,) = point_files(
        tmp_path, {"p_A_1.csv": pd.DataFrame({"when": [100, 200], "level": 0.0})}
    )
    seen = []
    layout = dataclasses.replace(
        POINTS,
        as_file=Tagged,
        columns=(*POINTS.columns, "tag"),
        fact_types={"tag": "object"},
        scan=lambda f: seen.append(1) or scan_points(f),
    )
    saved = build_source_manifest(layout, [Tagged(path)])
    for file, scans, stale in (
        (Tagged(path), 0, False),
        (Tagged(path, tag="b"), 1, True),
        (Tagged(path, priority=1), 0, True),  # the place is no part of the scan
    ):
        seen.clear()
        table = build_source_manifest(layout, [file], existing=saved)
        assert len(seen) == scans and table["source_priority"].item() == file.priority
        assert bool(stale_sources(layout, [file], ["A"], saved)) == stale
    # Missing, unknown or repeated entries verify nothing.
    for broken in (
        saved.drop(columns="scan_contract"),
        saved.assign(scan_contract=None),
        saved.assign(stream=None),
        pd.concat([saved, saved], ignore_index=True),
    ):
        seen.clear()
        again = build_source_manifest(layout, [Tagged(path)], existing=broken)
        assert seen and set(stale_sources(layout, [Tagged(path)], ["A"], broken)) == {
            "A"
        }
        pd.testing.assert_frame_equal(again, saved)


def held(table, source="A", layout=POINTS, is_local=True):
    return source_files.checked_records(layout, table, source, is_local=is_local)


def test_a_manifest_on_its_own_is_held_against_everything_known(tmp_path):
    files = point_files(
        tmp_path,
        {
            "p_A_1.csv": pd.DataFrame({"when": [100, 200], "level": 0.0}),
            "p_A_2.csv": pd.DataFrame({"when": [], "level": []}),
            "p_A_3.csv": "nothing useful\n1\n",
            "p_B_1.csv": pd.DataFrame({"when": [100], "level": 0.0}),
        },
    )
    good = build_source_manifest(POINTS, files)
    a = (good["source_participant_id"] == "A").to_numpy()
    shuffled = good.iloc[::-1]
    pd.testing.assert_frame_equal(held(shuffled), good[a].reset_index(drop=True))
    assert len(held(good, "C")) == len(held(good[:0])) == 0  # none was listed
    good.to_parquet(tmp_path / "m.parquet")
    assert len(held(pd.read_parquet(tmp_path / "m.parquet"))) == 3

    first = good.index[good["filename"] == "p_A_1.csv"][0]

    def change(row=first, **values):
        table = good.astype(object)
        for name, value in values.items():
            table.loc[row, name] = value
        return table

    for bad, why in (
        (change(stream="other"), "another stream"),
        (change(source_platform="other"), "another stream"),
        (change(scan_contract="other"), "another stream"),
        (change(scan_contract=None), "another stream"),
        (change(source_participant_id="B"), "another source"),
        (change(source_participant_id=None), "another source"),
        (change(order_key=9), "source order"),
        (change(source_priority=None), "place"),
        (change(source_priority=-1), "place"),
        (change(size_bytes=None), "size"),
        (change(size_bytes=1), "changed after"),
        (change(modified_ns=1), "changed after"),
        (change(source_file=str(tmp_path / "p_A_1.csv.gone")), "gone|source order"),
        (change(min_timestamp_ms=300), "contradict"),
        (change(min_timestamp_ms=None), "contradict"),
        (change(n_rows=1), "contradict"),
        (change(n_valid_timestamps=None), "contradict"),
        (change(file_state="empty"), "contradict"),
        (change(file_state="unreadable"), "contradict"),
        (change(scan_status="error"), "contradict"),
        (pd.concat([good, good[a][:1]], ignore_index=True), "twice"),
        *((good.drop(columns=c), "lacks") for c in ("scan_contract", "stream",
          "source_file", "source_participant_id", "file_state", "size_bytes")),
        (pd.DataFrame(), "lacks"),
    ):  # fmt: skip
        with pytest.raises(source_files.InventoryError, match=why) as caught:
            held(bad)
        assert str(tmp_path) not in str(caught.value) and "p_A" not in str(caught.value)
        if why not in ("lacks", "another source"):
            assert len(held(bad, "B")) == 1  # the others can still be used
    # Of files elsewhere, size and version are what the caller stated.
    assert len(held(change(modified_ns=1), is_local=False)) == 3
    # The saved bounds are looked at in the other two checks as well.
    broken = change(n_rows=1)
    assert "contradict" in stale_sources(POINTS, files, ["A"], broken)["A"]
    pd.testing.assert_frame_equal(
        build_source_manifest(POINTS, files, existing=broken), good
    )


def test_the_contract_is_the_same_in_every_process():
    script = (
        "from test_shared_processing import POINTS; print(POINTS.contract_id, end='')"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={
            **os.environ,
            "PYTHONHASHSEED": "7",
            "PYTHONPATH": os.pathsep.join(
                [str(Path(__file__).parent), *filter(None, sys.path)]
            ),
        },
    )
    assert done.stdout == POINTS.contract_id


class Chunks:
    """Chunks that end in an error, and whether they were closed."""

    def __init__(self, *items):
        self.items, self.closed = list(items), False

    def __iter__(self):
        return self

    def __next__(self):
        if not self.items:
            raise StopIteration
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return pd.DataFrame({"when": item})

    def close(self):
        self.closed = True


@pytest.mark.parametrize("policy", ["fail", "skip_and_report"])
@pytest.mark.parametrize("where", ["reader", "conversion", "transit"])
@pytest.mark.parametrize("early", [True, False])
def test_a_file_is_left_out_whole_or_ends_the_request(tmp_path, policy, where, early):
    good = pd.DataFrame({"when": [1, 2], "level": 0.0})
    records = build_source_manifest(
        POINTS, point_files(tmp_path, {"p_A_1.csv": good, "p_A_2.csv": good})
    )
    # Early: the first chunk has rows, but none inside the interval.
    first = [500.0] if early else [1.0]
    error = OSError("cut") if where == "transit" else ValueError("P1 /secret")
    opened, audit, rows = [], SourceAudit(), []

    def chunks(record):
        bad = not opened
        last = [-1.0] if where == "conversion" else error
        opened.append(Chunks(first, last) if bad else Chunks([2.0]))
        return opened[-1]

    def convert(chunk, place):
        if (chunk["when"] < 0).any():
            raise error
        _, t, counts = dated_rows(chunk["when"].to_numpy(), 0, 10)
        return pd.DataFrame({"t": t}), counts

    def read():
        for part in read_source_rows(
            records, 0, 10, chunks=chunks, convert=convert, audit=audit,
            policy=policy, what="A point",
        ):  # fmt: skip
            rows.extend(part["t"])

    entry = {"read_state": "unreadable", "error_type": type(error).__name__}
    if early and where != "transit" and policy == "skip_and_report":
        read()
        assert rows == [2] and len(opened) == 2
    else:
        fatal = SourceReadError if where == "transit" or not early else OSError
        with pytest.raises(fatal) as caught:
            read()
        assert "secret" not in str(caught.value) and len(opened) == 1
        assert rows == ([] if early else [1])
    assert entry.items() <= audit.files[0].items()
    # What was handed on is in the account, and nothing else.
    assert audit.files[0]["rows_yielded"] == (0 if early else 1)
    assert audit.rows.rows_yielded == len(rows)
    audit.check()
    assert all(c.closed for c in opened)


def test_a_consumer_that_stops_closes_the_file(tmp_path):
    good = pd.DataFrame({"when": [1, 2], "level": 0.0})
    records = build_source_manifest(POINTS, point_files(tmp_path, {"p_A_1.csv": good}))
    source = Chunks([1.0], [2.0])
    parts = read_source_rows(
        records, 0, 10, chunks=lambda r: source, audit=SourceAudit(), policy="fail",
        convert=lambda c, p: (c, dated_rows(c["when"].to_numpy(), 0, 10)[2]),
        what="A point",
    )  # fmt: skip
    next(parts)
    parts.close()
    assert source.closed


def counted_read(tmp_path, reports, *, policy="skip_and_report", more=None):
    """Reads one file whose chunks and reported counts are ``reports``."""
    good = pd.DataFrame({"when": [1, 2], "level": 0.0})
    records = build_source_manifest(POINTS, point_files(tmp_path, {"p_A_1.csv": good}))
    items = [r[0] if isinstance(r, tuple) else r for r in reports]
    source, told = Chunks(*items), iter([r[1] for r in reports if isinstance(r, tuple)])
    audit, also, rows = SourceAudit(more=more or {}), ReadAudit(), []

    def convert(chunk, place):
        _, t, counts = dated_rows(chunk["when"].to_numpy(float), 0, 10)
        return pd.DataFrame({"t": t}), {**counts, **next(told)}

    def read():
        for part in read_source_rows(
            records, 0, 10, chunks=lambda r: source, convert=convert, audit=audit,
            policy=policy, what="A point", also=also,
        ):  # fmt: skip
            rows.extend(part["t"])

    return read, rows, audit, also, source


UNDER = {"rows_outside_interval": 1, "rows_yielded": 0}


@pytest.mark.parametrize("policy", ["fail", "skip_and_report"])
@pytest.mark.parametrize(
    "report",
    [
        UNDER,  # the reviewed case
        {"rows_yielded": 2},
        {"rows_yielded": 2, "rows_read": 2},
        {"rows_read": 0, "rows_yielded": 0},
        {"rows_read": 2, "rows_without_time": 1},
        {"rows_without_time": 1},
        {"rows_without_time": -1, "rows_outside_interval": 1},
        {"rows_yielded": True},
        {"rows_yielded": 1.0},
        {"rows_yielded": None},
        {"something": 1},
        {"flag": 2},
    ],
)
def test_counts_that_differ_from_the_rows_are_fatal(tmp_path, policy, report):
    report = {"flag": 0, **report}
    read, rows, audit, also, source = counted_read(
        tmp_path,
        [([1.0], report), ValueError("cannot be parsed")],
        policy=policy,
        more={"flag": 0},
    )
    with pytest.raises(source_files.RowAccountingError):
        read()
    assert rows == [] and source.closed
    (entry,) = audit.files
    assert entry["read_state"] == "accounting_failed"
    assert entry["error_type"] == "RowAccountingError"
    assert audit.rows == also == ReadAudit() and entry["rows_read"] == 0


def test_errors_that_cancel_out_over_chunks_are_found_at_the_first(tmp_path):
    more = {"rows_yielded": 2, "rows_read": 2}
    read, rows, audit, also, source = counted_read(
        tmp_path, [([1.0], {}), ([2.0], UNDER), ([3.0], more)]
    )
    with pytest.raises(source_files.RowAccountingError):
        read()
    assert rows == [1] and audit.rows.rows_yielded == also.rows_yielded == 1
    assert source.closed and audit.files[0]["read_state"] == "accounting_failed"


def test_a_missing_count_is_fatal():
    whole = {"rows_read": 1, "rows_without_time": 0, "rows_outside_interval": 0,
             "rows_yielded": 1}  # fmt: skip
    assert source_files.check_counts(whole, 1, 1, ()) == whole
    for name in whole:
        less = {k: v for k, v in whole.items() if k != name}
        with pytest.raises(source_files.RowAccountingError, match="missing"):
            source_files.check_counts(less, 1, 1, ())
    for report in (None, whole):
        with pytest.raises(source_files.RowAccountingError, match="missing"):
            source_files.check_counts(report, 1, 1, ("flag",))


def test_empty_chunks_and_a_late_failure_with_right_counts(tmp_path):
    read, rows, audit, also, _ = counted_read(tmp_path, [([], {}), ([1.0], {})])
    read()
    assert rows == [1] and audit.files[0]["read_state"] == "read"
    assert audit.rows == also and also.rows_yielded == 1
    # An empty chunk delivers nothing: the file can still be left out whole.
    read, rows, audit, *_ = counted_read(
        tmp_path, [([], {}), ([50.0], {}), ValueError("bad")]
    )
    read()
    assert rows == [] and audit.files[0]["read_state"] == "unreadable"
    read, rows, audit, also, source = counted_read(
        tmp_path, [([1.0], {}), ([], {}), ValueError("bad")]
    )
    with pytest.raises(SourceReadError):
        read()
    assert rows == [1] and also.rows_yielded == 1 and source.closed


OWNER = {
    "study_id": "s",
    "participant_id": "001",
    "source_participant_id": "NA",
    "episode_id": "e",
}


class OneEpisode:
    def __init__(self, *chunks, episode=OWNER, study="s"):
        self.chunks, self.closed = chunks, False
        self.adapter = SimpleNamespace(study_id=study)
        self._episode = pd.Series(episode, dtype=object)

    def episode(self, episode_id):
        return self._episode

    def iter_stream(self, stream, *, episode_id, chunksize):
        try:
            yield from self.chunks
        finally:
            self.closed = True


def owned(n=3, **columns):
    return pd.DataFrame({k: objects(*[v] * n) for k, v in OWNER.items()} | columns)


@pytest.mark.parametrize("column", list(OWNER))
@pytest.mark.parametrize("wrong", [None, np.nan, pd.NA, "other", "nan", "None"])
@pytest.mark.parametrize("kind", [object, "category", "string"])
def test_one_row_of_no_or_another_owner_refuses_the_chunk(column, wrong, kind):
    for place in range(3):
        words = [OWNER[column]] * 3
        words[place] = wrong
        bad = owned(**{column: pd.Series(objects(*words)).astype(kind)})
        reader = OneEpisode(owned(), bad, owned())
        got = []
        with pytest.raises(RuntimeError, match=column) as caught:
            got.extend(owned_chunks(reader, "x", "e", chunk_rows=3))
        assert len(got) == 1 and reader.closed
        assert "001" not in str(caught.value) and "other" not in str(caught.value)
        assert not checkpoints.belongs_to(bad, OWNER)


def test_literal_ids_and_the_adapters_study_are_kept():
    reader = OneEpisode(owned())
    (chunk,) = owned_chunks(reader, "x", "e", chunk_rows=3)
    assert chunk["source_participant_id"].tolist() == ["NA"] * 3
    without = {k: v for k, v in OWNER.items() if k != "study_id"}
    assert len(list(owned_chunks(OneEpisode(owned(), episode=without), "x", "e",
                                 chunk_rows=3))) == 1  # fmt: skip
    for reader in (
        OneEpisode(owned(), episode=without, study="t"),
        OneEpisode(owned(), episode=without, study=None),
        OneEpisode(owned(), episode={**OWNER, "participant_id": None}),
        *(OneEpisode(owned().drop(columns=c)) for c in OWNER),
    ):
        with pytest.raises(RuntimeError):
            list(owned_chunks(reader, "x", "e", chunk_rows=3))
    assert checkpoints.belongs_to(owned(), OWNER)
    assert checkpoints.belongs_to(owned()[:0], OWNER)
    assert not checkpoints.belongs_to(owned()[:0].drop(columns="study_id"), OWNER)
    devices = owned(device_id=["d", "d", None])
    assert not checkpoints.belongs_to(devices, OWNER, {"d"})
    assert not checkpoints.belongs_to(owned(), OWNER, {"d"})
    assert checkpoints.belongs_to(devices[:2], OWNER, {"d", "e"})


def test_a_short_or_unreadable_source_is_never_an_empty_one(tmp_path):
    good = pd.DataFrame({"when": [1, 2, 3], "level": 0.0})
    files = point_files(tmp_path, {"p_A_1.csv": good, "p_A_2.csv": "x\n1\n"})
    records = build_source_manifest(POINTS, files)
    with pytest.raises(OSError):
        read_points(records, 0, 10, 2)
    rows, audit, _ = read_points(records, 0, 10, 2, policy="skip_and_report")
    assert len(rows) == 3
    assert [f["read_state"] for f in audit.files] == ["read", "unreadable"]
    cut = RawAccess(
        open_source=lambda p: nullcontext(BytesIO(Path(p).read_bytes()[:-4]))
    )
    for policy in ("fail", "skip_and_report"):  # no policy skips a loss in transit
        with pytest.raises(SourceReadError):
            read_points(records[:1], 0, 10, 2, cut, policy)
    with pytest.raises(RawReadNotAllowed):
        read_points(records[:1], 0, 10, 2, RawAccess(allow_reads=False))


# Checkpoints and publication ------------------------------------------------------


class TextStore(checkpoints.CheckedProductStore):
    """The smallest store: plain Parquet with the footer in the attributes."""

    bytes_per_row = 100

    def write_table(self, table, path, name, footer):
        table = table.copy()
        table.attrs = {**footer, "schema_version": self.schema_version(name)}
        table.to_parquet(path)

    def read_table(self, path):
        table = pd.read_parquet(path)
        return table, dict(table.attrs)

    def schema_version(self, name):
        return "1"

    def code_version(self):
        return "c1"


def test_a_saved_stage_is_reused_only_when_everything_matches(tmp_path):
    keys = checkpoints.StageKeys(
        {"unit": "u", "schema": "1"}, {"a": "code-a", "b": "b"}
    )
    store, table = TextStore(tmp_path), pd.DataFrame({"study_id": ["s"], "v": [0.0]})
    first = keys.record("one", "a", inputs=[1])
    store.save("one", "u", first, {"t": table}, run_id="r", identity=NO_KEYS)
    assert store.load("one", "u", first, identity=NO_KEYS)["t"]["v"].tolist() == [0.0]
    for other in (
        keys.record("one", "a", inputs=[2]),
        keys.record("one", "b", inputs=[1]),
        checkpoints.StageKeys({"unit": "u", "schema": "2"}, keys.code).record(
            "one", "a", inputs=[1]
        ),
    ):
        assert store.load("one", "u", other) is None
    assert store.load("one", "u", first, identity={"study_id": "x"}) is None
    with pytest.raises(RuntimeError, match="another identity"):
        store.save("one", "u", first, {"t": table}, identity={"study_id": "x"})
    path = store.folder("one", "u") / "t.parquet"
    path.write_bytes(path.read_bytes()[:-1])
    assert store.load("one", "u", first) is None
    with pytest.raises(ValueError, match="repeats"):
        keys.record("one", "a", unit="v")


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda t: t.assign(study_id=["s", None]),
        lambda t: t.assign(study_id=["s", "x"]),
        lambda t: t.drop(columns="study_id"),
        lambda t: t.assign(device_id=[None, "d"]),
    ],
)
def test_a_saved_table_with_a_lost_owner_is_not_reused(tmp_path, corrupt):
    class Owned(TextStore):
        def owner_columns(self, name):
            return ("device_id",)

    store, deps = Owned(tmp_path), {"a": 1}
    table = pd.DataFrame({"study_id": ["s", "s"], "device_id": ["d", "NA"], "v": 0.0})
    store.save("one", "u", deps, {"t": table}, run_id="r", identity=NO_KEYS)
    assert store.load("one", "u", deps, identity=NO_KEYS) is not None
    with pytest.raises(RuntimeError, match="another identity"):
        store.save("two", "u", deps, {"t": corrupt(table)}, identity=NO_KEYS)
    # Written past the checks, with a record that fits the file.
    folder = store.folder("one", "u")
    footer = pd.read_parquet(folder / "t.parquet").attrs
    bad = corrupt(table)
    bad.attrs = footer
    bad.to_parquet(folder / "t.parquet")
    record = json.loads((folder / "record.json").read_text())
    record["tables"]["t"]["sha256"] = checkpoints.sha256_file(folder / "t.parquet")
    (folder / "record.json").write_text(json.dumps(record))
    assert store.load("one", "u", deps, identity=NO_KEYS) is None


def test_two_code_files_of_one_name_are_refused(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "x.py").write_text(folder)
    with pytest.raises(ValueError):
        checkpoints.stage_code_digest([tmp_path / "a/x.py", tmp_path / "b/x.py"])


def test_a_failed_switch_keeps_the_published_result(tmp_path):
    def publish(text, switch=publication.point):
        attempt = publication.Attempt(tmp_path, {}, names=("r",), keep=2, switch=switch)
        (attempt.folder / "r").write_text(text)
        attempt.discard_parts()
        attempt.publish()

    def broken(link, target):
        raise OSError("disk")

    for text in ("1", "2", "3"):
        publish(text)
    assert (tmp_path / "r").read_text() == "3"
    assert len(list((tmp_path / "generations").iterdir())) == 2
    with pytest.raises(OSError):
        publish("4", broken)
    assert (tmp_path / "r").read_text() == "3"
    notes = [json.loads(p.read_text()) for p in (tmp_path / "attempts").glob("*.json")]
    assert len(notes) == 4


NAMES = ("tables", "links", "run.json")


def attempt_of(root, text, names=NAMES, switch=publication.point, keep=2):
    attempt = publication.Attempt(root, {}, names=names, keep=keep, switch=switch)
    for name in names:
        if "." in name or name in ("summary", "more"):
            (attempt.folder / name).write_text(text)
        else:
            (attempt.folder / name).mkdir()
            (attempt.folder / name / "t").write_text(text)
    attempt.discard_parts()
    return attempt


def seen_by_a_reader(root):
    """Content of every public name, links and their targets included."""
    out = {}
    for path in sorted(root.iterdir()):
        if path.name in ("attempts", "generations", "legacy"):
            continue
        out[path.name] = (
            os.readlink(path) if path.is_symlink() else None,
            {
                str(p.relative_to(path)): p.read_text()
                for p in sorted(path.rglob("*"))
                if p.is_file()
            }
            if path.is_dir()
            else path.read_text()
            if path.exists()
            else None,
        )
    return out


def generations(root):
    folder = root / "generations"
    return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def failing_at(name, after=False):
    """A switch that fails at one link, before or after moving it."""

    def switch(link, target):
        if after or link.name != name:
            publication.point(link, target)
        if link.name == name:
            raise OSError("disk")

    return switch


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("where", ["more", "published"])
def test_a_new_name_that_cannot_be_linked_publishes_nothing(tmp_path, where, after):
    attempt_of(tmp_path, "old", ("summary",)).publish()
    before, kept = seen_by_a_reader(tmp_path), generations(tmp_path)
    names = ("summary", "more")
    attempt = attempt_of(tmp_path, "new", names, failing_at(where, after))
    with pytest.raises(OSError, match="disk"):
        attempt.publish()
    assert seen_by_a_reader(tmp_path) == before and generations(tmp_path) == kept
    assert not attempt.published and attempt.problems == []
    assert attempt.folder == tmp_path / "attempts" / attempt.id
    assert (attempt.folder / "summary").read_text() == "new"  # kept as evidence
    attempt._switch = publication.point
    attempt.publish()  # the same attempt can be tried again
    assert (tmp_path / "summary").read_text() == (tmp_path / "more").read_text()
    assert (tmp_path / "more").read_text() == "new"


@pytest.mark.parametrize("damage", ["missing", "elsewhere", "file"])
@pytest.mark.parametrize("fails", ["links", "published", None])
def test_a_damaged_link_is_repaired_or_left_as_it_was(tmp_path, damage, fails):
    attempt_of(tmp_path, "old").publish()
    link = tmp_path / "links"
    link.unlink()
    if damage == "elsewhere":
        (tmp_path / "legacy").mkdir()
        link.symlink_to("legacy")
    elif damage == "file":
        link.write_text("someone's own")
    before, kept = seen_by_a_reader(tmp_path), generations(tmp_path)
    attempt = attempt_of(
        tmp_path, "new", switch=failing_at(fails) if fails else publication.point
    )
    if fails:
        with pytest.raises(OSError, match="disk"):
            attempt.publish()
        assert seen_by_a_reader(tmp_path) == before and generations(tmp_path) == kept
        assert not list(tmp_path.glob("legacy/*")) and attempt.problems == []
        return
    attempt.publish()
    assert os.readlink(link) == "published/links"
    assert (link / "t").read_text() == (tmp_path / "run.json").read_text() == "new"
    if damage == "file":
        (own,) = (tmp_path / "legacy").iterdir()
        assert own.read_text() == "someone's own"


@pytest.mark.parametrize("fails", [*NAMES, "published", "decision", None])
def test_results_without_generations_stay_readable_until_the_switch(tmp_path, fails):
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / "t").write_text("earlier")
    (tmp_path / "run.json").write_text("earlier")
    before, during = seen_by_a_reader(tmp_path), []

    class Deciding:
        def __enter__(self):
            during.append(
                [(tmp_path / n).read_text() for n in ("tables/t", "run.json")]
            )
            if fails == "decision":
                raise MemoryBreachError("full")

        def __exit__(self, *_):
            pass

    switch = failing_at(fails) if fails else publication.point
    attempt = attempt_of(tmp_path, "new", switch=switch)
    if fails:
        with pytest.raises((OSError, MemoryBreachError)):
            attempt.publish(Deciding)
        assert seen_by_a_reader(tmp_path) == before and attempt.problems == []
        assert not (tmp_path / "legacy").exists() and generations(tmp_path) == []
    else:
        attempt.publish(Deciding)
        assert (tmp_path / "tables" / "t").read_text() == "new"
        aside = {p.name.split(".", 1)[1]: p for p in (tmp_path / "legacy").iterdir()}
        assert aside["run.json"].read_text() == "earlier"
        assert (aside["tables"] / "t").read_text() == "earlier"
        assert generations(tmp_path) == [attempt.id]  # nothing temporary is left
    if fails in (None, "published", "decision"):
        assert during == ([["earlier", "earlier"]] if during else [])
        assert bool(during)


def legacy_results(root):
    for name in ("tables", "links"):
        (root / name).mkdir(parents=True)
        (root / name / "t").write_text("old")
    (root / "run.json").write_text("old")


PUBLIC = ("tables/t", "links/t", "run.json")


class Watch:
    """Reads the public paths before and after every change of a name."""

    CALLS = ("replace", "rename", "link", "symlink", "unlink", "rmdir")

    def __init__(self, root, patch, paths=PUBLIC):
        self.root, self.paths, self.seen, self.n = root, paths, [], 0
        self.stop_at = None  # this change is interrupted, before it happens
        self.on = True
        for name in self.CALLS:
            patch.setattr(publication.os, name, self.around(getattr(os, name)))
        patch.setattr(publication, "exchange", self.around(publication.exchange))
        rmtree = self.around(publication.shutil.rmtree)
        patch.setattr(publication.shutil, "rmtree", rmtree)

    def look(self):
        self.seen.append(tuple((self.root / p).read_text() for p in self.paths))

    def around(self, real):
        def call(*args, **kwargs):
            if not self.on:
                return real(*args, **kwargs)
            self.on = False  # one change, whatever it is made of
            try:
                self.look()
                self.n += 1
                if self.n == self.stop_at:
                    raise KeyboardInterrupt
                out = real(*args, **kwargs)
                self.look()
                return out
            finally:
                self.on = True

        return call


OLD, NEW = ("old",) * 3, ("new",) * 3


def layout_of(root):
    """Every public entry: what it is, and what it holds."""
    return {
        p.name: (p.is_symlink(), p.is_dir())
        for p in root.iterdir()
        if p.name != "generations"  # may stay behind, empty
    }, seen_by_a_reader(root)


def test_old_folders_are_readable_at_every_step(tmp_path, monkeypatch):
    legacy_results(tmp_path)
    attempt = attempt_of(tmp_path, "new")
    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch)
        attempt.publish()
    assert watch.n > 10 and set(watch.seen) == {OLD, NEW}  # nothing in between
    assert watch.seen == sorted(watch.seen, reverse=True)  # old, then new
    assert tuple((tmp_path / p).read_text() for p in PUBLIC) == NEW
    for name in NAMES:
        assert os.readlink(tmp_path / name) == f"published/{name}"
    kept = {p.name.split(".", 1)[1]: p for p in (tmp_path / "legacy").iterdir()}
    assert set(kept) == set(NAMES) and not any(p.is_symlink() for p in kept.values())
    assert (kept["tables"] / "t").read_text() == kept["run.json"].read_text() == "old"
    assert generations(tmp_path) == [attempt.id] and attempt.problems == []


def test_a_migration_interrupted_anywhere_is_undone_in_sight_of_readers(
    tmp_path, monkeypatch
):
    with monkeypatch.context() as patch:
        legacy_results(tmp_path / "count")
        attempt = attempt_of(tmp_path / "count", "new")
        watch = Watch(tmp_path / "count", patch)
        attempt.publish()
        before_switch = watch.seen.index(NEW) // 2 + 1
    assert before_switch > 10
    for step in range(1, before_switch + 1):
        root = tmp_path / str(step)
        legacy_results(root)
        attempt = attempt_of(root, "new")
        before = layout_of(root)
        with monkeypatch.context() as patch:
            watch = Watch(root, patch)
            watch.stop_at = step
            with pytest.raises(KeyboardInterrupt):
                attempt.publish()
        assert set(watch.seen) == {OLD}, step
        assert layout_of(root) == before, step
        assert attempt.problems == [] and not attempt.published
        assert attempt.folder == root / "attempts" / attempt.id
        assert not (root / "legacy").exists() and generations(root) == []
        attempt.publish()  # and it can be tried again
        assert tuple((root / p).read_text() for p in PUBLIC) == NEW


def test_the_switch_itself_can_fail_after_it_was_made(tmp_path, monkeypatch):
    legacy_results(tmp_path)
    before = seen_by_a_reader(tmp_path)
    attempt = attempt_of(tmp_path, "new", switch=failing_at("published", after=True))
    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch)
        with pytest.raises(OSError, match="disk"):
            attempt.publish()
    assert set(watch.seen) == {OLD, NEW} and watch.seen[-1] == OLD
    assert seen_by_a_reader(tmp_path) == before


@pytest.mark.parametrize("where", ["probe", "tables"])
@pytest.mark.parametrize("prior", [False, True])
def test_without_an_atomic_exchange_nothing_is_moved(
    tmp_path, monkeypatch, where, prior
):
    if prior:  # a published result, with one name that became a folder again
        attempt_of(tmp_path, "old").publish()
        (tmp_path / "tables").unlink()
        (tmp_path / "tables").mkdir()
        (tmp_path / "tables" / "t").write_text("old")
    else:
        legacy_results(tmp_path)
    attempt = attempt_of(tmp_path, "new")
    before = layout_of(tmp_path)
    real, asked = publication.exchange, []

    def unsupported(one, other):
        asked.append(one.name)
        if where == "probe" or one.name == "tables":
            raise OSError(publication.errno.ENOTSUP, "no")
        real(one, other)

    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch)
        patch.setattr(publication, "exchange", unsupported)
        with pytest.raises(publication.UnsafeMigrationError) as caught:
            attempt.publish()
        assert set(watch.seen) <= {OLD}
        text = str(caught.value)
        assert "move these folders" in text and str(tmp_path) not in text
        assert layout_of(tmp_path) == before and not (tmp_path / "legacy").exists()
        assert "tables" not in asked if where == "probe" else asked[-1] == "tables"
    # Ordinary publication needs no exchange.
    monkeypatch.setattr(publication, "exchange", unsupported)
    other = tmp_path / "other"
    for text in ("1", "2"):
        attempt_of(other, text).publish()
    assert (other / "tables" / "t").read_text() == "2"


def test_a_folder_back_in_place_of_a_link_stays_readable(tmp_path, monkeypatch):
    attempt_of(tmp_path, "old", ("tables",)).publish()
    for name in ("links",):  # a new name, that so far was a folder of its own
        (tmp_path / name).mkdir()
        (tmp_path / name / "t").write_text("old")
    (tmp_path / "run.json").write_text("old")
    attempt = attempt_of(tmp_path, "new")
    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch)
        attempt.publish()
    assert set(watch.seen) == {OLD, NEW}


# A published result, and beside it a real entry where a link should be: both
# have their own content, under two paths each.
BOTH = (*PUBLIC, *(f"published/{p}" for p in PUBLIC))
MIXED = {
    "one folder": ("tables",),
    "two folders": ("tables", "links"),
    "a file": ("run.json",),
    "everything": NAMES,
}


def mixed_layout(root, names, text="mine"):
    attempt_of(root, "old").publish()
    for name in names:
        (root / name).unlink()
        if "." in name:
            (root / name).write_text(text)
        else:
            (root / name).mkdir()
            (root / name / "t").write_text(text)
    own = [text if p.split("/")[0] in names else "old" for p in PUBLIC]
    return (*own, "old", "old", "old")


def read_both(root):
    return tuple((root / p).read_text() for p in BOTH)


@pytest.mark.parametrize("text", ["old", "mine"])
@pytest.mark.parametrize("names", MIXED.values(), ids=MIXED)
def test_both_copies_of_a_mixed_layout_are_readable_until_the_switch(
    tmp_path, monkeypatch, names, text
):
    before = mixed_layout(tmp_path, names, text)
    (earlier,) = generations(tmp_path)
    assert read_both(tmp_path) == before
    attempt = attempt_of(tmp_path, "new")
    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch, BOTH)
        attempt.publish()
    switched = watch.seen.index(("new",) * 6)
    assert switched > 10 and set(watch.seen[:switched]) == {before}
    assert set(watch.seen[switched:]) == {("new",) * 6}
    for name in NAMES:
        assert os.readlink(tmp_path / name) == f"published/{name}"
    kept = {p.name.split(".", 1)[1]: p for p in (tmp_path / "legacy").iterdir()}
    assert set(kept) == set(names)
    for place in kept.values():
        assert (place / "t" if place.is_dir() else place).read_text() == text
    # The generation before is whole and kept; nothing temporary is left.
    assert generations(tmp_path) == sorted([earlier, attempt.id])
    old = tmp_path / "generations" / earlier
    assert {(old / p).read_text() for p in PUBLIC} == {"old"}
    assert sorted(p.name for p in attempt.folder.iterdir()) == sorted(NAMES)
    assert attempt.problems == []
    attempt_of(tmp_path, "next").publish()  # and it is an ordinary folder again
    assert read_both(tmp_path) == ("next",) * 6 and len(generations(tmp_path)) == 2


@pytest.mark.parametrize("names", MIXED.values(), ids=MIXED)
def test_a_mixed_layout_interrupted_anywhere_is_as_it_was(tmp_path, monkeypatch, names):
    mixed_layout(tmp_path / "count", names)
    attempt = attempt_of(tmp_path / "count", "new")
    with monkeypatch.context() as patch:
        watch = Watch(tmp_path / "count", patch, BOTH)
        attempt.publish()
        steps = watch.seen.index(("new",) * 6) // 2 + 1
    for step in range(1, steps + 1):
        root = tmp_path / str(step)
        contents = mixed_layout(root, names)
        attempt = attempt_of(root, "new")
        before, kept = layout_of(root), generations(root)
        with monkeypatch.context() as patch:
            watch = Watch(root, patch, BOTH)
            watch.stop_at = step
            with pytest.raises(KeyboardInterrupt):
                attempt.publish()
        assert set(watch.seen) == {contents}, step
        assert layout_of(root) == before and generations(root) == kept, step
        assert attempt.problems == [] and not attempt.published
        assert not (root / "legacy").exists()
        assert attempt.folder == root / "attempts" / attempt.id
        assert sorted(p.name for p in attempt.folder.iterdir()) == sorted(NAMES)
        attempt.publish()
        assert read_both(root) == ("new",) * 6 and attempt.problems == []


class Refusing:
    def __enter__(self):
        raise MemoryBreachError("full")

    def __exit__(self, *_):
        pass


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("where", ["tables", "links", "published", "decision"])
def test_a_mixed_layout_survives_a_failed_link_switch_or_memory_check(
    tmp_path, monkeypatch, where, after
):
    contents = mixed_layout(tmp_path, ("tables", "links"))
    before, kept = layout_of(tmp_path), generations(tmp_path)
    attempt = attempt_of(tmp_path, "new", switch=failing_at(where, after))
    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch, BOTH)
        with pytest.raises((OSError, MemoryBreachError)):
            attempt.publish(Refusing if where == "decision" else nullcontext)
    new = {("new",) * 6} if where == "published" and after else set()
    assert set(watch.seen) == {contents} | new and watch.seen[-1] == contents
    assert layout_of(tmp_path) == before and generations(tmp_path) == kept
    assert attempt.problems == [] and not (tmp_path / "legacy").exists()
    attempt._switch = publication.point
    attempt.publish()
    assert read_both(tmp_path) == ("new",) * 6


@pytest.mark.parametrize("where", ["probe", "tables", "links"])
def test_a_mixed_layout_without_an_exchange_is_refused_with_both_copies(
    tmp_path, monkeypatch, where
):
    contents = mixed_layout(tmp_path, ("tables", "links"))
    before, kept = layout_of(tmp_path), generations(tmp_path)
    attempt, real = attempt_of(tmp_path, "new"), publication.exchange

    def unsupported(one, other):
        if where == "probe" or one.name == where:
            raise OSError(publication.errno.ENOTSUP, "no")
        real(one, other)

    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch, BOTH)
        patch.setattr(publication, "exchange", unsupported)
        with pytest.raises(publication.UnsafeMigrationError, match="move these") as e:
            attempt.publish()
    assert str(tmp_path) not in str(e.value) and attempt.id not in str(e.value)
    assert set(watch.seen) == {contents}
    assert layout_of(tmp_path) == before and generations(tmp_path) == kept


def test_a_mixed_layout_whose_undoing_fails_stays_readable_and_is_repaired(
    tmp_path, monkeypatch
):
    contents = mixed_layout(tmp_path, ("tables", "links"))
    attempt = attempt_of(tmp_path, "new", switch=failing_at("published"))
    real, calls = publication.exchange, []

    def once(one, other):
        calls.append(one.name)
        if calls.count("tables") == 2:  # the way back
            raise PermissionError("no")
        real(one, other)

    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch, BOTH)
        patch.setattr(publication, "exchange", once)
        with pytest.raises(OSError, match="disk"):
            attempt.publish()
    assert set(watch.seen) == {contents}
    assert attempt.problems == ["undoing: PermissionError"]
    again = attempt_of(tmp_path, "new")
    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch, BOTH)
        again.publish()
    assert set(watch.seen) == {contents, ("new",) * 6} and again.problems == []


def test_links_that_cannot_be_shortened_lead_to_the_new_result(tmp_path, monkeypatch):
    mixed_layout(tmp_path, ("tables",))

    def switch(link, target):
        if link.name == "tables" and target == "published/tables":
            raise PermissionError("/secret")
        publication.point(link, target)

    attempt = attempt_of(tmp_path, "new", switch=switch)
    attempt.publish()  # the result is public by then
    assert attempt.published and attempt.problems == ["link: PermissionError"]
    assert read_both(tmp_path) == ("new",) * 6
    following = attempt_of(tmp_path, "next")
    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch, BOTH)
        following.publish()
    assert set(watch.seen) == {("new",) * 6, ("next",) * 6}
    assert os.readlink(tmp_path / "tables") == "published/tables"
    assert following.problems == []


def test_an_undoing_that_fails_leaves_the_old_results_readable(tmp_path, monkeypatch):
    legacy_results(tmp_path)
    attempt = attempt_of(tmp_path, "new", switch=failing_at("published"))
    real, calls = publication.exchange, []

    def once(one, other):
        calls.append(one.name)
        if calls.count("tables") == 2:  # the way back
            raise PermissionError("no")
        real(one, other)

    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch)
        patch.setattr(publication, "exchange", once)
        with pytest.raises(OSError, match="disk"):
            attempt.publish()
    assert set(watch.seen) == {OLD}
    assert attempt.problems == ["undoing: PermissionError"]
    assert tuple((tmp_path / p).read_text() for p in PUBLIC) == OLD
    with monkeypatch.context() as patch:
        watch = Watch(tmp_path, patch)
        again = attempt_of(tmp_path, "new")
        again.publish()
    assert set(watch.seen) == {OLD, NEW} and again.problems == []


def test_a_failed_first_publication_shows_nothing(tmp_path):
    for fails in (*NAMES, "published"):
        with pytest.raises(OSError, match="disk"):
            attempt_of(tmp_path, "new", switch=failing_at(fails)).publish()
        assert seen_by_a_reader(tmp_path) == {} and generations(tmp_path) == []
    incomplete = attempt_of(tmp_path, "new")
    (incomplete.folder / "run.json").unlink()
    with pytest.raises(RuntimeError, match="complete result"):
        incomplete.publish()
    assert seen_by_a_reader(tmp_path) == {} and incomplete.folder.exists()


def test_a_failed_move_or_interruption_restores_everything(tmp_path, monkeypatch):
    attempt_of(tmp_path, "old").publish()
    before, kept = seen_by_a_reader(tmp_path), generations(tmp_path)
    attempt = attempt_of(tmp_path, "new")
    with monkeypatch.context() as patch:
        patch.setattr(
            publication.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("x"))
        )
        with pytest.raises(OSError):
            attempt.publish()
    assert seen_by_a_reader(tmp_path) == before and generations(tmp_path) == kept

    def interrupted(link, target):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        attempt_of(tmp_path, "new", switch=interrupted).publish()
    assert seen_by_a_reader(tmp_path) == before and generations(tmp_path) == kept


def test_cleaning_up_can_fail_without_undoing_the_publication(tmp_path, monkeypatch):
    ids = []
    for text in ("1", "2"):
        ids.append(attempt_of(tmp_path, text))
        ids[-1].publish()
    reader = (tmp_path / "tables").resolve()  # opened before the switch
    third = attempt_of(tmp_path, "3")
    with monkeypatch.context() as patch:
        patch.setattr(
            publication.shutil,
            "rmtree",
            lambda *a, **k: (_ for _ in ()).throw(PermissionError("/secret")),
        )
        third.publish()
    assert third.published and third.problems == ["old generation: PermissionError"]
    assert (tmp_path / "tables" / "t").read_text() == "3"
    os.utime(tmp_path / "generations" / third.id, ns=(1, 1))  # looks the oldest
    fourth = attempt_of(tmp_path, "4", keep=3)
    fourth.publish()  # removes what was left, and never the last two
    assert fourth.problems == [] and (reader / "t").read_text() == "2"
    assert generations(tmp_path) == sorted([ids[1].id, third.id, fourth.id])
    only = attempt_of(tmp_path, "5", keep=1)
    only.publish()
    assert generations(tmp_path) == [only.id]


# Memory and workers ---------------------------------------------------------------


def test_the_limit_is_at_most_half_of_the_memory():
    assert memory.memory_limit_bytes(0.5, 1000) == 500
    assert memory.memory_limit_bytes(0.1, 1000) == 100
    for wrong in (0.51, 0, -1):
        with pytest.raises(ValueError):
            memory.memory_limit_bytes(wrong, 1000)


def refuse(*args, **kwargs):
    raise PermissionError("denied")


def listing(*lines):
    return lambda *a, **k: SimpleNamespace(stdout="\n".join(lines))


def test_nothing_stands_in_for_a_tree_that_cannot_be_measured(monkeypatch):
    monkeypatch.setattr(memory, "peak_rss_bytes", lambda: 999)
    monkeypatch.setattr(memory.sys, "platform", "darwin")
    monkeypatch.setattr(memory, "_tree_rss_darwin", refuse)
    me = os.getpid()
    monkeypatch.setattr(memory.subprocess, "run", listing(f"{me} 1 7 S", "9 1 5 S"))
    assert memory.tree_rss_bytes() == 7 * 1024  # a reliable other way is used
    assert memory.tree_rss_bytes(9) == 5 * 1024
    for run in (
        refuse,
        lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("ps", 1)),
        lambda *a, **k: (_ for _ in ()).throw(subprocess.CalledProcessError(1, "ps")),
        listing(""),
        listing("8 1 5 S"),  # the process itself is not listed
        listing(f"{me} 1 7 S", "9 1 5 S", f"10 {me} -"),  # a line is cut
        listing(f"{me} 1 7 S", "9 1 5 S", f"10 {me} 0 S", "11 9 0 S"),  # a child hidden
        listing(f"{me} 1 0 S", "9 1 0 S"),
        listing(f"{me} 1 0 Z", "9 1 0 Z"),
    ):
        monkeypatch.setattr(memory.subprocess, "run", run)
        for pid in (None, 9):
            with pytest.raises(MemoryMeasurementError):
                memory.tree_rss_bytes(pid)
    # A child that has ended holds nothing: that is known, not guessed.
    monkeypatch.setattr(
        memory.subprocess, "run", listing(f"{me} 1 7 S", f"10 {me} 0 Z", "11 10 4 S")
    )
    assert memory.tree_rss_bytes() == 11 * 1024


class FakeCounters:
    """``libproc`` over a made-up tree: pid -> (bytes or errno, children)."""

    def __init__(self, tree, list_error=0):
        self.tree, self.list_error = tree, list_error

    def proc_pidinfo(self, pid, flavor, arg, info, size):
        held = self.tree[pid][0]
        if held < 0:
            memory.ctypes.set_errno(-held)
            return 0
        info._obj.resident_size = held
        return size

    def proc_listchildpids(self, pid, found, size):
        if self.list_error:
            memory.ctypes.set_errno(self.list_error)
            return 0
        kids = self.tree[pid][1][: len(found)]
        found[: len(kids)] = kids
        return len(kids)


def test_a_child_that_ended_is_told_from_one_that_is_hidden(monkeypatch):
    gone, denied = -memory.errno.ESRCH, -memory.errno.EPERM

    def measured(tree, **more):
        fake = FakeCounters(tree, **more)
        monkeypatch.setattr(memory.ctypes, "CDLL", lambda *a, **k: fake)
        return memory._tree_rss_darwin(1)

    assert measured({1: (5, [2, 3]), 2: (gone, []), 3: (6, [])}) == 11
    many = list(range(2, 3000))  # more children than one call returns
    assert measured({1: (5, many), **{k: (1, []) for k in many}}) == 5 + len(many)
    for tree in (
        {1: (denied, [])},
        {1: (gone, [])},
        {1: (5, [2]), 2: (denied, [])},
        {1: (5, [2]), 2: (0, [])},
    ):
        with pytest.raises(OSError):
            measured(tree)
    with pytest.raises(OSError):
        measured({1: (5, [])}, list_error=memory.errno.EPERM)


def test_one_failed_measurement_ends_the_run():
    readings = [10, 20, refuse, 30, 200]

    def measure():
        item = readings.pop(0)
        return item() if callable(item) else item

    guard = MemoryGuard(100, measure=measure)
    with pytest.raises(MemoryBudgetError):
        guard.require(95, "a large step")  # refused in advance
    assert guard.failure is guard.breach is None
    guard.check("a step")
    with pytest.raises(MemoryMeasurementError):
        guard.sample()
    assert (guard.failure.stage, guard.failure.error_type) == (
        "a step",
        "PermissionError",
    )
    with pytest.raises(MemoryMeasurementError, match="a step"):  # reads 30 again
        guard.check("the next step")
    assert guard.breach is None and guard.peak_bytes == 30
    guard.stop_reason = "something later"
    assert guard.stop_reason == "memory could not be measured: a step"
    assert not issubclass(MemoryMeasurementError, MemoryBudgetError)
    guard.sample()  # above the limit: both facts are kept
    assert guard.breach.measured_bytes == 200 and guard.failure.stage == "a step"


def test_a_moment_without_measurement_in_the_sampler_stops_the_decision(monkeypatch):
    monkeypatch.setattr(PeakSampler, "INTERVAL_S", 0.005)
    main, failed = threading.current_thread(), threading.Event()

    def measure():
        if threading.current_thread() is not main and not failed.is_set():
            failed.set()
            raise MemoryMeasurementError("for a moment")
        return 10

    guard, decided = MemoryGuard(100, measure=measure), []
    sampler = PeakSampler(guard)
    with sampler:
        assert failed.wait(10)
        time.sleep(0.03)
        assert guard.sample() == 10  # it can be read again
        with pytest.raises(MemoryMeasurementError), guard.deciding("publishing"):
            decided.append(1)
    assert decided == [] and not sampler._thread.is_alive()
    with pytest.raises(MemoryMeasurementError), PeakSampler(MemoryGuard(1, refuse)):
        pytest.fail("a run began without a first reading")


# The child of the accelerometer test, with its block locked in memory: a system
# short of memory compresses idle pages, and the child would then hold less than
# it touched. It says whether locking worked. Where it is not allowed the block stays
# as it was touched, and the independent readings show what is resident.
LOCKED_CHILD = TREE_CHILD.replace(
    'print("ready", flush=True)',
    "import ctypes\n"
    "place = ctypes.addressof(ctypes.c_char.from_buffer(block))\n"
    "locked = ctypes.CDLL(None).mlock(\n"
    "    ctypes.c_void_p(place), ctypes.c_size_t(len(block)))\n"
    'print("ready", locked, flush=True)',
)

# A run of its own, so that nothing pytest allocates or gives back takes part. It
# publishes once, starts the background sampler and then one child. From the
# child's start to its end only the sampler reads memory, always with the real
# ``tree_rss_bytes``. The resident memory of the parent can change at any time, so a
# reading is compared only with others of the same moment: right before and right
# after it the sampler waits until the test has asked ``ps`` about each process.
SAMPLED_PARENT = """
import ctypes, json, mmap, os, select, subprocess, sys, threading, time
from pathlib import Path
from cortex2_engine.execution.memory import (
    MemoryBreachError, MemoryGuard, PeakSampler, memory_limit_bytes, tree_rss_bytes,
)
from cortex2_engine.io.publication import Attempt

child_code, root = sys.argv[1], Path(sys.argv[2])
room, given_back = int(sys.argv[3]), int(sys.argv[4])
seen, news, now = [], threading.Condition(), {"phase": "alone", "pid": None}
held = mmap.mmap(-1, given_back) if given_back else None
if held:  # Locked like the child's block: only pages that are resident come back.
    held.write(b"x" * given_back)
    view = ctypes.c_char.from_buffer(held)
    ctypes.CDLL(None).mlock(
        ctypes.c_void_p(ctypes.addressof(view)), ctypes.c_size_t(given_back))
    del view

def tell(**facts):
    os.write(1, json.dumps(facts).encode() + b"\\n")

def ask():
    tell(ask=now["phase"], child=now["pid"])
    if not select.select([0], [], [], 30)[0] or os.read(0, 16) != b"measured\\n":
        raise RuntimeError("Nobody measured.")

def measure():
    with news:  # The phase cannot change during a reading.
        name = threading.current_thread().name
        paired = name == "cortex2-memory-sampler" and now["phase"] in ("child", "gone")
        if paired:
            ask()
        begun = time.monotonic()
        total = tree_rss_bytes()
        ended = time.monotonic()
        if paired:
            ask()
        seen.append(dict(thread=name, phase=now["phase"], paired=paired,
                         total=total, begun=begun, ended=ended))
        news.notify_all()
    return total

def enter(phase):
    with news:
        now["phase"] = phase

def wait_for(more):
    with news:
        wanted = len(seen) + more
        if not news.wait_for(lambda: len(seen) >= wanted, timeout=60):
            sys.exit("The sampler gave no reading in time.")

def result(text):
    attempt = Attempt(root, {}, names=("r",), keep=2)
    (attempt.folder / "r").write_text(text)
    attempt.discard_parts()
    return attempt

result("earlier").publish()
limit = tree_rss_bytes() + room if room else memory_limit_bytes(0.5)
guard, child = MemoryGuard(limit, measure), None
try:
    with PeakSampler(guard) as sampler:
        enter("starting")
        child = subprocess.Popen(
            [sys.executable, "-c", child_code],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
        )
        if not select.select([child.stdout], [], [], 30)[0]:
            sys.exit("The child was not ready in time.")
        word, *locked = child.stdout.readline().split()
        if word != b"ready":
            sys.exit("The child stopped before it was ready.")
        now["pid"] = child.pid
        enter("child")
        wait_for(4)
        if held:
            with news:  # Between two readings.
                held.close()
        wait_for(4)
        enter("leaving")
        child.stdin.close()
        code = child.wait(timeout=10)
        enter("gone")
        wait_for(3)
        enter("deciding")
        with news:
            background, peak = len(seen), guard.peak_bytes
        try:
            result("later").publish(lambda: guard.deciding("publishing"))
            outcome = "published"
        except MemoryBreachError:
            outcome = "refused"
    tell(
        seen=seen, background=background, limit=limit, peak=peak,
        final_peak=guard.peak_bytes, locked=locked == [b"0"],
        breach=guard.breach and guard.breach.measured_bytes,
        failure=guard.failure and guard.failure.error_type,
        outcome=outcome, sampling=sampler._thread.is_alive(), child=code,
    )
finally:
    if child is not None:
        if child.poll() is None:
            child.kill()
        child.wait()
"""


def sampled_run(root, room=0, given_back=0):
    """What the sampler of such a run saw, and ``ps`` around each of its readings.

    Args:
        root: Where the run publishes.
        room: Limit above the parent's own memory; 0 for half of the physical memory.
        given_back: Bytes that the parent holds and returns while the child lives.
    """
    parent = subprocess.Popen(
        [sys.executable, "-c", SAMPLED_PARENT, LOCKED_CHILD]
        + [str(root), str(room), str(given_back)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
        start_new_session=True,
    )
    apart, child_pid = [], None
    try:
        while True:
            assert select.select([parent.stdout], [], [], 90)[0], "No answer in time."
            text = parent.stdout.readline()
            assert text, "The parent stopped early."
            facts = json.loads(text)
            if "ask" not in facts:
                break
            child_pid = facts["child"]
            pids = [parent.pid] + [child_pid] * (facts["ask"] == "child")
            begun = time.monotonic()
            found = separate_rss_bytes(*pids)
            ended = time.monotonic()
            assert all(ppid == parent.pid for ppid, _ in found[1:])
            rss = [size for _, size in found] + [0] * (2 - len(found))
            apart.append(
                SimpleNamespace(begun=begun, ended=ended, parent=rss[0], child=rss[1])
            )
            parent.stdin.write(b"measured\n")
        assert parent.wait(timeout=30) == 0
    finally:
        parent.stdin.close()
        if parent.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(parent.pid, signal.SIGKILL)  # the parent and its child
            parent.wait()
        parent.stdout.close()
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)  # ended and reaped
    run = SimpleNamespace(**facts)
    run.seen = [SimpleNamespace(**s) for s in run.seen]
    # Two answers of ``ps`` belong to every paired reading, in the order asked.
    paired = [s for s in run.seen if s.paired]
    assert len(apart) == 2 * len(paired)
    for reading, before, after in zip(paired, apart[::2], apart[1::2], strict=True):
        reading.before, reading.after = before, after
        assert before.ended <= reading.begun <= reading.ended <= after.begun
    return run


def check_bracketed(reading, total=None):
    """A total lies within what ``ps`` found right before and after it.

    Each process may have changed in between, by what the two answers differ. Beyond
    that the allowance is the one of ``check_tree_total``. Without a change this is
    that check.
    """
    total = reading.total if total is None else total
    parents = [reading.before.parent, reading.after.parent]
    children = [reading.before.child, reading.after.child]
    low, high = min(parents) + min(children), max(parents) + max(children)
    text = (
        f"{reading.phase}: parent {parents[0]:,} then {parents[1]:,}, child "
        f"{children[0]:,} then {children[1]:,}, measured total {total:,}, "
        f"{total - low:+,} and {total - high:+,} bytes from the sums, within "
        f"{(reading.after.ended - reading.before.begun) * 1000:.0f} ms"
    )
    if reading.phase == "child":
        assert min(children) >= CHILD_BYTES, f"The block is not resident: {text}"
        assert total - min(parents) > 110_000_000, f"The child is missing: {text}"
    allowed = TREE_ALLOWANCE_BYTES
    assert low - allowed <= total <= high + allowed, f"Wrong total: {text}"
    return text


def check_what_is_refused(reading):
    """What is allowed for this very reading hides no missing or doubled child.

    The worst cases are taken: without the child the largest parent, and with the
    child twice the smallest figures of both.
    """
    parents = [reading.before.parent, reading.after.parent]
    child = min(reading.before.child, reading.after.child)
    with pytest.raises(AssertionError, match="The child is missing"):
        check_bracketed(reading, max(parents))
    with pytest.raises(AssertionError, match="Wrong total"):
        check_bracketed(reading, min(parents) + 2 * child)


@pytest.mark.parametrize(
    ("parents", "child", "total"),
    [
        ((100_450_304, 100_450_304), 132_579_328, 233_029_632),
        # Read under memory pressure: 21 MiB went between the two answers of ``ps``.
        ((66_912_256, 44_990_464), 127_614_976, 172_441_600),
        ((112_082_944, 87_392_256), 133_070_848, 220_577_792),
        ((44_990_464, 66_912_256), 127_614_976, 194_527_232),
    ],
)
def test_a_parent_that_changes_during_a_reading_hides_no_child(parents, child, total):
    before, after = (
        SimpleNamespace(begun=0.0, ended=0.0, parent=p, child=child) for p in parents
    )
    reading = SimpleNamespace(phase="child", total=total, before=before, after=after)
    check_bracketed(reading)
    check_what_is_refused(reading)
    for wrong in (-TREE_ALLOWANCE_BYTES - 1, TREE_ALLOWANCE_BYTES + 1):
        edge = (min if wrong < 0 else max)(parents) + child + wrong
        with pytest.raises(AssertionError, match="Wrong total"):
            check_bracketed(reading, edge)


def check_sampled_run(run):
    """Every paired reading of the sampler, and that its peak outlives the child."""
    own = run.seen[1 : run.background]
    names = {s.thread for s in own}
    assert names == {"cortex2-memory-sampler"}, "The run itself read the memory."
    alive = [s for s in own if s.paired and s.phase == "child"]
    after = [s for s in own if s.paired and s.phase == "gone"]
    print(f"\nblock locked: {run.locked}, limit {run.limit:,}, peak {run.peak:,}, "
          f"breach {run.breach}, {run.outcome}")  # fmt: skip
    for reading in (*alive, *after):
        print(check_bracketed(reading))
        if reading.phase == "child":
            check_what_is_refused(reading)
    assert len(alive) >= 8 and len(after) >= 3
    # The peak is a reading of the sampler, taken before the last check of the run,
    # and stays when the child is gone.
    assert run.peak == max(s.total for s in own)
    assert run.final_peak >= run.peak >= max(s.total for s in alive)
    assert run.child == 0 and run.failure is None and not run.sampling
    return alive, after


@pytest.mark.parametrize("room", [0, CHILD_BYTES // 2], ids=["inside", "above"])
def test_a_child_that_is_already_gone_is_in_the_peak(tmp_path, room):
    run = sampled_run(tmp_path, room)
    _, after = check_sampled_run(run)
    published = (tmp_path / "r").read_text()
    if room:
        # The breach is the sampler's; the tree is inside the limit again.
        assert run.breach > run.limit > max(s.total for s in after)
        assert run.outcome == "refused" and published == "earlier"
    else:
        assert run.breach is None and run.outcome == "published"
        assert published == "later"


def test_a_parent_that_gives_memory_back_is_no_wrong_total(tmp_path):
    """One reading of the parent does not stand for its memory at other times."""
    run = sampled_run(tmp_path, given_back=21 * MIB)
    alive, _ = check_sampled_run(run)
    most = max(alive, key=lambda s: s.before.parent)
    least = min(alive, key=lambda s: s.after.parent)
    assert most.before.parent - least.after.parent > TREE_ALLOWANCE_BYTES
    # A single snapshot, as this test once took it, calls a right total wrong. Which
    # of its two limits is passed first depends on the size of the child.
    with pytest.raises(AssertionError, match="Wrong total|The child is missing"):
        check_tree_total(most.before.parent, most.before.child, least.total)
    assert run.outcome == "published"


def test_a_breach_between_two_steps_is_kept():
    used = [10]
    guard = MemoryGuard(100, measure=lambda: used[0])
    with pytest.raises(MemoryBudgetError):
        guard.require(91, "a step")
    assert guard.breach is None
    used[0] = 101
    guard.sample()
    used[0] = 10
    with pytest.raises(MemoryBreachError):
        guard.check("the next step")


def answer_or_die(connection, job):
    if job["task"] == "dies":
        os._exit(3)
    if job["task"] in ("slow", "stays"):
        time.sleep(0.5 if job["task"] == "slow" else 30)
    answer = {"task": job["task"], "grant": job["grant"], "peak_tree": MIB}
    if job["task"] == "blind":
        answer["failure"] = memory.MemoryFailure("a step", "PermissionError")
    connection.send({**answer, "breach": None})
    connection.close()


def run_tasks(
    tasks, guard, need=lambda t: 8 * MIB, count=2, done=None, tree=lambda pid: 0
):
    done = [] if done is None else done
    facts = workers.run_in_workers(
        tasks,
        target=answer_or_die,
        job=lambda t: {"task": t},
        need=need,
        guard=guard,
        workers=count,
        smallest_grant=MIB,
        done=done,
        failed=lambda t, error, stop: {"task": t, "error": type(error).__name__},
        was_refused=lambda a: False,
        join_tries=lambda second, first: None,
        tree_bytes=tree,
        reserve_bytes=0,
    )
    return done, facts


def test_a_dead_worker_is_a_failure_and_the_others_finish():
    guard = MemoryGuard(64 * MIB, measure=lambda: MIB)
    done, facts = run_tasks(["slow", "dies", "ok"], guard)
    assert [d["task"] for d in done] == ["slow", "dies", "ok"]
    assert done[1]["error"] == "WorkerStoppedError" and "grant" in done[2]
    assert facts["max_workers_at_once"] == 2


def test_grants_stay_inside_the_one_limit():
    guard = MemoryGuard(20 * MIB, measure=lambda: MIB)
    done, facts = run_tasks(["a", "b"], guard, need=lambda t: 15 * MIB, count=2)
    assert facts["max_workers_at_once"] == 1 and facts["n_waits_for_memory"] >= 1
    assert [d["grant"] for d in done] == [15 * MIB] * 2
    # More than the limit: alone, with what there is and not more.
    done, _ = run_tasks(["a"], guard, need=lambda t: 99 * MIB)
    assert done[0]["grant"] == 19 * MIB


def test_a_breach_stops_every_worker_and_keeps_the_answers():
    used = [MIB]
    guard = MemoryGuard(64 * MIB, measure=lambda: used[0])
    done = []
    real = guard.check

    def check(stage):
        if stage == "running workers":
            used[0] = 65 * MIB
        return real(stage)

    guard.check = check
    with pytest.raises(MemoryBreachError):
        run_tasks(["slow", "slow2"], guard, done=done)
    assert guard.stop_reason.startswith("memory limit passed")


def test_a_worker_that_was_blind_ends_the_run():
    guard, done = MemoryGuard(64 * MIB, measure=lambda: MIB), []
    with pytest.raises(MemoryMeasurementError, match="PermissionError"):
        run_tasks(["blind", "slow", "ok"], guard, done=done)
    assert guard.failure.stage == "a step" and done[0]["task"] == "blind"
    assert not multiprocessing.active_children()


def test_a_worker_that_cannot_be_measured_is_no_worker_that_ended():
    def hidden(pid):
        raise MemoryMeasurementError("denied")

    guard = MemoryGuard(64 * MIB, measure=lambda: MIB)
    with pytest.raises(MemoryMeasurementError):
        run_tasks(["stays", "ok"], guard, tree=hidden)
    assert guard.failure is not None and not multiprocessing.active_children()

    def ended(pid):  # gone between the question and the reading
        for child in multiprocessing.active_children():
            if child.pid == pid:
                child.kill()
        raise MemoryMeasurementError("gone")

    guard = MemoryGuard(64 * MIB, measure=lambda: MIB)
    done, _ = run_tasks(["slow", "slow2"], guard, tree=ended)
    assert guard.failure is None and len(done) == 2
