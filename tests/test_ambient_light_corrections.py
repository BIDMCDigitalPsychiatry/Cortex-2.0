"""Screen file selection, and memory of many overlapping windows.

Synthetic data only.
"""

import os
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ambient_light_synthetic import (
    HOUR,
    SECOND,
    episode_reader,
    profile,
    roomy_guard,
    settings,
    study,
    tables_of,
    write_light,
)
from test_accelerometer_study import watched
from test_ambient_light_study import (
    MINUTE,
    NOON,
    RULE,
    contents,
    how,
    limit,
    same,
)

from cortex2_engine.adapters import mindlamp_screen
from cortex2_engine.execution import memory as memory_module
from cortex2_engine.execution.memory import MemoryBudgetError, MemoryGuard
from cortex2_engine.quality import ambient_light_pipeline as pipeline
from cortex2_engine.quality import ambient_light_study as study_module
from cortex2_engine.quality.ambient_light_pipeline import EpisodeRunner
from cortex2_engine.quality.ambient_light_study import run_ambient_light_study

SECOND_FILES = {"screen": {"path": "raw/screen", "filename_pattern": "screen_*_2.csv"}}
AT = [NOON - MINUTE, NOON, NOON + 10 * MINUTE, NOON + 40 * MINUTE]
OFF_ON = ["screen_off", "screen_on"] * 2
ON_OFF = OFF_ON[::-1]
STATES = [f"n_valid_screen_{name}" for name in ("on", "off", "unknown")]


# Screen files ---------------------------------------------------------------------


def screen(root, name, events, at=AT):
    folder = root / "raw" / "screen"
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"timestamp": at, "representation": events})
    table.to_csv(folder / f"screen_{name}.csv", index=False)


def one_reading(root, out="out", lux=1):
    """A study of one reading just after noon. An existing light file is kept."""
    if not (root / "raw" / "ambient_light" / "ambient_light_U1_1.csv").exists():
        write_light(root / "raw", [NOON + SECOND], [lux])
    return study(root, profile(**RULE), streams=SECOND_FILES, output_dir=out)


def seen(root, config, **options):
    """Screen files opened, readings by state, and the run."""
    with watched(root) as opened:
        result = run_ambient_light_study(config, **options)
    names = sorted(Path(p).name for p in opened if "/screen/" in p)
    assert result["raw_access"]["screen_files_opened"] == len(names)
    row = tables_of(result)["context_episode"].iloc[0]
    counts = [None if pd.isna(row[c]) else int(row[c]) for c in STATES]
    return names, counts, result


def test_a_file_outside_the_pattern_is_never_read(tmp_path):
    screen(tmp_path, "U1_1", OFF_ON)
    config = one_reading(tmp_path)
    names, counts, first = seen(tmp_path, config)
    assert (names, counts) == ([], [None] * 3)
    assert tables_of(first)["context_state"]["stream_state"].tolist() == ["no_events"]
    screen(tmp_path, "U1_1", ON_OFF)
    names, counts, again = seen(tmp_path, config)
    assert (names, counts, how(again)["context"]) == ([], [None] * 3, "reused")
    names, counts, fresh = seen(tmp_path, one_reading(tmp_path, "fresh"))
    assert (names, counts) == ([], [None] * 3)
    same(tables_of(first), tables_of(again))
    same(tables_of(first), tables_of(fresh))


def test_without_a_selected_file_a_zero_stays_a_valid_reading(tmp_path):
    screen(tmp_path, "U1_1", OFF_ON)
    config = one_reading(tmp_path, lux=0)
    _, counts, result = seen(tmp_path, config)
    row = tables_of(result)["quality_episode"].iloc[0]
    assert (row["n_valid"], row["zero_n"], row["zero_fraction"]) == (1, 1, 1.0)
    assert counts == [None] * 3


def test_only_selected_files_of_the_source_are_read_and_matter(tmp_path):
    screen(tmp_path, "U1_2", OFF_ON)
    screen(tmp_path, "U1_1", ON_OFF)  # excluded by the pattern
    screen(tmp_path, "U11_2", ON_OFF)  # selected, but of another source
    config = one_reading(tmp_path)

    def check(step, names, counts, context, light):
        """This run, and that a run without saved stages says the same."""
        got_names, got_counts, result = seen(tmp_path, config)
        assert (got_names, got_counts) == (names, counts), step
        assert how(result)["context"] == context, step
        assert result["raw_access"]["light_files_opened"] == light, step
        assert how(result)["readings"] == ("computed" if step == "first" else "reused")
        alone = run_ambient_light_study(one_reading(tmp_path, f"fresh {step}"))
        same(tables_of(result), tables_of(alone))

    one, two = ["screen_U1_2.csv"], ["screen_U1_2.csv", "screen_U1_b_2.csv"]
    on, off, none = [1, 0, 0], [0, 1, 0], [None] * 3
    folder = tmp_path / "raw" / "screen"
    check("first", one, on, "computed", 1)
    # Files that are not selected: changed and added, and another source's.
    screen(tmp_path, "U1_1", OFF_ON[:3], AT[:3])
    screen(tmp_path, "U1_3", ON_OFF)
    screen(tmp_path, "U11_2", OFF_ON)
    check("not selected", [], on, "reused", 0)
    # A selected file: changed, added, and removed. Light is counted again by the
    # new states, and its own stage stays.
    screen(tmp_path, "U1_2", ON_OFF)
    check("changed", one, off, "computed", 1)
    screen(tmp_path, "U1_b_2", ["unlock"], [NOON + 500])
    check("added", two, on, "computed", 1)
    (folder / "screen_U1_b_2.csv").unlink()
    check("removed", one, off, "computed", 1)
    (folder / "screen_U1_2.csv").unlink()
    check("none left", [], none, "computed", 0)


def replace_unseen(root):
    """Puts other events in the selected file: same path, size and modified time."""
    folder = root / "raw" / "screen"
    chosen, other = folder / "screen_U1_2.csv", folder / "screen_U1_new.csv"
    old = chosen.stat()
    screen(root, "U1_new", ON_OFF)  # not in the pattern
    assert other.stat().st_size == old.st_size
    assert other.read_bytes() != chosen.read_bytes()
    os.utime(other, ns=(old.st_atime_ns, old.st_mtime_ns))
    os.replace(other, chosen)
    new = chosen.stat()
    assert (new.st_size, new.st_mtime_ns) == (old.st_size, old.st_mtime_ns)
    assert new.st_ino != old.st_ino


def test_a_replaced_file_of_the_same_size_and_time_is_read_again(tmp_path):
    screen(tmp_path, "U1_2", OFF_ON)
    config = one_reading(tmp_path)
    names, counts, first = seen(tmp_path, config)
    assert (names, counts) == (["screen_U1_2.csv"], [1, 0, 0])
    replace_unseen(tmp_path)
    names, counts, cached = seen(tmp_path, config)
    fresh_names, fresh_counts, fresh = seen(tmp_path, one_reading(tmp_path, "fresh"))
    assert (fresh_names, fresh_counts) == (["screen_U1_2.csv"], [0, 1, 0])
    assert (names, counts) == (fresh_names, fresh_counts)
    assert how(cached)["context"] == "computed"
    # Light itself stays: only its readings are counted again by the new states.
    stages = ("readings", "windows", "eligibility")
    assert {how(cached)[stage] for stage in stages} == {"reused"}
    before, after = tables_of(first), tables_of(cached)
    parts = ("hour", "time_of_day", "day", "week", "episode")
    assert {f"context_{part}" for part in parts} <= set(after)
    same(after, tables_of(fresh))
    context = [name for name in after if name.startswith("context_")]
    same(before, after, skip=("status", *context))
    with watched(tmp_path) as opened:
        again = run_ambient_light_study(config)
    assert opened == [] and again["raw_access"]["total"] == 0
    assert how(again)["context"] == "reused"
    same(after, tables_of(again))


def test_a_run_that_may_not_read_refuses_a_replaced_file(tmp_path):
    screen(tmp_path, "U1_2", OFF_ON)
    config = one_reading(tmp_path)
    run_ambient_light_study(config)
    root = run_study_root(tmp_path)
    before = contents(root)
    replace_unseen(tmp_path)
    with watched(tmp_path) as opened:
        refused = run_ambient_light_study(config, eligibility_only=True)
    assert opened == [] and not refused["published"]
    assert refused["errors"] == {"RawReadNotAllowed": 1}
    assert contents(root) == before
    made = tables_of(run_ambient_light_study(config))
    with watched(tmp_path) as opened:
        kept = run_ambient_light_study(config, eligibility_only=True)
    assert opened == [] and kept["published"]
    same(made, tables_of(kept))


def test_every_captured_fact_of_a_file_is_in_the_key():
    facts = (120, 1_704_900_000_123_456_789, 1_704_900_001_123_456_789, 42)
    chosen = mindlamp_screen.ScreenSelection("U1", (Path("screen_U1_2.csv"),), (facts,))
    assert replace(chosen).fingerprint == chosen.fingerprint
    keys = {chosen.fingerprint}
    for place in range(len(facts)):  # size, modified, changed, inode: by one
        other = tuple(fact + (i == place) for i, fact in enumerate(facts))
        keys.add(replace(chosen, versions=(other,)).fingerprint)
    assert len(keys) == 1 + len(facts)


def test_files_that_change_while_they_are_read_are_not_used(tmp_path, monkeypatch):
    screen(tmp_path, "U1_2", OFF_ON)
    config = one_reading(tmp_path)
    real = mindlamp_screen.EpisodeReader.iter_stream

    def changing(self, stream, **options):
        yield from real(self, stream, **options)
        if stream == "screen":
            screen(tmp_path, "U1_x_2", ON_OFF)

    with monkeypatch.context() as patch:
        patch.setattr(mindlamp_screen.EpisodeReader, "iter_stream", changing)
        result = run_ambient_light_study(config)
    state = tables_of(result)["context_state"].iloc[0]
    assert state["stream_state"] == "failed"
    assert state["stream_error"] == "ScreenFilesChangedError"
    assert tables_of(result)["context_episode"][STATES].isna().all(axis=None)
    (tmp_path / "raw/screen/screen_U1_x_2.csv").unlink()
    # Nothing was saved for either list of files.
    names, counts, again = seen(tmp_path, config)
    assert (names, counts) == (["screen_U1_2.csv"], [1, 0, 0])
    assert how(again)["context"] == "computed"


def test_files_that_cannot_be_listed_are_a_failure_and_not_an_empty_stream(
    tmp_path, monkeypatch
):
    screen(tmp_path, "U1_2", OFF_ON)
    config = one_reading(tmp_path)

    def hidden(self, source_id):
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(mindlamp_screen.ScreenSource, "select", hidden)
        names, counts, result = seen(tmp_path, config)
        assert (names, counts) == ([], [None] * 3)
        state = tables_of(result)["context_state"]["stream_state"].tolist()
        assert state == ["failed"]
        refused = run_ambient_light_study(config, eligibility_only=True)
        assert refused["errors"] == {"RawReadNotAllowed": 1}
    assert seen(tmp_path, config)[1] == [1, 0, 0]


def test_context_of_the_old_selection_is_never_reused(tmp_path, monkeypatch):
    screen(tmp_path, "U1_1", OFF_ON)
    config = one_reading(tmp_path)
    # A product as the old code left it: its own code digest, and the state "on"
    # from the excluded file under a key of no file.
    code = {**pipeline.stage_code(), "context": "before the correction"}
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "stage_code", lambda: code)
        patch.setattr(
            mindlamp_screen.ScreenSource,
            "read",
            lambda self, episode_id, selection, memory: self.events(episode_id),
        )
        assert seen(tmp_path, config)[1] == [1, 0, 0]
        old = tables_of(run_ambient_light_study(config))
    root = Path(run_study_root(tmp_path))
    before = contents(root)
    with watched(tmp_path) as opened:
        refused = run_ambient_light_study(config, eligibility_only=True)
    assert opened == [] and refused["errors"] == {"RawReadNotAllowed": 1}
    assert contents(root) == before
    names, counts, new = seen(tmp_path, config)
    assert (names, counts) == ([], [None] * 3)
    assert how(new)["context"] == "computed" and how(new)["readings"] == "reused"
    assert new["raw_access"]["total"] == 0
    after = tables_of(new)
    pd.testing.assert_frame_equal(old["quality_episode"], after["quality_episode"])
    # Now it is valid, and a run that may not read keeps it.
    with watched(tmp_path) as opened:
        kept = run_ambient_light_study(config, eligibility_only=True)
    assert opened == [] and kept["published"]
    same(after, tables_of(kept))


def run_study_root(root):
    return next((root / "out").rglob("products")).parent


# Memory of windows ----------------------------------------------------------------

LO = NOON


def runner_of(root, windows, files, hi=LO + HOUR, *, memory=None, store="store"):
    """The production runner over supplied windows. files: (times, lux, device)."""
    for i, (times, lux, device) in enumerate(files):
        write_light(root, times, lux, number=i + 1, device=device)
    table = pd.DataFrame(windows, columns=["start_ms", "end_ms"])
    table["window_id"] = [f"w{i:04d}" for i in range(len(table))]
    return EpisodeRunner(
        episode_reader(root, LO, hi),
        settings(context=..., **RULE),
        root / store,
        supplied_windows=table.assign(participant_id="P1", episode_id="E1"),
        memory=memory or roomy_guard(),
    )


def alternating(n=3600):
    return LO + np.arange(n) * SECOND, np.arange(n) % 2


def overlapping(n):
    return [(LO + i, LO + HOUR) for i in range(n)]


def peak_of(runner, name="_windows"):
    """Runs an episode; returns its result and the traced peak of one step."""
    peaks, real = [], getattr(runner, name)

    def measured(*args):
        tracemalloc.start()
        try:
            return real(*args)
        finally:
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()

    setattr(runner, name, measured)
    return runner.run("E1"), peaks[0]


@pytest.mark.parametrize("n_windows, n_devices", [(100, 1), (100, 3), (1500, 1)])
def test_the_estimate_covers_overlapping_windows(tmp_path, n_windows, n_devices):
    times, lux = alternating()
    files = [(times, lux, f"phone-{i}") for i in range(n_devices)]
    runner = runner_of(tmp_path, overlapping(n_windows), files)
    result, peak = peak_of(runner)
    need = runner.window_need(runner.layout("E1"), n_devices)
    assert 0 < peak < need < 10 * peak
    assert runner.memory.largest_request_bytes >= need
    table = result.tables["quality_window"]
    assert len(table) == n_windows * n_devices
    # The first window has every zero; the others begin after it.
    assert set(table["n_zero_runs_started"]) == {1800, 1799}


def test_the_work_space_does_not_grow_with_windows_times_runs(tmp_path):
    values = np.arange(1800)
    peaks = []
    for n in (100, 1000):
        first = np.zeros(n, dtype="int64")
        tracemalloc.start()
        pipeline.quality_stage._grouped(first, first + 1800, values)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        assert peaks[-1] < pipeline.quality_stage.grouped_bytes(n)
    assert peaks[1] < 1.2 * peaks[0]


@pytest.mark.parametrize("days", [1, 28, 300])
@pytest.mark.parametrize("minutes", [False, True])
def test_the_layout_estimate_covers_the_layout(tmp_path, days, minutes):
    write_light(tmp_path, [LO], [1])
    every = ["hour", "time_of_day", "day", "week", "calendar_day", "episode"]
    runner = EpisodeRunner(
        episode_reader(tmp_path, LO, LO + days * 24 * HOUR),
        settings(
            context=...,
            time__resolutions=[*["minute"] * minutes, *every],
            time__segment_minutes=1 if minutes else 15,
        ),
        tmp_path / "store",
        supplied_windows=pd.DataFrame(
            overlapping(2000), columns=["start_ms", "end_ms"]
        ).assign(
            window_id=[f"w{i}" for i in range(2000)],
            participant_id="P1",
            episode_id="E1",
        ),
        memory=roomy_guard(),
    )
    tracemalloc.start()
    runner.edges(runner.layout("E1"))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < runner.layout_need("E1") < 4 * peak


def by_hand(times, lux, start, end):
    """Runs, gaps and counts of one window, straight from the readings."""
    bout = np.cumsum(np.r_[True, np.diff(times) > 10 * SECOND])
    zero = lux == 0
    opens = zero & np.r_[True, ~zero[:-1] | (np.diff(bout) > 0)]
    run = np.cumsum(opens)
    runs = [int(((run == k) & zero).sum()) for k in run[opens]]
    begun = [n for n, t in zip(runs, times[opens], strict=True) if start <= t < end]
    ends = np.flatnonzero(np.diff(bout))
    gaps = [(times[i], times[i + 1]) for i in ends]
    whole = [b - a for a, b in gaps if start <= a < end]
    inside = (times >= start) & (times < end)
    return {
        "n_valid": inside.sum(),
        "zero_n": (inside & zero).sum(),
        "zero_fraction": zero[inside].mean() if inside.any() else np.nan,
        "n_zero_runs_started": len(begun),
        "zero_run_median_readings": np.median(begun) if begun else np.nan,
        "zero_run_longest_readings": max(begun, default=np.nan),
        "n_gaps_started": len(whole),
        "gap_median_ms": np.median(whole) if whole else np.nan,
        "gap_longest_ms": max(whole, default=np.nan),
        "gap_ms": sum(max(0, min(b, end) - max(a, start)) for a, b in gaps),
    }


@pytest.mark.parametrize("at_once", [1, 7, 1 << 14])
def test_batches_equal_a_calculation_window_by_window(tmp_path, monkeypatch, at_once):
    monkeypatch.setattr(pipeline.quality_stage, "PAIRS_AT_ONCE", at_once)
    rng = np.random.default_rng(4)
    step = rng.choice([1000, 10_000, 10_001, 25_000], (2, 400), p=[0.4, 0.2, 0.2, 0.2])
    files = []
    for i in range(2):
        times = LO + np.cumsum(step[i])
        times = times[times < LO + HOUR]
        files.append((times, rng.integers(0, 2, len(times)), f"phone-{i}"))
    # Random and nested windows, two that touch at a reading, and a silent one.
    bounds = np.sort(rng.integers(LO, LO + HOUR, (40, 2)), axis=1)
    bounds[:, 1] += 1
    edge = int(files[0][0][50])
    extra = [(LO, LO + HOUR), (LO, edge), (edge, LO + HOUR), (LO, LO + 1)]
    windows = [*map(tuple, bounds.tolist()), *extra]
    result = runner_of(tmp_path, windows, files).run("E1")
    table = result.tables["quality_window"]
    for times, lux, device in files:
        own = table[table["device_id"].astype(str) == device].reset_index(drop=True)
        assert own["window_id"].tolist() == [f"w{i:04d}" for i in range(len(windows))]
        for i, (start, end) in enumerate(windows):
            for name, value in by_hand(times, lux, start, end).items():
                got = own[name][i]
                assert (pd.isna(got) and pd.isna(value)) or got == value, (i, name)


def tight(extra):
    """A guard with a fixed reading and so much room."""
    return MemoryGuard(1000 + int(extra), measure=lambda: 1000)


def test_windows_that_do_not_fit_are_refused_before_they_are_made(
    tmp_path, monkeypatch
):
    files = [(*alternating(), "phone-a")]
    good = runner_of(tmp_path, overlapping(100), files)
    good.run("E1")
    files = []  # The same export, as it is.
    layout, need = good.layout("E1"), good.layout_need("E1")
    calls = []

    def spied(name, owner):
        real = getattr(owner, name)
        monkeypatch.setattr(
            owner, name, lambda *a, **k: calls.append(name) or real(*a, **k)
        )

    spied("EpisodeWindows", pipeline)
    spied("summarize_windows", pipeline.quality_stage)
    # Not even the layout fits.
    small = runner_of(tmp_path, overlapping(100), files, memory=tight(need - 1))
    with pytest.raises(MemoryBudgetError, match="laying out the windows"):
        small.run("E1")
    assert calls == []
    # The saved readings can be loaded, and the windows do not fit beside them:
    # refused also where readings were saved by an earlier run.
    window_need = good.window_need(layout, 1)
    small = runner_of(tmp_path, overlapping(100), files, memory=tight(window_need))
    with pytest.raises(MemoryBudgetError, match="making the window tables"):
        small.run("E1")
    assert "summarize_windows" not in calls
    # With the room it asked for, the same saved readings are enough.
    enough = tight(good.memory.largest_request_bytes)
    kept = runner_of(tmp_path, overlapping(100), files, memory=enough).run("E1")
    assert kept.status["stage_readings"] == "reused" and not kept.status["raw_read"]


@pytest.mark.parametrize("workers", [1, 2])
def test_a_refused_study_keeps_what_was_published(tmp_path, monkeypatch, workers):
    times, lux = alternating()
    for uid in ("U1", "U2"):
        write_light(tmp_path / "raw", times, lux, uid=uid)
    people = [(f"P{i}", f"U{i}", "2024-01-10", "2024-01-10") for i in (1, 2)]

    def config(n):
        asked = pd.DataFrame(overlapping(n), columns=["start_ms", "end_ms"])
        asked["window_id"] = [f"w{i}" for i in range(n)]
        pd.concat([asked.assign(participant_id=p) for p, *_ in people]).to_csv(
            tmp_path / "ask.csv", index=False
        )
        settings = profile(context=..., computation__workers=workers, **RULE)
        return study(tmp_path, settings, people=people, analysis_windows="ask.csv")

    first = run_ambient_light_study(config(5))
    root = Path(first["study_root"])
    before = contents(root)
    many = config(20_000)
    room = study_module.PARENT_RESERVE_BYTES + study_module.WORKER_BASE_BYTES * 1.2
    made = []
    real = pipeline.quality_stage.summarize_windows
    with monkeypatch.context() as patch:
        limit(patch, memory_module.tree_rss_bytes() + room)
        patch.setattr(
            pipeline.quality_stage,
            "summarize_windows",
            lambda *a, **k: made.append(1) or real(*a, **k),
        )
        result = run_ambient_light_study(many)
    assert not result["published"] and result["errors"] == {"MemoryBudgetError": 2}
    assert made == [] and result["memory"]["breach"] is None
    assert (
        result["memory"]["peak_aggregate_rss_bytes"] <= result["memory"]["budget_bytes"]
    )
    assert contents(root) == before
    # Nothing half made is taken up: these windows are computed, not reused.
    again = run_ambient_light_study(config(6))
    assert again["published"] and how(again)["windows"] == "computed"
    assert len(tables_of(again)["quality_window"]) == 12


def test_a_worker_with_many_windows_stays_inside_the_budget(tmp_path):
    times, lux = alternating()
    write_light(tmp_path / "raw", times, lux)
    asked = pd.DataFrame(overlapping(100), columns=["start_ms", "end_ms"])
    asked["window_id"] = [f"w{i}" for i in range(100)]
    asked.assign(participant_id="P1").to_csv(tmp_path / "ask.csv", index=False)
    parts = {}
    for workers in (1, 2):
        result = run_ambient_light_study(
            study(
                tmp_path,
                profile(context=..., computation__workers=workers, **RULE),
                analysis_windows="ask.csv",
                output_dir=f"out{workers}",
            )
        )
        memory = result["memory"]
        assert result["published"] and memory["breach"] is None
        assert memory["peak_aggregate_rss_bytes"] <= memory["budget_bytes"]
        parts[workers] = tables_of(result)
    same(parts[1], parts[2])


# Memory of screen events ----------------------------------------------------------


def source_of(root):
    study_stream = type("Stream", (), {"path": root / "raw" / "screen"})()
    study_stream.filename_pattern = "screen_*.csv"
    episodes = pd.DataFrame(
        {
            "episode_id": ["E1"],
            "participant_id": ["P1"],
            "source_participant_id": ["U1"],
            "start_ms": [LO],
            "end_ms": [LO + 10 * HOUR],
        }
    )
    return mindlamp_screen.ScreenSource(study_stream, "synthetic", episodes)


def test_screen_events_ask_for_memory_before_they_are_read(tmp_path):
    n = 5000
    at = LO + np.arange(n) * SECOND
    screen(tmp_path, "U1_1", np.resize(OFF_ON[:2], n), at)
    screen(tmp_path, "U1_2", ["lock"], [at[-1] + 1])
    source = source_of(tmp_path)
    chosen = source.select("U1")
    with pytest.raises(MemoryBudgetError, match="reading screen events"):
        source.read("E1", chosen, tight(1_000_000))
    assert source.n_files_opened == 0
    # Less room gives smaller chunks and the same events.
    guard = roomy_guard()
    tracemalloc.start()
    whole = source.read("E1", chosen, guard)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < guard.largest_request_bytes <= source.read_need(chosen)
    parts = source.read("E1", chosen, tight(10_000_000))
    pd.testing.assert_frame_equal(whole, parts)
    pd.testing.assert_frame_equal(whole, source.events("E1"))
    assert len(whole) == n + 1


def test_a_memory_stop_in_the_screen_stream_is_not_a_failed_stream(
    tmp_path, monkeypatch
):
    screen(tmp_path, "U1_2", OFF_ON)
    config = one_reading(tmp_path)

    def full(self, episode_id, selection, memory):
        memory.require(memory.limit_bytes, "reading screen events")

    monkeypatch.setattr(mindlamp_screen.ScreenSource, "read", full)
    result = run_ambient_light_study(config)
    assert result["errors"] == {"MemoryBudgetError": 1} and not result["published"]
    assert result["memory"]["stop_reason"] == "reading screen events"
