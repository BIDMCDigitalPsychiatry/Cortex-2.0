"""The study route: inputs, reuse, workers, memory, publication and the CLI.

Synthetic data only.
"""

import json
import shutil
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ambient_light_synthetic import (
    HOUR,
    SECOND,
    episode_reader,
    messy_day,
    ms,
    profile,
    roomy_guard,
    settings,
    study,
    tables_of,
    write_light,
)
from test_accelerometer_shared_adoption import spy
from test_accelerometer_study import watched
from typer.testing import CliRunner

from cortex2_engine.accelerometer.study import load_accelerometer_study
from cortex2_engine.accelerometer.study import study_episodes as accelerometer_episodes
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.cli import app
from cortex2_engine.config import load_study_config
from cortex2_engine.execution import memory as memory_module
from cortex2_engine.execution.memory import (
    MemoryBreachError,
    MemoryBudgetError,
    MemoryGuard,
    MemoryMeasurementError,
)
from cortex2_engine.execution.workers import PARENT_RESERVE_BYTES
from cortex2_engine.io import publication
from cortex2_engine.io.products import digest
from cortex2_engine.io.publication import UnsafeMigrationError
from cortex2_engine.io.study_tables import StudyInputError, StudyInputWarning
from cortex2_engine.quality import ambient_light_study as study_module
from cortex2_engine.quality.ambient_light_pipeline import (
    EpisodeRunner,
    link_inputs,
    run_episode,
)
from cortex2_engine.quality.ambient_light_study import (
    LightStudyRun,
    light_settings,
    run_ambient_light_study,
    study_episodes,
)
from cortex2_engine.quality.common_fields import ACCOUNTING_FIELDS, WINDOW_FIELDS
from cortex2_engine.quality.screen_state import screen_intervals, state_at

NOON = ms("2024-01-10 12:00")
DAY = 24 * HOUR
MINUTE = 60 * SECOND
RULE = {"eligibility__min_hour_readings": 20}
TWO = [(f"P{i}", f"U{i}", "2024-01-10", "2024-01-11") for i in (1, 2)]
pytestmark = pytest.mark.filterwarnings(f"ignore::{StudyInputWarning.__module__}.{StudyInputWarning.__name__}")  # fmt: skip


def screen_file(root, uid, times, events):
    folder = root / "raw" / "screen"
    folder.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"timestamp": times, "representation": events})
    table.to_csv(folder / f"screen_{uid}_1.csv", index=False)


SCREEN = {"screen": {"path": "raw/screen", "filename_pattern": "screen_*.csv"}}


def two_people(root, *, screen=True, options=None, **changes):
    root.mkdir(parents=True, exist_ok=True)
    for i, (_, uid, *_) in enumerate(TWO):
        rows = messy_day(seed=i, hours=8)
        xy = list(zip(rows["x"], rows["y"], strict=True))
        write_light(root / "raw", rows["t"], rows["lux"], xy, uid=uid)
        if screen:
            screen_file(
                root,
                uid,
                [NOON - HOUR, NOON - 50 * MINUTE, NOON - 20 * MINUTE],
                ["screen_off", "screen_on", "screen_off"],
            )
    return configure(root, screen=screen, options=options, **changes)


def configure(root, *, screen=True, options=None, **changes):
    if not screen:
        changes.setdefault("context", ...)
    extra = {"people": TWO, **(options or {})}
    if screen:
        extra["streams"] = SCREEN
    return study(root, profile(**{**RULE, **changes}), **extra)


def same(a, b, skip=("status",)):
    assert set(a) == set(b)
    for name in set(a) - set(skip):
        pd.testing.assert_frame_equal(a[name], b[name], obj=name)


def contents(folder):
    return {p.name: p.read_bytes() for p in (folder / "tables").iterdir()}


def how(result):
    """Stage -> the one thing that was done with it."""
    out = {}
    for stage, counts in result["stages"].items():
        (out[stage],) = [k for k, n in counts.items() if n]
    return out


# Shared functions are used by every route -----------------------------------------

READING = {
    "io.source_files": (
        "build_source_manifest",
        "check_listed",
        "read_source_rows",
        "dated_rows",
        "owned_chunks",
        "input_files",
        "reconcile",
    ),
    "windows.intervals": ("clip_bounds", "overlap_ms", "point_policy"),
    "windows.pooling": ("ratio",),
    "quality.common_fields": (
        "declared_availability",
        "common_windows",
        "account",
        "count_words",
    ),
}
INPUTS = {"io.study_inputs": ("link_inputs", "clock_policy")}
STUDY = {
    "io.study_inputs": ("plan_episodes", "link_inputs", "clock_policy"),
    "io.publication": ("file_facts", "check_files"),
}


def direct(root, config, person="P1", **tables):
    """The standalone runner over the same files and periods."""
    loaded = load_study_config(config)
    settings = light_settings(loaded)
    run = LightStudyRun(loaded, settings)
    ids = run.episodes.set_index("participant_id")["episode_id"]
    # Its own reader and inputs: nothing linked by the study is handed over.
    reader = EpisodeReader(run.adapter, study_episodes(loaded, settings))
    return run_episode(
        reader, ids[person], settings, root / "direct", screen=run.screen, **tables
    )


def test_a_direct_run_is_done_by_the_shared_functions(tmp_path, monkeypatch):
    config = two_people(tmp_path)
    seen = spy(monkeypatch, {**READING, **INPUTS})
    direct(tmp_path, config)
    assert not [name for name, n in seen.items() if n == 0]


@pytest.mark.parametrize("route", ["function", "cli"])
def test_the_study_routes_are_done_by_the_shared_functions(
    tmp_path, monkeypatch, route
):
    config = two_people(tmp_path)
    seen = spy(monkeypatch, {**READING, **STUDY})
    if route == "cli":
        result = CliRunner().invoke(app, ["ambient-light-quality", "-c", str(config)])
        assert result.exit_code == 0, result.output
        assert "U1" not in result.output and "P1" not in result.output
    else:
        assert run_ambient_light_study(config)["published"]
    assert not [name for name, n in seen.items() if n == 0]


def test_workers_use_the_shared_pool_and_the_parent_plan(tmp_path, monkeypatch):
    config = two_people(tmp_path, computation__workers=2)
    seen = spy(monkeypatch, {"execution.workers": ("run_in_workers",), **STUDY})
    result = run_ambient_light_study(config)
    assert result["published"] and result["memory"]["max_workers_at_once"] == 2
    assert seen["execution.workers.run_in_workers"] == 1
    # The study tables are read once, by the parent.
    assert seen["io.study_inputs.plan_episodes"] == 1
    assert seen["io.study_inputs.link_inputs"] == 1


def test_direct_serial_and_parallel_runs_agree(tmp_path):
    serial = run_ambient_light_study(two_people(tmp_path / "a"))
    parallel = run_ambient_light_study(
        two_people(tmp_path / "b", computation__workers=2, computation__chunk_rows=61)
    )
    a, b = tables_of(serial), tables_of(parallel)
    same(a, b)
    own = direct(tmp_path / "a", tmp_path / "a" / "study.yaml").tables
    for name, table in own.items():
        if name == "status":
            continue
        part = a[name][a[name]["participant_id"].astype(str) == "P1"]
        pd.testing.assert_frame_equal(
            part.reset_index(drop=True).astype(object),
            table.reset_index(drop=True).astype(object),
            obj=name,
        )


# Selective reuse ------------------------------------------------------------------


def test_only_affected_stages_are_made_again(tmp_path):
    first = run_ambient_light_study(two_people(tmp_path))
    everything = ("readings", "context", "windows", "eligibility")
    assert how(first) == dict.fromkeys(everything, "computed")
    before = tables_of(first)

    def again(**changes):
        result = run_ambient_light_study(configure(tmp_path, **changes))
        assert result["published"]
        done = {k for k, v in how(result).items() if v == "computed"}
        return done, result["raw_access"], tables_of(result)

    none = {
        "inventory_scans": 0,
        "light_files_opened": 0,
        "screen_files_opened": 0,
        "total": 0,
    }
    done, opened, after = again()
    assert (done, opened) == (set(), none)
    same(before, after)
    done, opened, after = again(eligibility__min_hour_readings=2000)
    assert (done, opened) == ({"eligibility"}, none)
    pd.testing.assert_frame_equal(before["quality_hour"], after["quality_hour"])
    # Another week start regroups saved sums.
    done, opened, _ = again(time__week_start="monday")
    assert (done, opened) == ({"windows", "eligibility"}, none)
    # How the work is divided changes nothing.
    again()
    done, opened, _ = again(computation__chunk_rows=1000)
    assert (done, opened["total"]) == (set(), 0)
    # Only screen events: light is counted by them, and stays as it is.
    screen_file(tmp_path, "U1", [NOON - HOUR, NOON], ["screen_on", "screen_off"])
    result = run_ambient_light_study(configure(tmp_path))
    status = tables_of(result)["status"].set_index("participant_id")
    assert status["stage_context"].to_dict() == {"P1": "computed", "P2": "reused"}
    assert set(status["stage_readings"]) == {"reused"}
    pd.testing.assert_frame_equal(
        before["quality_hour"], tables_of(result)["quality_hour"]
    )
    # Another gap rule needs the readings.
    done, opened, _ = again(observation_time__bout_gap_s=20)
    assert "readings" in done and opened["light_files_opened"] == 2


@pytest.mark.parametrize("workers", [1, 2])
def test_an_eligibility_run_opens_no_source_file(tmp_path, workers):
    changes = {"computation__workers": workers}
    before = tables_of(run_ambient_light_study(two_people(tmp_path, **changes)))
    config = configure(tmp_path, **changes, eligibility__min_hour_readings=200)
    with watched(tmp_path) as opened:
        result = run_ambient_light_study(config, eligibility_only=True)
    assert result["published"] and opened == []
    assert set(result["raw_access"].values()) == {0}
    after = tables_of(result)
    for name in set(before) - {"status", "usable_hours", "common_accounting"}:
        if not name.startswith("eligibility"):
            pd.testing.assert_frame_equal(before[name], after[name], obj=name)
    hour = "eligibility_hour"
    assert 0 < after[hour]["is_eligible"].sum() < before[hour]["is_eligible"].sum()


def test_a_run_that_may_not_read_refuses_what_it_does_not_have(tmp_path):
    config = two_people(tmp_path)
    result = run_ambient_light_study(config, eligibility_only=True)
    assert result["errors"] == {"InventoryError": 2} and not result["published"]
    good = run_ambient_light_study(config)
    root = Path(good["study_root"])
    before = contents(root)
    # A window edge that no saved segment has.
    asked = pd.DataFrame(
        {
            "participant_id": ["P1"],
            "window_id": ["w"],
            "start_ms": [NOON - 3 * HOUR + 1],
        }
    ).assign(end_ms=NOON - HOUR)
    asked.to_csv(tmp_path / "ask.csv", index=False)
    config = configure(tmp_path, options={"analysis_windows": "ask.csv"})
    with watched(tmp_path) as opened:
        result = run_ambient_light_study(config, eligibility_only=True)
    assert opened == [] and not result["published"]
    assert result["errors"] == {"RawReadNotAllowed": 1, "None": 1}
    assert contents(root) == before
    # A normal run reads that one person again and no one else.
    result = run_ambient_light_study(config)
    assert result["published"]
    status = tables_of(result)["status"].set_index("participant_id")
    assert status["n_files_opened"].to_dict() == {"P1": 1, "P2": 0}
    assert status["raw_read_reason"]["P1"] == "a_window_needs_another_edge"
    assert tables_of(result)["quality_window"]["n_valid"][0] > 0
    # A changed file is stale, not silently used.
    write_light(tmp_path / "raw", [NOON], [1], uid="U1")
    result = run_ambient_light_study(config, eligibility_only=True)
    assert result["errors"] == {"InventoryError": 1, "None": 1}


def test_results_of_version_1_are_left_alone_and_never_used(tmp_path):
    config = two_people(tmp_path)
    # A finished version 1 study beside it, and one of its stages where the
    # new store looks: as its readings, under a changed key.
    old = tmp_path / "out" / "ambient_light" / "tables"
    old.mkdir(parents=True)
    pd.DataFrame({"recorded_s": [1.0]}).to_parquet(old / "quality_day.parquet")
    kept = (old / "quality_day.parquet").read_bytes()
    first = run_ambient_light_study(config)
    assert first["published"]
    root = Path(first["study_root"])
    assert root.parent.name == "ambient_light_observed"
    records = list((root / "products").rglob("record.json"))
    assert len(records) == 8
    for path in records:
        record = json.loads(path.read_text())
        record["dependencies"] |= {"light_code": "light-1.0", "schema": "v1"}
        record["key"] = digest(record["dependencies"])
        path.write_text(json.dumps(record))
    with watched(tmp_path) as opened:
        result = run_ambient_light_study(config, eligibility_only=True)
    assert result["errors"] == {"RawReadNotAllowed": 2} and opened == []
    result = run_ambient_light_study(config)
    assert result["published"]
    assert result["stages"]["readings"]["computed"] == 2
    assert (old / "quality_day.parquet").read_bytes() == kept
    same(tables_of(first), tables_of(result))


def test_nothing_of_a_reading_is_saved(tmp_path):
    # Seven values that no count, bound or sum of the study can equal.
    lux = [1234.5678 + i * 0.001 for i in range(7)]
    write_light(tmp_path / "raw", NOON + np.arange(7) * 1009, lux, uid="U1")
    config = study(tmp_path, profile(context=..., **RULE))
    root = Path(run_ambient_light_study(config)["study_root"])
    files = [*root.rglob("*.parquet"), *root.rglob("*.json")]
    assert len(files) > 20
    held = 0
    for path in root.rglob("*.parquet"):
        table = pd.read_parquet(path)
        for column in table.select_dtypes("number"):
            held += table[column].isin(lux[1:-1]).sum()
    assert held <= 1  # the most common value may be named


# Study inputs ---------------------------------------------------------------------


def refused(root, config, match):
    """A study table is refused before any source file, by both routes."""
    with watched(root) as opened, pytest.raises(StudyInputError, match=match) as error:
        run_ambient_light_study(config)
    assert opened == []
    assert not list(root.rglob("products/*"))
    return str(error.value)


@pytest.mark.parametrize(
    "columns, match",
    [
        ({"participant_id": ["P9"]}, "P9|participant|match|not in"),
        ({"end_ms": [NOON - 5]}, "end|before|after"),
        ({"min_eligible_days": ["many"]}, "min_eligible_days"),
        ({"min_eligible_days": [-1]}, "min_eligible_days"),
    ],
)
def test_bad_windows_are_refused_the_same_way_by_every_route(tmp_path, columns, match):
    config = two_people(tmp_path)
    table = {
        "participant_id": ["P1"],
        "window_id": ["w"],
        "start_ms": [NOON],
        "end_ms": [NOON + HOUR],
        **columns,
    }
    table = pd.DataFrame(table)
    table.to_csv(tmp_path / "ask.csv", index=False)
    config = configure(tmp_path, options={"analysis_windows": "ask.csv"})
    told = refused(tmp_path, config, match)
    loaded = load_study_config(config)
    settings = light_settings(loaded)
    with pytest.raises(StudyInputError) as error:
        link_inputs(
            study_episodes(loaded, settings),
            settings,
            study_id="synthetic",
            supplied_windows=tmp_path / "ask.csv",
        )
    assert type(error.value) is StudyInputError
    assert str(error.value).splitlines()[0] == told.splitlines()[0]


def test_two_enrollments_of_one_person_must_be_told_apart(tmp_path):
    people = [
        ("001", "U1", "2024-01-10", "2024-01-10"),
        ("001", "U1", "2024-01-20", "2024-01-20"),
    ]
    times = [NOON, NOON + 10 * DAY]
    write_light(tmp_path / "raw", times, [0, 7])
    ask = pd.DataFrame(
        {
            "participant_id": ["001"],
            "window_id": ["both"],
            "start_ms": [NOON],
            "end_ms": [NOON + 11 * DAY],
        }
    )
    ask.to_csv(tmp_path / "ask.csv", index=False)
    options = {"people": people, "analysis_windows": "ask.csv"}
    config = study(tmp_path, profile(context=..., **RULE), **options)
    refused(tmp_path, config, "enrollment|episode")
    # Named by its episode it is used, and only the reading of that one counts.
    loaded = load_study_config(config)
    episodes = study_episodes(loaded, light_settings(loaded))
    assert episodes["participant_id"].tolist() == ["001", "001"]
    ask.assign(episode_id=episodes["episode_id"][1]).to_csv(
        tmp_path / "ask.csv", index=False
    )
    result = run_ambient_light_study(config)
    assert result["published"]
    tables = tables_of(result)
    assert tables["quality_window"]["n_valid"].tolist() == [1]
    assert tables["quality_episode"]["zero_fraction"].tolist() == [1, 0]


@pytest.mark.parametrize("form", ["csv", "parquet"])
def test_source_intervals_come_from_either_format(tmp_path, form):
    config = two_people(tmp_path, screen=False)
    loaded = load_study_config(config)
    ids = study_episodes(loaded, light_settings(loaded))["episode_id"]
    table = pd.DataFrame(
        {
            "episode_id": [ids[0], ids[1]],
            "stream": "ambient_light",
            "boundary_source": "export log",
            "source_start_ms": pd.array([None, NOON - DAY], "Int64"),
            "source_end_ms": pd.array([NOON - 4 * HOUR, None], "Int64"),
        }
    )
    path = tmp_path / f"bounds.{form}"
    table.to_csv(path, index=False) if form == "csv" else table.to_parquet(path)
    options = {"source_intervals": path.name}
    result = run_ambient_light_study(configure(tmp_path, screen=False, options=options))
    whole = tables_of(result)["quality_episode"].set_index("participant_id")
    # A declared end that readings contradict: kept, and flagged.
    assert whole["n_valid_outside_declared"]["P1"] > 0
    plain = tables_of(run_ambient_light_study(configure(tmp_path, screen=False)))
    assert whole["n_valid"].tolist() == plain["quality_episode"]["n_valid"].tolist()


def test_one_study_file_gives_both_sensors_the_same_plan(tmp_path):
    section = {"time": {"study_dates": "local_days", "timezone": "America/New_York"}}
    config = two_people(tmp_path, screen=False, options={"accelerometer": section})
    loaded = load_study_config(config)
    ours = study_episodes(loaded, light_settings(loaded))
    theirs = accelerometer_episodes(
        tmp_path / "windows.csv", load_accelerometer_study(config)
    )
    pd.testing.assert_frame_equal(ours, theirs)
    assert ours["start_ms"].tolist() == [ms("2024-01-10 04:00")] * 2
    assert ours["end_ms"].tolist() == [ms("2024-01-12 04:00")] * 2


# Screen context -------------------------------------------------------------------


def test_screen_states_are_never_guessed():
    events = pd.DataFrame(
        {
            "timestamp_ms": [0, 10, 20, 500, 530, 540],
            "event": ["screen_on", "screen_off", "lock", "unlock", "unknown"]
            + ["screen_off"],
        }
    )
    table = screen_intervals(events, max_on_ms=50, max_off_ms=100)
    # Off from 10 to 500 is too long to be believed.
    assert table.to_numpy().tolist() == [[0, 10, 1], [500, 540, 1]]
    found = state_at([-1, 0, 9, 10, 499, 500, 540], table).tolist()
    assert found == [2, 1, 1, 2, 2, 1, 2]
    none = screen_intervals(events.iloc[:0], max_on_ms=1, max_off_ms=1)
    assert state_at([5], none).tolist() == [2]


def test_readings_are_counted_by_the_known_screen_state(tmp_path):
    # Off, on from 12:00, off from 12:10 to 12:40, then unknown.
    at = [NOON - MINUTE, NOON, NOON + 10 * MINUTE, NOON + 40 * MINUTE]
    screen_file(tmp_path, "U1", at, ["screen_off", "screen_on"] * 2)
    times = NOON + np.array([-90, 0, 599, 600, 2399, 2400, 3000]) * SECOND
    write_light(tmp_path / "raw", times, [0, 1, 1, 0, 0, 1, 1])
    config = study(tmp_path, profile(**RULE), streams=SCREEN)
    result = run_ambient_light_study(config)
    row = tables_of(result)["context_hour"].query(f"start_ms == {NOON}").iloc[0]
    names = ["n_valid_screen_on", "n_valid_screen_off", "n_valid_screen_unknown"]
    assert row[names].tolist() == [2, 2, 2]
    assert row["screen_on_fraction"] == 0.5
    assert row["screen_known_fraction"] == pytest.approx(4 / 6)
    whole = tables_of(result)["context_episode"].iloc[0]
    assert whole[names].sum() == whole["n_valid"] == 7


def test_context_never_changes_or_fails_the_light_results(tmp_path):
    write_light(tmp_path / "raw", NOON + np.arange(50) * SECOND, np.ones(50))
    alone = tables_of(
        run_ambient_light_study(study(tmp_path, profile(context=..., **RULE)))
    )
    folder = tmp_path / "raw" / "screen"
    folder.mkdir()
    states = {}
    for state, text in (
        ("no_events", None),
        ("failed", f"timestamp,wrong\n{NOON},screen_on\n"),
    ):
        if text:
            (folder / "screen_U1_1.csv").write_text(text)
        result = run_ambient_light_study(
            study(tmp_path, profile(**RULE), streams=SCREEN)
        )
        assert result["published"]
        tables = tables_of(result)
        states[state] = tables["context_state"]["stream_state"][0]
        assert tables["context_day"]["n_valid_screen_on"].isna().all()
        for name in set(alone) - {"status"}:
            pd.testing.assert_frame_equal(alone[name], tables[name], obj=name)
    assert states == {"no_events": "no_events", "failed": "failed"}
    # A failure may pass: it is asked again.
    screen_file(tmp_path, "U1", [NOON, NOON + 1], ["screen_on", "screen_off"])
    assert how(result)["context"] == "computed"


# Memory ---------------------------------------------------------------------------


def limit(patch, room):
    patch.setattr(memory_module, "physical_memory_bytes", lambda: int(2 * room))


@pytest.mark.parametrize("workers", [1, 2])
def test_an_overrun_keeps_the_published_study(tmp_path, monkeypatch, workers):
    changes = {"computation__workers": workers}
    config = two_people(tmp_path, **changes)
    root = Path(run_ambient_light_study(config)["study_root"])
    before = contents(root)
    config = configure(tmp_path, **changes, observation_time__bout_gap_s=20)
    here = memory_module.tree_rss_bytes()
    with monkeypatch.context() as patch:
        limit(patch, here + 2 * 1024**2)
        with pytest.raises((MemoryBudgetError, MemoryBreachError)):
            result = run_ambient_light_study(config)
            assert not result["published"]
            raise MemoryBudgetError(result["memory"]["stop_reason"])
    assert contents(root) == before
    assert run_ambient_light_study(config)["published"]


def test_memory_that_cannot_be_measured_stops_the_run(tmp_path, monkeypatch):
    config = two_people(tmp_path)

    def blind(pid=None):
        raise MemoryMeasurementError("no answer")

    guard = MemoryGuard(8 * 1024**3, measure=blind)
    monkeypatch.setattr(study_module, "guard_for", lambda settings: guard)
    with watched(tmp_path) as opened, pytest.raises(MemoryMeasurementError):
        run_ambient_light_study(config)
    assert opened == []
    root = next((tmp_path / "out").rglob("attempts")).parent
    assert not (root / "tables").exists() and not (root / "run.json").exists()


@pytest.mark.parametrize("days", [7, 28])
def test_the_window_estimate_covers_what_the_windows_need(tmp_path, monkeypatch, days):
    lo = ms("2024-01-01 04:00")
    times = np.arange(lo, lo + days * DAY, 5 * MINUTE)
    write_light(tmp_path, times, np.ones(len(times)))
    config = settings(
        context=...,
        time__resolutions=["hour", "time_of_day", "day", "week", "rolling", "episode"],
        time__rolling_days=7,
        eligibility__min_rolling_eligible_days=3,
        **RULE,
    )
    runner = EpisodeRunner(
        episode_reader(tmp_path, lo, lo + days * DAY),
        config,
        tmp_path / "store",
        memory=roomy_guard(),
    )
    peaks, real = [], runner._windows

    def measured(*args):
        tracemalloc.start()
        try:
            return real(*args)
        finally:
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()

    monkeypatch.setattr(runner, "_windows", measured)
    runner.run("E1")
    need = runner.window_need(runner.layout("E1"), 1)
    assert 0 < peaks[0] < need < 10 * peaks[0]


def test_workers_wait_for_room_in_one_budget(tmp_path, monkeypatch):
    config = two_people(tmp_path, computation__workers=2)
    grant = study_module.WORKER_BASE_BYTES
    limit(
        monkeypatch,
        memory_module.tree_rss_bytes() + PARENT_RESERVE_BYTES + 1.6 * grant,
    )
    result = run_ambient_light_study(config)
    memory = result["memory"]
    assert result["published"] and memory["max_workers_at_once"] == 1
    assert 0 < memory["peak_aggregate_rss_bytes"] <= memory["budget_bytes"]


# Publication ----------------------------------------------------------------------


def test_a_failed_person_keeps_the_published_study(tmp_path):
    config = two_people(tmp_path)
    good = run_ambient_light_study(config)
    root = Path(good["study_root"])
    before = contents(root)
    broken = tmp_path / "raw" / "ambient_light" / "ambient_light_U2_1.csv"
    text = broken.read_text()
    broken.write_text("timestamp,brightness\n1,2\n")
    result = run_ambient_light_study(config)
    assert (result["failed"], result["published"]) == (1, False)
    assert contents(root) == before
    assert Path(result["root"]) != root
    part = run_ambient_light_study(
        config, episodes=[tables_of(good)["status"]["episode_id"][0]]
    )
    assert not part["published"] and contents(root) == before
    broken.write_text(text)
    assert run_ambient_light_study(config)["published"]


def make_mixed(root):
    """A real folder where the published study has a link, with other data."""
    link = root / "tables"
    real = link.resolve()
    link.unlink()
    shutil.copytree(real, link)
    (link / "status.parquet").write_bytes(b"the copy of the user")


def test_a_mixed_layout_is_replaced_whole_or_refused_with_both_copies(
    tmp_path, monkeypatch
):
    config = two_people(tmp_path)
    root = Path(run_ambient_light_study(config)["study_root"])
    make_mixed(root)
    mine = contents(root)
    official = {p.name: p.read_bytes() for p in (root / "published/tables").iterdir()}
    assert mine != official

    def unsupported(one, other):
        raise OSError(45, "not supported")

    with monkeypatch.context() as patch:
        patch.setattr(publication, "exchange", unsupported)
        with pytest.raises(UnsafeMigrationError):
            run_ambient_light_study(config)
    assert contents(root) == mine
    assert {
        p.name: p.read_bytes() for p in (root / "published/tables").iterdir()
    } == official
    result = run_ambient_light_study(config)
    assert result["published"] and (root / "tables").is_symlink()
    assert contents(root).keys() == official.keys()
    assert tables_of(result)["status"]["processing_state"].tolist() == ["complete"] * 2


def test_the_run_record_has_settings_and_no_identifier(tmp_path):
    people = [("Person-A", "Source-B", "2024-01-10", "2024-01-10")]
    config = study(tmp_path, profile(context=...), people=people)
    write_light(tmp_path / "raw", [NOON], [1], uid="Source-B", device="Phone-C")
    root = Path(run_ambient_light_study(config)["study_root"])
    record = json.loads((root / "run.json").read_text())
    assert record["settings_version"] == 2
    assert record["eligibility_rule"]["hour_rule_decided"] is False
    texts = [p.read_text() for p in root.rglob("*.json")]
    names = [str(p.relative_to(root)) for p in root.rglob("*")]
    for hidden in ("Person-A", "Source-B", "Phone-C", str(tmp_path)):
        assert not [t for t in [*texts, *names] if hidden in t]


# Shared tables --------------------------------------------------------------------


def test_the_comparable_tables_have_the_shared_fields_and_add_up(tmp_path):
    result = run_ambient_light_study(two_people(tmp_path))
    tables = tables_of(result)
    common, accounts = tables["common_window"], tables["common_accounting"]
    assert set(WINDOW_FIELDS) <= set(common) and set(ACCOUNTING_FIELDS) <= set(accounts)
    keys = ["participant_id", "device_id", "resolution", "window_id"]
    detail = pd.concat(
        [t for n, t in tables.items() if n.startswith("quality_")], ignore_index=True
    )
    both = common.astype({k: str for k in keys}).merge(
        detail.astype({k: str for k in keys}), on=keys, suffixes=("", "_d")
    )
    assert len(both) == len(common) == len(detail)
    for column in ("n_valid", "n_observed", "start_ms", "end_ms"):
        assert both[column].astype("Int64").equals(both[f"{column}_d"].astype("Int64"))
    by = [*keys[:2], "population", "resolution", "measure_id", "rule"]
    group = accounts.astype(object).fillna({k: "-" for k in by}).groupby(by)
    assert (group["n"].sum() == group["n_population"].first()).all()


def test_reads_are_counted_at_the_file(tmp_path):
    config = two_people(tmp_path)
    with watched(tmp_path) as opened:
        result = run_ambient_light_study(config)
    light = [p for p in opened if "ambient_light_U" in p]
    assert {p.rsplit("/", 1)[1] for p in light} == {
        "ambient_light_U1_1.csv",
        "ambient_light_U2_1.csv",
    }
    assert result["raw_access"]["inventory_scans"] == 2
    assert result["raw_access"]["light_files_opened"] == 2
    assert result["raw_access"]["screen_files_opened"] >= 2
