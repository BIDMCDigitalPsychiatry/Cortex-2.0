"""Running, reusing and publishing a multimodal study. Synthetic data only."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from multimodal_synthetic import (
    CONFIGS,
    HOUR,
    REPO,
    Result,
    every,
    light,
    ms,
    reference,
    run,
    study,
    write_acc,
    write_gps,
)
from pandas.testing import assert_frame_equal

from cortex2_engine.execution.memory import MemoryBreachError
from cortex2_engine.multimodal import (
    check_multimodal_study,
    load_multimodal_study,
)
from cortex2_engine.multimodal import study as study_module
from cortex2_engine.multimodal.tables import (
    PUBLISHED,
    TABLES,
    write_parts,
)

DAYS = ["2025-06-02", "2025-06-03"]
PEOPLE = ("P1", "P2", "P3")
SETS = {
    "main": {
        "gps": {"measure": "shared_eligible_location_entropy_nats"},
        "accelerometer": {"measure": "original_jerk", "rules": "covered"},
        "ambient_light": {"measure": "zero_fraction"},
    }
}


def acc_profile(coverage=0.05) -> dict:
    """The shipped profile with a rule for windows, which the study would decide."""
    raw = yaml.safe_load(
        (CONFIGS / "accelerometer" / "four_measure_v2.yaml").read_text()
    )["accelerometer"]
    raw["eligibility"] = {
        "covered": {
            "kind": "per_feature",
            "rule_version": "1",
            "measures": ["original_jerk"],
            "min_window_epoch_coverage": coverage,
        }
    }
    return raw


def light_profile() -> dict:
    raw = yaml.safe_load(
        (CONFIGS / "ambient_light" / "digital_clinic_v2.yaml").read_text()
    )
    raw = raw["ambient_light"]
    raw["time"] |= {"timezone": "UTC", "day_start": "00:00"}
    raw["eligibility"] |= {"min_hour_readings": 30}
    return raw


def tables_of_people() -> dict:
    return {
        "enrollments": [(p, f"E-{p}", DAYS[0], DAYS[1]) for p in PEOPLE],
        "source_links": [
            {
                "participant_id": p,
                "enrollment_id": f"E-{p}",
                "stream": stream,
                "source_participant_id": f"{letter}{p[1]}",
                "evidence": "made up",
                "phone_platform": "ios" if p == "P1" else "android",
                "cadence": "1 Hz" if stream == "ambient_light" else None,
            }
            for p in PEOPLE
            for stream, letter in (
                ("gps", "G"),
                ("accelerometer", "A"),
                ("ambient_light", "L"),
            )
        ],
    }


def make(root: Path, **changes):
    """Three persons with two days; the third has neither motion nor light."""
    for n, person in enumerate(PEOPLE, 1):
        for d, date in enumerate(DAYS):
            start = ms(date) + 8 * HOUR
            write_gps(root, every(start, start + 8 * HOUR, 30_000), source=f"G{n}",
                      number=d + 1)  # fmt: skip
            if n == 3:
                continue
            begin = start + n * HOUR
            write_acc(root, every(begin, begin + 2 * HOUR, 200), source=f"A{n}",
                      number=d + 1)  # fmt: skip
            light(root, every(begin, begin + 5 * HOUR, 60_000 // n), source=f"L{n}",
                  number=d + 1)  # fmt: skip
        reference(root, person, DAYS)
    return again(root, **changes)


def again(root: Path, **changes):
    """The study file once more, with other settings."""
    sensors = {
        "gps": {"references": "references"},
        "accelerometer": {"profile": acc_profile()},
        "ambient_light": {"profile": light_profile()},
    }
    for stream, own in changes.pop("sensors", {}).items():
        sensors[stream].update(own)
    given = {"eligibility": SETS, "bins": {"widths_ms": [HOUR, 60_000]}, **changes}
    return study(root, tables_of_people(), sensors=sensors, **given)


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    root = tmp_path_factory.mktemp("study")
    return root, run(make(root))


@pytest.fixture
def copy(first, tmp_path):
    """The study after its first run. What a test does to its results is undone.

    The recordings stay untouched: one that is written again is another file.
    """
    root, kept = first[0], tmp_path / "kept"
    shutil.copytree(root / "out", kept, symlinks=True)
    yield root
    shutil.rmtree(root / "out")
    shutil.copytree(kept, root / "out", symlinks=True)
    again(root)


def same_tables(one: Result, other: Result, but=("status",)) -> None:
    assert set(one.tables) == set(other.tables) == set(PUBLISHED)
    for name, table in one.tables.items():
        if name not in but:
            assert_frame_equal(table, other.tables[name], obj=name)


def stage_words(found: Result, prefix: str = "") -> dict[str, set[str]]:
    return {
        k: set(v) for k, v in found.summary["stages"].items() if k.startswith(prefix)
    }


# Results ------------------------------------------------------------------------------


def test_all_sensors_can_be_eligible_together(first):
    found = first[1]
    assert found.summary["published"], found.summary
    own = found.rows("joint_eligibility", combination="gps+accelerometer+ambient_light")
    decided = own.groupby("participant_id", observed=True)["decision"].agg(set)
    assert decided["P1"] == decided["P2"] == {"eligible"}
    assert decided["P3"] == {"unavailable"}
    pair = found.rows("joint_support", combination="gps+accelerometer")
    pair = pair.set_index("participant_id")["supported_ms"]
    # Motion of two hours lies wholly inside the GPS of eight.
    assert set(pair["P1"]) == {2 * HOUR - 200}
    assert set(pair["P3"]) == {0}
    counted = found.rows("light_in_support", participant_id="P1")
    # Light starts with motion, once a minute; two hours of it meet support.
    assert set(counted["n_light_in_support"]) == {120}
    people = found.one(
        "cohort_accounting", unit="participants", category="with_eligible_window",
        scope="eligibility:main:gps+accelerometer+ambient_light",
    )  # fmt: skip
    assert (people["n"], people["n_total"]) == (2, 3)


def test_requested_and_eligible_time_stand_side_by_side(first):
    summary = (
        first[1]
        .rows(
            "cohort_summary",
            grouping="all",
            combination="gps",
            measure="occupied_hours",
        )
        .set_index("population")
    )
    assert summary.loc["requested", "denominator"] == 3 * 48
    assert summary.loc["eligible:main", "denominator"] == 3 * 48
    triple = first[1].rows(
        "cohort_summary", grouping="all", measure="occupied_hours",
        combination="gps+accelerometer+ambient_light",
    ).set_index("population")  # fmt: skip
    assert triple.loc["requested", ["n_participants", "denominator"]].tolist() == [
        3,
        144,
    ]
    assert triple.loc["eligible:main", ["n_participants", "denominator"]].tolist() == [
        2,
        96,
    ]
    levels = first[1].rows("cohort_summary", grouping="phone_platform")["level"]
    assert set(levels) == {"ios", "android"}
    levels = first[1].rows("cohort_summary", grouping="cadence")["level"]
    assert "ambient_light=1 Hz" in set(levels) and "gps=not_given" in set(levels)


def test_every_count_reconciles_with_its_parts(first):
    found = first[1]
    joint = found.tables["joint_occupancy"]
    assert (
        joint["n_bins"]
        == joint["n_occupied"] + joint["n_not_occupied"] + joint["n_unknown"]
    ).all()
    keys = ["window_key", "bin_ms"]
    patterns = found.tables["bin_patterns"].groupby(keys, observed=True)["n_bins"].sum()
    whole = found.rows("joint_occupancy", combination="gps").set_index(keys)["n_bins"]
    assert patterns.sort_index().equals(whole.sort_index())
    support = found.tables["joint_support"].dropna(subset=["supported_ms"])
    parts = support[["supported_ms", "unknown_ms", "not_supported_ms"]].sum(axis=1)
    assert (parts == support["member_ms"]).all()
    assert (support["supported_ms"] <= support["union_ms"]).all()
    # The profile of daily windows without overlap adds up to the windows.
    profile = found.rows("time_profile", population="requested", dimension="all")
    for name in ("gps", "accelerometer", "gps+accelerometer"):
        total = profile.loc[profile["combination"] == name, "supported_ms"].sum()
        assert (
            total == found.rows("joint_support", combination=name)["supported_ms"].sum()
        )
    for dimension in ("study_day", "local_hour", "weekday"):
        own = found.rows("time_profile", population="requested", dimension=dimension)
        for column in ("n_hours", "n_hours_occupied", "requested_ms"):
            assert own[column].sum() == profile[column].sum()


# Reuse --------------------------------------------------------------------------------


def test_nothing_is_read_or_made_twice(first, copy):
    found = run(load_multimodal_study(copy / "study.yaml"), reuse_only=True)
    assert found.summary["published"]
    assert found.summary["raw_access"]["total"] == 0
    assert set.union(*stage_words(found).values()) == {"reused"}
    same_tables(first[1], found)
    # Without the option the files are compared by name, size and time only.
    found = run(load_multimodal_study(copy / "study.yaml"))
    assert found.summary["raw_access"]["files_opened"] == 0


def test_reuse_only_refuses_what_it_would_have_to_read(tmp_path):
    made = make(tmp_path)
    found = run(made, reuse_only=True)
    assert not found.summary["published"] and found.summary["failed"] == 3
    assert found.summary["raw_access"]["total"] == 0
    assert set(found.tables["sensor_windows"]["evidence_state"]) == {"failed"}
    assert len(found.tables["windows"]) == 6
    assert not (made.root / "published").exists()


@pytest.mark.parametrize(
    ("changes", "computed", "opened"),
    [
        # Only the decision changes: no file, no measure, no evidence again.
        (
            {"sensors": {"accelerometer": {"profile": acc_profile(0.5)}}},
            {"accelerometer.own_eligibility"},
            0,
        ),
        ({"eligibility": {}}, set(), 0),
        ({"devices": "single"}, set(), 0),
        # Bins are counted from rows, and which readings support time is kept.
        (
            {"bins": {"widths_ms": [HOUR, 120_000]}},
            {f"{s}.counts" for s in ("gps", "accelerometer", "ambient_light")},
            14,  # 6 of GPS, 4 of motion and 4 of light, each opened once
        ),
        ({"light_in_support": False}, set(), 0),
    ],
    ids=["acc rule", "sets", "devices", "bins", "light"],
)
def test_a_change_makes_only_what_depends_on_it(copy, changes, computed, opened):
    found = run(again(copy, **changes))
    assert found.summary["published"], found.summary["errors"]
    made = {k for k, v in stage_words(found).items() if "computed" in v}
    assert made == computed
    assert found.summary["raw_access"]["files_opened"] == opened


def test_a_changed_file_touches_its_sensor_and_person_only(first, tmp_path):
    made = make(tmp_path)
    run(made)
    start = ms(DAYS[0]) + 8 * HOUR
    write_gps(tmp_path, every(start, start + 4 * HOUR, 30_000), source="G2")
    found = run(made)
    words = found.tables["status"].set_index("participant_id")["stages"]
    for person in ("P1", "P3"):
        assert "computed" not in words[person]
    made = {w.split(":")[0] for w in words["P2"].split("|") if w.endswith("computed")}
    assert {"gps.support", "gps.counts"} <= made
    # Light keeps its counts; only those inside the changed support are new.
    assert {m for m in made if not m.startswith("gps")} == {"ambient_light.in_support"}
    before = first[1].rows("joint_support", participant_id="P1").reset_index(drop=True)
    after = found.rows("joint_support", participant_id="P1").reset_index(drop=True)
    assert_frame_equal(before, after)


def test_other_windows_keep_the_supported_time(copy):
    found = run(again(copy, windows={"kind": "daily", "timezone": "Europe/Paris"}))
    words = stage_words(found)
    assert words["accelerometer.support"] == {"computed"}  # other enrollment bounds
    found = run(again(copy, bins={"widths_ms": [HOUR], "anchor": "utc_epoch"}))
    assert stage_words(found)["accelerometer.support"] == {"reused"}


def test_a_damaged_stage_is_made_again(first, copy):
    made = load_multimodal_study(copy / "study.yaml")
    for path in (made.root / "evidence").glob("gps.support/*/support_runs.parquet"):
        path.write_bytes(path.read_bytes()[:-20])
    found = run(made)
    assert stage_words(found)["gps.support"] == {"computed"}
    same_tables(first[1], found)


# Ways of running ----------------------------------------------------------------------


@pytest.mark.parametrize("way", ["workers", "chunks"])
def test_no_way_of_running_changes_a_result(first, tmp_path, way):
    if way == "workers":
        made = make(tmp_path, computation={"workers": 3})
    else:
        acc, lux = acc_profile(), light_profile()
        acc["ingestion"]["chunk_rows"] = 1111
        lux["computation"] = {"chunk_rows": 97}
        gps = yaml.safe_load((CONFIGS / "gps" / "daily_ema_v1.yaml").read_text())
        gps = gps.get("gps", gps)
        gps["computation"] = {**gps.get("computation", {}), "chunk_rows": 53}
        own = {"accelerometer": acc, "ambient_light": lux, "gps": gps}
        made = make(tmp_path, sensors={k: {"profile": v} for k, v in own.items()})
    found = run(made)
    assert found.summary["published"], found.summary["errors"]
    same_tables(first[1], found)
    memory = found.summary["memory"]
    assert 0 < memory["peak_aggregate_rss_bytes"] < memory["budget_bytes"]
    if way == "workers":
        assert memory["max_workers_at_once"] > 1
    assert found.summary["settings_hash"] is not None


def test_memory_never_exceeds_the_lowest_limit(tmp_path, monkeypatch):
    acc = acc_profile()
    acc["computation"]["memory_fraction"] = 0.25
    made = make(tmp_path, sensors={"accelerometer": {"profile": acc}})
    settings = study_module.SensorSettings(made)
    assert settings.memory_fraction(made) == 0.25
    with pytest.raises(ValueError, match="memory_fraction"):
        again(tmp_path, computation={"memory_fraction": 0.6})


def test_a_breach_publishes_nothing(copy, monkeypatch):
    made = load_multimodal_study(copy / "study.yaml")
    before = os.readlink(made.root / "published")
    real = study_module.MultimodalRun.run_one

    def breach(self, *args):
        out = real(self, *args)
        self.memory.record(self.memory.limit_bytes + 1)
        return out

    monkeypatch.setattr(study_module.MultimodalRun, "run_one", breach)
    with pytest.raises(MemoryBreachError):
        run(made)
    assert os.readlink(made.root / "published") == before
    assert check_multimodal_study(made)["published"]


def test_a_step_that_does_not_fit_fails_with_all_rows(copy, monkeypatch):
    made = again(copy, bins={"widths_ms": [HOUR]})
    from cortex2_engine.execution.memory import MemoryBudgetError
    from cortex2_engine.multimodal import evidence

    real = evidence._READ["accelerometer"]

    def small(run, episode_id, lo, hi, new):
        if "P2" in episode_id:
            raise MemoryBudgetError("Stopped before reading: too little room.")
        return real(run, episode_id, lo, hi, new)

    monkeypatch.setitem(evidence._READ, "accelerometer", small)
    found = run(made)
    assert not found.summary["published"]
    status = found.tables["status"].set_index("participant_id")
    assert status["processing_state"].to_dict() == {
        "P1": "complete",
        "P2": "failed",
        "P3": "complete",
    }
    assert len(found.tables["joint_support"]) == 6 * 7
    states = found.rows("co_observation", participant_id="P2", n_sensors=3)["state"]
    assert set(states) == {"processing_failed"}


def test_one_failed_sensor_leaves_the_others(copy, monkeypatch):
    made = again(copy, bins={"widths_ms": [HOUR]})
    from cortex2_engine.multimodal import evidence

    def broken(*_):
        raise OSError("/a/path/that/must/not/be/shown")

    monkeypatch.setitem(evidence._READ, "ambient_light", broken)
    found = run(made)
    assert not found.summary["published"]
    status = found.tables["status"].set_index("participant_id")
    # The third person has no light file, so nothing had to be read.
    assert status["failed_sensors"].dropna().to_dict() == {
        "P1": "ambient_light",
        "P2": "ambient_light",
    }
    assert "/a/path" not in json.dumps(found.summary)
    assert found.tables["status"]["error"].isna().all()
    pair = found.rows("joint_support", combination="gps+accelerometer")
    assert (pair["unknown_ms"] >= 0).all() and pair["supported_ms"].max() > 0
    row = found.rows("light_in_support")
    assert set(row["reason"]) == {"ambient_light:failed:OSError"} | (
        {"accelerometer:no_source_file"}
    )


def test_evidence_that_differs_from_the_sensor_stops_publication(copy, monkeypatch):
    made = again(copy, bins={"widths_ms": [HOUR]})
    from cortex2_engine.multimodal import evidence

    real = evidence._READ["accelerometer"]

    def one_less(*args):
        counters, n = real(*args)
        for counter in counters.values():
            counter.n -= 1
        return counters, n

    monkeypatch.setitem(evidence._READ, "accelerometer", one_less)
    shutil.rmtree(made.root / "evidence")
    found = run(made)
    assert not found.summary["published"]
    assert "RuntimeError" in found.summary["errors"]


# Publication --------------------------------------------------------------------------


def everything(folder: Path) -> dict[str, bytes | str]:
    return {
        str(p.relative_to(folder)): os.readlink(p) if p.is_symlink() else p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_symlink() or p.is_file()
    }


def test_a_run_for_persons_is_never_published(copy):
    made = load_multimodal_study(copy / "study.yaml")
    before = everything(made.root / "generations")
    front = os.readlink(made.root / "published")
    for people in (["P1"], list(PEOPLE)):
        found = run(made, participants=people)
        assert not found.summary["published"]
        assert set(found.tables["windows"]["participant_id"]) == set(people)
        assert found.summary["n_participants"] == len(people)
    assert everything(made.root / "generations") == before
    assert os.readlink(made.root / "published") == front
    with pytest.raises(ValueError, match="not in the study"):
        run(made, participants=["nobody"])


@pytest.mark.parametrize("where", ["_write_tables", "_check_generation"])
def test_an_interrupted_run_leaves_the_published_study(copy, monkeypatch, where):
    made = load_multimodal_study(copy / "study.yaml")
    single = copy / "out" / "gps_observed"
    single.mkdir()
    (single / "run.json").write_text("{}")
    before = everything(copy / "out" / "multimodal" / "aligned" / "generations")
    front = os.readlink(made.root / "published")

    def stop(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(study_module, where, stop)
    with pytest.raises(KeyboardInterrupt):
        run(made)
    monkeypatch.undo()
    assert everything(made.root / "generations") == before
    assert os.readlink(made.root / "published") == front
    assert (single / "run.json").read_text() == "{}"
    notes = [json.loads(p.read_text()) for p in (made.root / "attempts").glob("*.json")]
    assert sorted(n["state"] for n in notes) == ["interrupted", "published"]
    left = [p for p in (made.root / "attempts").iterdir() if p.is_dir()]
    assert not any((p / ".parts").exists() or (p / "run.json").exists() for p in left)
    assert check_multimodal_study(made)["published"]


def test_the_study_before_can_be_brought_back(copy):
    made = load_multimodal_study(copy / "study.yaml")
    old = os.readlink(made.root / "published")
    run(again(copy, bins={"widths_ms": [HOUR]}))
    assert os.readlink(made.root / "published") != old
    assert (made.root / old / "run.json").exists()
    (made.root / "published").unlink()
    (made.root / "published").symlink_to(old)
    assert check_multimodal_study(made)["published"]


def test_a_check_sees_other_settings_plans_and_tables(copy):
    made = load_multimodal_study(copy / "study.yaml")
    assert check_multimodal_study(made)["n_windows"] == 6
    with pytest.raises(RuntimeError, match="other settings"):
        check_multimodal_study(again(copy, devices="single"))
    again(copy)
    links = pd.read_csv(copy / "links.csv")
    links.loc[0, "source_participant_id"] = "G9"
    links.to_csv(copy / "links.csv", index=False)
    with pytest.raises(RuntimeError, match="another plan"):
        check_multimodal_study(made)
    again(copy)
    tables = made.root / "tables"
    shutil.copyfile(tables / "enrollments.parquet", tables / "windows.parquet")
    with pytest.raises(RuntimeError, match="does not read back"):
        check_multimodal_study(made)


def test_nothing_saved_holds_a_reading_a_place_or_a_path(first):
    root, found = first
    folder = root / "out"
    names = {c for t in TABLES.values() for c in t}
    assert not names & {"latitude", "longitude", "lux", "x", "y", "z", "timestamp"}
    text = json.dumps(found.summary | {"root": None, "study_root": None})
    assert str(root) not in text and "P1" not in text and "G1" not in text
    evidence = folder / "multimodal" / "aligned" / "evidence"
    # A stage of 28,800 readings holds a few runs and counts.
    assert sum(p.stat().st_size for p in evidence.rglob("*.parquet")) < 600_000


# Tables, command, example -------------------------------------------------------------


def test_the_command_runs_reuses_and_checks(copy):
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}

    def command(*options):
        return subprocess.run(
            [sys.executable, "-m", "cortex2_engine.cli", "multimodal",
             "--config", str(copy / "study.yaml"), *options],
            env=env, capture_output=True, text=True, check=False,
        )  # fmt: skip

    done = command("--reuse-only")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["raw_access"]["total"] == 0
    assert json.loads(command("--check").stdout)["published"]
    assert command("--check", "--reuse-only").returncode != 0
    one = json.loads(command("--participant", "P1").stdout)
    assert not one["published"] and one["n_enrollments"] == 1
    shutil.rmtree(copy / "out" / "multimodal" / "aligned" / "evidence")
    assert command("--reuse-only").returncode == 1


def test_a_null_needs_a_stated_reason(tmp_path):
    from cortex2_engine.multimodal.tables import table_of

    row = dict.fromkeys(TABLES["window_parts"], 0) | {"window_key": None}
    with pytest.raises(ValueError, match="holds nulls"):
        table_of([row], "window_parts")
    with pytest.raises(ValueError, match="does not know"):
        table_of([row | {"extra": 1}], "window_parts")
    assert write_parts(iter([]), tmp_path / "x.parquet", "window_parts", {}) == 0
