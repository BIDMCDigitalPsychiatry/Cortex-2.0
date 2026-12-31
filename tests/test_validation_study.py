"""Running, reusing and publishing a validation study. Synthetic recordings only."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from multimodal_synthetic import HOUR, MINUTE, every, ms, supplied
from multimodal_synthetic import run as run_reference
from pandas.testing import assert_frame_equal
from test_multimodal_study import DAYS, again, make
from typer.testing import CliRunner

from cortex2_engine import cli
from cortex2_engine.execution import memory as memory_module
from cortex2_engine.execution.memory import MemoryBreachError, MemoryMeasurementError
from cortex2_engine.multimodal import load_multimodal_study
from cortex2_engine.validation import (
    ValidationStudy,
    check_validation,
    plan_validation,
    read_table,
    run_validation,
)
from cortex2_engine.validation import (
    study as study_module,
)
from cortex2_engine.validation.tables import PUBLISHED

ACC, GPS, LIGHT = "accelerometer", "gps", "ambient_light"
#: 8 of 24 h are recorded by GPS, 2 h by the accelerometer and 5 h by light.
CRITERIA = {
    GPS: {"min_hours_observed": 8},
    ACC: {"min_hours_observed": 2},
    LIGHT: {"min_observations": 100},
}
SETTINGS = {
    "is_synthetic": True,
    "hourly": "hourly",
    "reference_windows": CRITERIA,
    "loss": {
        "retained": [0.5], "replicates": 1, "slot_ms": 10 * MINUTE,
        "placements": ["active", "09:00"], "thin": {ACC: 2},
    },
    "mechanisms": {"kinds": ["random", "activity"], "low_share": 0.5, "replicates": 1},
    "synchrony": {"replicates": 1},
    "reliability": {"period_days": 1, "block_days": 1, "min_windows": 1},
    "resolution": {"anchors": ["window_start"]},
    "timing": {"known_motion_minutes": 1},
    "statistics": {"n_bootstrap": 100, "min_participants": 3},
    "thresholds": {
        "candidates": {
            "motion_2h": {"stream": ACC, "measures": ["original_jerk", "mad_native_5hz"],
                          "require": {"min_hours_observed": 2}},
            "mad_45_45": {"stream": ACC, "measures": ["mad_native_5hz"],
                          "epoch_rules": "readings_and_slots",
                          "require": {"min_epoch_coverage": 0.05}},
        },
        "epoch_rules": {
            "readings_and_slots": {
                "kind": "per_feature", "measures": ["mad_native_5hz"],
                "min_n_used": {"mad_native_5hz": 45},
                "min_occupied_slots": {"mad_native_5hz": 45},
            }
        },
    },
}  # fmt: skip


def settings(root: Path, **changes) -> ValidationStudy:
    given = {**SETTINGS, **changes}
    given.setdefault("studies", {k: root / f"{k}.yaml" for k in ("daily", "hourly")})
    return ValidationStudy(name="checked", output_dir=root / "val", **given)


class Found:
    """A run with its tables at hand."""

    def __init__(self, study: ValidationStudy, **options):
        self.summary = run_validation(study, **options)
        folder = Path(self.summary["root"]) / "tables"
        self.tables = {p.stem: read_table(p)[0] for p in folder.glob("*.parquet")}

    def rows(self, table: str, **where) -> pd.DataFrame:
        own = self.tables[table]
        for column, value in where.items():
            own = own[own[column].astype(object) == value]
        return own

    def of(self, table: str, family: str, pattern: str, **where) -> pd.DataFrame:
        kinds = self.rows("experiments", family=family, pattern=pattern)
        own = self.rows(table, **where)
        return own[own["experiment_id"].isin(kinds["experiment_id"])]


def references(root: Path) -> None:
    """The three persons of the multimodal tests, by day and by clock hour."""
    assert run_reference(make(root, profile="daily")).summary["published"]
    shutil.copy(root / "study.yaml", root / "daily.yaml")
    start = ms(DAYS[0])
    rows = [
        row
        for p in ("P1", "P2", "P3")
        for h in range(48)
        for row in supplied((f"h{h:02d}", start + h * HOUR, start + (h + 1) * HOUR),
                            person=p, enrollment=f"E-{p}")
    ]  # fmt: skip
    pd.DataFrame(rows).to_csv(root / "hours.csv", index=False)
    windows = {"kind": "supplied", "table": "hours.csv"}
    made = again(root, profile="hourly", windows=windows)
    assert run_reference(made).summary["published"]
    shutil.move(root / "study.yaml", root / "hourly.yaml")


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    root = tmp_path_factory.mktemp("validation")
    references(root)
    before = everything(root / "out")
    found = Found(settings(root, computation={"workers": 3}))
    # What a worker is granted is enough for all of its work.
    memory = found.summary["memory"]
    assert (memory["max_workers_at_once"], memory["n_rerun_alone"]) == (3, 0)
    # The references are only read.
    assert everything(root / "out") == before
    return root, found


@pytest.fixture
def copy(first, tmp_path):
    """The run as it was published first. What a test does to it is undone."""
    root, kept = first[0], tmp_path / "kept"
    shutil.copytree(root / "val", kept, symlinks=True)
    yield root
    shutil.rmtree(root / "val", ignore_errors=True)
    shutil.copytree(kept, root / "val", symlinks=True)


def everything(folder: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(folder)): (p.stat().st_mtime_ns, p.stat().st_size)
        for p in folder.rglob("*")
        if p.is_file()
    }


def same_results(one: Found, other: Found) -> None:
    assert set(one.tables) == set(other.tables) == set(PUBLISHED)
    for name, table in one.tables.items():
        if name != "status":
            assert_frame_equal(table, other.tables[name], obj=name)
    assert one.summary["figures"] == other.summary["figures"]


# Loss -------------------------------------------------------------------------------------


def test_nothing_lost_gives_the_published_study(first):
    """The run itself refuses a control that differs in any table; here by value."""
    root, found = first
    assert found.summary["published"], found.summary["error_texts"]
    assert set(found.tables["status"]["control"]) == {"same"}
    folder = load_multimodal_study(root / "daily.yaml").root / "tables"
    theirs = pd.read_parquet(folder / "sensor_features.parquet")
    keys = ["window_key", "stream", "device_id", "measure_id"]
    ours = found.of("paired", "control", "none").astype({k: str for k in keys})
    ours = ours.set_index(keys)["value"]
    theirs = theirs.astype({k: str for k in keys}).set_index(keys)["value"]
    assert len(ours) == len(theirs) > 40
    old = theirs.reindex(ours.index).to_numpy(float)
    assert np.array_equal(ours.to_numpy(float), old, equal_nan=True)
    rows = found.of("paired", "control", "none")
    assert (rows["error"].dropna() == 0).all()
    assert (
        rows["reference_decision"].astype(str) == rows["decision"].astype(str)
    ).all()


def test_complete_loss_keeps_every_window_and_says_why(first):
    found = first[1]
    windows = found.of("realized_loss", "loss", "complete")
    assert len(windows) == 3 * 2 * 3
    had = windows["n_reference"].fillna(0) > 0
    assert set(windows.loc[had, "evidence_state"]) == {"absent"}
    assert (windows.loc[had, "n_observations"] == 0).all()
    pairs = found.of("paired", "loss", "complete")
    assert pairs["error"].notna().sum() == (pairs["measure_id"] == "n_valid").sum() - 2
    lost = pairs[pairs["computability"] == "lost"]
    assert set(lost.loc[lost["stream"] == ACC, "reason"]) == {"no_available_epoch"}
    assert set(lost.loc[lost["stream"] == LIGHT, "reason"]) == {"no_observation"}
    assert not pairs["decision"].astype(str).str.contains(":eligible").any()
    # Attrition is told where the error has nothing to say.
    rows = found.rows("loss_summary", pattern="complete", grouping="all",
                      measure_id="original_jerk", weighting="participant")  # fmt: skip
    rows = rows.set_index("statistic")
    assert pd.isna(rows.loc["mean_absolute_error", "estimate"])
    assert rows.loc["mean_absolute_error", "reason"] == "no_value"
    assert rows.loc["computability_lost", "estimate"] == 1.0


def test_equal_loss_in_other_patterns_is_told_apart(first):
    found = first[1]
    gaps = {}
    for pattern in ("distributed", "contiguous", "repeated"):
        own = found.of("realized_loss", "loss", pattern, stream=GPS)
        assert (own["removed_ms"] == 12 * HOUR).all()  # Of every day of 24 h.
        gaps[pattern] = own["longest_gap_ms"].astype(float).mean()
    assert gaps["contiguous"] > gaps["repeated"] > gaps["distributed"]


def test_an_outage_that_nothing_known_can_place_is_named(first):
    """Motion is known for two hours, and the outage would last for seven."""
    status = first[1].tables["status"].set_index("participant_id")
    assert set(status["n_not_identifiable"][:2]) == {1}
    assert set(status["reasons"][:2]) == {
        "activity_not_known_for_any_outage_of_this_length"
    }
    assert "no_activity_known" in status.loc["P3", "reasons"]


def test_thinned_readings_are_no_5_hz_recording(first):
    pairs = first[1].of("paired", "thinning", "thinned", stream=ACC)
    pairs = pairs[pairs["reference_value"].notna()]
    names = pairs["measure_id"].astype(str)
    native = pairs[names.str.contains("native")]
    assert len(native) == 3 * 4 and native["value"].isna().all()
    reasons = {"rate_not_admitted_as_5_hz", "no_available_epoch"}
    assert "rate_not_admitted_as_5_hz" in set(native["reason"]) <= reasons
    assert pairs.loc[names == "original_jerk", "value"].notna().all()


def test_stillness_and_darkness_stay_values(first):
    """The people of this study lie still under constant light."""
    pairs = first[1].of("paired", "loss", "distributed")
    pairs = pairs[pairs["value"].notna()]
    values = pairs.groupby("measure_id", observed=True)["value"].agg(["min", "max"])
    for measure in ("original_jerk", "mad_native_5hz", "enmo_native_5hz"):
        assert values.loc[measure].tolist() == [0.0, 0.0]
    assert values.loc["vector_magnitude_native_5hz"].tolist() == [1.0, 1.0]
    zeros = pairs[pairs["measure_id"] == "original_jerk"]
    assert zeros["relative_error"].isna().all() and (zeros["error"] == 0).all()


def test_every_requested_window_is_accounted_for(first):
    found = first[1]
    own = found.tables["accounting"]
    sums = own.groupby(["scope", "stream", "item"], observed=True, dropna=False)
    assert (sums["n_windows"].sum() == 6).all() and (own["n_requested"] == 6).all()
    whole = found.rows("populations", population="requested")
    assert (whole["n_windows"] == 6).all() and (whole["n_participants"] == 3).all()
    # The third person has no motion and is counted among those without.
    motion = found.rows("populations", population="computable", item="original_jerk")
    row = motion.iloc[0]
    assert (row["n_windows"], row["n_participants_without"]) == (4, 1)
    hours = found.rows("missingness_profile", dimension="phone_platform")
    assert hours.groupby("stream", observed=True)["n_hours"].sum().eq(144).all()
    parts = hours["n_unknown"] + hours["n_empty"] + hours["n_observed"]
    assert (parts == hours["n_hours"]).all()


def test_shipped_rules_stay_as_they_are(first):
    rules = first[1].tables["threshold_rules"].set_index("rule")
    assert "shipped:covered" in rules.index
    status = rules["status"].astype(str)
    assert set(status[~rules.index.str.startswith("shipped:")]) == {
        "experimental_candidate"
    }
    results = first[1].rows("threshold_results", pattern="all")
    assert "mad_45_45" in set(results["rule"])
    assert set(first[1].tables["threshold_choices"]["recommendation"]) == {"withheld"}


# Plan and reuse ---------------------------------------------------------------------------


def test_a_plan_promises_no_less_than_is_read(first, copy):
    shutil.rmtree(copy / "val")
    promised = plan_validation(settings(copy))["raw_access"]["files_at_most"]
    opened = first[1].summary["raw_access"]["files_opened"]
    assert 0.8 * promised <= opened <= promised


def test_a_plan_writes_and_opens_nothing(first, copy):
    before = everything(copy)
    plan = plan_validation(settings(copy))
    assert (
        plan["work"]["n_to_compute"] == 0 and plan["raw_access"]["files_at_most"] == 0
    )
    assert plan["raw_access"]["possible_with_reuse_only"]
    more = settings(copy, loss={**SETTINGS["loss"], "retained": [0.5, 0.2]})
    plan = plan_validation(more)
    # Three patterns for three persons; two sources files of a day, read twice at most.
    assert plan["work"]["n_to_compute"] == 9
    assert plan["raw_access"]["files_at_most"] == 3 * 2 * (6 + 6 + 2)
    assert plan["memory"]["budget_bytes"] <= plan["memory"]["physical_bytes"] / 2
    assert plan["memory"]["largest_estimate_bytes"] > 0
    analyses = pd.DataFrame(plan["analyses"])
    assert analyses.loc[analyses["state"] == "unavailable", "reason"].notna().all()
    drift = analyses[analyses["analysis"] == "drift of a clock"].iloc[0]
    assert drift["reason"] == "no_outside_clock"
    assert everything(copy) == before


@pytest.mark.parametrize("way", ["again", "one process", "reuse only"])
def test_no_way_of_running_changes_a_result(first, copy, way):
    root, found = first
    if way == "one process":  # From nothing. The first run had three workers.
        shutil.rmtree(root / "val")
    other = Found(settings(copy), reuse_only=way == "reuse only")
    assert other.summary["published"], other.summary["error_texts"]
    same_results(found, other)
    opened = other.summary["raw_access"]["total"]
    fresh = way == "one process"
    assert opened == (found.summary["raw_access"]["total"] if fresh else 0)


@pytest.mark.parametrize(
    ("changes", "computed"),
    [
        ({"statistics": {"n_bootstrap": 120, "min_participants": 3}}, set()),
        ({"reference_windows": {**CRITERIA, GPS: {"min_hours_observed": 7}}}, set()),
        ({"figures": ["original_jerk"]}, set()),
        (
            {
                "thresholds": {
                    "candidates": {},
                    "epoch_rules": SETTINGS["thresholds"]["epoch_rules"],
                    "version": "2",
                }
            },
            set(),
        ),
        (
            {"timing": {"burst_ms": {GPS: 5, ACC: 5, LIGHT: 5}, "known_motion": False}},
            {"cadence"},
        ),
        ({"seed": 9}, {"loss", "synchrony", "mechanism"}),
    ],
    ids=["statistics", "criteria", "figures", "candidates", "cadence", "seed"],
)
def test_a_change_makes_only_what_depends_on_it(copy, changes, computed):
    found = Found(settings(copy, **changes), reuse_only=not computed)
    assert found.summary["published"], found.summary["error_texts"]
    stages = found.summary["stages"]
    assert {k.split(":")[0] for k in stages if k.endswith("computed")} == computed
    if "seed" in changes:  # Complete loss and placed outages know no chance.
        assert stages["loss:reused"] == 3 and stages["placement:reused"] == 3
    if not computed:
        assert found.summary["raw_access"]["total"] == 0


def test_published_evidence_alone_answers_what_it_can(copy):
    """Nothing was ever computed for this run, and no source file may be opened."""
    study = settings(
        copy,
        analyses=["reliability", "missingness", "resolution"],
        loss={"studies": []},
        resolution={"studies": []},
    )
    study.name = "published_only"
    plan = plan_validation(study)
    assert plan["raw_access"]["possible_with_reuse_only"]
    found = Found(study, reuse_only=True)
    assert found.summary["published"], found.summary["not_published_because"]
    assert found.summary["raw_access"]["total"] == 0
    for name in ("missingness_profile", "outages", "populations", "accounting",
                 "stability_pairs", "resolution", "joint_retention"):  # fmt: skip
        assert len(found.tables[name]), name
    assert not len(found.tables["paired"]) and not len(found.tables["experiments"])


def test_an_epoch_rule_is_part_of_what_was_saved(copy):
    grid = json.loads(json.dumps(SETTINGS["thresholds"]))
    grid["epoch_rules"]["readings_and_slots"]["min_n_used"]["mad_native_5hz"] = 44
    study = settings(copy, thresholds=grid)
    before = os.readlink(study.root / "published")
    found = Found(study, reuse_only=True)
    assert not found.summary["published"]
    assert found.summary["not_published_because"] == [
        "not every enrollment is complete"
    ]
    assert found.summary["raw_access"]["total"] == 0
    assert "may read no source file" in found.summary["error_texts"][0]
    assert os.readlink(study.root / "published") == before
    assert check_validation(settings(copy))["published"]


def test_work_that_was_stopped_is_taken_up(first, copy, monkeypatch):
    shutil.rmtree(copy / "val")
    real, n = study_module.compute_outcome, [0]

    def stop(*args, **options):
        n[0] += 1
        if n[0] == 8:
            raise KeyboardInterrupt
        return real(*args, **options)

    monkeypatch.setattr(study_module, "compute_outcome", stop)
    with pytest.raises(KeyboardInterrupt):
        run_validation(settings(copy))
    monkeypatch.undo()
    root = settings(copy).root
    assert not (root / "published").exists()
    note = json.loads(next((root / "attempts").glob("*.json")).read_text())
    assert note["state"] == "interrupted" and note["raw_access"]["files_opened"] > 0
    found = Found(settings(copy))
    assert sum(v for k, v in found.summary["stages"].items() if "reused" in k) == 7
    same_results(first[1], found)


# Refusals ---------------------------------------------------------------------------------


def unpublished(study: ValidationStudy, error, monkeypatch) -> dict:
    """Runs a study that must fail; its published result and nothing else is left."""
    before = os.readlink(study.root / "published")
    kept = everything(study.root / "generations")
    with pytest.raises(error):
        run_validation(study)
    monkeypatch.undo()
    assert os.readlink(study.root / "published") == before
    assert everything(study.root / "generations") == kept
    assert check_validation(study)["published"]
    notes = [
        json.loads(p.read_text()) for p in (study.root / "attempts").glob("*.json")
    ]
    left = [p for p in (study.root / "attempts").iterdir() if p.is_dir()]
    assert not any((p / ".parts").exists() or (p / "run.json").exists() for p in left)
    return max(notes, key=lambda n: n["attempt"])


@pytest.mark.parametrize("where", ["_analyse", "draw_figures", "_check_generation"])
def test_an_interrupted_run_leaves_the_published_one(copy, monkeypatch, where):
    def stop(*_, **__):
        raise KeyboardInterrupt

    monkeypatch.setattr(study_module, where, stop)
    note = unpublished(settings(copy), KeyboardInterrupt, monkeypatch)
    assert note["state"] == "interrupted"


def test_a_breach_and_a_blind_moment_publish_nothing(copy, monkeypatch):
    real = study_module.ValidationRun.run_one

    def breach(self, *args):
        out = real(self, *args)
        self.memory.record(self.memory.limit_bytes + 1)
        return out

    monkeypatch.setattr(study_module.ValidationRun, "run_one", breach)
    note = unpublished(settings(copy), MemoryBreachError, monkeypatch)
    assert note["memory"]["breach"]["measured_bytes"] > note["memory"]["budget_bytes"]

    def blind(self, *args):
        out = real(self, *args)
        self.memory.record_failure("OSError")
        return out

    monkeypatch.setattr(study_module.ValidationRun, "run_one", blind)
    note = unpublished(settings(copy), MemoryMeasurementError, monkeypatch)
    assert note["memory"]["failure"] is not None


def test_a_breach_of_a_worker_is_kept(copy, monkeypatch):
    """A worker's own guard passes its breach to the parent, which ends the run."""

    def too_much(tasks, *, target, job, guard, done, **_):
        class Pipe:
            def send(self, answer):
                self.answer = answer

            def close(self):
                pass

        pipe = Pipe()
        target(pipe, {**job(tasks[0]), "grant": 1})  # Any memory is too much.
        assert pipe.answer["breach"] is not None
        guard.record(guard.limit_bytes + 1)
        guard.check("a worker's answer")

    monkeypatch.setattr(study_module, "run_in_workers", too_much)
    study = settings(copy, computation={"workers": 2})
    unpublished(study, MemoryBreachError, monkeypatch)


def test_a_table_that_does_not_fit_stops_the_run(copy, monkeypatch):
    real = memory_module.MemoryGuard.require

    def small(self, extra, stage):
        if stage == "reading saved outcomes":
            raise memory_module.MemoryBudgetError("Stopped: too little room.")
        return real(self, extra, stage)

    monkeypatch.setattr(memory_module.MemoryGuard, "require", small)
    note = unpublished(settings(copy), memory_module.MemoryBudgetError, monkeypatch)
    assert note["error"] == "Stopped: too little room."


def test_a_reference_that_changed_is_not_used(copy, tmp_path):
    study = settings(copy, studies={"daily": copy / "daily.yaml",
                                    "hourly": copy / "nowhere.yaml"})  # fmt: skip
    before = os.readlink(study.root / "published")
    found = Found(study)
    assert found.summary["not_published_because"] == [
        "a reference study cannot be used"
    ]
    assert found.summary["refused_references"] == {
        "hourly": "cannot_be_opened:FileNotFoundError"
    }
    assert found.summary["raw_access"]["total"] == 0
    rows = found.rows("availability", study_label="hourly", state="unavailable")
    assert len(rows) >= 2
    assert os.readlink(study.root / "published") == before


def test_a_control_that_differs_is_no_reference(copy, monkeypatch):
    from cortex2_engine.validation import variants

    shutil.rmtree(copy / "val" / "validation" / "checked" / "outcomes")
    real = variants._between
    monkeypatch.setattr(variants.LossRun, "compute", _one_reading_more(variants))
    found = Found(settings(copy))
    assert real is variants._between
    assert not found.summary["published"]
    assert set(found.summary["errors"]) == {"ReferenceChanged"}
    assert found.summary["stages"] == {}


def _one_reading_more(variants):
    real = variants.LossRun.compute

    def compute(self, enrollment_id):
        tables, evidence, epochs = real(self, enrollment_id)
        tables["sensor_windows"][0]["n_observations"] += 1
        return tables, evidence, epochs

    return compute


def test_a_check_sees_other_settings_and_files(copy):
    study = settings(copy)
    assert check_validation(study)["published"]
    with pytest.raises(RuntimeError, match="other settings"):
        check_validation(settings(copy, seed=3))
    figure = next((study.root / "figures").glob("*.svg"))
    text = figure.read_text()
    figure.write_text(text + " ")
    with pytest.raises(RuntimeError, match="figure"):
        check_validation(study)
    figure.write_text(text)
    path = study.root / "tables" / "paired.parquet"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(Exception, match=r".+"):
        check_validation(study)


def test_nothing_saved_holds_a_reading_a_place_or_a_path(first):
    root, found = first
    names = {c for t in found.tables.values() for c in t.columns}
    assert not names & {"timestamp", "latitude", "longitude", "lux", "x", "y", "z",
                        "source_file", "path"}  # fmt: skip
    folder = root / "val"
    for path in (
        *folder.rglob("*.json"),
        *folder.rglob("*.svg"),
        *folder.rglob("*.md"),
    ):
        assert str(root) not in path.read_text(), path.name
    readings = 2 * 2 * 2 * 3600 * 5
    assert max(len(t) for t in found.tables.values()) < readings
    assert not any(p.name == "work" for p in folder.rglob("*"))


def test_the_command_plans_runs_reuses_and_checks(copy):
    path = copy / "validation.yaml"
    raw = settings(copy).model_dump(mode="json")
    raw["output_dir"], raw["studies"] = "val", {k: f"{k}.yaml" for k in raw["studies"]}
    path.write_text(json.dumps(raw))
    call = CliRunner().invoke
    done = call(cli.app, ["validation", "--config", str(path), "--plan"])
    assert done.exit_code == 0 and json.loads(done.output)["work"]["n_to_compute"] == 0
    done = call(cli.app, ["validation", "--config", str(path), "--reuse-only"])
    assert done.exit_code == 0 and json.loads(done.output)["published"]
    done = call(cli.app, ["validation", "--config", str(path), "--check"])
    assert done.exit_code == 0
    raw["seed"] = 77
    path.write_text(json.dumps(raw))
    done = call(cli.app, ["validation", "--config", str(path), "--reuse-only"])
    assert done.exit_code == 1 and not json.loads(done.output)["published"]
    done = call(cli.app, ["validation", "--config", str(path), "--plan", "--check"])
    assert done.exit_code == 2


def test_figures_are_plain_labelled_and_marked_as_made_up(first):
    root, found = first
    folder = settings(root).root / "figures"
    kinds = {n[0] for n in found.summary["figures"] if n.endswith(".svg")}
    captions = (folder / "captions.md").read_text()
    # Two days have no weekday in common, so nothing can be matched between them.
    assert kinds == {"2", "3", "4", "5"} and "- Figure type 1:" in captions
    for name in found.summary["figures"]:
        if name.endswith(".svg"):
            text = (folder / name).read_text()
            assert "Synthetic example" in text and "<title" not in text
            assert captions.count(f"`{name}`") == 1
    assert captions.count("**Figure ") == len(found.summary["figures"]) - 1


def test_known_schedules_change_jerk_and_not_the_motion(first):
    rows = first[1].tables["known_motion"].astype({"measure_id": str, "schedule": str})
    jerk = rows[rows["measure_id"] == "original_jerk"].set_index("schedule")
    assert jerk.loc["even_5hz", "difference"] == 0
    slow = [s for s in jerk.index if not jerk.loc[s, "rate_admitted"]]
    assert slow and jerk.loc[slow, "value"].notna().all()
    others = rows[(rows["measure_id"] != "original_jerk") & ~rows["rate_admitted"]]
    assert others["value"].isna().all() and others["reason"].notna().all()


def test_recorded_times_are_described_by_what_the_sensor_is(first):
    own = first[1].rows("cadence", dimension="all")
    motion = own[own["stream"] == ACC]
    assert (motion["p50_ms"].sub(200).abs() <= 2).all()
    assert (motion["nominal_departure"].abs() < 0.01).all()
    light = own[own["stream"] == LIGHT]
    # Light follows no schedule, so nothing of it is late or missing.
    assert light["nominal_ms"].isna().all() and light["nominal_departure"].isna().all()
    assert set(own["clock_drift"]) == {"not_identifiable"}
    assert set(every(0, 3, 1)) == {0, 1, 2}
