"""One limit on memory holds everywhere in a validation run.

The limits here are made small or are only looked at. No test uses up the memory of the
computer; the real processes are those of ``test_shared_processing.py``.
"""

from __future__ import annotations

import json
import os

import pytest
from multimodal_synthetic import MINUTE, every, one_person, run, write_acc
from test_multimodal_corrections import T, asked
from test_multimodal_study import acc_profile

from cortex2_engine.execution import memory as memory_module
from cortex2_engine.execution.memory import (
    MemoryBreachError,
    MemoryBudgetError,
    MemoryGuard,
    MemoryMeasurementError,
    physical_memory_bytes,
)
from cortex2_engine.multimodal import study as multimodal_runner
from cortex2_engine.validation import (
    ValidationStudy,
    check_validation,
    plan_validation,
    run_validation,
)
from cortex2_engine.validation import references as references_module
from cortex2_engine.validation import study as runner

ACC, GPS, LIGHT = "accelerometer", "gps", "ambient_light"
ONLY = {GPS: None, LIGHT: None}


def made(root, *, own=0.5, study=0.5, sensor=0.5, workers=1) -> ValidationStudy:
    """A small published study and a validation run, each with its own share."""
    root.mkdir(exist_ok=True)
    write_acc(root, T + every(0, MINUTE, 200), hz=5)
    profile = acc_profile()
    profile["computation"] = {
        **profile.get("computation", {}), "memory_fraction": sensor,
    }  # fmt: skip
    two = one_person("2025-06-02", gps=None, ambient_light=None)
    two["enrollments"].append(("P2", "E2", "2025-06-02", "2025-06-02"))
    link = {**two["source_links"][0], "participant_id": "P2", "enrollment_id": "E2",
            "source_participant_id": "A2"}  # fmt: skip
    two["source_links"].append(link)
    write_acc(root, T + every(0, MINUTE, 200), source="A2", hz=5)
    reference = asked(
        root, ("w", 0, MINUTE), tables=two,
        sensors={**ONLY, ACC: {"profile": profile}},
        computation={"memory_fraction": study},
    )  # fmt: skip
    assert run(reference).summary["published"]
    return ValidationStudy(
        name="x", output_dir=root / "val", studies={"own": root / "study.yaml"},
        reference_windows={GPS: {}, ACC: {}, LIGHT: {}}, is_synthetic=True,
        analyses=["resolution"], synchrony={"replicates": 1},
        statistics={"n_bootstrap": 100},
        computation={"memory_fraction": own, "workers": workers},
    )  # fmt: skip


@pytest.fixture
def seen(monkeypatch):
    """Every guard that is made, and every stage at which one is asked."""
    limits, stages = [], []
    real_init, real_check = MemoryGuard.__init__, MemoryGuard.check

    def init(self, limit_bytes, *args, **more):
        limits.append(limit_bytes)
        real_init(self, limit_bytes, *args, **more)

    def check(self, stage):
        stages.append((self.limit_bytes, stage))
        return real_check(self, stage)

    monkeypatch.setattr(MemoryGuard, "__init__", init)
    monkeypatch.setattr(MemoryGuard, "check", check)
    return limits, stages


@pytest.mark.parametrize(
    "shares",
    [
        {"own": 0.5, "study": 0.35, "sensor": 0.2},
        {"own": 0.2, "study": 0.5, "sensor": 0.35},
        {"own": 0.35, "study": 0.2, "sensor": 0.5},
    ],
    ids=["sensor", "validation", "multimodal"],
)
def test_the_lowest_share_holds_on_every_path(tmp_path, seen, shares):
    study = made(tmp_path / "a", **shares)
    lowest = memory_module.memory_limit_bytes(0.2)
    assert lowest == pytest.approx(0.2 * physical_memory_bytes(), abs=1)
    limits, stages = seen
    calls = {
        "plan": lambda: plan_validation(study)["memory"],
        "run": lambda: run_validation(study)["memory"],
        "reuse": lambda: run_validation(study, reuse_only=True)["memory"],
        "check": lambda: check_validation(study)["memory"],
    }
    for name, call in calls.items():
        limits.clear()
        stages.clear()
        memory = call()
        assert (memory["memory_fraction"], memory["budget_bytes"]) == (0.2, lowest), (
            name
        )
        # One guard, and no stage under any other.
        assert limits == [lowest], name
        assert {limit for limit, _ in stages} == {lowest}, name
        words = [stage for _, stage in stages]
        assert any("reference" in w for w in words), name
        if name == "run":
            for part in ("writing tables", "drawing", "checking the run",
                         "writing the run summary"):  # fmt: skip
                assert any(part in w for w in words), part


def test_workers_share_that_limit(tmp_path, monkeypatch):
    study = made(tmp_path / "a", own=0.5, study=0.35, sensor=0.2, workers=2)
    real, given = runner.run_in_workers, []

    def watched(tasks, **more):
        given.append((more["guard"].limit_bytes, more["workers"]))
        return real(tasks, **more)

    monkeypatch.setattr(runner, "run_in_workers", watched)
    found = run_validation(study)
    assert found["published"], found["error_texts"]
    lowest = memory_module.memory_limit_bytes(0.2)
    assert given == [(lowest, 2)]
    assert found["memory"]["budget_bytes"] == lowest
    assert found["memory"]["peak_aggregate_rss_bytes"] <= lowest


def kept(study):
    root = study.root
    return os.readlink(root / "published"), {
        str(p.relative_to(root)): p.read_bytes()
        for p in (root / "generations").rglob("*") if p.is_file()
    }  # fmt: skip


def test_a_small_limit_stops_before_the_first_table_is_read(tmp_path, monkeypatch):
    """The references are checked under the limit, and before it nothing is read."""
    study = made(tmp_path / "a", sensor=0.2)
    run_validation(study)
    before = kept(study)
    # A computer on which 0.2 of the memory is less than this process has.
    monkeypatch.setattr(memory_module, "physical_memory_bytes", lambda: 64 * 1024**2)

    def never(*_, **__):
        raise AssertionError("a table was read above the limit")

    monkeypatch.setattr(multimodal_runner, "read_table", never)
    monkeypatch.setattr(references_module, "make_plan", never)
    for call in (plan_validation, run_validation, check_validation):
        with pytest.raises((MemoryBreachError, MemoryBudgetError)):
            call(study)
    monkeypatch.undo()
    assert kept(study) == before
    assert check_validation(study)["published"]


@pytest.mark.parametrize("call", [plan_validation, run_validation, check_validation])
def test_a_limit_met_in_a_reference_is_no_refused_reference(
    tmp_path, monkeypatch, call
):
    study = made(tmp_path / "a")
    run_validation(study)
    before = kept(study)
    real = MemoryGuard.check

    def blind(self, stage):
        if "reference" in stage:
            self.record_failure("OSError")
        return real(self, stage)

    monkeypatch.setattr(MemoryGuard, "check", blind)
    with pytest.raises(MemoryMeasurementError):
        call(study)
    monkeypatch.undo()
    assert kept(study) == before
    if call is run_validation:
        notes = [json.loads(p.read_text())
                 for p in (study.root / "attempts").glob("*.json")]  # fmt: skip
        assert "failed" in {n["state"] for n in notes}
        note = next(n for n in notes if n["state"] == "failed")
        assert note["memory"]["failure"] is not None
        assert note["raw_access"]["files_opened"] == 0
