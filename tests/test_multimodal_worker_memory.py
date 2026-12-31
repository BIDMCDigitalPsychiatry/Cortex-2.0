"""A worker above its own share of the limit runs once more alone. Synthetic data only.

The limits are small numbers beside a normal process. No memory is used up.
"""

from __future__ import annotations

import pytest
from multimodal_synthetic import run
from pandas.testing import assert_frame_equal
from test_multimodal_shared_source import made as make
from test_multimodal_shared_source import record

from cortex2_engine.accelerometer.study.memory import MemoryGuard
from cortex2_engine.multimodal import study as runner
from cortex2_engine.multimodal.tables import OF_UNIT, PUBLISHED

MIB = 1024**2


def test_a_share_that_was_too_small_costs_one_more_try(tmp_path, monkeypatch):
    """Real processes. Any of them has more than 60 MiB."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for name in "ab":
        record(tmp_path / name, False)
    plain = run(make(tmp_path / "a", False))
    monkeypatch.setattr(runner.MultimodalRun, "estimate", lambda *_: 60 * MIB)
    again = run(make(tmp_path / "b", False, computation={"workers": 2}))
    assert again.summary["published"], again.summary["errors"]
    memory = again.summary["memory"]
    assert memory["n_rerun_alone"] == 2 and memory["max_workers_at_once"] == 2
    assert memory["breach"] is None and memory["stop_reason"] is None
    for name in PUBLISHED:
        if name != "status":
            assert_frame_equal(plain.tables[name], again.tables[name])


class Answer:
    sent, closed = None, False

    def send(self, what):
        self.sent = what

    def close(self):
        self.closed = True


@pytest.mark.parametrize("grant", [1, 60 * MIB])
def test_a_worker_above_its_share_answers_and_says_so(tmp_path, grant):
    record(tmp_path, False)
    study = make(tmp_path, False)
    settings = runner.SensorSettings(study)
    plan = runner.make_plan(study)
    enrollment = plan.enrollments["enrollment_id"].iloc[0]
    guard = MemoryGuard(8 * 1024 * MIB)
    parent = runner.MultimodalRun(study, settings, plan, memory=guard)
    connection = Answer()
    runner._worker(connection, {
        "grant": grant, "study": study, "settings": settings, "plan": plan,
        "reuse_only": False, "made": parent.sensors.inventories(), "enrollment_id": enrollment,
        "folder": tmp_path / "work",
    })  # fmt: skip
    answer = connection.sent
    assert connection.closed and answer["breach"].limit_bytes == grant
    assert answer["status"]["processing_state"] == "failed"
    assert answer["status"]["error_type"] == "MemoryBreachError"
    # Its parent has the room to write what failed.
    parent.write_failure(enrollment, tmp_path / "work", answer["unwritten"])
    assert all((tmp_path / "work" / f"{n}.parquet").exists() for n in OF_UNIT)


def test_very_many_windows_are_part_of_what_a_worker_needs(tmp_path):
    record(tmp_path, False)
    study = make(tmp_path, False)
    settings = runner.SensorSettings(study)
    plan = runner.make_plan(study)
    guard = MemoryGuard(8 * 1024 * MIB)
    enrollment = plan.enrollments["enrollment_id"].iloc[0]
    one = runner.MultimodalRun(study, settings, plan, memory=guard)
    few = one.estimate(enrollment)
    real = plan.of_enrollment
    windows, links = real(enrollment)
    many = windows.loc[windows.index.repeat(1000)]
    plan.__dict__["of_enrollment"] = lambda _: (many, links)
    extra = 999 * len(windows) * runner.ROWS_PER_WINDOW * runner.BYTES_PER_TABLE_ROW
    assert one.estimate(enrollment) - few == extra
