"""Published studies are compared only where they read the same recordings.

Synthetic recordings only. The expected answers are written here by hand: at rest Original
Jerk is 0, and x that goes from 0.5 g to 0 and back every 200 ms gives 2.5 g/s.
"""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from multimodal_synthetic import (
    HOUR,
    MINUTE,
    every,
    one_person,
    run,
    study,
    supplied,
    write_acc,
    write_gps,
)
from multimodal_synthetic import light as write_lux
from test_validation_scales import (
    MIDNIGHT,
    change_of,
    compare,
    compared,
    comparing,
    has_no_number,
    lengths,
    mean_of,
    minutes,
    published,
)
from test_validation_study import Found

from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.execution.memory import (
    MemoryBudgetError,
    MemoryGuard,
    tree_rss_bytes,
)
from cortex2_engine.io.recordings import Fingerprint, differing, overall
from cortex2_engine.io.source_files import RawAccess
from cortex2_engine.multimodal import (
    check_multimodal_study,
    load_multimodal_study,
    run_multimodal_study,
)
from cortex2_engine.multimodal import study as joint_study
from cortex2_engine.validation import check_validation, plan_validation
from cortex2_engine.validation import study as runner
from cortex2_engine.validation.drawing import ticks
from cortex2_engine.validation.proofs import (
    OTHER_VERSION,
    UNCLEAR,
    UNPROVEN,
    reached,
)
from cortex2_engine.validation.references import DAMAGED, NO_TABLE
from cortex2_engine.validation.variants import ReferenceChanged, check_untouched

ACC, GPS, LIGHT = "accelerometer", "gps", "ambient_light"
PAIR = "1_hour_with_1_day"
DAY_MS = 24 * HOUR
HOURS = lengths(0, 1, HOUR)
ONE_DAY = (("P1", "E1", 0, 1),)
NOTHING = {"files_at_most": 0, "bytes_at_most": 0, "possible_with_reuse_only": True}


# One recording that is replaced ---------------------------------------------------------


def recording(root, moving, *, source="A1", number=1, day=0, hour=9, shift=0, n=1):
    """Whole minutes at 5 Hz. Every version of a file has the same number of bytes."""
    times = MIDNIGHT + day * DAY_MS + hour * HOUR + shift + every(0, n * MINUTE, 200)
    x = [f"{0.5 * moving * (i % 2 == 0):.1f}" for i in range(len(times))]
    folder = Path(root) / "raw" / "acc"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"acc_{source}_{number}.csv"
    rows = (f"{t},{v},0.0,1.0,phone,g,5.0" for t, v in zip(times, x, strict=True))
    head = "timestamp,x,y,z,device_id,unit,sampling_hz"
    path.write_text("\n".join([head, *rows]) + "\n")
    return path


def replaced(path: Path, make) -> None:
    """Another content in the same place, with the old size and time of modification."""
    before = path.stat()
    make()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def daily(root, **more):
    return published(root, "daily", people=ONE_DAY, **more)


def hourly(root, **more):
    return published(root, "hourly", HOURS, people=ONE_DAY, **more)


@pytest.fixture
def opened(monkeypatch):
    """Counts every opening and listing of a sensor file, however it is asked for."""
    seen = Counter()
    stream = RawAccess.stream

    def counting(self, location, purpose):
        seen[purpose] += 1
        return stream(self, location, purpose)

    monkeypatch.setattr(RawAccess, "stream", counting)
    return seen


def without_a_comparison(found, reason, stream=ACC):
    has_no_number(found, PAIR)
    rows = found.rows("scale_comparisons", comparison=PAIR)
    assert set(rows["reason"]) == {reason}
    rows = found.rows("scale_features", comparison=PAIR, stream=stream)
    assert len(rows) and (rows["compared_ms"] == 0).all()
    assert set(rows["reason"]) == {reason}
    told = found.rows("scale_recordings", comparison=PAIR, stream=stream)
    return told.set_index("study_label")


@pytest.mark.parametrize("way", ["rewritten", "same size and time"])
def test_two_versions_of_a_recording_give_no_effect_of_length(tmp_path, way, opened):
    path = recording(tmp_path, moving=False)
    studies = {"daily": daily(tmp_path)}
    if way == "rewritten":
        recording(tmp_path, moving=True)
    else:
        replaced(path, lambda: recording(tmp_path, moving=True))
    studies["hourly"] = hourly(tmp_path)
    assert sum(opened.values()) == 2 * 3  # Per study a scan and two passes.
    opened.clear()
    # The published studies are enough: the recordings are not there any more.
    shutil.move(tmp_path / "raw", tmp_path / "away")
    made = comparing(tmp_path, {}, studies=studies)
    assert plan_validation(made)["raw_access"] == NOTHING
    for options in ({}, {"reuse_only": True}):
        found = Found(made, **options)
        assert found.summary["published"], found.summary["not_published_because"]
        told = without_a_comparison(found, OTHER_VERSION)
        assert told.loc["hourly", "state"] == "different_versions"
        assert told.loc["hourly", "n_other_version"] == 1
        assert told.loc["daily", "state"] == "same_recording"
        own = {"population": "own"}
        assert mean_of(found, "1_hour", **own)["estimate"] == pytest.approx(2.5)
        assert mean_of(found, "1_day", **own)["estimate"] == 0
        assert found.summary["raw_access"]["total"] == 0
    assert check_validation(made)["published"]
    # No figure has the two side by side, and the list of figures says why.
    drawn = Path(found.summary["root"]) / "figures"
    assert not (drawn / "5_window_lengths_original_jerk.svg").exists()
    text = " ".join(p.read_text() for p in drawn.glob("*.md"))
    assert "not known to have read the same recordings" in " ".join(text.split())
    changes = (drawn / "5_window_length_changes_original_jerk.svg").read_text()
    assert "not compared: the studies read different versions" in changes
    assert "2.5" not in changes
    assert not opened
    # The older study is made again. Then nothing differs.
    shutil.move(tmp_path / "away", tmp_path / "raw")
    with pytest.raises(RuntimeError, match="other reference studies"):
        daily(tmp_path)
        check_validation(made)
    found = Found(made)
    change = change_of(found, PAIR, "1_hour")
    assert (change["estimate"], change["n_participants"]) == (0, 1)
    assert change["compared_ms"] == DAY_MS
    for scale in ("1_hour", "1_day"):
        assert mean_of(found, scale, comparison=PAIR)["estimate"] == pytest.approx(2.5)
    assert set(found.rows("scale_recordings")["state"]) == {"same_recording"}


def test_a_result_that_did_not_look_at_the_recordings_is_refused(tmp_path, monkeypatch):
    recording(tmp_path, moving=False)
    studies = {"daily": daily(tmp_path)}
    recording(tmp_path, moving=True)
    studies["hourly"] = hourly(tmp_path)
    made = comparing(tmp_path, {}, studies=studies)
    with monkeypatch.context() as before:
        before.setattr(runner, "MATCHING_VERSION", "1.0")
        assert Found(made).summary["published"]
        assert check_validation(made)["published"]
    with pytest.raises(RuntimeError, match="another version"):
        check_validation(made)
    without_a_comparison(Found(made), OTHER_VERSION)
    assert check_validation(made)["published"]


@pytest.mark.parametrize("shift", [1, 100, HOUR])
def test_a_shift_in_time_with_equal_counts_is_another_recording(tmp_path, shift):
    path = recording(tmp_path, moving=True)
    studies = {"daily": daily(tmp_path)}
    replaced(path, lambda: recording(tmp_path, moving=True, shift=shift))
    studies["hourly"] = hourly(tmp_path)
    found = compare(tmp_path, studies)
    told = without_a_comparison(found, OTHER_VERSION)
    assert told.loc["hourly", "n_other_version"] == 1


# Two folders ------------------------------------------------------------------------------


def two_folders(root, make_one, make_other):
    one, other = root / "one", root / "other"
    make_one(one)
    make_other(other)
    return {"daily": daily(one), "hourly": hourly(other)}


def test_the_same_names_in_two_folders_are_not_the_same_recording(tmp_path):
    studies = two_folders(
        tmp_path, lambda r: recording(r, False), lambda r: recording(r, True)
    )
    without_a_comparison(compare(tmp_path, studies), OTHER_VERSION)


def test_copies_are_compared_and_a_difference_of_length_is_found(tmp_path):
    """One minute that moves and three at rest in the next hour.

    The day has 2.5 / 4 = 0.625 g/s. The hours have 2.5 and 0, on average 1.25.
    """

    def make(root, first, then):
        recording(root, True, number=first, hour=9)
        recording(root, False, number=then, hour=10, n=3)

    studies = two_folders(tmp_path, lambda r: make(r, 1, 2), lambda r: make(r, 40, 77))
    for path in (tmp_path / "other" / "raw" / "acc").iterdir():
        os.utime(path, (1_000_000_000, 1_000_000_000))
    found = compare(tmp_path, studies)
    change = change_of(found, PAIR, "1_hour")
    assert change["estimate"] == pytest.approx(1.25 - 0.625)
    assert change["compared_ms"] == DAY_MS
    assert set(found.rows("scale_recordings")["state"]) == {"same_recording"}


# What a change leaves, and what it can reach ----------------------------------------------


def test_a_change_on_one_day_leaves_the_days_that_it_cannot_reach(tmp_path):
    people = (("P1", "E1", 0, 8),)
    for day in range(8):
        recording(tmp_path, moving=False, day=day, number=day)
    studies = {"daily": published(tmp_path, "daily", people=people)}
    recording(tmp_path, moving=True, day=3, number=3)
    windows = lengths(0, 8, HOUR)
    studies["hourly"] = published(tmp_path, "hourly", windows, people=people)
    found = compare(tmp_path, studies)
    rows = compared(found, PAIR)
    assert rows["n_windows"].to_dict() == {"1_hour": 7 * 24, "1_day": 7}
    assert set(rows["elapsed_ms"]) == {7 * DAY_MS}
    assert rows["windows_left_out"].tolist() == [
        f"{OTHER_VERSION}:24", f"{OTHER_VERSION}:1",
    ]  # fmt: skip
    change = change_of(found, PAIR, "1_hour")
    assert (change["estimate"], change["compared_ms"]) == (0, 7 * DAY_MS)
    assert change["not_compared_ms"] == f"{OTHER_VERSION}:{DAY_MS}"
    # A change on a day that is not compared changes nothing.
    windows = lengths(0, 2, HOUR)
    studies["hourly"] = published(tmp_path, "hourly", windows, people=people)
    found = compare(tmp_path, studies)
    rows = compared(found, PAIR)
    assert rows["n_windows"].to_dict() == {"1_hour": 48, "1_day": 2}
    assert set(rows["n_observations"]) == {600}


def test_a_change_beside_a_day_is_told_apart(tmp_path):
    """The hour after midnight changed. The day before may rest on it, and it is unsure."""
    people = (("P1", "E1", 0, 3),)
    for day, hour in ((0, 9), (1, 9), (2, 0)):
        recording(tmp_path, moving=False, day=day, hour=hour, number=day)
    studies = {"daily": published(tmp_path, "daily", people=people)}
    recording(tmp_path, moving=True, day=2, hour=0, number=2)
    windows = lengths(0, 3, HOUR)
    studies["hourly"] = published(tmp_path, "hourly", windows, people=people)
    rows = compared(compare(tmp_path, studies), PAIR)
    assert rows["n_windows"].to_dict() == {"1_hour": 24, "1_day": 1}
    assert set(rows.loc["1_day", "windows_left_out"].split("|")) == {
        f"{OTHER_VERSION}:1", f"{UNCLEAR}:1",
    }  # fmt: skip


def test_what_a_changed_hour_can_reach():
    def table(*cells):
        rows = [("A1", c * HOUR, (c + 1) * HOUR, "x") for c in cells]
        names = ["source", "start_ms", "end_ms", "fingerprint"]
        return pd.DataFrame(rows, columns=names)

    def units(word):
        return pd.DataFrame({"source": ["A1"], "read_in": [word]})

    def spread(stream, hour, one, other=None, words=("g", "g"), gap=1000):
        cells = [table(*one), table(*(one if other is None else other))]
        found = reached(
            table(hour)[["source", "start_ms", "end_ms"]], cells,
            [units(w) for w in words], ["source"], stream, gap,
        )  # fmt: skip
        return tuple(found[["start_ms", "end_ms"]].iloc[0])

    # A light reading or a fix reaches as far as two of them are joined.
    assert spread(LIGHT, 5, [5]) == (5 * HOUR - 1000, 6 * HOUR + 1000)
    assert spread(GPS, 5, [5], gap=60_000) == (5 * HOUR - 60_000, 6 * HOUR + 60_000)
    # The accelerometer: the UTC day, and hours in a row with one more on either side.
    assert spread(ACC, 30, [30]) == (24 * HOUR, 48 * HOUR)
    assert spread(ACC, 47, [46, 47, 48, 49, 51]) == (24 * HOUR, 51 * HOUR)
    assert spread(ACC, 47, [47], [47, 48]) == (24 * HOUR, 50 * HOUR)
    # Without one known unit in both studies it is all of the source.
    for words in (("g", None), (None, None), ("g", "m/s^2")):
        start, end = spread(ACC, 30, [30], words=words)
        assert start == 0 and end > 10**12


# Without a proof ----------------------------------------------------------------------------


def as_published_before(path: Path) -> None:
    """The study as it was before studies said what they read."""
    root = load_multimodal_study(path).root
    summary = json.loads((root / "run.json").read_text())
    del summary["tables"]["recordings"], summary["code"]["recordings"]
    (root / "tables" / "recordings.parquet").unlink()
    (root / "run.json").write_text(json.dumps(summary))
    for folder in (root / "evidence").glob("*.recording"):
        shutil.rmtree(folder)


def test_an_older_publication_is_described_and_not_compared(tmp_path, opened):
    recording(tmp_path, moving=True)
    studies = {"daily": daily(tmp_path), "hourly": hourly(tmp_path)}
    as_published_before(studies["daily"])
    opened.clear()
    made = comparing(tmp_path, {}, studies=studies)
    plan = plan_validation(made)
    assert plan["raw_access"] == NOTHING
    problems = [r["recordings_problem"] for r in plan["references"]]
    assert problems == [NO_TABLE, None]
    found = Found(made)
    told = without_a_comparison(found, UNPROVEN)
    assert told.loc["daily", ["state", "problem"]].tolist() == ["not_proven", NO_TABLE]
    for scale in ("1_hour", "1_day"):
        own = mean_of(found, scale, population="own")
        assert own["estimate"] == pytest.approx(2.5)
    assert check_validation(made)["published"]
    # No proof is made up from the files of today, and none of them is opened for it.
    old = load_multimodal_study(studies["daily"])
    with pytest.raises(RuntimeError, match="another version"):
        check_multimodal_study(old)
    refused = run_multimodal_study(old, reuse_only=True)
    assert not refused["published"]
    assert not opened
    # The refused try left the older publication in use.
    assert check_multimodal_study(old, needs_recordings=False)["published"]
    # Run again it reads the recordings, although all that it had saved is still there.
    again = run(old)
    assert again.summary["published"]
    assert again.summary["raw_access"]["files_opened"] == 2
    change = change_of(Found(made), PAIR, "1_hour")
    assert (change["estimate"], change["compared_ms"]) == (0, DAY_MS)


@pytest.mark.parametrize("way", ["missing", "changed", "inconsistent", "one source"])
def test_a_damaged_proof_allows_no_comparison(tmp_path, way):
    recording(tmp_path, moving=True)
    studies = {"daily": daily(tmp_path), "hourly": hourly(tmp_path)}
    root = load_multimodal_study(studies["daily"]).root
    path = root / "tables" / "recordings.parquet"
    if way == "missing":
        path.unlink()
    elif way == "changed":
        path.write_bytes(path.read_bytes()[:-1] + b"x")
    else:  # A table that reads back and does not hold together.
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        rows = table.to_pylist()
        if way == "inconsistent":
            next(r for r in rows if r["scope"] == "hour")["n_rows"] += 1
        else:
            rows = [r for r in rows if r["scope"] == "hour"]
        pq.write_table(type(table).from_pylist(rows, schema=table.schema), path)
        summary = json.loads((root / "run.json").read_text())
        facts = joint_study.file_facts(path, len(rows))
        summary["tables"]["recordings"] = facts
        (root / "run.json").write_text(json.dumps(summary))
    found = compare(tmp_path, studies)
    told = without_a_comparison(found, UNPROVEN)
    assert told.loc["daily", "state"] == "not_proven"
    assert told.loc["daily", "n_without_proof"] == 1
    problem = told.loc["daily", "problem"]
    assert problem == DAMAGED if way in ("missing", "changed") else pd.isna(problem)
    assert mean_of(found, "1_day", population="own")["estimate"] == pytest.approx(2.5)
    with pytest.raises((RuntimeError, OSError, ValueError)):
        check_multimodal_study(load_multimodal_study(studies["daily"]))


# Saved results and files that change --------------------------------------------------------


def value_of(path, statistic="value"):
    root = load_multimodal_study(path).root
    table = pd.read_parquet(root / "tables" / "sensor_features.parquet")
    own = table[table["measure_id"].astype(str).eq("original_jerk")]
    return own[statistic].dropna().tolist()


def test_a_new_file_never_gets_the_saved_values_of_the_old(tmp_path):
    """Size and time of modification are those of the file that was read before."""
    path = recording(tmp_path, moving=False)
    made = daily(tmp_path)
    assert set(value_of(made)) == {0}
    before = check_multimodal_study(load_multimodal_study(made))
    replaced(path, lambda: recording(tmp_path, moving=True))
    refused = run_multimodal_study(load_multimodal_study(made), reuse_only=True)
    assert not refused["published"] and refused["raw_access"]["total"] == 0
    kept = check_multimodal_study(load_multimodal_study(made))
    assert kept["created_utc"] == before["created_utc"]
    done = run(load_multimodal_study(made))
    assert done.summary["published"] and set(value_of(made)) == {2.5}
    # The result rests on this content now, and nothing is read for it again.
    done = run(load_multimodal_study(made), reuse_only=True)
    assert done.summary["published"] and done.summary["raw_access"]["total"] == 0


def test_a_file_that_moves_into_the_period_unnoticed_is_found(tmp_path):
    """The saved inventory has the old bounds, and by these the file has no row here."""
    path = recording(tmp_path, moving=True, day=5)
    made = daily(tmp_path)
    assert not value_of(made)
    replaced(path, lambda: recording(tmp_path, moving=True, day=0))
    assert run(load_multimodal_study(made)).summary["published"]
    assert value_of(made) == [2.5]


@pytest.mark.parametrize(
    ("when", "workers"),
    [("between passes", 1), ("before the switch", 1), ("before the switch", 2)],
)
def test_a_file_that_changes_during_a_run_publishes_nothing(
    tmp_path, monkeypatch, when, workers
):
    path = recording(tmp_path, moving=False)
    people = (("P1", "E1", 0, 1), ("P2", "E2", 0, 1))
    recording(tmp_path, moving=False, source="A2")
    links = [("E1", "A1"), ("E2", "A2")]
    more = {"computation": {"workers": workers}}
    made = published(tmp_path, "daily", people=people, links=links, **more)
    kept = check_multimodal_study(load_multimodal_study(made))
    recording(tmp_path, moving=False, n=2)
    changed = tmp_path / "changed"

    def change():
        if not changed.exists():
            changed.touch()
            replaced(path, lambda: recording(tmp_path, moving=True, n=2))

    if when == "between passes":
        read = joint_study.read_evidence

        def reading(stream, run_, link, *rest):
            if str(link.source_participant_id) == "A1":
                change()
            return read(stream, run_, link, *rest)

        monkeypatch.setattr(joint_study, "read_evidence", reading)
    else:
        check = joint_study._check_generation

        def checking(*args):
            check(*args)
            change()

        monkeypatch.setattr(joint_study, "_check_generation", checking)
    try:
        assert not run_multimodal_study(load_multimodal_study(made))["published"]
    except RuntimeError as error:
        assert "changed while the study ran" in str(error)
    monkeypatch.undo()
    now = check_multimodal_study(load_multimodal_study(made))
    assert now["created_utc"] == kept["created_utc"]
    # Nothing of the disturbed run is taken for the new file.
    assert run(load_multimodal_study(made)).summary["published"]
    assert sorted(value_of(made)) == [0, 2.5]


def test_an_outcome_of_a_loss_needs_the_recording_of_its_study(tmp_path):
    recording(tmp_path, moving=True)
    made = daily(tmp_path)
    recording(tmp_path, moving=True, hour=11, number=2)
    opened = runner.load_studies(comparing(tmp_path, {}, studies={"daily": made}))
    guard = opened.guard()
    found = runner.ask(comparing(tmp_path, {}, studies={"daily": made}), opened, guard)
    one = found.references["daily"]
    rows = one.read("recordings").to_dict("records")
    check_untouched(one, "E1", rows)
    hour = next(r for r in rows if r["scope"] == "hour")
    # A mask took rows away: that says nothing.
    check_untouched(one, "E1", [{**hour, "n_rows": 20, "fingerprint": "other"}])
    for other in ({"fingerprint": "other"}, {"n_rows": hour["n_rows"] + 1},
                  {"start_ms": hour["start_ms"] + HOUR}):  # fmt: skip
        with pytest.raises(ReferenceChanged, match="not those that the published"):
            check_untouched(one, "E1", [{**hour, **other}])


def test_a_saved_outcome_is_not_used_after_a_hidden_replacement(tmp_path):
    """The control of the study was saved. It is made again and tells of the new file."""
    path = recording(tmp_path, moving=False)
    made = daily(tmp_path)
    loss = {"studies": ["daily"], "retained": [0.5], "patterns": ["distributed"],
            "replicates": 1, "placements": [], "slot_ms": 300_000}  # fmt: skip
    asked = comparing(tmp_path, {}, studies={"daily": made}, loss=loss,
                      analyses=["sampling"], timing={"known_motion": False})  # fmt: skip
    first = Found(asked).summary
    assert first["published"]
    assert plan_validation(asked)["raw_access"] == NOTHING
    replaced(path, lambda: recording(tmp_path, moving=True))
    assert plan_validation(asked)["raw_access"]["files_at_most"] > 0
    second = runner.run_validation(asked)
    assert not second["published"]
    assert second["errors"] == {"ReferenceChanged": 1}
    # The result before stays, and it is still that of its own references.
    assert check_validation(asked)["created_utc"] == first["created_utc"]


@pytest.mark.parametrize(
    "low, high",
    [(0, 0), (1, 1), (-1, -1), (0, 1e-300), (1, 1 + 2**-52), (0.3, 0.1 + 0.2),
     (60, 60.00000000000001), (-1.1, -1.0999999999999999), (0, 1e-8), (2, 5)],
)  # fmt: skip
def test_equal_means_give_an_axis_with_a_width(low, high):
    """Lengths made from one recording can have means that differ by rounding only."""
    marks = ticks(low, high)
    assert marks[0] <= low + 1e-9 and high - 1e-9 <= marks[-1]
    assert len(set(marks)) == len(marks) > 1


# Three sensors of one phone -----------------------------------------------------------------

PHONE = "S1"
CHANGES = {
    ACC: lambda root: write_acc(
        root, START + every(0, 10 * MINUTE, 200), source=PHONE, device="p", hz=5,
        xyz=np.tile([0.1, 0.0, 1.0], (3000, 1)),
    ),
    GPS: lambda root: write_gps(
        root, START + every(0, 10 * MINUTE, 30_000), source=PHONE, at=(10.01, -30.0)
    ),
    LIGHT: lambda root: write_lux(
        root, START + every(0, 10 * MINUTE, 30_000), [70.0] * 20, source=PHONE,
        device="p",
    ),
}  # fmt: skip
START = MIDNIGHT + 9 * HOUR


def three(root, label, rows=None, **changes):
    tables = one_person(
        "2025-06-02", gps=PHONE, accelerometer=PHONE, ambient_light=PHONE
    )
    windows = {"kind": "daily"}
    if rows:
        windows = {"kind": "supplied"}
        names = (f"h{i:02d}" for i in range(len(rows)))
        tables["table"] = supplied(*((n, *r) for n, r in zip(names, rows, strict=True)))
    folder = root / label
    paths = {GPS: "gps", ACC: "acc", LIGHT: "ambient_light"}
    sensors = {s: {"path": str(root / "raw" / p)} for s, p in paths.items()}
    made = study(folder, tables, windows=windows, sensors=sensors, **changes)
    done = run(made)
    assert done.summary["published"], done.summary["errors"]
    return folder / "study.yaml"


@pytest.fixture(scope="module")
def phone(tmp_path_factory):
    """Days of a phone with three sensors under one source id."""
    root = tmp_path_factory.mktemp("phone")
    write_acc(root, START + every(0, 10 * MINUTE, 200), source=PHONE, device="p", hz=5)
    write_gps(root, START + every(0, 10 * MINUTE, 30_000), source=PHONE)
    write_lux(root, START + every(0, 10 * MINUTE, 30_000), source=PHONE, device="p")
    return root, three(root, "daily")


@pytest.mark.parametrize("stream", [None, GPS, ACC, LIGHT])
def test_a_change_of_one_sensor_leaves_the_others(phone, tmp_path, stream):
    first, days = phone
    shutil.copytree(first / "raw", tmp_path / "raw")
    if stream is not None:
        CHANGES[stream](tmp_path)
    studies = {"daily": days, "hourly": three(tmp_path, "hourly", HOURS)}
    found = compare(tmp_path, studies)
    rows = found.rows("scale_comparisons", comparison=PAIR)
    assert rows["combination"].nunique() == 7
    for row in rows.itertuples():
        touched = stream in str(row.combination).split("+")
        expected = ("unavailable", OTHER_VERSION, 0) if touched else (
            "available", None, DAY_MS)  # fmt: skip
        reason = None if pd.isna(row.reason) else row.reason
        assert (row.state, reason, row.elapsed_ms) == expected, row.combination
    bins = set(found.rows("scale_occupancy", comparison=PAIR)["combination"])
    assert bins == set(rows.loc[rows["state"].eq("available"), "combination"])
    told = found.rows("scale_recordings", comparison=PAIR, study_label="hourly")
    states = told.set_index("stream")["state"].to_dict()
    same = dict.fromkeys((GPS, ACC, LIGHT), "same_recording")
    assert states == (
        same if stream is None else {**same, stream: "different_versions"}
    )


def test_lengths_made_from_changed_recordings_are_compared_by_sensor(phone, tmp_path):
    """Computed and published lengths together, with a sensor that changed since."""
    first, _ = phone
    shutil.copytree(first / "raw", tmp_path / "raw")
    studies = {"daily": three(tmp_path, "daily")}
    CHANGES[LIGHT](tmp_path)
    studies["hourly"] = three(tmp_path, "hourly", HOURS)
    scales = {"base": "daily", "compute": ["5_minutes"]}
    found = compare(tmp_path, studies, scales=scales)
    for name in (PAIR, "5_minutes_with_1_day"):
        rows = found.rows("scale_comparisons", comparison=name)
        kept = rows["state"].eq("available")
        assert (kept == ~rows["combination"].str.contains(LIGHT)).all()
    pair = found.rows("scale_recordings", comparison=PAIR, stream=LIGHT)
    assert dict(zip(pair["study_label"], pair["state"], strict=True)) == {
        "daily": "same_recording", "hourly": "different_versions",
    }  # fmt: skip


@pytest.mark.parametrize("way", ["workers", "resumed", "other chunks"])
def test_no_way_of_running_changes_what_was_read(tmp_path, monkeypatch, way):
    people = (("P1", "E1", 0, 2), ("P2", "E2", 0, 2))
    for source in ("A1", "A2"):
        for day in range(2):
            minutes(tmp_path, day, moving=day == 0, source=source)
    more = {"people": people, "links": [("E1", "A1"), ("E2", "A2")]}
    first = published(tmp_path, "daily", **more)

    def table(path):
        root = load_multimodal_study(path).root
        return pd.read_parquet(root / "tables" / "recordings.parquet")

    if way == "resumed":
        folder = tmp_path / "other"
        real, calls = joint_study.read_evidence, []

        def stopping(*args):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(*args)

        monkeypatch.setattr(joint_study, "read_evidence", stopping)
        with pytest.raises(KeyboardInterrupt):
            published(folder, "daily", recorded=tmp_path, **more)
        monkeypatch.undo()
        other = published(folder, "daily", recorded=tmp_path, **more)
    elif way == "workers":
        other = published(tmp_path / "other", "daily", recorded=tmp_path,
                          computation={"workers": 2}, **more)  # fmt: skip
    else:
        real = EpisodeReader.iter_stream

        def small(self, stream, *, episode_id, chunksize=0):
            return real(self, stream, episode_id=episode_id, chunksize=7)

        monkeypatch.setattr(EpisodeReader, "iter_stream", small)
        other = published(tmp_path / "other", "daily", recorded=tmp_path, **more)
    pd.testing.assert_frame_equal(table(first), table(other))
    found = table(first)
    assert found.groupby("scope", observed=True)["n_rows"].sum().to_dict() == {
        "source": 1200, "hour": 1200,
    }  # fmt: skip
    assert set(found["unit"].dropna()) == {"g"}


def test_the_table_has_no_place_name_or_value(tmp_path):
    recording(tmp_path, moving=True, number=4321)
    root = load_multimodal_study(daily(tmp_path)).root
    table = pd.read_parquet(root / "tables" / "recordings.parquet")
    assert set(table) == {
        "study_id", "participant_id", "enrollment_id", "stream",
        "source_participant_id", "scope", "start_ms", "end_ms", "n_rows", "fingerprint",
        "unit",
    }  # fmt: skip
    # Bounds are those of hours and of the link. None is the time of a reading.
    assert not (table[["start_ms", "end_ms"]] % HOUR).any(axis=None)
    text = table.to_csv() + (root / "run.json").read_text()
    for word in ("4321", str(tmp_path), "acc_A1", ".csv"):
        assert word not in text
    noted = [p for p in root.rglob("file_versions.json")]
    assert noted and all("acc_A1" not in p.read_text() for p in noted)


# The fingerprint ----------------------------------------------------------------------------


def rows_of(n=5000, start=0, step=1000):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "timestamp_ms": start + np.arange(n) * step,
            "device_id": np.where(np.arange(n) % 3 == 0, "a", "b"),
            "x": rng.normal(size=n),
            "unit": "g",
            "source_file": "somewhere",
        }
    )


def of_rows(table, *cuts, file=0, end=10**9, memory=None):
    found = Fingerprint(0, end, memory)
    for a, b in zip((0, *cuts), (*cuts, len(table)), strict=True):
        found.add(table.iloc[a:b], file)
    return found.cells()


def test_a_fingerprint_is_of_rows_and_not_of_how_they_come():
    table = rows_of()
    first = of_rows(table)
    assert first["n_rows"].tolist() == [3600, 1400]
    for cuts in ((1,), (3599, 3601), tuple(range(7, 5000, 7))):
        pd.testing.assert_frame_equal(of_rows(table, *cuts), first)
    moved = table.assign(source_file="elsewhere", participant_id="P9", file_index=3)
    assert overall(of_rows(moved)) == overall(first)
    # Two files one after the other, whatever order their names give them.
    whole = {}
    for order in ((0, 1), (1, 0)):
        found = Fingerprint(0, 10**9)
        for k in order:
            found.add(
                table.iloc[[slice(0, 1000), slice(1000, 5000)][k]], order.index(k)
            )
        whole[order] = overall(found.cells())
    assert len(set(whole.values())) == 1
    # The words and nulls of a column count, and one form stands for every null.
    null = table.assign(x=table["x"].where(table.index != 5))
    masked = table.assign(x=null["x"].astype("Float64"))
    assert overall(of_rows(null)) == overall(of_rows(masked)) != overall(first)
    # A column that is empty in the first chunk and has words in the second.
    late = table.assign(unit=table["unit"].where(table.index >= 1000))
    found = Fingerprint(0, 10**9)
    for part in (late.iloc[:1000].astype({"unit": float}), late.iloc[1000:]):
        found.add(part)
    assert overall(found.cells()) == overall(of_rows(late))


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t.assign(x=t["x"].where(t.index != 4000, 0.0)),
        lambda t: t.assign(timestamp_ms=t["timestamp_ms"] + (t.index == 4000)),
        lambda t: t.assign(device_id=t["device_id"].where(t.index != 4000, "c")),
        lambda t: t.assign(device_id=t["device_id"].where(t.index != 4000)),
        lambda t: t.assign(unit=t["unit"].where(t.index != 4000, "m/s^2")),
        lambda t: t.drop(index=4000),
        lambda t: pd.concat([t, t.iloc[[4000]]]),
    ],
)
def test_every_change_of_a_row_changes_its_hour_alone(change):
    table = rows_of()
    one = of_rows(table).assign(source="A1")
    other = of_rows(change(table)).assign(source="A1")
    found = differing(one, other, ["source"])
    assert found[["source", "start_ms"]].to_numpy().tolist() == [["A1", HOUR]]


def test_a_fingerprint_keeps_within_its_limit():
    table = rows_of(20_000)
    small = MemoryGuard(tree_rss_bytes() + 8 * 1024**2)
    with pytest.raises(MemoryBudgetError, match="fingerprinting"):
        of_rows(table, memory=small)
