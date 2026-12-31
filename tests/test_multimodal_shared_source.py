"""One source id for several sensors. Synthetic data only.

A phone that supplies all three sensors has one source id, and its links hold for the
same dates. Every study here is made twice from the same recordings: with an id for each
sensor and with one id for all. Nothing but the ids may differ.
"""

from __future__ import annotations

import json
import shutil

import pytest
from multimodal_synthetic import (
    HOUR,
    MINUTE,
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
from test_multimodal_study import DAYS, SETS, acc_profile, light_profile, stage_words

from cortex2_engine.io.study_tables import StudyInputError
from cortex2_engine.multimodal import check_multimodal_study
from cortex2_engine.multimodal import evidence as evidence_module
from cortex2_engine.multimodal.tables import PUBLISHED
from cortex2_engine.validation import ValidationStudy, read_table, run_validation

STREAMS = ("gps", "accelerometer", "ambient_light")
LETTERS = {"gps": "G", "accelerometer": "A", "ambient_light": "L"}
PEOPLE = ("P1", "P2")
#: Columns that name a source, or name something by it.
NAMES = ["source_participant_id", "episode_id"]


def source(stream: str, person: str, shared: bool) -> str:
    return f"{'U' if shared else LETTERS[stream]}{person[1]}"


def links(shared: bool, streams=STREAMS) -> list[dict]:
    return [
        {
            "participant_id": p,
            "enrollment_id": f"E-{p}",
            "stream": s,
            "source_participant_id": source(s, p, shared),
            "evidence": "made up",
        }
        for p in PEOPLE
        for s in streams
    ]


def record(root, shared: bool, streams=STREAMS) -> None:
    """Two days of two persons. Motion and light lie inside the hours of GPS."""
    for n, person in enumerate(PEOPLE, 1):
        for d, date in enumerate(DAYS):
            start = ms(date) + 9 * HOUR
            own = {s: source(s, person, shared) for s in STREAMS}
            if "gps" in streams:
                write_gps(root, every(start, start + 8 * HOUR, 30_000),
                          source=own["gps"], number=d + 1)  # fmt: skip
            if "accelerometer" in streams:
                write_acc(root, every(start, start + n * 20 * MINUTE, 200),
                          source=own["accelerometer"], number=d + 1)  # fmt: skip
            if "ambient_light" in streams:
                light(root, every(start, start + 4 * HOUR, 60_000),
                      source=own["ambient_light"], number=d + 1)  # fmt: skip
        reference(root, person, DAYS)


def made(root, shared: bool, order=1, tables=None, **changes):
    own = links(shared)[::order]
    given = {
        "enrollments": [(p, f"E-{p}", *DAYS) for p in PEOPLE][::order],
        "source_links": own,
        **(tables or {}),
    }
    sensors = {
        "gps": {"references": "references"},
        "accelerometer": {"profile": acc_profile(0.01)},
        "ambient_light": {"profile": light_profile()},
    }
    given_changes = {"eligibility": SETS, "bins": {"widths_ms": [HOUR, MINUTE]}}
    return study(root, given, sensors=sensors, **{**given_changes, **changes})


def same_science(one, other) -> None:
    """Every published table, less the names of sources and the notes of the run."""
    assert set(one.tables) == set(other.tables) == set(PUBLISHED)
    for name, table in one.tables.items():
        if name == "status":
            continue
        assert len(table), name
        columns = [c for c in table if c not in NAMES]
        assert_frame_equal(table[columns], other.tables[name][columns], obj=name)


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    out = {}
    for shared in (False, True):
        root = tmp_path_factory.mktemp(f"shared-{shared}")
        record(root, shared)
        out[shared] = root, run(made(root, shared))
    return out


def test_one_id_gives_what_three_ids_give(both):
    one, other = both[False][1], both[True][1]
    assert one.summary["published"] and other.summary["published"], other.summary[
        "errors"
    ]
    same_science(one, other)
    # The case is not empty: values, eligibility and joint support are there.
    ids = other.tables["source_links"]
    assert (
        ids.groupby("participant_id", observed=True)["episode_id"].nunique().eq(1).all()
    )
    assert ids["source_participant_id"].nunique() == 2
    decided = other.rows(
        "joint_eligibility", combination="gps+accelerometer+ambient_light"
    )
    assert set(decided["decision"]) == {"eligible"}
    pair = other.rows("joint_support", combination="gps+accelerometer")
    assert sorted(pair["supported_ms"]) == [n * 20 * MINUTE - 200 for n in (1, 1, 2, 2)]
    counted = ids.set_index(["participant_id", "stream"])["n_observations"]
    # By hand: 8 h of fixes, 20 min of motion and 4 h of light on each of two days.
    assert counted["P1"].to_dict() == {
        "gps": 2 * 960, "accelerometer": 2 * 6000, "ambient_light": 2 * 240,
    }  # fmt: skip


def test_an_id_of_a_single_sensor_is_the_one_it_was(both):
    """Existing ids and the evidence saved under them stay good."""
    ids = both[False][1].tables["source_links"]
    from cortex2_engine.canonical.episodes import make_episode_id

    for r in ids.itertuples():
        assert r.episode_id == make_episode_id(
            r.study_id, r.participant_id, r.source_participant_id, r.start_ms, r.end_ms
        )


@pytest.fixture
def kept(both, tmp_path):
    """The study of the one id. What a test does to its results is undone.

    Inventories belong to a path, so a copy elsewhere would have to read again.
    """
    root = both[True][0]
    shutil.copytree(root / "out", tmp_path / "kept", symlinks=True)
    yield root
    shutil.rmtree(root / "out")
    shutil.copytree(tmp_path / "kept", root / "out", symlinks=True)
    made(root, True)


@pytest.mark.parametrize("way", ["reordered", "workers", "reuse only"])
def test_no_way_of_running_mixes_the_sensors(both, kept, way):
    if way == "workers":
        shutil.rmtree(kept / "out")
        own = made(kept, True, computation={"workers": 2})
    else:
        own = made(kept, True, order=-1 if way == "reordered" else 1)
    found = run(own, reuse_only=way != "workers")
    assert found.summary["published"], found.summary["errors"]
    same_science(both[True][1], found)
    if way == "workers":
        assert stage_words(found) == stage_words(both[True][1])
    else:
        assert set.union(*stage_words(found).values()) == {"reused"}
    assert bool(found.summary["raw_access"]["total"]) == (way == "workers")


@pytest.mark.parametrize("changed", ["gps", "ambient_light"])
def test_a_changed_file_is_that_of_its_sensor(tmp_path, changed):
    record(tmp_path, True)
    assert run(made(tmp_path, True)).summary["published"]
    start = ms(DAYS[0]) + 9 * HOUR
    if changed == "gps":
        write_gps(tmp_path, every(start, start + 2 * HOUR, 30_000), source="U1")
    else:
        light(tmp_path, every(start, start + 2 * HOUR, 60_000), source="U1")
    found = run(made(tmp_path, True))
    assert found.summary["published"], found.summary["errors"]
    words = found.tables["status"].set_index("participant_id")["stages"]
    assert "computed" not in words["P2"]
    computed = {
        w.split(":")[0] for w in words["P1"].split("|") if w.endswith("computed")
    }
    assert {f"{changed}.support", f"{changed}.counts"} <= computed
    assert not any(w.startswith("accelerometer") for w in computed)
    rest = {w for w in computed if not w.startswith(changed)}
    assert rest <= {"ambient_light.in_support"}


@pytest.mark.parametrize("missing", STREAMS)
def test_a_sensor_without_a_file_is_missing_alone(tmp_path, missing):
    found = {}
    for shared in (False, True):
        root = tmp_path / str(shared)
        record(root, shared, [s for s in STREAMS if s != missing])
        found[shared] = run(made(root, shared))
        assert found[shared].summary["published"], found[shared].summary["errors"]
    same_science(found[False], found[True])
    states = found[True].tables["source_links"].set_index("stream")["source_state"]
    assert set(states[missing]) == {"no_source_file"}
    assert set(states.drop(missing)) == {"readable"}


@pytest.mark.parametrize("failing", STREAMS)
def test_an_error_stays_with_its_sensor(kept, monkeypatch, failing):
    shutil.rmtree(kept / "out")

    def fail(*_):
        raise OSError("made to fail")

    monkeypatch.setitem(evidence_module._READ, failing, fail)
    found = run(made(kept, True))
    assert not found.summary["published"]
    assert set(found.tables["status"]["failed_sensors"]) == {failing}
    own = found.tables["source_links"].set_index("stream")
    assert set(own.loc[failing, "error_type"]) == {"OSError"}
    assert own.drop(failing)["error_type"].isna().all()


def test_a_source_of_two_persons_is_still_refused(tmp_path):
    record(tmp_path, True)
    own = links(True)
    for row in own:
        if row["participant_id"] == "P2" and row["stream"] == "ambient_light":
            row["source_participant_id"] = "U1"
    for order in (1, -1):
        with pytest.raises(StudyInputError, match="two persons"):
            run(made(tmp_path, True, tables={"source_links": own[::order]}))
    own = [*links(True), links(True)[0]]
    with pytest.raises(StudyInputError, match="twice"):
        run(made(tmp_path, True, tables={"source_links": own}))


def test_a_declared_time_goes_to_the_sensor_it_names(tmp_path):
    """The one id is declared to end early for light, and for no other sensor."""
    found = {}
    end = ms(DAYS[0]) + 11 * HOUR
    for shared in (False, True):
        root = tmp_path / str(shared)
        record(root, shared)
        declared = [
            {"participant_id": "P1", "enrollment_id": "E-P1", "stream": "ambient_light",
             "source_participant_id": source("ambient_light", "P1", shared),
             "source_start_ms": ms(DAYS[0]), "source_end_ms": end,
             "source_boundary_evidence": "made up"}
        ]  # fmt: skip
        found[shared] = run(made(root, shared, tables={"source_intervals": declared}))
    same_science(found[False], found[True])
    own = found[True].tables["source_links"]
    given = own[own["declared_end_ms"].notna()]
    assert given[["participant_id", "stream", "declared_end_ms"]].values.tolist() == [
        ["P1", "ambient_light", end]
    ]


def test_a_result_of_the_version_that_mixed_them_is_refused(kept):
    """Without a requested measure the old version published wrong counts silently."""
    own = made(kept, True)
    assert check_multimodal_study(own)["published"]
    path = (own.root / "run.json").resolve()
    summary = json.loads(path.read_text())
    summary["code"]["joint"] = "2.1"
    path.write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match="another version"):
        check_multimodal_study(own)
    # The saved evidence was always kept by sensor, so no file is opened again.
    assert run(own, reuse_only=True).summary["raw_access"]["total"] == 0
    assert check_multimodal_study(own)["published"]


def test_without_a_requested_measure_every_count_is_that_of_its_sensor(tmp_path):
    """The half enrollment leaves no window that a measure could be taken in."""
    record(tmp_path, True)
    noon = ms(DAYS[0]) + 12 * HOUR
    own = [
        {**row, "effective_start_ms": ms(DAYS[0]), "effective_end_ms": noon}
        for row in links(True)
    ]
    found = run(made(tmp_path, True, tables={"source_links": own}))
    assert found.summary["published"]
    counted = found.tables["source_links"].set_index(["participant_id", "stream"])
    assert counted.loc["P1", "n_observations"].to_dict() == {
        "gps": 3 * 120, "accelerometer": 6000, "ambient_light": 180,
    }  # fmt: skip


def test_the_validation_control_holds_for_a_shared_id(both, tmp_path):
    """Nothing lost: every table comes again, and epochs and repeats find their sensor."""
    results = {}
    for shared, (root, _) in both.items():
        out = run_validation(
            ValidationStudy(
                name=f"v{shared}", output_dir=tmp_path, is_synthetic=True,
                studies={"own": root / "study.yaml"},
                reference_windows={s: {} for s in STREAMS},
                analyses=["reliability", "sampling"],
                loss={"retained": [0.5], "replicates": 1, "placements": [],
                      "patterns": ["contiguous"], "slot_ms": 600_000},
                timing={"known_motion": False},
            )
        )  # fmt: skip
        assert out["published"], out["error_texts"]
        folder = tmp_path / "validation" / f"v{shared}" / "published" / "tables"
        results[shared] = {
            n: read_table(folder / f"{n}.parquet")[0]
            for n in ("status", "paired", "cadence", "realized_loss")
        }
        assert set(results[shared]["status"]["control"]) == {"same"}
    for name in ("paired", "cadence", "realized_loss"):
        one, other = (results[k][name] for k in (False, True))
        columns = [c for c in one if c not in (*NAMES, "experiment_id")]
        assert_frame_equal(one[columns], other[columns], obj=name)
    own = results[True]["cadence"]
    own = own[own["dimension"].eq("all") & own["stream"].eq("accelerometer")]
    # A file without a named phone is a device of its own: two for each person.
    assert (own["n_repeated_times"] == 0).all()
    assert own["n_observations"].tolist() == [6000, 6000, 12_000, 12_000]
