"""Whose something is when a validation run uses several studies, and by the hour.

Synthetic recordings only. The expected answers are written here by hand.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from multimodal_synthetic import (
    DAY,
    HOUR,
    MINUTE,
    every,
    light,
    one_person,
    run,
    study,
    supplied,
    write_acc,
)
from test_multimodal_corrections import T, asked
from test_validation_scales import (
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

from cortex2_engine.io.study_tables import StudyInputError
from cortex2_engine.validation import (
    ValidationStudy,
    analyses,
    check_validation,
    missingness,
    plan_validation,
    reliability,
)
from cortex2_engine.validation import study as runner
from cortex2_engine.validation.analyses import same_recordings
from cortex2_engine.validation.masks import Activity, days_of
from cortex2_engine.validation.matching import NOT_ONE, OTHER_SOURCES, _mates
from cortex2_engine.validation.ownership import (
    NO_SUCH,
    OTHER_DATES,
    OTHER_STUDY,
    OwnershipError,
    verify_ownership,
)
from cortex2_engine.validation.proofs import OTHER_VERSION, UNPROVEN
from cortex2_engine.validation.references import activity_of, hours_of
from cortex2_engine.validation.scales import SCALE_TABLES

ACC, GPS, LIGHT = "accelerometer", "gps", "ambient_light"
CRITERIA = {GPS: {}, ACC: {}, LIGHT: {}}
MIDNIGHT = T - 9 * HOUR
MAD = "mad_native_5hz"
HOURS = [
    (f"h{h:02d}", MIDNIGHT + h * HOUR, MIDNIGHT + (h + 1) * HOUR) for h in range(24)
]
ACC_ONLY = {GPS: None, LIGHT: None}


# Persons, enrollments and sources --------------------------------------------------------


def made_reference(study_id, people, links=(), folder="/a") -> SimpleNamespace:
    """What the check needs of a study.

    Args:
        people: person, enrollment, first and last day.
        links: enrollment, sensor, source, first and last day.
    """
    names = ["participant_id", "enrollment_id", "start_ms", "end_ms"]
    enrollments = pd.DataFrame(people, columns=names).assign(study_id=study_id)
    names = ["enrollment_id", "stream", "source_participant_id", "start_ms", "end_ms"]
    links = pd.DataFrame(links, columns=names)
    for table in (enrollments, links):
        table[["start_ms", "end_ms"]] = table[["start_ms", "end_ms"]].astype("int64")
        table[["start_ms", "end_ms"]] *= DAY
    sensors = {s: SimpleNamespace(path=Path(folder)) for s in (GPS, ACC, LIGHT)}
    return SimpleNamespace(
        plan=SimpleNamespace(enrollments=enrollments, links=links),
        study=SimpleNamespace(sensors=sensors),
    )


def pair(a, b, **options):
    return verify_ownership({"a": a, "b": b}, **options)


def table_of_pairs(path, *rows):
    names = ["study_label", "participant_id", "enrollment_id", "other_study_label",
             "other_participant_id", "other_enrollment_id", "evidence"]  # fmt: skip
    pd.DataFrame(rows, columns=names).to_csv(path, index=False)
    return path


def test_one_study_under_two_labels_is_matched_over_the_common_time():
    one = made_reference("S", [("P1", "E1", 0, 10), ("P2", "E2", 0, 4)])
    other = made_reference("S", [("P2", "E2", 0, 4), ("P1", "E1", 3, 12)])
    found = pair(one, other).counterpart("a", "E1", "b")
    assert found.enrollment_id == "E1"
    assert (found.start_ms, found.end_ms) == (3 * DAY, 10 * DAY)
    assert pair(one, other).person("a", "P1") == pair(one, other).person("b", "P1")
    # No order of rows or studies has a part in it.
    for own in itertools.permutations([("P1", "E1", 0, 10), ("P2", "E2", 0, 4)]):
        assert pair(made_reference("S", own), other).pairs == pair(one, other).pairs
        turned = pair(other, made_reference("S", own))
        assert turned.counterpart("b", "E1", "a") == found


def test_equal_enrollment_ids_of_independent_studies_are_nobody():
    one = made_reference("S", [("P1", "E1", 0, 1)], [("E1", ACC, "A1", 0, 1)])
    other = made_reference("R", [("P2", "E1", 0, 1)], [("E1", ACC, "A2", 0, 1)])
    found = pair(one, other)
    assert found.counterpart("a", "E1", "b").reason == NO_SUCH
    assert found.person("a", "P1") != found.person("b", "P2")


def test_equal_names_alone_prove_nothing_and_a_shared_source_does():
    one = made_reference("S", [("P1", "E1", 0, 2)], [("E1", ACC, "A1", 0, 2)])
    copy = made_reference("R", [("P1", "E1", 0, 2)], [("E1", ACC, "A1", 0, 2)])
    apart = made_reference(
        "R", [("P1", "E1", 0, 2)], [("E1", ACC, "A1", 0, 2)], folder="/b"
    )
    assert pair(one, copy).counterpart("a", "E1", "b").enrollment_id == "E1"
    found = pair(one, apart)
    assert found.counterpart("a", "E1", "b").reason == OTHER_STUDY
    # Two persons may have one name in two studies.
    assert found.person("a", "P1") != found.person("b", "P1")


def test_repeated_enrollments_and_other_dates_are_kept_apart():
    one = made_reference("S", [("P1", "E1", 0, 5), ("P1", "E2", 10, 15)])
    other = made_reference("S", [("P1", "E1", 0, 5), ("P1", "E2", 20, 25)])
    found = pair(one, other)
    assert found.counterpart("a", "E1", "b").enrollment_id == "E1"
    late = found.counterpart("a", "E2", "b")
    assert (late.enrollment_id, late.reason) == (None, OTHER_DATES)
    # Both enrollments are of one person, who is on one side of every split.
    assert found.person("a", "P1") == found.person("b", "P1")
    assert found.counterpart("a", "E3", "b").reason == NO_SUCH


@pytest.mark.parametrize(
    ("other", "words"),
    [
        # One enrollment of one study, two persons.
        (("S", [("P2", "E1", 0, 1)], [("E1", ACC, "A1", 0, 1)]), "two persons"),
        (("S", [("P2", "E1", 0, 1)], []), "two persons"),
        # One source at one time, two persons, whatever the studies are called.
        (("R", [("P2", "E9", 0, 1)], [("E9", ACC, "A1", 0, 1)]), "two persons"),
        # The same person and enrollment, another recording at the same time.
        (("S", [("P1", "E1", 0, 1)], [("E1", ACC, "A2", 0, 1)]), "different sources"),
    ],
    ids=["enrollment and source", "enrollment", "source", "other source"],
)
def test_contradictions_stop_the_run(other, words):
    one = made_reference("S", [("P1", "E1", 0, 1)], [("E1", ACC, "A1", 0, 1)])
    for order in (("a", "b"), ("b", "a")):
        given = dict(zip(order, (one, made_reference(*other)), strict=True))
        with pytest.raises(OwnershipError, match=words) as error:
            verify_ownership(given)
        assert not any(name in str(error.value) for name in ("P1", "P2", "E1", "A1"))


def test_a_source_may_change_hands_when_the_dates_do():
    one = made_reference("S", [("P1", "E1", 0, 5)], [("E1", ACC, "A1", 0, 5)])
    other = made_reference("R", [("P2", "E2", 5, 9)], [("E2", ACC, "A1", 5, 9)])
    assert pair(one, other).person("a", "P1") != pair(one, other).person("b", "P2")


def test_verified_pairs_join_other_names_and_must_hold(tmp_path):
    one = made_reference("S", [("P1", "E1", 0, 5)], [("E1", ACC, "A1", 0, 5)])
    other = made_reference("R", [("X", "Y", 2, 9)], [("Y", ACC, "A1", 2, 9)], "/b")
    row = ("a", "P1", "E1", "b", "X", "Y", "consent form")
    path = table_of_pairs(tmp_path / "pairs.csv", row)
    found = pair(one, other, correspondence=path)
    own = found.counterpart("a", "E1", "b")
    assert (own.enrollment_id, own.start_ms, own.end_ms) == ("Y", 2 * DAY, 5 * DAY)
    assert found.counterpart("b", "Y", "a").enrollment_id == "E1"
    assert found.person("a", "P1") == found.person("b", "X")
    # Written from the other side it says the same.
    turned = table_of_pairs(tmp_path / "turned.csv", (*row[3:6], *row[:3], "form"))
    assert pair(one, other, correspondence=turned).pairs == found.pairs
    for wrong in (
        [(*row[:6], None)],
        [row, row],
        [("a", "P2", "E1", *row[3:])],
        [("c", *row[1:])],
    ):
        with pytest.raises(StudyInputError):
            pair(one, other, correspondence=table_of_pairs(path, *wrong))
    two = made_reference("R", [("X", "Y", 0, 5), ("X", "Z", 5, 9)])
    path = table_of_pairs(path, row, (*row[:5], "Z", "consent form"))
    with pytest.raises(OwnershipError, match="two of another"):
        pair(one, two, correspondence=path)


def test_recorded_times_are_those_of_another_study_only_for_the_same_source(
    monkeypatch,
):
    def found(one, two, other="b"):
        studies = {"a": one, "b": two}
        return same_recordings(pair(one, two), studies, "a", "E1", other)

    nothing = np.empty((0, 2), dtype=np.int64)
    monkeypatch.setattr(analyses, "time_of_other_versions", lambda *_: (nothing, None))
    links = [("E1", ACC, "A1", 0, 2), ("E1", GPS, "G1", 0, 2)]
    one = made_reference("S", [("P1", "E1", 0, 2)], links)
    shorter = [links[0], ("E1", GPS, "G1", 0, 1)]
    same = made_reference("S", [("P1", "E1", 0, 2)], shorter)
    assert found(one, same) == {ACC: "E1"}
    other = made_reference("R", [("P2", "E1", 0, 2)], [("E1", ACC, "A2", 0, 2)])
    assert found(one, other) == {}
    assert found(one, same, None) == {}
    # Of the same sources, but the studies read other rows of them, or do not say what.
    for answer in ((np.array([[0, HOUR]]), None), (np.empty((0, 2)), UNPROVEN)):
        monkeypatch.setattr(analyses, "time_of_other_versions", lambda *_: answer)  # noqa: B023
        assert found(one, same) == {}


# The same through the public runner ----------------------------------------------------


def of_person(person, source):
    tables = one_person(
        "2025-06-02", gps=None, ambient_light=None, accelerometer=source
    )
    tables["enrollments"] = [(person, *tables["enrollments"][0][1:])]
    for link in tables["source_links"]:
        link["participant_id"] = person
    return tables


def two_studies(root, person, source, hourly_name="synthetic", copied=False):
    """A daily study of P1 and an hourly one, active from 09:00 to 10:00 only.

    ``copied`` gives the daily study the recording of the hourly one.
    """
    one, other = root / "one", root / "other"
    for folder in (one, other):
        folder.mkdir(parents=True)
    write_acc(one, MIDNIGHT + every(0, 24 * HOUR, 1000), source="A1", hz=1)
    times = MIDNIGHT + every(9 * HOUR, 10 * HOUR, 200)
    wild = np.random.default_rng(0).normal(0, 0.1, (len(times), 2))
    xyz = np.c_[wild, np.ones(len(times))]
    write_acc(other, times, source=source, hz=5, xyz=xyz)
    if copied:
        write_acc(one, times, source="A1", hz=5, xyz=xyz)
    daily = study(one, of_person("P1", "A1"), profile="daily", sensors=ACC_ONLY)
    tables = of_person(person, source)
    tables["table"] = supplied(*HOURS, person=person)
    hourly = study(
        other, tables, name=hourly_name, profile="hourly",
        windows={"kind": "supplied"}, sensors=ACC_ONLY,
    )  # fmt: skip
    for made in (daily, hourly):
        assert run(made).summary["published"]
    return ValidationStudy(
        name="x", output_dir=root / "val", is_synthetic=True, hourly="hourly",
        studies={"daily": one / "study.yaml", "hourly": other / "study.yaml"},
        reference_windows=CRITERIA, analyses=["sampling"],
        loss={"studies": ["daily"], "retained": [0.5], "patterns": ["distributed"],
              "replicates": 1, "placements": ["active", "09:00"],
              "placement_retained": 1 - 1 / 24, "slot_ms": 300_000},
        timing={"known_motion": False},
    )  # fmt: skip


def test_a_contradiction_is_told_before_anything_is_read(tmp_path, monkeypatch):
    """Daily P1/E1 took its active hour from hourly P2/E1."""
    made = two_studies(tmp_path, "P2", "A2")

    def never(*_, **__):
        raise AssertionError("work was begun")

    monkeypatch.setattr(runner, "compute_outcome", never)
    monkeypatch.setattr(runner, "compute_cadence", never)
    for ask in (runner.run_validation, plan_validation):
        with pytest.raises(OwnershipError, match="two persons"):
            ask(made)
    assert not (made.root / "published").exists()
    notes = [p.read_text() for p in (made.root / "attempts").glob("*.json")]
    assert len(notes) == 1 and '"files_opened": 0' in notes[0]


def test_another_study_with_the_same_number_leaves_the_rest_as_it_is(tmp_path):
    made = two_studies(tmp_path, "P2", "A2", hourly_name="independent")
    found = Found(made)
    assert found.summary["published"]
    rows = found.rows("availability", study_label="daily", question="sampling")
    rows = rows.set_index("analysis")
    lost = rows.loc["outage at: active", ["state", "reason"]]
    assert tuple(lost) == ("unavailable", NO_SUCH)
    assert rows.loc["outage at: 09:00", "state"] == "available"
    kinds = found.rows("experiments", family="placement").set_index("placement")
    placed = found.tables["outage_placements"].set_index("experiment_id")
    lost = placed.loc[kinds.loc["active", "experiment_id"]]
    assert (lost["reason"], pd.isna(lost["start_ms"])) == (NO_SUCH, True)
    kept = placed.loc[kinds.loc["09:00", "experiment_id"]]
    assert kept["start_ms"] == MIDNIGHT + 9 * HOUR
    own = found.rows("status").iloc[0]
    assert (own["n_not_identifiable"], own["reasons"]) == (1, NO_SUCH)
    assert len(found.of("realized_loss", "loss", "distributed", stream=ACC)) == 1
    assert check_validation(made)["published"]


def test_a_verified_person_gives_the_active_hour(tmp_path):
    """The same two studies, joined by a table; without it nothing is taken over."""
    made = two_studies(tmp_path, "P2", "A1", hourly_name="independent", copied=True)
    path = table_of_pairs(
        tmp_path / "pairs.csv", ("daily", "P1", "E1", "hourly", "P2", "E1", "form")
    )
    before = runner.fingerprint(made)
    made = made.model_copy(update={"correspondence": path})
    assert runner.fingerprint(made) != before
    found = Found(made)
    kinds = found.rows("experiments", family="placement", placement="active")
    placed = found.tables["outage_placements"].set_index("experiment_id")
    placed = placed.loc[kinds["experiment_id"].iloc[0]]
    assert placed["start_ms"] == MIDNIGHT + 9 * HOUR
    assert placed["end_ms"] == MIDNIGHT + 10 * HOUR
    assert plan_validation(made)["raw_access"]["files_at_most"] == 0


def test_an_active_hour_is_not_taken_from_another_recording(tmp_path):
    """Both studies say A1, and the files of that name are not the same."""
    made = two_studies(tmp_path, "P2", "A1", hourly_name="independent")
    path = table_of_pairs(
        tmp_path / "pairs.csv", ("daily", "P1", "E1", "hourly", "P2", "E1", "form")
    )
    found = Found(made.model_copy(update={"correspondence": path}))
    assert found.summary["published"]
    rows = found.rows("availability", study_label="daily", question="sampling")
    rows = rows.set_index("analysis")
    lost = rows.loc["outage at: active", ["state", "reason"]]
    assert tuple(lost) == ("unavailable", OTHER_VERSION)
    assert rows.loc["outage at: 09:00", "state"] == "available"


# By the hour ------------------------------------------------------------------------------


def hours_from(*windows, timezone="UTC"):
    rows = [(f"w{i}", "E1", a, b, 1, True) for i, (a, b) in enumerate(windows)]
    names = ["window_key", "enrollment_id", "start_ms", "end_ms", "n_parts"]
    table = pd.DataFrame(rows, columns=[*names, "is_included"])
    return hours_of(SimpleNamespace(windows=table), timezone)


def test_only_whole_clock_hours_stand_for_hours():
    found = hours_from(
        (T, T + HOUR), (T, T + 2 * MINUTE), (T, T + HOUR), (T + HOUR, T + 2 * HOUR)
    )
    assert found.problem is None
    assert found.table["start_ms"].tolist() == [T, T + HOUR]
    assert (found.n_parts, found.n_again) == (1, 1)


@pytest.mark.parametrize(
    ("windows", "problem"),
    [
        ([(T, T + MINUTE)], "no_window_is_a_whole_clock_hour"),
        ([(T, T + 2 * HOUR)], "a_window_is_longer_than_an_hour"),
        (
            [(T, T + HOUR), (T + 30 * MINUTE, T + 90 * MINUTE)],
            "a_window_reaches_into_another_clock_hour",
        ),
    ],
)
def test_windows_that_are_no_hours_are_refused_with_a_reason(windows, problem):
    assert hours_from(*windows).problem == problem


def test_hours_follow_the_local_clock_and_the_repeated_one_is_two():
    first = int(pd.Timestamp("2025-11-02 05:00", tz="UTC").timestamp() * 1000)
    # 01:00 to 02:00 is shown twice.
    found = hours_from(
        (first, first + HOUR), (first + HOUR, first + 2 * HOUR),
        timezone="America/New_York",
    )  # fmt: skip
    assert found.table["start_ms"].tolist() == [first, first + HOUR]
    half = MINUTE * 30
    # Clock hours of India begin at half past the hour in UTC.
    own = hours_from((T + half, T + half + HOUR), timezone="Asia/Kolkata")
    assert own.problem is None and own.table["start_ms"].tolist() == [T + half]
    own = hours_from((T, T + HOUR), timezone="Asia/Kolkata")
    assert own.problem == "a_window_reaches_into_another_clock_hour"


def test_the_value_of_an_hour_ends_with_the_hour():
    own = Activity({T: 2.0, T + HOUR: 6.0, T + 3 * HOUR: 0.0})
    starts = [T, T + 50 * MINUTE, T + 110 * MINUTE, T - MINUTE, T + 3 * HOUR]
    ends = [T + 5 * MINUTE, T + 70 * MINUTE, T + 121 * MINUTE, T, T + 4 * HOUR]
    found = own.between(starts, ends)
    # In one hour; half in each of two; over an edge without a next hour; none; zero.
    assert found[:2].tolist() == [2.0, 4.0]
    assert np.isnan(found[2:4]).all() and found[4] == 0.0
    # An hour that only partly lies in a study day is no hour of it.
    day = days_of(T + HOUR // 2, T + DAY, "UTC", "09:30")[0]
    assert own.of_day(day) == (6.0 + 0.0) / 2


def hourly_study(root, *windows, devices, readings):
    root.mkdir(exist_ok=True)
    for i, (device, start, end, wild) in enumerate(readings):
        times = T + every(start, end, 200)
        random = np.random.default_rng(i).normal(0, 0.1, (len(times), 2)) * wild
        xyz = np.c_[random, np.ones(len(times))]
        write_acc(root, times, device=device, number=i, hz=5, xyz=xyz)
    tables = one_person("2025-06-02", gps=None, ambient_light=None)
    found = run(asked(root, *windows, tables=tables, sensors=ACC_ONLY, devices=devices))
    assert found.summary["published"]
    made = ValidationStudy(
        name="x", output_dir=root / "val", hourly="h",
        # The same study by the hour, and as one whose windows lose evidence.
        studies={k: root / "study.yaml" for k in ("h", "own")}, reference_windows=CRITERIA, is_synthetic=True,
        analyses=["missingness", "reliability"], mechanisms={"replicates": 1},
        loss={"retained": [0.5], "patterns": ["distributed"], "replicates": 1,
              "placements": []},
        statistics={"n_bootstrap": 100},
    )  # fmt: skip
    return found, made, runner.ask(made)


def values_at(asked_, *minutes):
    own = activity_of(asked_.references["h"], MAD, "E1")
    if own is None:
        return None
    return own.at(T + np.array(minutes) * MINUTE).tolist()


#: The first hour has two phones; the second one phone that lies still; the third none.
TWO_PHONES = [("a", 0, HOUR, 1), ("b", 20 * MINUTE, HOUR, 1), ("a", HOUR, 2 * HOUR, 0)]
THREE = [(f"h{i}", i * HOUR, (i + 1) * HOUR) for i in range(3)]


def test_a_minute_says_nothing_of_minute_50(tmp_path):
    for i, end in enumerate((MINUTE, 2 * MINUTE)):
        found = hourly_study(
            tmp_path / str(i), ("w", 0, end), devices="single",
            readings=[("a", 0, 2 * MINUTE, 1)],
        )  # fmt: skip
        assert found[2].hourly is None
        assert values_at(found[2], 50) is None
        rows = plan_validation(found[1])["analyses"]
        reasons = {r["reason"] for r in rows if r["analysis"].startswith("hours")}
        assert reasons == {"no_window_is_a_whole_clock_hour"}
    # Beside whole hours a part of one is no evidence of its own.
    found = hourly_study(
        tmp_path / "both", ("w", 0, 2 * MINUTE), THREE[1], devices="single",
        readings=[("a", 0, 2 * HOUR, 1)],
    )  # fmt: skip
    first, second = values_at(found[2], 1, 61)
    assert np.isnan(first) and second > 0


def test_a_blocked_hour_gives_nothing_and_a_joined_one_does(tmp_path):
    single, _, asked_ = hourly_study(
        tmp_path / "single", *THREE, devices="single", readings=TWO_PHONES
    )
    own = single.one("sensor_windows", stream=ACC, scope="combined", window_id="h0")
    assert own["reason"] == "several_devices"
    # The rows of each phone stay in the study.
    rows = single.rows("sensor_features", stream=ACC, window_id="h0", measure_id=MAD)
    assert rows["value"].notna().sum() == 2
    first, still, none = values_at(asked_, 30, 90, 150)
    assert np.isnan(first) and np.isnan(none)
    assert still == 0.0  # Lying still is a value.
    _, _, asked_ = hourly_study(
        tmp_path / "union", *THREE, devices="union", readings=TWO_PHONES
    )
    first, still, none = values_at(asked_, 30, 90, 150)
    # Of joined phones the one with most epochs gives its own value.
    assert first > 0 and still == 0.0 and np.isnan(none)


def test_no_analysis_takes_one_phone_for_a_blocked_sensor(tmp_path):
    _, made, asked_ = hourly_study(
        tmp_path / "s", *THREE, devices="single", readings=TWO_PHONES
    )
    found = Found(made)
    assert found.summary["published"], found.summary["error_texts"]
    key = asked_.references["h"].plan.windows.set_index("window_id")["window_key"]["h0"]
    # Longitudinal, reference windows, later observability and matching.
    pairs = found.rows("stability_pairs", stream=ACC, measure_id=MAD)
    assert set(pairs["study_label"]) == {"h", "own"}
    assert (pairs[["n_a", "n_b"]].sum(axis=1) <= 1).all()
    own = found.rows("reference_windows", stream=ACC, window_key=key).iloc[0]
    assert not own["is_reference"]
    assert own["unavailable_criteria"] == "several_devices"
    assert pd.isna(own["n_quarters_observed"])
    values = found.rows("reference_measures", stream=ACC, window_key=key)
    assert len(values) > 0 and not values["is_reference"].any()
    profile = found.rows("missingness_profile", stream=ACC, dimension="study_day")
    # The blocked hour is not known, the still one is seen, the last one is empty.
    names = ["n_hours", "n_unknown", "n_observed", "n_empty"]
    assert profile[names].sum().tolist() == [3, 1, 1, 1]


def test_repeated_and_overlapping_windows_multiply_nothing(tmp_path):
    readings = [("a", 0, 3 * HOUR, 1)]
    more = [("again", 0, HOUR), ("part", HOUR, HOUR + 10 * MINUTE), *THREE]
    one = hourly_study(tmp_path / "one", *THREE, devices="single", readings=readings)
    two = hourly_study(tmp_path / "two", *more, devices="single", readings=readings)
    a, b = Found(one[1]), Found(two[1])
    row = b.rows("references").iloc[0]
    names = ["n_whole_hours", "n_other_windows", "n_repeated_hours"]
    assert row[names].tolist() == [3, 1, 1]
    names = ["n_pairs", "n_excluded_unknown", "n_excluded_no_value"]
    for table, columns in (
        ("associations", names),
        ("missingness_profile", ["n_hours", "n_observed"]),
        ("stability_pairs", ["n_requested_a", "n_requested_b", "n_a", "n_b"]),
    ):
        shown = [t.tables[table][columns].reset_index(drop=True) for t in (a, b)]
        assert len(shown[0]) > 0
        pd.testing.assert_frame_equal(*shown)


def test_a_lagged_pair_needs_the_hour_that_ends_there():
    keys = ("window_key", "enrollment_id", "stream", "start_ms", "end_ms", "state")
    rows = [
        ("h0", "E1", ACC, T, T + HOUR, "observed"),
        ("h1", "E1", ACC, T + HOUR, T + 2 * HOUR, "unknown"),
        ("h2", "E1", ACC, T + 2 * HOUR, T + 3 * HOUR, "observed"),
    ]
    hours = pd.DataFrame(rows, columns=keys).assign(
        supported_ms=0, member_ms=HOUR, n_observations=1.0
    )
    features = pd.DataFrame(
        {"window_key": ["h0", "h1", "h1"], "stream": ACC, "device_id": ["a", "a", "b"],
         "measure_id": "m", "value": [0.0, 5.0, 7.0], "n_base": [9, 9, 3]}
    )  # fmt: skip
    found = missingness.association_pairs(hours, features, "m").set_index("window_key")
    value = found["value"]
    # Zero is a value; the hour of two phones that are not joined hands nothing on.
    assert value["h1"] == 0.0 and pd.isna(value["h2"]) and pd.isna(value["h0"])
    with pytest.raises(pd.errors.MergeError):
        missingness.association_pairs(pd.concat([hours, hours[:1]]), features, "m")


def test_windows_that_overlap_are_taken_once():
    rows = [
        ("day", T, T + DAY),
        ("part", T, T + HOUR),
        ("late", T + HOUR, T + DAY + HOUR),
        ("next", T + DAY, T + 2 * DAY),
    ]
    table = pd.DataFrame(rows, columns=["window_key", "start_ms", "end_ms"])
    table = table.assign(enrollment_id="E1", is_included=True)
    assert reliability.separate(table)["window_key"].tolist() == ["day", "next"]
    turned = reliability.separate(table[::-1].reset_index(drop=True))
    assert set(turned["window_key"]) == {"day", "next"}


# Windows of several lengths ---------------------------------------------------------------


def pair_of(found, scale="1_hour"):
    """The row of hours against days, and what the comparison has at both lengths."""
    return change_of(found, "1_hour_with_1_day", scale), compared(
        found, "1_hour_with_1_day"
    )


@pytest.mark.parametrize("way", ["published", "computed"])
def test_no_difference_is_made_between_enrollments_that_are_not_one(tmp_path, way):
    """Days of E1 at rest and hours of E2 that move, of one name on one date: +2.5 g/s."""
    one, other = tmp_path / "one", tmp_path / "other"
    minutes(one, 0, False, source="A1")
    minutes(other, 0, True, source="A2")
    studies = {
        "daily": published(one, "daily", people=(("P1", "E1", 0, 1),)),
        "hourly": published(other, "hourly", lengths(0, 1, HOUR),
                            people=(("P1", "E2", 0, 1),), links=[("E2", "A2")]),
    }  # fmt: skip
    scales = {}
    if way == "computed":
        scales = {"base": "daily", "compute": ["1_minute", "5_minutes"]}
    made = comparing(tmp_path, scales, studies=studies)
    known = runner.ask(made).ownership.counterpart("daily", "E1", "hourly")
    assert known.reason == NO_SUCH
    found = compare(tmp_path, studies, scales=scales)
    has_no_number(found, "1_hour_with_1_day")
    change, rows = pair_of(found)
    assert (change["reason"], change["compared_ms"]) == (NO_SUCH, 0)
    assert set(rows["reason"]) == {NO_SUCH}
    assert set(rows["enrollments_left_out"]) == {f"{NO_SUCH}:1"}
    assert rows["windows_left_out"].tolist() == [f"{NO_SUCH}:24", f"{NO_SUCH}:1"]
    # Both descriptions stay.
    assert mean_of(found, "1_hour", population="own")["estimate"] == pytest.approx(2.5)
    assert mean_of(found, "1_day", population="own")["estimate"] == 0
    changes = found.rows("scale_features", statistic="mean_change_from_1_day")
    assert not changes["estimate"].fillna(0).any()
    if way == "computed":
        # Lengths made of the days' own recordings are compared with the days, and the
        # group that needs the hours of the other enrollment is not.
        row = change_of(found, "1_minute_with_1_day", "1_minute")
        assert (row["estimate"], row["n_enrollments"]) == (0, 1)
        has_no_number(found, "minutes_to_day")
        assert set(compared(found, "minutes_to_day")["reason"]) == {NO_SUCH}
    # A figure of changes has a row for it only to say why there is none.
    drawn = Path(found.summary["root"]) / "figures"
    for path in drawn.glob("5_window_length_changes_*.svg"):
        assert "not compared: no verified counterpart" in path.read_text()


def test_other_names_are_compared_when_they_are_verified(tmp_path):
    """P1/E1 and P9/E9 of two studies with a copy of the recordings each."""
    one, other = tmp_path / "one", tmp_path / "other"
    for folder in (one, other):
        minutes(folder, 0, True, hour=9)
        minutes(folder, 0, False, hour=10, n=3)
    studies = {
        "daily": published(one, "daily", people=(("P1", "E1", 0, 1),)),
        "hourly": published(other, "hourly", lengths(0, 1, HOUR), name="independent",
                            people=(("P9", "E9", 0, 1),)),
    }  # fmt: skip
    found = compare(tmp_path, studies)
    has_no_number(found, "1_hour_with_1_day")
    assert pair_of(found)[0]["reason"] == NO_SUCH
    before = runner.run_validation(comparing(tmp_path, {}, studies=studies))
    assert check_validation(comparing(tmp_path, {}, studies=studies))["published"]
    table = table_of_pairs(
        tmp_path / "pairs.csv", ("daily", "P1", "E1", "hourly", "P9", "E9", "form")
    )
    verified = comparing(tmp_path, {}, studies=studies, correspondence=table)
    # What was compared without the table is no answer with it.
    with pytest.raises(RuntimeError, match="other settings"):
        check_validation(verified)
    found = Found(verified)
    assert found.summary["published"] and found.summary["raw_access"]["total"] == 0
    row, rows = pair_of(found)
    assert row["estimate"] == pytest.approx(1.25 - 0.625)
    assert (row["n_participants"], row["n_enrollments"]) == (1, 1)
    assert rows["n_windows"].tolist() == [24, 1] and (rows["elapsed_ms"] == DAY).all()
    assert Path(before["root"]).is_dir()  # The earlier publication is kept.
    with pytest.raises(RuntimeError, match="other settings"):
        check_validation(comparing(tmp_path, {}, studies=studies))


def test_equal_ids_of_two_studies_are_not_compared(tmp_path):
    one, other = tmp_path / "one", tmp_path / "other"
    minutes(one, 0, False)
    minutes(other, 0, True)
    people = (("P1", "E1", 0, 1),)
    studies = {
        "daily": published(one, "daily", people=people),
        "hourly": published(other, "hourly", lengths(0, 1, HOUR), people=people,
                            name="independent"),
    }  # fmt: skip
    found = compare(tmp_path, studies)
    has_no_number(found, "1_hour_with_1_day")
    assert pair_of(found)[0]["reason"] == OTHER_STUDY


def test_sources_are_checked_over_the_time_that_is_compared(tmp_path):
    """The phone changes on day 2. One study does not know of the second one."""
    for day in range(4):
        minutes(tmp_path, day, day == 3, source="A1" if day < 2 else "A2")
    people = (("P1", "E1", 0, 4),)
    start, change, end = (MIDNIGHT + d * DAY for d in (0, 2, 4))
    both = [("E1", "A1", start, change), ("E1", "A2", change, end)]
    hours = lengths(0, 4, HOUR)
    daily = published(tmp_path, "daily", people=people, links=both)
    same = published(tmp_path, "same", hours, people=people, links=both)
    first = published(tmp_path, "first", hours, people=people, links=both[:1])
    # A change in the middle of a day, which one study puts at noon.
    noon = change + 12 * HOUR
    late = [("E1", "A1", start, change), ("E1", "A2", noon, end)]
    late = published(tmp_path, "late", hours, people=people, links=late)
    found = {}
    for name, hourly in {"same": same, "first": first, "late": late}.items():
        (tmp_path / f"v-{name}").mkdir()
        studies = {"daily": daily, "hourly": hourly}
        found[name] = compare(tmp_path / f"v-{name}", studies)
    row, rows = pair_of(found["same"])
    assert rows["n_windows"].tolist() == [96, 4] and row["compared_ms"] == 4 * DAY
    assert row["estimate"] == 0
    row, rows = pair_of(found["first"])
    assert rows["n_windows"].tolist() == [48, 2] and row["compared_ms"] == 2 * DAY
    assert row["not_compared_ms"] == f"{OTHER_SOURCES}:{2 * DAY}"
    assert (
        mean_of(found["first"], "1_day", comparison="1_hour_with_1_day")["estimate"]
        == 0
    )  # Day 3, which moves, is on neither side.
    row, rows = pair_of(found["late"])
    assert rows["n_windows"].tolist() == [72, 3]
    assert row["not_compared_ms"] == f"{OTHER_SOURCES}:{DAY}"


def test_only_the_days_that_both_studies_have_are_compared(tmp_path):
    for day in range(6):
        minutes(tmp_path, day, day in (0, 5))
    studies = {
        "daily": published(tmp_path, "daily", people=(("P1", "E1", 0, 4),)),
        "hourly": published(tmp_path, "hourly", lengths(2, 6, HOUR),
                            people=(("P1", "E1", 2, 6),)),
    }  # fmt: skip
    found = compare(tmp_path, studies)
    row, rows = pair_of(found)
    assert rows["n_windows"].tolist() == [48, 2]
    assert (rows["elapsed_ms"] == 2 * DAY).all()
    assert (row["estimate"], row["compared_ms"]) == (0, 2 * DAY)
    # Enrollments that never meet have nothing to compare.
    (tmp_path / "apart").mkdir()
    studies["hourly"] = published(tmp_path, "apart", lengths(4, 6, HOUR),
                                  people=(("P1", "E1", 4, 6),))  # fmt: skip
    found = compare(tmp_path / "apart", studies)
    has_no_number(found, "1_hour_with_1_day")
    assert pair_of(found)[0]["reason"] == OTHER_DATES


def test_a_person_with_two_enrollments_counts_once(tmp_path):
    """P1 has E1 with a difference and E2 without one. P2 and P3 have none.

    In a day with a minute that moves and three at rest an hour later, hours have
    1.25 and the day 0.625. Changes: E1 0.625 on 1 day, E2 0 on 3 days, the others
    0 on 1 day. P1 is the mean of its two, 0.3125, and the three persons a third of it.
    """
    minutes(tmp_path, 0, True)
    minutes(tmp_path, 0, False, hour=10, n=3)
    for day in (10, 11, 12):
        minutes(tmp_path, day, False)
    for source in ("B1", "C1"):
        minutes(tmp_path, 0, False, source=source)
    people = [("P1", "E1", 0, 1), ("P1", "E2", 10, 13), ("P2", "E3", 0, 1)]
    people.append(("P3", "E4", 0, 1))
    links = [("E1", "A1"), ("E2", "A1"), ("E3", "B1"), ("E4", "C1")]
    hours = {e: lengths(a, b, HOUR) for _, e, a, b in people}

    def tables(root, order):
        root.mkdir()
        rows = [people[i] for i in order]
        own = [links[i] for i in order]
        windows = {e: hours[e][:: 1 if order[0] == 0 else -1] for _, e, *_ in rows}
        given = {"recorded": tmp_path, "people": rows, "links": own}
        studies = {"daily": published(root, "daily", **given),
                   "hourly": published(root, "hourly", windows, **given)}  # fmt: skip
        if order[0]:
            studies = dict(reversed(studies.items()))
        return compare(root, studies, scales={"published": {"1_hour": "hourly"}},
                       statistics={"n_bootstrap": 100, "min_participants": 3})  # fmt: skip

    found = tables(tmp_path / "forward", (0, 1, 2, 3))
    row, rows = pair_of(found)
    assert row["estimate"] == pytest.approx(0.625 / 2 / 3)
    assert (row["n_participants"], row["n_enrollments"], row["n_values"]) == (3, 4, 4)
    assert 0 <= row["ci_low"] <= row["ci_high"] <= 0.3125
    assert rows["n_participants"].tolist() == [3, 3]
    assert rows["n_enrollments"].tolist() == [4, 4]
    assert rows["n_windows"].tolist() == [144, 6]
    # The change is that of the means which are shown.
    shown = [mean_of(found, s, comparison="1_hour_with_1_day")["estimate"]
             for s in ("1_hour", "1_day")]  # fmt: skip
    assert row["estimate"] == pytest.approx(shown[0] - shown[1])
    # No order of rows, windows or studies has a part in it.
    turned = tables(tmp_path / "turned", (3, 2, 1, 0))
    for name in SCALE_TABLES:
        own, other = (
            t.tables[name].astype(object).sort_values(KEYS[name]).reset_index(drop=True)
            for t in (found, turned)
        )
        pd.testing.assert_frame_equal(own, other)


KEYS = {
    "scale_recordings": ["comparison", "scale", "stream"],
    "scales": ["scale", "population", "comparison"],
    "scale_comparisons": ["comparison", "scale", "combination"],
    "scale_features": ["scale", "population", "comparison", "measure_id", "statistic",
                       "weighting"],
    "scale_occupancy": ["scale", "population", "comparison", "combination", "bin_ms"],
}  # fmt: skip


def test_sensors_are_compared_each_on_its_own_and_together_with_all(tmp_path):
    """The hourly study has no light source for the second day."""
    for day in (0, 1):
        minutes(tmp_path, day, False)
        light(tmp_path, MIDNIGHT + day * DAY + every(9 * HOUR, 10 * HOUR, MINUTE),
              number=day)  # fmt: skip
    tables = one_person("2025-06-02", "2025-06-03", gps=None)
    made = study(tmp_path, tables, sensors={GPS: None}, profile="daily")
    assert run(made).summary["published"]
    (tmp_path / "study.yaml").rename(tmp_path / "daily.yaml")
    for link in tables["source_links"]:
        is_light = link["stream"] == LIGHT
        link["effective_start_ms"] = MIDNIGHT
        link["effective_end_ms"] = MIDNIGHT + (1 if is_light else 2) * DAY
    (tmp_path / "links.csv").rename(tmp_path / "links_daily.csv")
    text = (tmp_path / "daily.yaml").read_text().replace("links.csv", "links_daily.csv")
    (tmp_path / "daily.yaml").write_text(text)
    tables["table"] = supplied(
        *[(f"h{i}", a, b) for i, (a, b) in enumerate(lengths(0, 2, HOUR))]
    )
    made = study(tmp_path, tables, sensors={GPS: None}, profile="hourly",
                 windows={"kind": "supplied"})  # fmt: skip
    assert run(made).summary["published"]
    studies = {"daily": tmp_path / "daily.yaml", "hourly": tmp_path / "study.yaml"}
    found = compare(tmp_path, studies)
    expected = {ACC: 2, LIGHT: 1, f"{ACC}+{LIGHT}": 1}
    for combination, days in expected.items():
        rows = compared(found, "1_hour_with_1_day", combination)
        assert rows["n_windows"].tolist() == [24 * days, days]
        bins = found.rows("scale_occupancy", comparison="1_hour_with_1_day",
                          combination=combination)  # fmt: skip
        assert (bins["member_ms"] == days * DAY).all()
    both = rows["windows_left_out"].tolist()
    assert both == [f"{OTHER_SOURCES}:24", f"{OTHER_SOURCES}:1"]
    values = found.rows("scale_features", comparison="1_hour_with_1_day",
                        measure_id="n_valid", scale="1_hour")  # fmt: skip
    assert set(values["compared_ms"]) == {DAY} and set(values["n_windows_asked"]) == {
        24
    }
    # No GPS in any study: nothing is said of it.
    names = found.rows("scale_comparisons")["combination"].astype(str)
    assert not names.str.contains(GPS).any()


def test_three_studies_that_match_one_enrollment_differently_are_not_compared(tmp_path):
    """Days say E1 is hours' E1 and weeks' E9. Hours say theirs is weeks' E8."""
    own = {
        "daily": made_reference("S", [("P1", "E1", 0, 7)]),
        "hourly": made_reference("S", [("P1", "E1", 0, 7)]),
        "weekly": made_reference("R", [("P9", "E9", 0, 7), ("P9", "E8", 0, 7)]),
    }
    labels = ["daily", "hourly", "weekly"]
    rows = [("daily", "P1", "E1", "weekly", "P9", "E9", "form")]
    table = table_of_pairs(tmp_path / "one.csv", *rows)
    found = {"daily": "E1"}
    assert _mates(verify_ownership(own, table), labels, found) is None
    assert found == {"daily": "E1", "hourly": "E1", "weekly": "E9"}
    rows.append(("hourly", "P1", "E1", "weekly", "P9", "E8", "form"))
    table = table_of_pairs(tmp_path / "two.csv", *rows)
    known = verify_ownership(own, table)
    assert _mates(known, labels, {"daily": "E1"}) == NOT_ONE
    # Two of the three can still be compared.
    assert _mates(known, labels[:2], {"daily": "E1"}) is None
