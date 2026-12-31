"""The shared analysis plan: exact time, owners and refusals. Synthetic only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from multimodal_synthetic import (
    DAY,
    HOUR,
    MINUTE,
    every,
    light,
    ms,
    one_person,
    run,
    study,
    supplied,
    write_acc,
    write_gps,
)

from cortex2_engine.io.study_tables import StudyInputError
from cortex2_engine.multimodal import make_plan

NY = "America/New_York"
LOCAL = {"kind": "daily", "timezone": NY, "day_start": "04:00"}


def link(stream, source, person="P1", enrollment="E1", **more):
    return {
        "participant_id": person,
        "enrollment_id": enrollment,
        "stream": stream,
        "source_participant_id": source,
        "evidence": "made up",
        **more,
    }


# Exact time ---------------------------------------------------------------------------


def test_utc_and_local_days(tmp_path):
    utc = make_plan(study(tmp_path / "a", one_person("2025-03-08", "2025-03-10")))
    assert (utc.windows["member_ms"] == DAY).all() and len(utc.windows) == 3
    assert (utc.windows["start_ms"] % DAY == 0).all()
    local = make_plan(
        study(tmp_path / "b", one_person("2025-03-08", "2025-03-10"), windows=LOCAL)
    )
    # Clocks change on 9 March at 02:00: the day from 8 March 04:00 has 23 hours.
    assert (local.windows["member_ms"] // HOUR).tolist() == [23, 24, 24]
    assert local.windows["start_ms"].iloc[0] == ms("2025-03-08 04:00", NY)
    autumn = make_plan(
        study(tmp_path / "c", one_person("2025-11-01", "2025-11-02"), windows=LOCAL)
    )
    assert (autumn.windows["member_ms"] // HOUR).tolist() == [25, 24]


@pytest.mark.parametrize(
    ("date", "hours"), [("2025-03-10", 167), ("2025-11-03", 169), ("2025-06-10", 168)]
)
def test_seven_days_are_calendar_days(tmp_path, date, hours):
    tables = one_person("2025-01-01", "2025-12-31")
    tables["assessments"] = [
        {"window_id": "w", "enrollment_id": "E1", "assessment_date": date}
    ]
    made = study(tmp_path / "ny", tables, windows={**LOCAL, "kind": "weekly"})
    window = make_plan(made).windows.iloc[0]
    assert window["nominal_ms"] == window["member_ms"] == hours * HOUR
    first = pd.Timestamp(date) - pd.Timedelta(days=6)
    assert window["start_ms"] == ms(f"{first:%Y-%m-%d} 04:00", NY)
    made = study(tmp_path / "utc", tables, windows={"kind": "weekly"})
    window = make_plan(made).windows.iloc[0]
    assert window["member_ms"] == 168 * HOUR
    assert window["end_ms"] == ms(date) + DAY  # offsets -6 to 0


def test_the_repeated_hour_is_two_hours(tmp_path):
    made = study(tmp_path, one_person("2025-11-01"), windows=LOCAL)
    # 01:30 New York time, once before and once after the clock went back.
    first = ms("2025-11-02 05:30")
    write_acc(tmp_path, every(first, first + 5 * MINUTE, 200))
    write_gps(tmp_path, every(first + HOUR, first + HOUR + 5 * MINUTE, 30_000))
    found = run(made)
    hours = found.rows("time_profile", dimension="local_hour", level="01")
    hours = hours.set_index("combination")
    assert hours.loc["accelerometer", ["n_hours", "n_hours_occupied"]].tolist() == [
        2,
        1,
    ]
    # Both sensors have an hour called 01 on that date, and share none.
    assert hours.loc["gps+accelerometer", "n_hours_occupied"] == 0
    assert found.one("joint_occupancy", combination="gps")["n_bins"] == 25


def test_equal_labels_with_other_time_are_refused(tmp_path):
    tables = one_person("2025-06-02")
    day = ms("2025-06-02")
    # The same date, read by a sensor as a New York day from 04:00.
    other = tmp_path / "gps_windows.csv"
    pd.DataFrame(supplied(("2025-06-02", day + 8 * HOUR, day + 32 * HOUR))).to_csv(
        other, index=False
    )
    made = study(tmp_path, tables, sensor_windows={"gps": str(other)})
    with pytest.raises(StudyInputError, match="other time in them"):
        make_plan(made)
    pd.DataFrame(supplied(("2025-06-02", day, day + DAY))).to_csv(other, index=False)
    assert len(make_plan(made).windows) == 1


def test_equal_bounds_with_other_members_are_refused(tmp_path):
    start = ms("2025-06-02")
    tables = one_person("2025-06-02", "2025-06-08")
    tables["table"] = supplied(("w", start, start + 7 * DAY))
    tables["parts"] = supplied(
        ("w", start, start + 2 * DAY), ("w", start + 4 * DAY, start + 7 * DAY)
    )
    other = tmp_path / "gps_windows.csv"
    pd.DataFrame(
        supplied(("w", start, start + 3 * DAY), ("w", start + 5 * DAY, start + 7 * DAY))
    ).to_csv(other, index=False)
    made = study(
        tmp_path,
        tables,
        windows={"kind": "supplied"},
        sensor_windows={"gps": str(other)},
    )
    with pytest.raises(StudyInputError, match=r"\(1 with the same outer bounds"):
        make_plan(made)
    # The same days in other pieces are the same time.
    days = [("w", start + d * DAY, start + (d + 1) * DAY) for d in (0, 1, 4, 5, 6)]
    pd.DataFrame(supplied(*days)).to_csv(other, index=False)
    window = make_plan(made).windows.iloc[0]
    assert (window["member_ms"], window["n_parts"]) == (5 * DAY, 2)
    assert window["is_partial"]


def test_partial_windows_are_clipped_or_listed(tmp_path):
    start = ms("2025-06-02")
    tables = one_person("2025-06-02")
    tables["table"] = supplied(
        ("in", start, start + DAY),
        ("across", start - DAY, start + HOUR),
        ("outside", start + 2 * DAY, start + 3 * DAY),
    )
    clip = make_plan(study(tmp_path / "a", tables, windows={"kind": "supplied"}))
    own = clip.windows.set_index("window_id")
    assert own.loc["across", ["nominal_ms", "member_ms"]].tolist() == [25 * HOUR, HOUR]
    assert own["is_included"].to_dict() == {
        "in": True,
        "across": True,
        "outside": False,
    }
    leave = {"kind": "supplied", "partial": "exclude"}
    found = run(study(tmp_path / "b", tables, windows=leave))
    own = found.tables["windows"].set_index("window_id")
    assert own["exclusion_reason"].dropna().to_dict() == {
        "across": "partial_window_excluded",
        "outside": "outside_enrollment",
    }
    counted = found.rows("cohort_accounting", unit="windows", scope="requested")
    assert counted["n"].sum() == 3 and set(counted["n_total"]) == {3}
    assert len(found.tables["joint_support"]) == 7  # the included window only


# Whose what is ------------------------------------------------------------------------


def refused(tmp_path, tables, text, **changes):
    made = study(tmp_path, tables, **changes)
    with pytest.raises(StudyInputError, match=text) as caught:
        run(made)
    assert not (made.root / "sensors").exists()  # nothing was listed
    assert "P1" not in str(caught.value) and "G1" not in str(caught.value)


def test_contradictory_owners_are_refused_before_any_file(tmp_path):
    two = [("P1", "E1", "2025-06-02", "2025-06-02")]
    two.append(("P2", "E2", "2025-06-02", "2025-06-02"))
    cases = {
        "two persons at the same time": [
            link("gps", "G1"),
            link("accelerometer", "G1", "P2", "E2"),
        ],
        "gives an enrollment to a person": [link("gps", "G1", "P2", "E1")],
        "names nobody": [link("gps", "G1", "P3", "E3")],
        "links one source twice": [link("gps", "G1"), link("gps", "G1")],
        "without evidence": [link("gps", "G1", evidence=None)],
        "holds at no time": [
            link(
                "gps",
                "G1",
                effective_start_utc="2025-07-01T00:00:00Z",
                effective_end_utc=None,
            )
        ],
    }
    for n, (text, links) in enumerate(cases.items()):
        tables = {"enrollments": two, "source_links": links}
        refused(tmp_path / str(n), tables, text)


def test_a_person_who_enrolled_again_needs_the_enrollment(tmp_path):
    enrollments = [
        ("P1", "E1", "2025-06-02", "2025-06-02"),
        ("P1", "E2", "2025-06-10", "2025-06-10"),
    ]
    refused(
        tmp_path / "a",
        {
            "enrollments": enrollments,
            "source_links": [link("gps", "G1", enrollment=None)],
        },
        "enrolled again",
    )
    overlapping = [enrollments[0], ("P1", "E2", "2025-06-02", "2025-06-03")]
    tables = {"enrollments": overlapping, "source_links": [link("gps", "G1")]}
    refused(tmp_path / "b", tables, "overlap")
    # Named, both enrollments keep their own windows, episodes and results.
    links = [link(s, x) for s, x in (("gps", "G1"), ("accelerometer", "A1"))]
    links += [{**x, "enrollment_id": "E2"} for x in links]
    root = tmp_path / "c"
    write_gps(root, every(ms("2025-06-02"), ms("2025-06-02") + HOUR, 30_000))
    write_acc(root, every(ms("2025-06-10"), ms("2025-06-10") + HOUR, 200))
    found = run(study(root, {"enrollments": enrollments, "source_links": links}))
    seen = found.rows("sensor_windows", scope="combined")
    seen = seen.set_index(["enrollment_id", "stream"])["evidence_state"]
    assert seen["E1", "gps"] == "observed" and seen["E2", "gps"] == "absent"
    assert seen["E1", "accelerometer"] == "absent"
    row = found.one("cohort_summary", grouping="all", combination="gps",
                    measure="occupied_hours")  # fmt: skip
    assert (row["n_participants"], row["n_enrollments"]) == (1, 2)


def test_another_name_of_a_person_joins_only_when_verified(tmp_path):
    tables = one_person("2025-06-02")
    tables["source_links"][0]["participant_id"] = "old-name"
    tables["source_links"][0]["enrollment_id"] = None
    refused(tmp_path / "a", tables, "names nobody")
    tables["aliases"] = [
        {"participant_id": "old-name", "alias_of": "P1", "evidence": "consent form"}
    ]
    plan = make_plan(study(tmp_path / "b", tables))
    assert set(plan.links["participant_id"]) == {"P1"}


def test_the_plan_does_not_depend_on_row_order_or_recordings(tmp_path):
    tables = one_person("2025-06-02", "2025-06-04")
    first = make_plan(study(tmp_path / "a", tables))
    tables["source_links"].reverse()
    write_gps(tmp_path / "b", every(ms("2025-06-02"), ms("2025-06-03"), 60_000))
    second = make_plan(study(tmp_path / "b", tables))
    assert first.fingerprint() == second.fingerprint()
    assert first.windows.equals(second.windows)
    links = one_person("2025-06-02", "2025-06-04", gps="G9")
    assert make_plan(study(tmp_path / "c", links)).fingerprint() != first.fingerprint()


# Every state of a source --------------------------------------------------------------


@pytest.fixture(scope="module")
def states(tmp_path_factory):
    """Seven persons whose accelerometer is each in another state."""
    root = tmp_path_factory.mktemp("states")
    day = ms("2025-06-02")
    people = ["still", "absent", "empty", "broken", "nolink", "nofile", "partial"]
    tables = {"enrollments": [], "source_links": [], "source_intervals": []}
    for n, name in enumerate(people):
        tables["enrollments"].append((name, f"E{n}", "2025-06-02", "2025-06-02"))
        who = {"person": name, "enrollment": f"E{n}"}
        tables["source_links"].append(link("gps", f"G{n}", **who))
        tables["source_links"].append(link("ambient_light", f"L{n}", **who))
        if name != "nolink":
            tables["source_links"].append(link("accelerometer", f"A{n}", **who))
        write_gps(root, every(day, day + 2 * HOUR, 30_000), source=f"G{n}")
        light(root, every(day, day + HOUR, 60_000), [0.0] * 60, source=f"L{n}")
    write_acc(root, every(day, day + 2 * HOUR, 200), source="A0")
    write_acc(root, every(day - DAY, day - DAY + HOUR, 200), source="A1")
    (root / "raw" / "acc" / "acc_A2_1.csv").write_text("")
    (root / "raw" / "acc" / "acc_A3_1.csv").write_text("no,table\n1,2\n")
    write_acc(root, every(day, day + HOUR, 200), source="A6")
    (root / "raw" / "acc" / "acc_A6_2.csv").write_text("no,table\n1,2\n")
    del tables["source_intervals"]
    return run(study(root, tables, eligibility={
        "main": {"gps": {"measure": "location_entropy_nats"},
                 "accelerometer": {"measure": "original_jerk",
                                   "rules": "per_feature_v2"}}}))  # fmt: skip


def test_absence_is_not_missing_evidence(states):
    own = states.rows("sensor_windows", stream="accelerometer", scope="combined")
    own = own.set_index("participant_id")
    assert own["evidence_state"].to_dict() == {
        "still": "observed",
        "absent": "absent",
        "empty": "unavailable",
        "broken": "unavailable",
        "nolink": "unavailable",
        "nofile": "unavailable",
        "partial": "observed",
    }
    assert own["reason"].dropna().to_dict() == {
        "empty": "source_empty",
        "broken": "source_unreadable",
        "nolink": "no_verified_link",
        "nofile": "no_source_file",
        "partial": "partly_readable",
    }
    # Counted zero where all was read; null where nothing was.
    assert own.loc["absent", "n_observations"] == 0
    assert (
        own.loc[["empty", "broken", "nolink", "nofile"], "n_observations"].isna().all()
    )


def test_unknown_bins_are_counted_apart(states):
    own = states.rows("joint_occupancy", combination="gps+accelerometer")
    own = own.set_index("participant_id")[["n_occupied", "n_not_occupied", "n_unknown"]]
    assert own.loc["still"].tolist() == [2, 22, 0]
    assert own.loc["absent"].tolist() == [0, 24, 0]
    # GPS is known to be without in 22 hours, whatever the other would have shown.
    for name in ("empty", "broken", "nolink", "nofile"):
        assert own.loc[name].tolist() == [0, 22, 2]
    assert own.loc["partial"].tolist() == [1, 22, 1]
    words = states.rows("co_observation", combination="gps+accelerometer")
    assert words.set_index("participant_id")["state"].to_dict() == {
        "still": "observed_together",
        "absent": "some_absent",
        "empty": "source_unavailable",
        "broken": "source_unavailable",
        "nolink": "source_unavailable",
        "nofile": "source_unavailable",
        "partial": "observed_together",
    }


def test_zero_lux_and_stillness_are_observations(states):
    dark = states.rows("sensor_features", stream="ambient_light",
                       measure_id="zero_fraction")  # fmt: skip
    assert (dark["value"] == 1).all() and (dark["n_base"] == 60).all()
    still = states.one(
        "sensor_features", participant_id="still", measure_id="mad_native_5hz"
    )
    assert still["value"] == 0 and still["feature_status"] == "available"


def test_every_requested_window_stays_and_adds_up(states):
    windows = states.tables["windows"]
    assert len(windows) == 7 and windows["is_included"].all()
    for name in ("joint_support", "joint_eligibility", "co_observation"):
        table = states.tables[name]
        assert len(table) == 49
        assert set(table["window_key"]) == set(windows["window_key"])
    account = states.tables["cohort_accounting"]
    sums = account.groupby(["unit", "scope"], observed=True)["n"].sum()
    totals = account.groupby(["unit", "scope"], observed=True)["n_total"].agg(
        ["min", "max"]
    )
    assert (sums == totals["min"]).all() and (totals["min"] == totals["max"]).all()
    assert set(sums.xs("participants")) == set(sums.xs("windows")) == {7}


def test_an_unassessed_rule_is_no_pass(states):
    own = states.rows("joint_eligibility", combination="accelerometer")
    own = own.set_index("participant_id")
    assert own.loc["still", "decision"] == "unassessed"
    assert own.loc["still", "reasons"] == "accelerometer:unassessed:no_rule"
    assert own.loc["nolink", "decision"] == "unavailable"
    assert not (states.tables["joint_eligibility"]["decision"] == "eligible").any()
    light_only = states.rows("joint_eligibility", combination="ambient_light")
    assert set(light_only["reasons"]) == {"ambient_light:unassessed:sensor_not_in_set"}


# Links that hold for a part, and declared time -----------------------------------------


def test_a_source_that_changes_hands_within_a_window(tmp_path):
    """One phone until noon and another from noon: each counts for its time only."""
    day, noon = ms("2025-06-02"), ms("2025-06-02 12:00")
    tables = one_person("2025-06-02", ambient_light=None)
    swap = "2025-06-02T12:00:00Z"
    tables["source_links"] = [
        link("gps", "G1"),
        link("accelerometer", "A1", effective_end_utc=swap, effective_start_utc=None),
        link("accelerometer", "A2", effective_start_utc=swap, effective_end_utc=None),
    ]
    write_gps(tmp_path, every(day, day + DAY, 60_000))
    # Both phones record from 11:00 to 13:00. Half of each is not this person's time.
    for n in (1, 2):
        times = every(noon - HOUR, noon + HOUR, 200)
        write_acc(tmp_path, times, source=f"A{n}")
    found = run(study(tmp_path, tables, sensors={"ambient_light": None}))
    own = found.one("sensor_windows", stream="accelerometer", scope="combined")
    assert (own["n_sources"], own["linked_ms"]) == (2, DAY)
    assert own["n_observations"] == 36_000
    parts = found.rows("sensor_windows", stream="accelerometer", scope="device")
    assert parts["n_observations"].tolist() == [18_000, 18_000]
    # No pair is made across the change of the phone.
    assert own["supported_ms"] == 2 * HOUR - 400
    rows = found.rows("sensor_features", stream="accelerometer")
    assert set(rows["reason"]) == {"link_covers_part_of_window"}


def test_readings_in_declared_absence_are_kept_and_flagged(tmp_path):
    day = ms("2025-06-02")
    tables = one_person("2025-06-02", ambient_light=None)
    tables["source_intervals"] = [
        {
            "participant_id": "P1",
            "enrollment_id": "E1",
            "stream": "accelerometer",
            "source_start_ms": day + 6 * HOUR,
            "source_end_ms": day + DAY,
        }
    ]
    write_gps(tmp_path, every(day, day + 8 * HOUR, 60_000))
    write_acc(tmp_path, every(day + 5 * HOUR, day + 7 * HOUR, 1000))
    found = run(study(tmp_path, tables, sensors={"ambient_light": None}))
    own = found.one("sensor_windows", stream="accelerometer", scope="combined")
    assert own["contradicts_declaration"]
    assert (own["n_observations"], own["n_outside_declared"]) == (7200, 3600)
    assert own["known_ms"] == 18 * HOUR
    bins = found.one("joint_occupancy", combination="accelerometer")
    # 05:00 and 06:00 have readings, 00:00 to 05:00 is unknown, the rest is empty.
    assert bins[["n_occupied", "n_not_occupied", "n_unknown"]].tolist() == [2, 17, 5]


def test_members_are_whole_milliseconds(tmp_path):
    plan = make_plan(study(tmp_path, one_person("2025-06-02")))
    for table in (plan.windows, plan.parts, plan.links, plan.enrollments):
        assert table["start_ms"].dtype == np.int64
        assert table["end_ms"].dtype == np.int64
