"""Windows of six lengths with one rule for bins, and bins of the same windows.

Synthetic recordings only. Expected numbers come from arithmetic written in the tests.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from multimodal_synthetic import (
    CONFIGS,
    DAY,
    HOUR,
    MINUTE,
    every,
    light,
    one_person,
    run,
    study,
    write_acc,
    write_gps,
)
from pydantic import ValidationError
from test_multimodal_corrections import T
from test_validation_study import Found

from cortex2_engine.accelerometer.study.profile import load_profile
from cortex2_engine.execution.memory import MemoryBudgetError
from cortex2_engine.multimodal import load_multimodal_study, run_multimodal_study
from cortex2_engine.multimodal.config import WindowSettings
from cortex2_engine.validation import (
    ValidationStudy,
    check_validation,
    plan_validation,
    read_table,
    reliability,
)
from cortex2_engine.validation import scales as lengths_module
from cortex2_engine.validation import study as runner
from cortex2_engine.validation import tables as schemas
from cortex2_engine.validation.config import SCALES
from cortex2_engine.validation.matching import (
    BLOCKED,
    NO_COMMON,
    NO_WINDOW,
    NOT_MEASURED,
    NOTHING,
    OTHER_BOUNDS,
    OTHER_EVIDENCE,
    OTHER_MEASURE,
    OTHER_SETTINGS,
    _stretches,
)
from cortex2_engine.validation.proofs import OTHER_VERSION
from cortex2_engine.validation.scales import (
    NAMED_WITHOUT,
    NO_WINDOWS,
    SCALE_TABLES,
    TOO_SHORT,
    is_of,
    kinds,
    windows_for,
)

ACC, GPS, LIGHT = "accelerometer", "gps", "ambient_light"
CRITERIA = {GPS: {}, ACC: {}, LIGHT: {}}
MIDNIGHT = T - 9 * HOUR
NEW_YORK = "America/New_York"
MEASURE = "zero_fraction"


# What is a window of a length --------------------------------------------------------------


def plan_of(windows, start, end):
    """A plan of one enrollment with these bounds of windows."""
    table = pd.DataFrame(windows, columns=["start_ms", "end_ms"]).astype("int64")
    table = table.assign(
        enrollment_id="E1", n_parts=1, is_partial=False, is_included=True
    )
    own = pd.DataFrame({"participant_id": ["P1"], "enrollment_id": ["E1"],
                        "start_ms": [start], "end_ms": [end]})  # fmt: skip
    return SimpleNamespace(windows=table, enrollments=own)


def at(text, zone=NEW_YORK):
    return int(pd.Timestamp(text, tz=zone).timestamp() * 1000)


def clock(zone=NEW_YORK, day_start="00:00"):
    return WindowSettings(kind="daily", timezone=zone, day_start=day_start)


def test_a_length_is_exact_and_lies_on_the_clock():
    start, end = at("2025-06-02"), at("2025-06-10")
    noon = at("2025-06-02 12:00")
    windows = {
        "1_minute": (noon, noon + MINUTE),
        "5_minutes": (noon + 5 * MINUTE, noon + 10 * MINUTE),
        "1_hour": (noon, noon + HOUR),
        "1_day": (start, start + DAY),
        "1_week": (start + DAY, start + 8 * DAY),
        "whole_enrollment": (start, end),
    }
    odd = [
        (noon + 1000, noon + 1000 + MINUTE), (noon, noon + 2 * MINUTE),
        (noon + MINUTE, noon + 6 * MINUTE), (noon + 5 * MINUTE, noon + 65 * MINUTE),
        (noon, noon + DAY), (start, start + 6 * DAY), (noon, noon + 7 * DAY),
        (start, start + 7 * DAY - 1), (start, end - HOUR),
    ]  # fmt: skip
    plan = plan_of([*windows.values(), *odd], start, end)
    assert kinds(plan, clock()).tolist() == [*windows, *["other"] * len(odd)]
    # A window that was cut, has gaps or is left out is of no length.
    for name, value in (("is_partial", True), ("n_parts", 2), ("is_included", False)):
        cut = plan_of([windows["1_day"]], start, end)
        cut.windows[name] = value
        assert not is_of("1_day", cut, clock()).any()


def test_days_and_weeks_follow_the_clock_through_its_changes():
    spring, autumn = at("2025-03-09"), at("2025-11-02")
    assert (at("2025-03-10") - spring, at("2025-11-03") - autumn) == (
        23 * HOUR,
        25 * HOUR,
    )
    for day in (spring, autumn):
        end = at(f"{pd.Timestamp(day, unit='ms') + pd.Timedelta(days=8):%Y-%m-%d}")
        plan = plan_of([(day, day + DAY)], day, end)
        assert kinds(plan, clock()).tolist() == ["other"]  # 24 h are not that day.
        days = windows_for("1_day", plan, clock(), None)
        assert len(days) == 8
        assert is_of(
            "1_day", plan_of(days[["start_ms", "end_ms"]], day, end), clock()
        ).all()
        week = windows_for("1_week", plan, clock(), None)
        # One week of days, and one day is left over.
        assert week[["start_ms", "end_ms"]].to_numpy().tolist() == [
            [days["start_ms"][0], days["end_ms"][6]]
        ]
        assert (week["end_ms"] - week["start_ms"])[0] in (
            7 * DAY - HOUR,
            7 * DAY + HOUR,
        )
    # The repeated hour is two hours; the skipped one is none.
    for day, n in ((spring, 23), (autumn, 25)):
        hours = windows_for("1_hour", plan_of([(day, day + 1)], day, day + n * HOUR),
                            clock(), None)  # fmt: skip
        assert len(hours) == n and hours["start_ms"].is_unique
    # A day that begins at 04:00, and hours of a zone half an hour off.
    start = at("2025-06-02 04:00")
    plan = plan_of([(start, start + DAY)], start, start + 2 * DAY)
    assert kinds(plan, clock(day_start="04:00")).tolist() == ["1_day"]
    assert kinds(plan, clock()).tolist() == ["other"]
    start = at("2025-06-02", "Asia/Kolkata")
    plan = plan_of([(start, start + HOUR), (start + HOUR // 2, start + 3 * HOUR // 2)],
                   start, start + DAY)  # fmt: skip
    assert kinds(plan, clock("Asia/Kolkata")).tolist() == ["1_hour", "other"]


def test_short_windows_can_be_limited_to_the_first_days():
    start = at("2025-06-02")
    plan = plan_of([(start, start + 1)], start, start + 3 * DAY)
    n = {k: len(windows_for(k, plan, clock(), 1)) for k in SCALES}
    assert list(n.values()) == [1440, 288, 24, 3, 0, 1]
    assert len(windows_for("1_hour", plan, clock(), None)) == 72


def test_weeks_that_overlap_are_counted_once():
    start = at("2025-06-02", "UTC")
    weeks = [(start + d * DAY, start + (d + 7) * DAY) for d in (0, 3, 7)]
    plan = plan_of(weeks, start, start + 14 * DAY)
    assert is_of("1_week", plan, clock("UTC")).all()
    table = plan.windows.assign(window_key=["a", "b", "c"])
    assert reliability.separate(table)["window_key"].tolist() == ["a", "c"]


def test_the_study_file_names_one_source_for_a_length():
    def made(**scales):
        return ValidationStudy(name="x", output_dir=".", studies={"a": "a"},
                               reference_windows=CRITERIA,
                               resolution={"scales": scales})  # fmt: skip

    for scales, words in (
        ({"published": {"1_day": "b"}}, "no study is called"),
        ({"compute": ["1_day"], "base": "b"}, "no study is called"),
        ({"published": {"1_day": "a"}, "compute": ["1_day"]}, "both published"),
        ({"compute": ["1_day", "1_day"]}, "twice"),
        ({"compute": ["2_days"]}, "1_day"),
    ):
        with pytest.raises(ValidationError, match=words):
            made(**scales)


# All six of one study ----------------------------------------------------------------------------


def recordings(root, first=0):
    """An hour from 09:00 on the first and third day, for two persons.

    GPS every 30 s, motion at rest for the first half hour, and light every 2 min, of
    which the first 8 of 30 readings are dark.
    """
    lux = [0.0] * 8 + [10.0] * 22
    for person in "12":
        for i in (0, 2):
            start = MIDNIGHT + i * DAY + 9 * HOUR + first
            gps = start + every(0, HOUR, 30_000)
            write_gps(root, gps, source=f"G{person}", number=i)
            write_acc(root, start + every(0, 30 * MINUTE, 200), source=f"A{person}",
                      number=i, device="a", hz=5)  # fmt: skip
            light(root, start + every(0, HOUR, 2 * MINUTE), lux, source=f"L{person}",
                  number=i)  # fmt: skip


def people():
    """P1 is enrolled for a week and P2 for three days."""
    tables = one_person("2025-06-02", "2025-06-08", gps="G1", accelerometer="A1",
                        ambient_light="L1")  # fmt: skip
    tables["enrollments"].append(("P2", "E2", "2025-06-02", "2025-06-04"))
    tables["source_links"] += [
        {**link, "participant_id": "P2", "enrollment_id": "E2",
         "source_participant_id": link["source_participant_id"][0] + "2"}
        for link in tables["source_links"]
    ]  # fmt: skip
    return tables


BINS = [HOUR, 5 * MINUTE, MINUTE]


def comparing(root, scales, **changes):
    given = {
        "studies": {"daily": root / "study.yaml"},
        "analyses": ["resolution"], "loss": {"studies": []},
        "statistics": {"n_bootstrap": 100},
        "resolution": {"studies": [], "scales": scales}, **changes,
    }  # fmt: skip
    return ValidationStudy(
        name="x", output_dir=root / "val", is_synthetic=True, reference_windows=CRITERIA, **given,
    )  # fmt: skip


OTHERS = {"compute": [s for s in SCALES if s != "1_day"], "days": 1}


@pytest.fixture(scope="module")
def six(tmp_path_factory):
    root = tmp_path_factory.mktemp("scales")
    recordings(root)
    assert run(study(root, people(), bins={"widths_ms": BINS})).summary["published"]
    made = comparing(root, OTHERS, computation={"memory_fraction": 0.3})
    plan = plan_validation(made)
    found = Found(made)
    assert found.summary["published"], found.summary["not_published_because"]
    return root, made, plan, found


def of(found, table, **where) -> pd.DataFrame:
    return found.rows(table, **where).set_index("scale")


def test_six_lengths_with_persons_time_and_what_is_left_out(six):
    *_, found = six
    own = of(found, "scales", population="own")
    assert own.index.tolist() == list(SCALES)
    assert own["source"].tolist() == ["computed"] * 3 + ["published"] + ["computed"] * 2
    # Two persons with a day each, ten days, one week, and two enrollments.
    assert own["n_windows"].tolist() == [2 * 1440, 2 * 288, 2 * 24, 10, 1, 2]
    assert own["n_participants"].tolist() == [2, 2, 2, 2, 1, 2]
    assert (own["n_participants_requested"] == 2).all()
    days = [2, 2, 2, 10, 7, 10]
    assert own["elapsed_ms"].tolist() == [d * DAY for d in days]
    assert own["n_clock_hours"].tolist() == [24 * d for d in days]
    assert (own["requested_ms"] == 10 * DAY).all()
    # Only P1 has a week.
    persons = of(found, "scales", population="same_persons")
    assert persons["n_windows"].tolist() == [1440, 288, 24, 7, 1, 1]
    assert (persons["n_participants"] == 1).all()
    # The first day of both persons has every length up to a day.
    same = of(found, "scales", comparison="minutes_to_day")
    assert same["n_windows"].tolist() == [2 * 1440, 2 * 288, 2 * 24, 2]
    assert same["elapsed_ms"].tolist() == [2 * DAY] * 4 and same["reason"].isna().all()
    # No week and no whole enrollment fits into it, and no length is dropped for that.
    same = of(found, "scales", comparison="all_six_lengths")
    assert same.index.tolist() == list(SCALES)
    assert (same[["n_windows", "elapsed_ms", "n_participants"]] == 0).all(axis=None)
    assert set(same["reason"]) == {NO_COMMON}
    rows = found.rows("scale_comparisons", comparison="all_six_lengths",
                      combination=ACC, scale="1_week").iloc[0]  # fmt: skip
    assert rows["members"] == "+".join(SCALES)
    assert (rows["n_enrollments_requested"], rows["n_enrollments"]) == (2, 0)
    assert rows["enrollments_left_out"] == f"{NO_COMMON}:1|{NO_WINDOW}:1"
    # Days fill the whole enrollment of both.
    whole = of(found, "scales", comparison="whole_enrollment_with_1_day")
    assert whole["n_windows"].tolist() == [10, 2]
    assert whole["elapsed_ms"].tolist() == [10 * DAY] * 2


def test_wider_bins_of_the_same_windows_change_bins_only(six):
    """Membership is fixed and the width varies."""
    *_, found = six
    for scale in ("1_hour", "1_day", "1_week", "whole_enrollment"):
        for combination, times in (
            ("gps", 1), ("gps+accelerometer", 2), ("accelerometer+ambient_light", 4),
        ):  # fmt: skip
            rows = found.rows("scale_occupancy", scale=scale, population="own",
                              combination=combination)  # fmt: skip
            assert sorted(rows["bin_ms"], reverse=True) == BINS
            for name in (
                "member_ms",
                "supported_ms",
                "n_windows",
                "n_light_in_support",
            ):
                assert rows[name].nunique(dropna=False) == 1, name
            rows = rows.set_index("bin_ms")
            assert rows["n_bins"][MINUTE] == 60 * rows["n_bins"][HOUR]
            # Of the minutes of its hour GPS fills all, motion half, and light every
            # second one of these.
            share = rows["occupied_fraction"]
            assert share[HOUR] == pytest.approx(share[MINUTE] * times)
    # In the first day of a person GPS fills 1 of 24 hours, 12 of 288 and 60 of 1440.
    rows = found.rows("scale_occupancy", scale="1_day", comparison="minutes_to_day",
                      combination="gps").set_index("bin_ms")  # fmt: skip
    assert rows.loc[BINS, "n_occupied"].tolist() == [2 * 1, 2 * 12, 2 * 60]
    assert rows.loc[BINS, "n_bins"].tolist() == [2 * 24, 2 * 288, 2 * 1440]


def test_longer_windows_with_one_rule_for_bins_change_windows_only(six):
    """The bins of one minute are fixed and the windows vary, over a day of each."""
    *_, found = six
    scales = list(SCALES[:4])
    expected = {
        # Occupied minutes, and supported time from pairs of readings.
        "gps": (60, 119 * 30_000),
        "accelerometer": (30, 30 * MINUTE - 200),
        "gps+accelerometer": (30, 30 * MINUTE - 200),
        "ambient_light": (30, None),
    }
    for combination, (n, supported) in expected.items():
        rows = of(found, "scale_occupancy", comparison="minutes_to_day", bin_ms=MINUTE,
                  combination=combination)  # fmt: skip
        assert rows.index.tolist() == scales
        assert rows["n_windows"].tolist() == [2 * 1440, 2 * 288, 2 * 24, 2]
        assert (rows["n_bins"] == 2 * 1440).all()
        assert (rows["member_ms"] == 2 * DAY).all()
        assert (rows["n_occupied"] == 2 * n).all()
        if supported is None:
            assert rows["supported_ms"].isna().all()
        else:
            assert (rows["supported_ms"] == 2 * supported).all()
    # A bin that is wider than the window is no bin, which is told.
    rows = found.rows("scale_occupancy", scale="1_minute", bin_ms=HOUR)
    assert (rows["n_bins"] == 0).all() and rows["occupied_fraction"].isna().all()
    assert set(rows["reason"]) == {"no_whole_bin_of_this_width_in_the_windows"}


def test_values_are_those_of_windows_and_none_is_made_from_another(six):
    *_, found = six
    where = {"measure_id": MEASURE, "population": "own", "weighting": "participant"}
    rows = of(found, "scale_features", statistic="mean_of_windows", **where)
    # 8 of 30 readings are dark. In five minutes there are 3 or 2 readings: the first
    # three windows are dark (0 to 14 min), the others are not: 3 of 12.
    parts = [8 / 30, 3 / 12, 8 / 30, 8 / 30, 8 / 30, 8 / 30]
    assert rows["estimate"].tolist() == pytest.approx(parts)
    assert rows["n_windows_with_value"].tolist() == [60, 24, 2, 4, 1, 2]
    assert rows["n_windows_asked"].tolist() == [2880, 576, 48, 10, 1, 2]
    assert rows["why_without_value"].astype(object).fillna("").tolist() == [
        "no_observation"
    ] * 4 + [
        "",
        "",
    ]
    # A description of a length is compared with nothing.
    rows = found.rows("scale_features", statistic="mean_change_from_1_day")
    assert set(rows["population"]) == {"same_time"}
    change = of(found, "scale_features", statistic="mean_change_from_1_day",
                measure_id=MEASURE, comparison="minutes_to_day")  # fmt: skip
    assert change.index.tolist() == ["1_minute", "5_minutes", "1_hour"]
    assert change["estimate"]["5_minutes"] == pytest.approx(3 / 12 - 8 / 30)
    assert change["estimate"]["1_hour"] == pytest.approx(0)
    # GPS measures are not cut into shorter ones: they have a reason at every length,
    # while bins and support are shown there.
    gps = found.rows("scale_features", stream=GPS)
    gps = gps[gps["scale"].astype(str) != "1_day"]
    assert gps["estimate"].isna().all() and (gps["n_windows_with_value"] == 0).all()
    gps = gps[gps["population"] == "own"]
    assert set(gps["why_without_value"]) == {"defined_for_one_whole_utc_day_only"}


def test_a_plan_a_repeat_and_a_lower_limit(six):
    root, made, plan, found = six
    n = 2 * 2 * 3  # Persons, days and sensors.
    assert plan["work"]["n_scales_to_compute"] == 5
    assert plan["raw_access"]["files_at_most"] == 5 * 2 * n
    raw = found.summary["raw_access"]
    assert 0 < raw["files_opened"] <= plan["raw_access"]["files_at_most"]
    # The runs of the windows work under the limit of this one.
    for name in OTHERS["compute"]:
        folder = made.root / "scales" / name / "multimodal" / "aligned"
        memory = json.loads((folder / "run.json").read_text())["memory"]
        assert memory["memory_fraction"] == found.summary["memory"]["memory_fraction"]
    after = plan_validation(made)
    assert after["raw_access"]["possible_with_reuse_only"]
    assert all(s.get("is_saved", True) for s in after["scales"].values())
    again = Found(made, reuse_only=True)
    assert again.summary["published"] and again.summary["raw_access"]["total"] == 0
    for name in SCALE_TABLES:
        pd.testing.assert_frame_equal(again.tables[name], found.tables[name])
    # Another length that is not saved needs recordings, so this run is not published.
    before = os.readlink(made.root / "published")
    more = comparing(root, {**OTHERS, "days": 2})
    lost = Found(more, reuse_only=True)
    assert not lost.summary["published"] and lost.summary["raw_access"]["total"] == 0
    assert "1_minute are not saved" in lost.summary["not_published_because"][0]
    assert os.readlink(made.root / "published") == before


# What is missing ------------------------------------------------------------------------------------


def small(root, end="2025-06-04", **changes):
    start = MIDNIGHT + 9 * HOUR
    write_acc(root, start + every(0, 10 * MINUTE, 200), device="a", hz=5)
    light(root, start + every(0, 10 * MINUTE, MINUTE))
    made = study(root, one_person("2025-06-02", end, gps=None), sensors={GPS: None},
                 bins={"widths_ms": BINS}, **changes)  # fmt: skip
    assert run(made).summary["published"]


def test_a_length_that_no_study_has_says_what_would_give_it(tmp_path):
    small(tmp_path)
    found = Found(comparing(tmp_path, {"compute": ["1_week"]}))
    assert found.summary["published"]
    own = of(found, "scales", population="own")
    assert own["source"].tolist() == [
        "missing", "missing", "missing", "published", "missing", "missing",
    ]  # fmt: skip
    assert own["reason"]["1_week"] == TOO_SHORT
    assert own["reason"]["1_hour"] == NO_WINDOWS
    assert "whole local clock hours" in own["required_input"]["1_hour"]
    assert "resolution.scales.compute" in own["required_input"]["1_hour"]
    assert "seven whole study days" in own["required_input"]["1_week"]
    rows = found.rows("availability", question="resolution").set_index("analysis")
    assert rows["reason"]["windows of: 1_minute"] == NO_WINDOWS
    assert rows["state"]["windows of: 1_day"] == "available"


def test_recordings_that_changed_are_not_compared(tmp_path):
    small(tmp_path)
    made = comparing(tmp_path, {"compute": ["whole_enrollment"]})
    light(tmp_path, MIDNIGHT + 9 * HOUR + every(0, 10 * MINUTE, 2 * MINUTE))
    found = Found(made)
    assert found.summary["published"]
    # The length was made of the new light. It is not compared with the old, alone or
    # with another sensor. The accelerometer did not change and is compared.
    name = "whole_enrollment_with_1_day"
    rows = found.rows("scale_comparisons", comparison=name).set_index("combination")
    for combination in (LIGHT, f"{ACC}+{LIGHT}"):
        own = rows.loc[[combination]]
        assert set(own["reason"]) == {OTHER_VERSION}
        assert (own[["n_participants", "n_windows", "elapsed_ms"]] == 0).all(axis=None)
    assert set(rows.loc[[ACC], "state"]) == {"available"}
    changes = found.rows("scale_features", comparison=name, stream=LIGHT)
    assert len(changes) and changes["estimate"].isna().all()
    # The reference is made again; then both are of the same recordings.
    assert run(study(tmp_path, one_person("2025-06-02", "2025-06-04", gps=None),
                     sensors={GPS: None}, bins={"widths_ms": BINS})).summary["published"]  # fmt: skip
    found = Found(made)
    assert found.summary["published"]
    rows = found.rows("scale_comparisons", comparison=name)
    assert set(rows["state"]) == {"available"}


def test_other_bins_leave_values_and_support_as_they_are(tmp_path, monkeypatch):
    # Days begin at 00:30, so bins of an hour lie elsewhere with the other anchor.
    small(tmp_path, windows={"kind": "daily", "day_start": "00:30"})
    resolution = {"studies": ["daily"], "anchors": ["utc_epoch"]}
    made = comparing(tmp_path, {}, resolution=resolution)
    found = Found(made)
    assert found.summary["published"], found.summary["error_texts"]
    assert found.summary["stages"]["bins:computed"] == 2
    rows = found.tables["resolution"]
    keys = ["combination", "bin_ms"]
    support = rows[rows["variant"].isin(["bins", "control"])].groupby(
        keys, observed=True
    )
    assert (support["supported_ms"].nunique() <= 1).all()
    assert (support["member_ms"].nunique() == 1).all()
    # The run itself refuses bins with which any value or support would differ.
    from cortex2_engine.validation import variants

    real = variants.LossRun.compute

    def compute(self, enrollment_id):
        tables, evidence, epochs = real(self, enrollment_id)
        if self.run.study.bins.anchor == "utc_epoch":
            row = next(r for r in tables["joint_support"] if r["supported_ms"])
            row["supported_ms"] += 1
        return tables, evidence, epochs

    shutil.rmtree(made.root / "outcomes")
    monkeypatch.setattr(variants.LossRun, "compute", compute)
    wrong = runner.run_validation(made)
    assert not wrong["published"] and set(wrong["errors"]) == {"ReferenceChanged"}


def test_bins_of_another_study_file_leave_every_value(tmp_path):
    """Two studies that differ in the width of their bins alone."""
    small(tmp_path)
    first = run(study(tmp_path, one_person("2025-06-02", gps=None), profile="wide",
                      sensors={GPS: None}, bins={"widths_ms": [HOUR]}))  # fmt: skip
    second = run(study(tmp_path, one_person("2025-06-02", gps=None), profile="narrow",
                       sensors={GPS: None}, bins={"widths_ms": [MINUTE]}))  # fmt: skip
    for name in ("sensor_features", "joint_support", "sensor_eligibility"):
        pd.testing.assert_frame_equal(first.tables[name], second.tables[name])
    both = [t.rows("joint_occupancy", combination=ACC)["n_occupied"].tolist()
            for t in (first, second)]  # fmt: skip
    assert both == [[1], [10]]
    own = first.rows("joint_support", combination=ACC)
    assert own["supported_ms"].tolist() == [10 * MINUTE - 200]


def test_published_studies_are_used_and_assessments_that_overlap_count_once(tmp_path):
    """Days, clock hours and clinical weeks, each from a study of its own."""
    small(tmp_path, end="2025-06-15")
    hours = pd.DataFrame({"participant_id": "P1", "enrollment_id": "E1",
                          "window_id": ["a", "b", "short"],
                          "start_ms": MIDNIGHT + np.array([8, 9, 10]) * HOUR})  # fmt: skip
    hours["end_ms"] = hours["start_ms"] + [HOUR, HOUR, 20 * MINUTE]
    hours.to_csv(tmp_path / "hours.csv", index=False)
    # The first assessment has three days before it. The second and third share days.
    dates = ["2025-06-04", "2025-06-08", "2025-06-11", "2025-06-15"]
    pd.DataFrame({"participant_id": "P1", "enrollment_id": "E1", "window_id": dates,
                  "assessment_date": dates}).to_csv(
        tmp_path / "assessments.csv", index=False)  # fmt: skip
    files = {"daily": tmp_path / "study.yaml"}
    kinds_of = {
        "hourly": {"kind": "supplied", "table": "hours.csv"},
        "weekly": {"kind": "weekly", "assessments": "assessments.csv"},
    }
    text = files["daily"].read_text()
    for name, windows in kinds_of.items():
        raw = yaml.safe_load(text)
        raw |= {"name": name, "profile": name, "windows": windows}
        files[name] = tmp_path / f"{name}.yaml"
        files[name].write_text(yaml.safe_dump(raw))
        out = run_multimodal_study(load_multimodal_study(files[name]))
        assert out["published"], out["errors"]
    made = comparing(tmp_path, {}, studies=files)
    found = Found(made)
    assert found.summary["published"], found.summary["not_published_because"]
    assert found.summary["raw_access"]["total"] == 0
    own = of(found, "scales", population="own")
    assert own["study_label"].astype(object).where(own["study_label"].notna(), "").tolist() == [
        "", "", "hourly", "daily", "weekly", "",
    ]  # fmt: skip
    assert own["n_windows"].tolist() == [0, 0, 2, 14, 2, 0]
    # The twenty minutes are no hour, and the cut week is no week.
    assert own["n_other_windows"]["1_hour"] == own["n_other_windows"]["1_week"] == 1
    assert own["n_overlapping_windows"]["1_week"] == 1
    assert own["elapsed_ms"]["1_week"] == 14 * DAY
    # A name for a length overrides the order in the file, and is checked.
    wrong = Found(
        comparing(tmp_path, {"published": {"1_week": "daily"}}, studies=files)
    )
    assert of(wrong, "scales", population="own")["reason"]["1_week"] == NAMED_WITHOUT


def test_all_six_over_the_same_week_of_one_person(tmp_path):
    """An enrollment of seven days, so that every length has the same time."""
    small(tmp_path, end="2025-06-08")
    found = Found(comparing(tmp_path, {"compute": OTHERS["compute"]}))
    assert found.summary["published"], found.summary["not_published_because"]
    same = of(found, "scales", comparison="all_six_lengths")
    assert same["n_windows"].tolist() == [7 * 1440, 7 * 288, 7 * 24, 7, 1, 1]
    assert (same["elapsed_ms"] == 7 * DAY).all() and (
        same["n_clock_hours"] == 168
    ).all()
    assert same["reason"].isna().all()
    # Ten minutes of motion and of light every minute: with bins of one minute nothing
    # but the number of windows differs.
    for combination, supported in ((ACC, 10 * MINUTE - 200), (LIGHT, None)):
        rows = of(found, "scale_occupancy", comparison="all_six_lengths", bin_ms=MINUTE,
                  combination=combination)  # fmt: skip
        assert rows.index.tolist() == list(SCALES)
        assert (rows["n_bins"] == 7 * 1440).all() and (rows["n_occupied"] == 10).all()
        if supported is not None:
            assert (rows["supported_ms"] == supported).all()
    # Every window is asked for, whether it has a value or not.
    values = of(found, "scale_features", comparison="all_six_lengths", measure_id="n_valid",
                weighting="participant", statistic="mean_of_windows")  # fmt: skip
    assert values["n_windows_asked"].tolist() == same["n_windows"].tolist()


# The same time at every length --------------------------------------------------------------

JERK = "original_jerk"
#: The days of the examples: June 2, 2025 is day 0. All at midnight UTC.
WEEK = 7 * DAY


def minutes(root, day, moving, *, n=1, hour=9, source="A1", device="a", number=None):
    """Whole minutes at 5 Hz from the start of an hour.

    At rest Original Jerk is 0. When x goes from 0.5 g to 0 and back every 200 ms it is
    0.5 / 0.2 = 2.5 g/s.
    """
    times = MIDNIGHT + day * DAY + hour * HOUR + every(0, n * MINUTE, 200)
    x = np.where(np.arange(len(times)) % 2 == 0, 0.5, 0.0) * moving
    number = 24 * day + hour if number is None else number
    write_acc(root, times, source=source, number=number, device=device, hz=5,
              xyz=np.c_[x, np.zeros(len(x)), np.ones(len(x))])  # fmt: skip


def date(day):
    return f"{pd.Timestamp('2025-06-02') + pd.Timedelta(days=day):%Y-%m-%d}"


def lengths(first, last, size, start=MIDNIGHT):
    """Windows of one size one after the other, from day ``first`` to before ``last``."""
    edges = np.arange(start + first * DAY, start + last * DAY + 1, size)
    return list(itertools.pairwise(edges))


def published(root, label, windows=None, *, recorded=None, people=(("P1", "E1", 0, 14),),
              links=None, **changes):  # fmt: skip
    """Runs an accelerometer study and gives its file.

    Args:
        windows: Bounds of its windows, or enrollment -> bounds. None: study days.
        recorded: Folder of the recordings; that of the study by default.
        people: Person, enrollment, first day and the day after the last.
        links: Enrollment, source and optionally the time of the link; A1 by default.
    """
    folder = root / label
    who = {e: p for p, e, *_ in people}
    tables = {
        "enrollments": [(p, e, date(a), date(b - 1)) for p, e, a, b in people],
        "source_links": [],
    }
    for enrollment, source, *time in links or [(e, "A1") for e in who]:
        link = {"participant_id": who[enrollment], "enrollment_id": enrollment,
                "stream": ACC, "source_participant_id": source,
                "evidence": "list"}  # fmt: skip
        if time or any(len(k) > 2 for k in links or ()):
            start, end = time or (None, None)
            link |= {"effective_start_ms": start, "effective_end_ms": end}
        tables["source_links"].append(link)
    kind = {"kind": "daily"}
    if windows is not None:
        kind = {"kind": "supplied"}
        if not isinstance(windows, dict):
            windows = dict.fromkeys(who, windows)
        tables["table"] = [
            {"participant_id": who[e], "enrollment_id": e, "window_id": f"w{i:04d}",
             "start_ms": a, "end_ms": b}
            for e, own in windows.items() for i, (a, b) in enumerate(own)
        ]  # fmt: skip
    kind |= changes.pop("windows_more", {})
    own = {"path": str((recorded or root) / "raw" / "acc"), **changes.pop("acc", {})}
    made = study(folder, tables, windows=kind, profile=label,
                 sensors={GPS: None, LIGHT: None, ACC: own}, **changes)  # fmt: skip
    done = run(made)
    assert done.summary["published"], done.summary["errors"]
    return folder / "study.yaml"


def compare(root, studies, **changes):
    given = {"scales": changes.pop("scales", {})}
    made = comparing(root, given["scales"], studies=studies, **changes)
    found = Found(made)
    assert found.summary["published"], found.summary["not_published_because"]
    return found


def change_of(found, comparison, scale, measure=JERK):
    """The row of the difference of a length from one day."""
    rows = found.rows("scale_features", comparison=comparison, scale=scale,
                      measure_id=measure,
                      statistic="mean_change_from_1_day")  # fmt: skip
    assert len(rows) == 1
    return rows.iloc[0]


def mean_of(found, scale, weighting="participant", measure=JERK, **where):
    rows = found.rows("scale_features", scale=scale, measure_id=measure,
                      weighting=weighting, statistic="mean_of_windows",
                      **where)  # fmt: skip
    assert len(rows) == 1
    return rows.iloc[0]


def compared(found, comparison, combination=ACC):
    return of(
        found, "scale_comparisons", comparison=comparison, combination=combination
    )


def has_no_number(found, comparison):
    """Nothing of a comparison can be read as a paired difference, in any table."""
    rows = found.rows("scales", comparison=comparison)
    assert len(rows) and (rows[["n_participants", "n_windows"]] == 0).all(axis=None)
    assert rows["reason"].notna().all()
    rows = found.rows("scale_comparisons", comparison=comparison)
    assert set(rows["state"]) == {"unavailable"} and (rows["elapsed_ms"] == 0).all()
    rows = found.rows("scale_features", comparison=comparison)
    assert rows[["estimate", "ci_low", "ci_high"]].isna().all(axis=None)
    assert (rows[["n_participants", "n_windows"]] == 0).all(axis=None)
    assert not len(found.rows("scale_occupancy", comparison=comparison))


@pytest.fixture(scope="module")
def fortnight(tmp_path_factory):
    """A minute on each of 14 days: at rest in the first week, moving in the second."""
    root = tmp_path_factory.mktemp("fortnight")
    for day in range(14):
        minutes(root, day, moving=day >= 7)
    return root, {
        "daily": published(root, "daily"),
        "weekly": published(root, "weekly", lengths(0, 14, WEEK)),
    }


@pytest.mark.parametrize("hourly_days", [8, 7])
def test_a_week_is_compared_with_its_own_days(fortnight, tmp_path, hourly_days):
    """Hours of day 8 brought day 8 into the days and not into the week: -0.3125 g/s."""
    root, studies = fortnight
    name = f"hourly{hourly_days}"
    hourly = published(root, name, lengths(0, hourly_days, HOUR))
    found = compare(tmp_path, {**studies, "hourly": hourly})
    assert found.summary["raw_access"]["total"] == 0
    rows = compared(found, "hour_day_week")
    assert rows.index.tolist() == ["1_hour", "1_day", "1_week"]
    assert set(rows["members"]) == {"1_hour+1_day+1_week"}
    assert rows["n_windows"].tolist() == [7 * 24, 7, 1]
    assert (rows["elapsed_ms"] == 604_800_000).all()
    assert (rows["n_observations"] == 7 * 300).all()
    assert rows["n_windows_requested"].tolist() == [24 * hourly_days, 14, 2]
    left = [f"{NO_COMMON}:24" if hourly_days == 8 else "", f"{NO_COMMON}:7",
            f"{NO_COMMON}:1"]  # fmt: skip
    assert rows["windows_left_out"].astype(object).fillna("").tolist() == left
    for scale in ("1_hour", "1_week"):
        row = change_of(found, "hour_day_week", scale)
        assert (row["estimate"], row["n_participants"], row["n_enrollments"]) == (
            0,
            1,
            1,
        )
        assert row["compared_ms"] == 604_800_000 and pd.isna(row["not_compared_ms"])
    # Each length alone still has all of its windows, such as those of day 8.
    own = of(found, "scales", population="own")
    assert own["n_windows"].tolist()[2:5] == [24 * hourly_days, 14, 2]
    moving = hourly_days - 7
    assert mean_of(found, "1_hour", population="own")["estimate"] == pytest.approx(
        2.5 * moving / hourly_days
    )
    assert mean_of(found, "1_day", population="own")["estimate"] == pytest.approx(1.25)
    # Hours and days alone have day 8 in common, and it is in both.
    pair = compared(found, "1_hour_with_1_day")
    assert pair["n_windows"].tolist() == [24 * hourly_days, hourly_days]
    assert change_of(found, "1_hour_with_1_day", "1_hour")["estimate"] == 0
    # All six at once are not there, and none of the six is dropped to get a number.
    has_no_number(found, "all_six_lengths")
    assert len(compared(found, "all_six_lengths")) == 6
    # The figure draws changes of comparisons only.
    drawn = found.summary["figures"]
    assert f"5_window_length_changes_{JERK}.svg" in drawn


def test_a_difference_that_lengths_make_is_found(tmp_path):
    """One minute that moves at 09:00 and three at rest at 10:00, on each of two days.

    The day has 4 minutes, of which one moves: 2.5 / 4. The two hours with a value have
    2.5 and 0. The change is 1.25 - 0.625 in every measure of the same kind.
    """
    for day in (0, 1):
        minutes(tmp_path, day, True, n=1, hour=9)
        minutes(tmp_path, day, False, n=3, hour=10)
    people = (("P1", "E1", 0, 2),)
    studies = {
        "daily": published(tmp_path, "daily", people=people),
        "hourly": published(tmp_path, "hourly", lengths(0, 2, HOUR), people=people),
    }
    found = compare(tmp_path, studies, scales={"compute": ["1_minute", "5_minutes"]})
    row = change_of(found, "1_hour_with_1_day", "1_hour")
    assert row["estimate"] == pytest.approx(1.25 - 0.625)
    assert row["reason"] == "too_few_participants_for_an_interval"
    # 46 of the 48 hours have nothing, which is told and takes no time away.
    assert (row["n_windows_asked"], row["n_windows_with_value"]) == (48, 4)
    assert (row["n_windows"], row["compared_ms"]) == (4, 2 * DAY)
    # Published and computed lengths of the same enrollment are compared at once. Each
    # minute counts once in minutes, as in the day.
    assert compared(found, "minutes_to_day")["n_windows"].tolist() == [
        2880, 576, 48, 2,
    ]  # fmt: skip
    expected = {"1_minute": 0.0, "5_minutes": 0.625, "1_hour": 0.625}
    for scale, change in expected.items():
        row = change_of(found, "minutes_to_day", scale)
        assert row["estimate"] == pytest.approx(change, abs=1e-12)
        shown = mean_of(found, scale, comparison="minutes_to_day")["estimate"]
        day = mean_of(found, "1_day", comparison="minutes_to_day")["estimate"]
        assert row["estimate"] == pytest.approx(shown - day, abs=1e-12)


def stretches(*windows, common=(0, 100)):
    given = [tuple(np.array(w).T) for w in windows]
    low, high = _stretches(given, np.array([common]))
    return list(zip(low.tolist(), high.tolist(), strict=True))


def test_stretches_are_what_whole_windows_of_every_length_fill():
    tens = [(i, i + 10) for i in range(0, 100, 10)]
    fifties = [(0, 50), (50, 100)]
    assert stretches(tens, fifties) == fifties
    # As long as each other and shifted: nothing is the same time.
    assert stretches(tens, [(a + 5, b + 5) for a, b in tens[:-1]]) == []
    # A gap inside takes the long window, and only that one.
    assert stretches(tens[:2] + tens[3:], fifties) == [(50, 100)]
    assert stretches(tens[:2] + tens[3:], tens) == tens[:2] + tens[3:]
    # What does not fit at one length is lost at all, however long the chain is.
    assert stretches(tens, [(0, 30), (30, 60), (60, 90)], fifties) == []
    assert stretches(tens, [(0, 30), (30, 50), (50, 100)], fifties) == fifties
    # Outside of the time of an enrollment nothing counts.
    assert stretches(tens, fifties, common=(5, 100)) == [(50, 100)]
    # The most time is found at once: going on until nothing changes gives no more.
    random = np.random.default_rng(3)
    for _ in range(200):
        given = []
        for size in (1, 2, 3):
            edges = np.unique(np.r_[0, random.integers(0, 40, 30 // size), 40])
            own = np.column_stack([edges[:-1], edges[1:]])
            given.append(own[random.random(len(own)) > 0.1])
        kept = [w.tolist() for w in given]
        while True:
            covers = [{t for a, b in w for t in range(a, b)} for w in kept]
            both = set.intersection(*covers)
            after = [[w for w in own if set(range(*w)) <= both] for own in kept]
            if after == kept:
                break
            kept = after
        found = {t for a, b in stretches(*given) for t in range(a, b)}
        assert found == both


def test_gaps_shifts_and_part_weeks_leave_the_same_time_on_both_sides(tmp_path):
    for day in range(9):
        minutes(tmp_path, day, moving=day in (2, 8))
    people = (("P1", "E1", 0, 9),)

    def made(label, windows=None, **more):
        return published(tmp_path, label, windows, people=people, **more)

    hours = lengths(0, 9, HOUR)
    daily = made("daily")
    # Day 2 lacks the hour from 03:00. The day before and after it stay.
    gap = [w for w in hours if w[0] != MIDNIGHT + 2 * DAY + 3 * HOUR]
    cases = {
        "gap": {"daily": daily, "hourly": made("gap", gap)},
        "part": {"daily": daily, "hourly": made("part", hours[24:]),
                 "weekly": made("first", [(MIDNIGHT, MIDNIGHT + WEEK)])},
        "shift": {"daily": daily,
                  "weekly": made("second", [(MIDNIGHT + 2 * DAY, MIDNIGHT + 9 * DAY)])},
        "anchor": {"daily": daily, "weekly": made(
            "four", [(MIDNIGHT + 4 * HOUR, MIDNIGHT + 4 * HOUR + WEEK)],
            windows_more={"day_start": "04:00"})},
    }  # fmt: skip
    found = {}
    for name, studies in cases.items():
        (tmp_path / f"v-{name}").mkdir()
        found[name] = compare(tmp_path / f"v-{name}", studies)
    rows = compared(found["gap"], "1_hour_with_1_day")
    assert rows["n_windows"].tolist() == [8 * 24, 8]
    assert (rows["elapsed_ms"] == 8 * DAY).all()
    assert rows["windows_left_out"].tolist() == [f"{NO_COMMON}:23", f"{NO_COMMON}:1"]
    row = change_of(found["gap"], "1_hour_with_1_day", "1_hour")
    assert row["estimate"] == 0  # Day 2 moves, at 09:00, on neither side.
    # Hours from day 1 on fill no whole week, and are still compared with days.
    has_no_number(found["part"], "hour_day_week")
    rows = compared(found["part"], "hour_day_week")
    assert set(rows["reason"]) == {NO_COMMON}
    rows = compared(found["part"], "1_hour_with_1_day")
    assert rows["n_windows"].tolist() == [8 * 24, 8]
    # A week that begins on day 2 is compared with days 2 to 8.
    row = change_of(found["shift"], "1_week_with_1_day", "1_week")
    assert row["estimate"] == pytest.approx(0) and row["compared_ms"] == WEEK
    day = mean_of(found["shift"], "1_day", comparison="1_week_with_1_day")
    assert day["estimate"] == pytest.approx(2 * 2.5 / 7)
    # A week of days that begin at 04:00 is as long and is not the same time.
    assert of(found["anchor"], "scales", population="own")["n_windows"]["1_week"] == 1
    has_no_number(found["anchor"], "1_week_with_1_day")
    row = change_of(found["anchor"], "1_week_with_1_day", "1_week")
    assert row["reason"] == NO_COMMON


@pytest.mark.parametrize(
    ("first", "n_hours"), [("2025-03-03", 7 * 24 - 1), ("2025-10-27", 7 * 24 + 1)]
)
def test_weeks_with_a_day_of_23_or_25_hours_are_compared(tmp_path, first, n_hours):
    """The clock of New York changes on the last day of both weeks."""
    start = at(first)
    write_acc(tmp_path, start + 6 * DAY + 12 * HOUR + every(0, MINUTE, 200),
              source="A1", device="a", hz=5)  # fmt: skip
    last = f"{pd.Timestamp(first) + pd.Timedelta(days=6):%Y-%m-%d}"
    tables = one_person(first, last, gps=None, ambient_light=None)
    made = study(tmp_path, tables, sensors={GPS: None, LIGHT: None},
                 windows={"kind": "daily", "timezone": NEW_YORK})  # fmt: skip
    assert run(made).summary["published"]
    found = Found(comparing(tmp_path, {"compute": ["1_hour", "1_week"]}))
    rows = compared(found, "hour_day_week")
    assert rows["n_windows"].tolist() == [n_hours, 7, 1]
    assert (rows["elapsed_ms"] == n_hours * HOUR).all()
    assert (rows["n_observations"] == 300).all()
    assert change_of(found, "hour_day_week", "1_week")["estimate"] == 0


def test_a_value_that_one_length_lacks_is_missing_at_all(tmp_path):
    """Two phones on day 1 in different hours, and a study that does not join them.

    Every hour has one phone and a value. The day has two and none.
    """
    for day in range(3):
        minutes(tmp_path, day, moving=day == 1)
    minutes(tmp_path, 1, True, hour=15, device="b")
    people = (("P1", "E1", 0, 3),)
    given = {"people": people, "devices": "single"}
    studies = {
        "daily": published(tmp_path, "daily", **given),
        "hourly": published(tmp_path, "hourly", lengths(0, 3, HOUR), **given),
    }
    found = compare(tmp_path, studies)
    assert mean_of(found, "1_hour", population="own")["n_windows_with_value"] == 4
    assert mean_of(found, "1_day", population="own")["n_windows_with_value"] == 2
    rows = compared(found, "1_hour_with_1_day")
    assert rows["n_windows"].tolist() == [48, 2]
    assert rows["windows_left_out"].tolist() == [f"{BLOCKED}:24", f"{BLOCKED}:1"]
    row = change_of(found, "1_hour_with_1_day", "1_hour")
    assert (row["estimate"], row["compared_ms"]) == (0, 2 * DAY)  # Not 1.25.
    assert row["not_compared_ms"] == f"{BLOCKED}:{DAY}"
    # Bins are counted in the same windows as values.
    bins = found.rows(
        "scale_occupancy", comparison="1_hour_with_1_day", combination=ACC
    )
    assert (bins["member_ms"] == 2 * DAY).all() and (bins["n_unknown"] == 0).all()
    # When both phones count as one sensor, the widest phone speaks for a window. For
    # the day it is one phone and for the hours both, which is not the same evidence.
    given["devices"] = "union"
    minutes(tmp_path, 1, True, hour=20, device="b", n=2)
    other = {
        "daily": published(tmp_path, "daily2", **given),
        "hourly": published(tmp_path, "hourly2", lengths(0, 3, HOUR), **given),
    }
    (tmp_path / "union").mkdir()
    found = compare(tmp_path / "union", other)
    row = change_of(found, "1_hour_with_1_day", "1_hour")
    assert (row["estimate"], row["compared_ms"]) == (0, 2 * DAY)
    assert row["not_compared_ms"] == f"{OTHER_EVIDENCE}:{DAY}"
    assert compared(found, "1_hour_with_1_day")["n_windows"].tolist() == [72, 3]


def test_studies_of_other_recordings_measures_and_rules_are_not_compared(tmp_path):
    minutes(tmp_path, 0, False)
    people = (("P1", "E1", 0, 2),)
    hours = lengths(0, 2, HOUR)
    daily = published(tmp_path, "daily", people=people)
    fewer = published(tmp_path, "fewer", hours, people=people,
                      acc={"measures": ["mad_native_5hz"]})  # fmt: skip
    profile = load_profile(CONFIGS / "accelerometer" / "four_measure_v2.yaml")
    renamed = {**profile, "profile": "mine"}
    mine = published(tmp_path, "mine", hours, people=people, acc={"profile": renamed})
    # A file that came after the daily study was published.
    minutes(tmp_path, 1, True)
    minutes(tmp_path, 0, True, hour=12)
    later = published(tmp_path, "later", hours, people=people)
    found = {}
    for name, hourly in {"fewer": fewer, "mine": mine, "later": later}.items():
        (tmp_path / f"v-{name}").mkdir()
        found[name] = compare(
            tmp_path / f"v-{name}", {"daily": daily, "hourly": hourly}
        )
    rows = found["fewer"].rows("scale_features", measure_id=JERK,
                               comparison="1_hour_with_1_day")  # fmt: skip
    assert rows["estimate"].isna().all() and set(rows["reason"]) == {NOT_MEASURED}
    row = change_of(found["fewer"], "1_hour_with_1_day", "1_hour", "mad_native_5hz")
    assert row["estimate"] == pytest.approx(0, abs=1e-12)
    row = change_of(found["mine"], "1_hour_with_1_day", "1_hour")
    assert pd.isna(row["estimate"]) and row["reason"] == OTHER_MEASURE
    has_no_number(found["later"], "1_hour_with_1_day")
    row = change_of(found["later"], "1_hour_with_1_day", "1_hour")
    assert row["reason"] == OTHER_VERSION
    assert mean_of(found["later"], "1_hour", population="own")["n_windows"] == 3


def test_a_day_without_any_reading_is_told_and_changes_nothing(tmp_path):
    """Planned time, observed time and values are three things."""
    minutes(tmp_path, 0, True)
    people = (("P1", "E1", 0, 3),)
    studies = {
        "daily": published(tmp_path, "daily", people=people),
        "hourly": published(tmp_path, "hourly", lengths(0, 3, HOUR), people=people),
    }
    found = compare(tmp_path, studies)
    rows = compared(found, "1_hour_with_1_day")
    assert (rows["elapsed_ms"] == 3 * DAY).all()
    assert (rows["n_observations"] == 300).all()
    assert (rows["supported_ms"] == MINUTE - 200).all()
    row = change_of(found, "1_hour_with_1_day", "1_hour")
    assert (row["estimate"], row["compared_ms"]) == (0, DAY)
    assert row["not_compared_ms"] == f"{NOTHING}:{2 * DAY}"
    assert (row["n_windows_asked"], row["n_windows_with_value"]) == (72, 1)
    # A zero is a value.
    still = mean_of(found, "1_hour", comparison="1_hour_with_1_day",
                    measure="vector_magnitude_native_5hz")  # fmt: skip
    assert still["n_windows_with_value"] == 1


def test_part_of_an_enrollment_is_not_the_whole(tmp_path):
    """The study with the long window ends the enrollment earlier than the other."""
    minutes(tmp_path, 0, True)
    minutes(tmp_path, 4, False)
    daily = published(tmp_path, "daily", people=(("P1", "E1", 0, 5),))
    given = {"people": (("P1", "E1", 0, 3),)}
    short = published(tmp_path, "short", lengths(0, 3, 3 * DAY), **given)
    found = compare(tmp_path, {"daily": daily, "short": short})
    assert of(found, "scales", population="own")["n_windows"]["whole_enrollment"] == 1
    has_no_number(found, "whole_enrollment_with_1_day")
    row = change_of(found, "whole_enrollment_with_1_day", "whole_enrollment")
    assert row["reason"] == OTHER_BOUNDS


def test_a_result_of_another_way_to_compare_is_refused(tmp_path, monkeypatch):
    """Saved sensor evidence stays in use; the comparison does not."""
    minutes(tmp_path, 0, True)
    daily = published(tmp_path, "daily", people=(("P1", "E1", 0, 1),))
    made = comparing(tmp_path, {"compute": ["1_hour"]}, studies={"daily": daily},
                     computation={"workers": 2})  # fmt: skip
    first = Found(made)
    assert check_validation(made)["published"]
    before = os.readlink(made.root / "published")
    monkeypatch.setattr(runner, "MATCHING_VERSION", "later")
    with pytest.raises(RuntimeError, match="another version"):
        check_validation(made)
    second = Found(made, reuse_only=True)
    assert second.summary["published"] and second.summary["raw_access"]["total"] == 0
    assert os.readlink(made.root / "published") != before
    assert (made.root / before).is_dir()  # The earlier one is kept.
    # One process and two, made and read back, agree.
    alone = made.model_copy(update={"output_dir": tmp_path / "alone",
                                    "computation": made.computation.model_copy(
                                        update={"workers": 1})})  # fmt: skip
    third = Found(alone)
    for name in SCALE_TABLES:
        for other in (second, third):
            pd.testing.assert_frame_equal(first.tables[name], other.tables[name])
    # A table of the schema before is no table of this one.
    path = made.root / "tables" / "scale_features.parquet"
    monkeypatch.setattr(schemas, "SCALE_VERSION", "2.0")
    with pytest.raises(ValueError, match="no validation table of schema 2.0"):
        read_table(path)


def test_windows_are_matched_within_the_limit_on_memory(tmp_path, monkeypatch):
    minutes(tmp_path, 0, True)
    daily = published(tmp_path, "daily", people=(("P1", "E1", 0, 1),))
    made = comparing(tmp_path, {}, studies={"daily": daily})
    assert Found(made).summary["published"]
    before = os.readlink(made.root / "published")
    monkeypatch.setattr(lengths_module, "BYTES_PER_MATCH", 10**12)
    with pytest.raises(MemoryBudgetError, match="matching windows of all lengths"):
        Found(made)
    assert os.readlink(made.root / "published") == before


def test_a_recording_that_runs_over_the_bounds_of_windows_is_compared(tmp_path):
    """Epochs and readings of a recording belong to one window at every length.

    Two hours from 09:29:59.930 on, so that no reading lies on the bound of a window.
    """
    random = np.random.default_rng(5)
    times = MIDNIGHT + 9 * HOUR + 30 * MINUTE - 70 + every(0, 2 * HOUR, 200)
    wild = random.normal(0, 0.1, (len(times), 2))
    write_acc(tmp_path, times, source="A1", device="a", hz=5,
              xyz=np.c_[wild, np.ones(len(times))])  # fmt: skip
    daily = published(tmp_path, "daily", people=(("P1", "E1", 0, 1),))
    computed = {"compute": ["1_minute", "5_minutes", "1_hour"]}
    found = compare(tmp_path, {"daily": daily}, scales=computed)
    for measure in found.tables["scale_features"]["measure_id"].unique():
        for scale in computed["compute"]:
            row = change_of(found, "minutes_to_day", scale, measure)
            assert pd.notna(row["estimate"]) and row["compared_ms"] == DAY, measure


def test_sensors_that_are_read_by_other_rules_are_not_compared(tmp_path):
    """The daily and the clinical-weekly GPS profile differ in the fixes they take."""
    tables = one_person("2025-06-02", "2025-06-08", accelerometer=None,
                        ambient_light=None)  # fmt: skip
    write_gps(tmp_path, MIDNIGHT + 9 * HOUR + every(0, HOUR, 30_000))
    only = {ACC: None, LIGHT: None}
    made = study(tmp_path, tables, profile="daily", sensors=only)
    assert run(made).summary["published"]
    (tmp_path / "study.yaml").rename(tmp_path / "daily.yaml")
    tables["table"] = [{"participant_id": "P1", "enrollment_id": "E1", "window_id": "w",
                        "start_ms": MIDNIGHT, "end_ms": MIDNIGHT + WEEK}]  # fmt: skip
    rules = yaml.safe_load((CONFIGS / "gps" / "daily_ema_v1.yaml").read_text())
    rules = rules.get("gps", rules)
    rules["fixes"]["drop_exact_repeats"] = False
    made = study(tmp_path, tables, profile="weekly", windows={"kind": "supplied"},
                 sensors={**only, GPS: {"profile": rules}})  # fmt: skip
    assert run(made).summary["published"]
    studies = {"daily": tmp_path / "daily.yaml", "weekly": tmp_path / "study.yaml"}
    found = compare(tmp_path, studies)
    rows = compared(found, "1_week_with_1_day", GPS)
    assert set(rows["reason"]) == {OTHER_SETTINGS} and (rows["n_windows"] == 0).all()
    assert not len(found.rows("scale_occupancy", comparison="1_week_with_1_day"))
    # A week that is made of the recordings of the daily study follows its rules.
    found = compare(
        tmp_path, {"daily": studies["daily"]}, scales={"compute": ["1_week"]}
    )
    rows = compared(found, "1_week_with_1_day", GPS)
    assert (
        rows["n_windows"].tolist() == [7, 1] and (rows["n_observations"] == 120).all()
    )
