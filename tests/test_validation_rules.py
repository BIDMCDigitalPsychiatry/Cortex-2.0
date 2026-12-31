"""Selection, sample sizes, quarters, outages and reference criteria, each by hand.

Synthetic recordings only. Expected numbers come from arithmetic written in the tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from multimodal_synthetic import (
    HOUR,
    MINUTE,
    every,
    light,
    one_person,
    run,
    write_acc,
    write_gps,
)
from pydantic import ValidationError
from test_multimodal_corrections import T, asked
from test_validation_methods import CRITERIA, chosen, judged_frame, sampler
from test_validation_study import Found

from cortex2_engine.validation import (
    ValidationStudy,
    missingness,
    plan_validation,
    thresholds,
)
from cortex2_engine.validation.masks import (
    Experiment,
    NotIdentifiable,
    days_of,
    masks_of,
    placements_of,
)
from cortex2_engine.validation.variants import Quarters

ACC, GPS, LIGHT = "accelerometer", "gps", "ambient_light"
NEW_YORK = "America/New_York"
MAD = "mad_native_5hz"


# Who and what is left --------------------------------------------------------------------


def effects(rows, people=8, draws=500) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Estimates by part, all rows, and the rows of each repeat.

    Args:
        rows: person, window, value before, value after or None, and the repeat.
    """
    frame = judged_frame(
        [
            (p, f"{p}{w}", "unavailable" if after is None else "kept", before,
             np.nan if after is None else after, "computable")
            for p, w, before, after, *_ in rows
        ]
    )  # fmt: skip
    frame["replicate"] = [r[4] if len(r) > 4 else 0 for r in rows]
    keys, own = {"study_label": "s"}, sampler(draws, people)
    found = pd.DataFrame(missingness.selection_effects(keys, frame, own, "mg"))
    each = pd.DataFrame(missingness.selection_replicates(keys, frame, "mg"))
    return found.set_index("part")["estimate"], found, each


PARTS = [
    "participant_selection",
    "window_selection",
    "selection",
    "measurement",
    "total",
]


def test_a_person_who_loses_everything_is_part_of_the_selection():
    parts, found, each = effects([("a", 0, 2.0, 2.0), ("b", 0, 10.0, None)])
    assert parts[PARTS].tolist() == [-4.0, 0.0, -4.0, 0.0, -4.0]
    row = found.iloc[0]
    means = [
        "complete_mean",
        "retained_persons_mean",
        "retained_windows_mean",
        "left_mean",
    ]
    assert row[means].tolist() == [6.0, 2.0, 2.0, 2.0]
    assert (row["n_participants_complete"], row["n_participants_never_left"]) == (2, 1)
    row = each.iloc[0]
    assert row[means].tolist() == [6.0, 2.0, 2.0, 2.0]
    names = ["n_participants_left", "n_participants_dropped", "n_values_left"]
    assert row[names].tolist() == [1, 1, 1] and row["n_values_excluded"] == 1


def test_the_parts_are_those_of_unequal_persons_who_lose_some_windows():
    rows = [
        # a: mean 3 before; keeps 1 and 2 (mean 1.5), read as 2 and 3.
        ("a", 0, 1.0, 2.0), ("a", 1, 2.0, 3.0), ("a", 2, 3.0, None), ("a", 3, 6.0, None),
        # b: one window of 5, kept as it is. c: 4 and 12, nothing kept.
        ("b", 0, 5.0, 5.0), ("c", 0, 4.0, None), ("c", 1, 12.0, None),
    ]  # fmt: skip
    parts, *_ = effects(rows)
    a, b = (3 + 5 + 8) / 3, (3 + 5) / 2
    c, d = (1.5 + 5) / 2, (2.5 + 5) / 2
    assert parts[PARTS].tolist() == pytest.approx([b - a, c - b, c - a, d - c, d - a])
    assert parts["participant_selection"] + parts["window_selection"] == pytest.approx(
        parts["selection"]
    )
    assert parts["selection"] + parts["measurement"] == pytest.approx(parts["total"])
    # A person counts once: more windows of b change nothing.
    more = [("b", i, 5.0, 5.0) for i in range(1, 9)]
    assert effects(rows + more)[0].tolist() == pytest.approx(parts.tolist())


def test_without_loss_nothing_is_selected_and_without_anybody_nothing_is_known():
    parts, *_ = effects([("a", 0, 2.0, 2.0), ("b", 0, 10.0, 10.0)])
    assert parts[PARTS].tolist() == [0.0] * 5
    parts, found, each = effects([("a", 0, 2.0, None), ("b", 0, 10.0, None)])
    assert parts.isna().all()
    assert set(found["reason"]) == {"no_window_left_in_any_repeat"}
    # The reference itself is known, and only that.
    assert found["complete_mean"].eq(6.0).all() and found["left_mean"].isna().all()
    assert each.iloc[0]["reason"] == "no_window_left"
    parts, found, each = effects([("a", 0, np.nan, None)])
    assert parts.isna().all() and set(found["reason"]) == {"no_value"}
    assert each.iloc[0]["n_participants_without_reference"] == 1


def test_repeats_are_averaged_and_one_without_anybody_is_counted():
    rows = [("a", 0, 2.0, 2.0, 0), ("b", 0, 10.0, None, 0),
            ("a", 0, 2.0, None, 1), ("b", 0, 10.0, 11.0, 1),
            ("a", 0, 2.0, None, 2), ("b", 0, 10.0, None, 2)]  # fmt: skip
    parts, found, each = effects(rows)
    # -4 in the first repeat and +4 in the second; +1 of error in the second.
    assert parts["participant_selection"] == 0.0 and parts["measurement"] == 0.5
    row = found.iloc[0]
    assert (row["n_replicates"], row["n_replicates_without_anybody"]) == (3, 1)
    assert each["participant_selection"].tolist()[:2] == [-4.0, 4.0]
    assert each["reason"].fillna("").tolist() == ["", "", "no_window_left"]


def test_intervals_draw_persons_with_what_they_lost():
    """Exact ends of the contrast: every person is 0 and kept, or 1 and lost."""
    rows = [(f"p{i}", 0, float(i % 2), 0.0 if i % 2 == 0 else None) for i in range(12)]
    _, found, _ = effects(rows, draws=5000)
    row = found.set_index("part").loc["participant_selection"]
    # B is 0 in every draw with a survivor and A the share of persons with a 1, which
    # is a binomial of 12 with one half: 2.5% and 97.5% at 3 and 9 of 12.
    assert row["estimate"] == -0.5
    assert row[["ci_low", "ci_high"]].astype(float).tolist() == pytest.approx(
        [-9 / 12, -3 / 12], abs=1 / 24
    )
    # Fewer persons than the study file asks for give the figure and no interval.
    _, found, _ = effects(rows, people=13)
    assert set(found["reason"]) == {"too_few_participants_for_an_interval"}


# How many persons a choice rests on ---------------------------------------------------------

PEOPLE = ["P0", "P1", "P2", "P3"]
SPLIT = thresholds.split(PEOPLE, 0.5, 1)
SIDE = {w: [p for p in PEOPLE if SPLIT[p] == w] for w in ("development", "evaluation")}


def choice(without=(), repeat=1, limit=6.0, **study):
    """The choice when these persons have no value after the loss.

    Every other person has windows with an error of 1 (rule ``thirty``) and 5.
    """
    rows = []
    for p in PEOPLE:
        for r in range(repeat):
            for error in (1.0, 5.0):
                for rule in ("computable", "thirty", "ten"):
                    lost = p in without
                    state = "unavailable" if lost else "kept"
                    if rule == "thirty" and error > 1 and not lost:
                        state = "failed"
                    value = np.nan if lost else 10.0 + error
                    rows.append((p, f"{p}-{error}-{r}", state, 10.0, value, rule))
    judged = judged_frame(rows).assign(pattern="distributed")
    given = {n: {"stream": LIGHT, "measures": ["m"]} for n in ("thirty", "ten")}
    made = ValidationStudy(
        name="x", output_dir=".", studies={"a": "a"}, reference_windows=CRITERIA,
        thresholds={"max_error": {} if limit is None else {"m": limit},
                    "min_participants": 2, "candidates": given},
        **study,
    )  # fmt: skip
    keys = {"study_label": "s", "stream": LIGHT, "measure_id": "m"}
    found = thresholds.threshold_results(keys, judged, SPLIT, "-", sampler(100))
    return thresholds.choose(keys, found, made)


def counts(found) -> list[int]:
    return [found[f"n_{p}{e}"] for p in SIDE for e in ("", "_with_error")]


def test_persons_without_an_error_do_not_count_for_the_minimum():
    without = (SIDE["development"][0], SIDE["evaluation"][0])
    found = choice(without)
    assert counts(found) == [2, 1, 2, 1]
    assert found["recommendation"] == "withheld"
    assert found["reason"] == "exploratory:too_few_participants"
    assert found["chosen_in_development"] is None
    # More devices, windows or repeats of one person are still one person.
    assert counts(choice(without, repeat=5)) == [2, 1, 2, 1]
    assert choice(without, repeat=5)["recommendation"] == "withheld"


def test_too_few_held_out_persons_withhold_the_frozen_choice():
    found = choice((SIDE["evaluation"][1],))
    assert counts(found) == [2, 2, 2, 1]
    assert (found["chosen_in_development"], found["development_error"]) == ("ten", 3.0)
    assert (found["evaluation_error"], found["meets_max_error"]) == (3.0, True)
    assert found["recommendation"] == "withheld"
    assert found["reason"] == thresholds.FEW_HELD_OUT == found["numerical_result"]
    # No candidate at all in the other part changes nothing of the choice either.
    found = choice(tuple(SIDE["evaluation"]))
    assert (found["chosen_in_development"], found["meets_max_error"]) == ("ten", None)
    assert found["reason"] == thresholds.FEW_HELD_OUT


def test_exactly_enough_persons_are_enough():
    found = choice()
    assert counts(found) == [2, 2, 2, 2]
    assert (found["numerical_result"], found["recommendation"], found["reason"]) == (
        "passed", "for_review", None,
    )  # fmt: skip


def test_the_figures_are_told_apart_from_the_other_safeguards():
    found = choice(is_synthetic=True)
    assert (found["numerical_result"], found["reason"]) == (
        "passed",
        "made_up_recordings",
    )
    assert found["recommendation"] == "withheld"
    found = choice((SIDE["evaluation"][1],), is_synthetic=True)
    assert found["numerical_result"] == thresholds.FEW_HELD_OUT
    assert found["reason"] == "made_up_recordings"
    found = choice(limit=None)
    assert found["reason"] == "no_largest_error_in_the_study_file"
    assert chosen(min_participants=3)["numerical_result"] == thresholds.FEW


# Quarters -----------------------------------------------------------------------------------


def test_quarters_are_half_open_and_exact():
    own = Quarters(T, 4 * MINUTE)
    edges = own.edges
    assert edges.tolist() == [T + i * MINUTE for i in range(5)]
    assert own.number(edges[:4]).tolist() == [0, 1, 2, 3]
    assert own.number(edges[1:4] - 1).tolist() == [0, 1, 2]
    # A length that four does not divide: no reading is in two quarters or none.
    own = Quarters(T, 1001)
    times = np.arange(T, T + 1001)
    number = own.number(times)
    assert set(number) == {0, 1, 2, 3} and (np.diff(number) >= 0).all()
    assert (np.searchsorted(own.edges, times, "right") - 1 == number).all()


def quarter_study(root, gps, acc, lux, *windows, analyses=("reliability",), **changes):
    root.mkdir(exist_ok=True)
    write_gps(root, T + np.asarray(gps))
    write_acc(root, T + np.asarray(acc), hz=5)
    light(root, T + np.asarray(lux))
    assert run(asked(root, *windows, **changes)).summary["published"]
    return ValidationStudy(
        name="x", output_dir=root / "val", studies={"own": root / "study.yaml"},
        is_synthetic=True, analyses=list(analyses),
        reference_windows={s: {"min_quarters_observed": 4} for s in CRITERIA},
        loss={"retained": [0.5], "replicates": 1, "patterns": ["distributed"],
              "placements": []},
        statistics={"n_bootstrap": 100},
    )  # fmt: skip


def quarters(found, window="hour", what="n_quarters_observed"):
    rows = found.rows("reference_windows", window_id=window).set_index("stream")
    return [int(rows.loc[s, what]) for s in (GPS, ACC, LIGHT)]


FULL = (every(0, HOUR, 30_000), every(0, HOUR, 200), every(0, HOUR, MINUTE))


def test_an_hour_of_readings_fills_its_four_quarters(tmp_path):
    found = Found(quarter_study(tmp_path / "one", *FULL, ("hour", 0, HOUR)))
    rows = found.tables["reference_windows"].set_index("stream")
    assert rows.loc[[GPS, ACC, LIGHT], "n_observations"].tolist() == [120, 18_000, 60]
    assert quarters(found) == [4, 4, 4]
    assert rows["is_reference"].all()
    # Hours are fragments of clock hours, and one hour is still one.
    assert (rows["n_hours_observed"] == 1).all()
    # Windows that overlap split the hours into fragments and change nothing.
    more = [("hour", 0, HOUR), ("late", 20 * MINUTE, HOUR), ("early", 0, 7 * MINUTE)]
    again = Found(quarter_study(tmp_path / "more", *FULL, *more))
    assert quarters(again) == [4, 4, 4]
    names = [
        "n_hours_observed",
        "n_quarters_observed",
        "n_days_observed",
        "is_reference",
    ]
    own = again.rows("reference_windows", window_id="hour").set_index("stream")
    assert own[names].equals(rows.loc[own.index, names])


def test_readings_count_where_they_lie_and_support_does_not(tmp_path):
    q = 15 * MINUTE
    gps = [0, q, 2 * q, 3 * q]  # On the four starts.
    acc = every(q, 2 * q, 200)  # In the second quarter alone.
    lux = [q - 1, 2 * q - 1, 3 * q - 1]  # The last ms of three quarters.
    made = quarter_study(tmp_path, gps, acc, lux, ("hour", 0, HOUR), ("half", 0, 2 * q))
    found = Found(made)
    assert quarters(found) == [4, 1, 3]
    # The first half hour has quarters of its own.
    assert quarters(found, "half") == [2, 2, 2]
    rows = found.rows("reference_windows", window_id="hour").set_index("stream")
    assert rows["is_reference"].to_dict() == {GPS: True, ACC: False, LIGHT: False}
    assert rows.loc[ACC, "failed_criteria"] == "min_quarters_observed"


def test_support_over_a_quarter_puts_no_reading_there(tmp_path):
    """Two fixes 20 min apart support the time between; the middle has no reading."""
    window = ("w", 0, 32 * MINUTE)
    gps = [7 * MINUTE, 12 * MINUTE, 17 * MINUTE]
    made = quarter_study(tmp_path, gps, [0], [0], window)
    row = Found(made).rows("reference_windows", stream=GPS).iloc[0]
    # Quarters of 8 minutes: fixes in the first, second and third.
    assert row["n_quarters_observed"] == 3
    gps = [7 * MINUTE + 30_000, 16 * MINUTE + 30_000 - 1]
    made = quarter_study(tmp_path / "gap", gps, [0], [0], window)
    row = Found(made).rows("reference_windows", stream=GPS).iloc[0]
    assert row["n_quarters_observed"] == 2
    if row["supported_ms"]:  # The rule in use bridges it: the quarter stays empty.
        assert row["supported_ms"] == gps[1] - gps[0] > 8 * MINUTE


def test_a_window_with_gaps_keeps_the_quarters_of_its_whole_time(tmp_path):
    q = 15 * MINUTE
    made = quarter_study(
        tmp_path, *FULL, ("hour", 0, HOUR),
        parts=[("hour", 0, q), ("hour", 3 * q, HOUR)],
    )  # fmt: skip
    found = Found(made)
    assert quarters(found) == [2, 2, 2]
    assert quarters(found, what="n_quarters_requested") == [2, 2, 2]


def test_a_day_of_23_hours_has_four_equal_quarters():
    first = int(pd.Timestamp("2025-03-09", tz=NEW_YORK).timestamp() * 1000)
    end = int(pd.Timestamp("2025-03-10", tz=NEW_YORK).timestamp() * 1000)
    assert end - first == 23 * HOUR
    edges = Quarters(first, end - first).edges
    assert np.diff(edges).tolist() == [int(5.75 * HOUR)] * 4


# Outages at a clock time -----------------------------------------------------------------------


def outage(date, begins, place, hours=1, zone=NEW_YORK, slot=300_000):
    start = int(pd.Timestamp(f"{date} {begins}", tz=zone).timestamp() * 1000)
    days = days_of(start, start + HOUR, zone, begins)
    length = (days[0].end_ms - days[0].start_ms) / HOUR
    made = Experiment("s", "placement", "contiguous", 1 - hours / length, 1,
                      placement=place, slot_ms=slot)  # fmt: skip
    masks = masks_of(made, seed=0, enrollment_id="E", days=days, timezone=zone)
    removed = masks[GPS].removed
    shown = [f"{pd.Timestamp(int(t), unit='ms', tz=zone):%m-%d %H:%M %z}"
             for t in np.ravel(removed)]  # fmt: skip
    (row,) = placements_of(made, masks, days, zone)
    assert [row["start_ms"], row["end_ms"]] == np.ravel(removed).tolist()
    return shown, row["note"]


@pytest.mark.parametrize(
    ("day", "place", "expected", "note"),
    [
        (("2025-06-03", "04:00"), "02:00", ["06-04 02:00 -0400", "06-04 03:00 -0400"], None),
        (("2025-06-03", "04:00"), "04:00", ["06-03 04:00 -0400", "06-03 05:00 -0400"], None),
        (("2025-06-03", "00:00"), "02:00", ["06-03 02:00 -0400", "06-03 03:00 -0400"], None),
        # To the end of the day and no further.
        (("2025-06-03", "04:00"), "03:00", ["06-04 03:00 -0400", "06-04 04:00 -0400"], None),
        # Between slots the next one is taken, never the one before.
        (("2025-06-03", "00:00"), "09:02", ["06-03 09:05 -0400", "06-03 10:05 -0400"],
         "rounded_up_to_a_slot"),
        # Spring: 02:30 is never shown. Autumn: 01:30 is shown twice.
        (("2025-03-08", "04:00"), "02:30", ["03-09 03:00 -0400", "03-09 04:00 -0400"],
         "clock_time_skipped"),
        (("2025-03-09", "00:00"), "09:00", ["03-09 09:00 -0400", "03-09 10:00 -0400"], None),
        (("2025-11-02", "00:00"), "01:30", ["11-02 01:30 -0400", "11-02 01:30 -0500"],
         "first_of_two"),
        (("2025-11-02", "00:00"), "09:00", ["11-02 09:00 -0500", "11-02 10:00 -0500"], None),
    ],
)  # fmt: skip
def test_a_clock_time_means_its_place_in_the_study_day(day, place, expected, note):
    assert outage(*day, place) == (expected, note)


def test_an_outage_that_does_not_fit_is_not_moved():
    with pytest.raises(NotIdentifiable, match="does_not_fit"):
        outage("2025-06-03", "00:00", "23:30")
    with pytest.raises(NotIdentifiable, match="does_not_fit"):
        outage("2025-06-03", "04:00", "03:05")


def test_a_run_tells_where_outages_were_asked_for_and_lie(tmp_path):
    write_acc(tmp_path, T + every(0, HOUR, 200), hz=5)
    tables = one_person("2025-06-02", gps=None, ambient_light=None)
    only = {GPS: None, LIGHT: None}
    assert run(asked(tmp_path, ("hour", 0, HOUR), tables=tables, sensors=only)).summary[
        "published"
    ]
    made = ValidationStudy(
        name="x", output_dir=tmp_path / "val", is_synthetic=True,
        studies={"own": tmp_path / "study.yaml"}, reference_windows=CRITERIA,
        analyses=["sampling"], timing={"known_motion": False},
        loss={"retained": [0.5], "replicates": 1, "patterns": ["distributed"],
              "placements": ["09:02", "23:30"], "placement_retained": 1 - 1 / 24,
              "slot_ms": 300_000},
    )  # fmt: skip
    found = Found(made)
    assert found.summary["published"]
    rows = found.tables["outage_placements"].set_index("requested")
    assert rows.loc["09:02", "requested_local"] == "2025-06-02T09:02"
    assert rows.loc["09:02", "start_ms"] == T + 5 * MINUTE
    assert rows.loc["09:02", "note"] == "rounded_up_to_a_slot"
    assert pd.isna(rows.loc["23:30", "start_ms"])
    assert rows.loc["23:30", "reason"].startswith("outage_does_not_fit")
    assert found.tables["status"]["n_not_identifiable"].tolist() == [1]


# What makes a window a reference window ------------------------------------------------------------


def test_combinations_without_a_meaning_are_refused_in_the_study_file():
    def study(stream, criteria, **more):
        return ValidationStudy(
            name="x", output_dir=".", studies={"a": "a"},
            reference_windows={**CRITERIA, stream: criteria}, **more,
        )  # fmt: skip

    for stream, criteria, words in (
        (GPS, {"min_n_base": 1}, "no min_n_base"),
        (GPS, {"min_epoch_coverage": 0.5, "epoch_rules": "shipped:a"}, "only the acc"),
        (
            LIGHT,
            {"min_epoch_coverage": 0.5, "epoch_rules": "shipped:a"},
            "only the acc",
        ),
        (LIGHT, {"max_gap_ms": 1}, "points"),
        (ACC, {"min_epoch_coverage": 0.5}, "need each other"),
        (ACC, {"epoch_rules": "shipped:a"}, "need each other"),
        (ACC, {"min_epoch_coverage": 0.5, "epoch_rules": "nowhere"}, "unknown rule"),
    ):
        with pytest.raises(ValidationError, match=words):
            study(stream, criteria)


@pytest.fixture(scope="module")
def minutes(tmp_path_factory):
    """Ten minutes: 1 min of motion in ``one``, all of ``ten``, and no reading in ``no``."""
    root = tmp_path_factory.mktemp("minutes")
    write_acc(root, T + every(0, MINUTE, 200), device="a", number=1, hz=5)
    write_acc(
        root, T + every(20 * MINUTE, 30 * MINUTE, 200), device="a", number=2, hz=5
    )
    light(root, T + every(0, 5 * MINUTE, MINUTE))
    windows = [("one", 0, 10 * MINUTE), ("ten", 20 * MINUTE, 30 * MINUTE),
               ("no", 40 * MINUTE, 50 * MINUTE)]  # fmt: skip
    tables = one_person("2025-06-02", gps=None)
    made = asked(root, *windows, tables=tables, sensors={GPS: None})
    assert run(made).summary["published"]
    return root


RULES = {
    # An epoch has 50 readings at most: one rule passes these epochs and one none.
    # The last epoch reaches past the last reading, so the rate has no part in them.
    name: {"kind": "per_feature", "measures": [MAD], "min_n_used": {MAD: limit},
           "require_binned_rate": False}
    for name, limit in (("all", 45), ("none", 51))
}  # fmt: skip


def judged_by(root, acc=None, lux=None, name="x"):
    made = ValidationStudy(
        name=name, output_dir=root / "val", studies={"own": root / "study.yaml"},
        is_synthetic=True, analyses=["reliability", "thresholds"],
        reference_windows={GPS: {}, ACC: acc or {}, LIGHT: lux or {}},
        thresholds={"epoch_rules": RULES},
        loss={"retained": [0.5], "replicates": 1, "patterns": ["distributed"],
              "placements": []}, statistics={"n_bootstrap": 100},
    )  # fmt: skip
    found = Found(made)
    assert found.summary["published"], found.summary["error_texts"]
    return found


def by_window(found, stream=ACC, measure=MAD):
    rows = found.rows("reference_measures", stream=stream, measure_id=measure)
    return rows.set_index("window_id")


def test_the_base_of_a_value_is_a_criterion_of_that_value(minutes):
    base = by_window(judged_by(minutes))["n_base"]
    # Epochs of 10 s: 6 in a minute and 60 in ten.
    assert (base["one"], base["ten"]) == (6, 60)
    for limit, expected in (
        (6, [True, True]),
        (7, [False, True]),
        (61, [False, False]),
    ):
        found = judged_by(minutes, {"min_n_base": limit})
        own = by_window(found)
        assert own.loc[["one", "ten"], "is_reference"].tolist() == expected
        failed = own.loc[["one", "ten"], "failed_criteria"]
        assert [pd.isna(f) for f in failed] == expected
        # The window itself has no such criterion.
        assert (
            found.rows("reference_windows", stream=ACC)["failed_criteria"].isna().all()
        )
        pairs = found.of("paired", "loss", "distributed", stream=ACC, measure_id=MAD)
        shown = pairs.set_index("window_id")["is_reference_window"]
        assert shown[["one", "ten"]].tolist() == expected


def test_a_value_that_is_not_known_fails_no_criterion(minutes):
    own = by_window(judged_by(minutes, {"min_n_base": 1})).loc["no"]
    assert not own["is_reference"]
    unknown, failed = own["unavailable_criteria"], own["failed_criteria"]
    # Nothing was recorded: a base of none is no figure, and a base of 0 is one.
    assert (
        (unknown == "min_n_base")
        if pd.isna(own["n_base"])
        else (failed == "min_n_base" and own["n_base"] == 0)
    )


def test_the_share_of_epochs_is_that_of_the_named_rule(minutes):
    whole = {"min_epoch_coverage": 0.1, "epoch_rules": "all"}
    own = by_window(judged_by(minutes, whole))
    assert set(own["epoch_rule_set"]) == {"all"}
    assert own.loc[["one", "ten"], "n_epochs_passed"].tolist() == [6, 60]
    assert own.loc[["one", "ten"], "n_epochs_expected"].tolist() == [60, 60]
    # 6 of 60 is the limit itself.
    assert own.loc[["one", "ten"], "is_reference"].tolist() == [True, True]
    own = by_window(judged_by(minutes, {**whole, "min_epoch_coverage": 0.11}))
    assert own.loc[["one", "ten"], "is_reference"].tolist() == [False, True]
    assert own.loc["one", "failed_criteria"] == "min_epoch_coverage"
    # The other rule passes no epoch: a share of zero, which is known.
    found = judged_by(minutes, {**whole, "epoch_rules": "none"})
    own = by_window(found)
    assert own.loc[["one", "ten"], "epoch_coverage"].tolist() == [0.0, 0.0]
    assert not own["is_reference"].any()
    # A measure the rule says nothing of has no share, and that is told apart.
    other = by_window(found, measure="original_jerk").loc["ten"]
    assert pd.isna(other["epoch_coverage"]) and pd.isna(other["failed_criteria"])
    assert other["unavailable_criteria"] == "min_epoch_coverage"
    # Without a reference value there is nothing to judge a rule on.
    assert found.rows("threshold_results", stream=ACC)["n_reference"].sum() == 0


def test_both_criteria_together_and_a_shipped_rule(minutes):
    own = by_window(judged_by(minutes, {
        "min_n_base": 7, "min_epoch_coverage": 0.5, "epoch_rules": "all"}))  # fmt: skip
    assert own.loc["one", "failed_criteria"] == "min_n_base|min_epoch_coverage"
    assert own.loc["ten", "is_reference"]
    shipped = {"min_epoch_coverage": 0.5, "epoch_rules": "shipped:per_feature_v2"}
    found = judged_by(minutes, shipped)
    own = by_window(found, measure="original_jerk")
    assert own.loc[["one", "ten"], "is_reference"].tolist() == [False, True]
    assert set(own["epoch_rule_set"]) == {"per_feature_v2"}
    common = {**shipped, "epoch_rules": "shipped:three_measure_common_v1"}
    own = by_window(judged_by(minutes, common), measure="original_jerk")
    assert set(own["epoch_rule_set"]) == {"three_measure_common_v1:common"}
    assert own.loc[["one", "ten"], "is_reference"].tolist() == [False, True]


def test_a_rule_that_no_reference_has_is_told_before_any_work(minutes):
    made = ValidationStudy(
        name="x", output_dir=minutes / "val", studies={"own": minutes / "study.yaml"},
        reference_windows={**CRITERIA, ACC: {
            "min_epoch_coverage": 0.5, "epoch_rules": "shipped:nowhere"}},
    )  # fmt: skip
    with pytest.raises(ValueError, match="does not have"):
        plan_validation(made)


@pytest.mark.parametrize(
    ("stream", "criteria", "expected"),
    [
        # Ten minutes; the first has 1 min of motion and 5 light readings.
        (ACC, {"min_supported_fraction": 0.2}, [False, True]),
        (ACC, {"max_gap_ms": 5 * MINUTE}, [False, True]),
        (ACC, {"min_days_supported": 1}, [False, True]),
        (ACC, {"min_observations": 301}, [False, True]),
        (ACC, {"min_quarters_observed": 2}, [False, True]),
        (ACC, {"min_hours_observed": 1}, [True, True]),
        (ACC, {"min_hours_observed": 2}, [False, False]),
        (LIGHT, {"min_observations": 5}, [True, False]),
        (LIGHT, {"min_quarters_observed": 2}, [True, False]),
        (LIGHT, {"min_hours_observed": 1}, [True, False]),
        (LIGHT, {"min_n_base": 5}, [True, False]),
    ],
)
def test_every_other_criterion_runs_too(minutes, stream, criteria, expected):
    found = judged_by(minutes, **{"acc" if stream == ACC else "lux": criteria})
    measure = MAD if stream == ACC else "zero_fraction"
    own = by_window(found, stream, measure)
    assert own.loc[["one", "ten"], "is_reference"].tolist() == expected
