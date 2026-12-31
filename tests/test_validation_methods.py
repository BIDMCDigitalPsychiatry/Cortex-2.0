"""The estimators and masks of the validation workflow, against answers made by hand.

No recording and no workflow runs here. Expected numbers come from arithmetic written in
the tests, never from the functions under test.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from cortex2_engine.validation import missingness, reliability, resolution, thresholds
from cortex2_engine.validation.config import (
    Criteria,
    ReliabilitySettings,
    StatisticsSettings,
    ThresholdSettings,
    ValidationStudy,
)
from cortex2_engine.validation.figures import Figures
from cortex2_engine.validation.masks import (
    Activity,
    Experiment,
    NotIdentifiable,
    days_of,
    masks_of,
)
from cortex2_engine.validation.statistics import Sampler, agreement, rank_correlation

HOUR, DAY = 3_600_000, 86_400_000
MONDAY = int(pd.Timestamp("2025-06-02", tz="UTC").timestamp() * 1000)
ACC, GPS, LIGHT = "accelerometer", "gps", "ambient_light"
CRITERIA = {GPS: {}, ACC: {}, LIGHT: {}}


def sampler(n=2000, people=8, seed=5) -> Sampler:
    return Sampler(StatisticsSettings(n_bootstrap=n, min_participants=people), seed)


# Intervals ------------------------------------------------------------------------------


def test_persons_count_once_whatever_they_contribute():
    values, persons = [1.0] * 9 + [3.0], ["a"] * 9 + ["b"]
    found = sampler().means(values, persons, ("x",))
    assert found["participant"].value == 2.0
    assert found["pooled"].value == pytest.approx(1.2)
    assert found["participant"].reason == "too_few_participants_for_an_interval"
    assert found["participant"].low is None


def exact_ends(values: list[int], confidence: float) -> tuple[float, float]:
    """Quantiles of the mean of a resample, from all resamples and their chances."""
    one = np.zeros(max(values) + 1)
    for v in values:
        one[v] += 1 / len(values)
    chance = np.ones(1)
    for _ in values:
        chance = np.convolve(chance, one)
    below = np.cumsum(chance)
    tail = (1 - confidence) / 2
    return tuple(np.searchsorted(below, q) / len(values) for q in (tail, 1 - tail))


def test_the_interval_is_that_of_all_resamples():
    values = [1, 2, 2, 5, 7, 8, 9, 12, 13, 20]
    people = [f"p{i}" for i in range(len(values))]
    found = sampler(10_000).means(values, people, ("x",))["participant"]
    low, high = exact_ends(values, 0.95)
    assert found.low == pytest.approx(low, abs=0.15)
    assert found.high == pytest.approx(high, abs=0.15)


def test_repeats_and_order_add_no_precision():
    values = np.sqrt(np.arange(10.0))
    people = np.array([f"p{i}" for i in range(10)])
    once = sampler().means(values, people, ("x",))["participant"]
    many = sampler().means(np.tile(values, 50), np.tile(people, 50), ("x",))
    many = many["participant"]
    assert (many.low, many.high) == pytest.approx((once.low, once.high))
    assert many.n_values == 500
    order = np.random.default_rng(0).permutation(10)
    assert sampler().means(values[order], people[order], ("x",))["participant"] == once
    other = sampler(seed=6).means(values, people, ("x",))["participant"]
    assert other.value == once.value and other.low != once.low


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        ([np.nan] * 9, "no_value"),
        ([4.0] * 9, "no_variation_between_participants"),
        ([4.0, 5.0, 6.0], "too_few_participants_for_an_interval"),
    ],
)
def test_too_little_gives_a_reason_and_no_interval(values, reason):
    people = [f"p{i}" for i in range(len(values))]
    found = sampler().means(values, people, ("x",))["participant"]
    assert (found.low, found.high, found.reason) == (None, None, reason)


def test_agreement_is_not_correlation():
    before = np.array([1.0, 2.0, 3.0, 4.0])
    rows = np.column_stack([before, before + 1])
    assert rank_correlation(rows) == pytest.approx(1.0)
    # Between persons 10/3, between periods 2, rest 0: (10/3) / (10/3 + 2/4 * 2).
    assert agreement(rows) == pytest.approx(10 / 13)
    assert agreement(np.column_stack([before, before])) == pytest.approx(1.0)
    assert np.isnan(rank_correlation(np.ones((4, 2))))
    found = sampler().of_persons(np.ones((9, 2)), agreement, ("x",))
    assert (found.value, found.low) == (None, None)
    assert found.reason == "no_variation_between_participants"


def test_blocks_of_days_are_drawn_within_a_person():
    # Values that keep to runs of days: single days would give too narrow an interval.
    def days(values):
        return np.column_stack([values, np.ones(len(values))])

    a, b = days(np.repeat([0.0, 4.0], 8)), days(np.repeat([6.0], 16))
    single = sampler().change(a, b, 1, ("x",))
    blocks = sampler().change(a, b, 4, ("x",))
    assert single[0] < 4 < single[1] and blocks[0] < 4 < blocks[1]
    assert blocks[1] - blocks[0] > 1.4 * (single[1] - single[0])
    assert sampler().change(a[:3], b[:3], 2, ("x",))[2] == "too_few_days_for_blocks"
    assert sampler().change(b, b, 2, ("x",))[2] == "no_variation_between_days"


# Masks ----------------------------------------------------------------------------------

DAYS = days_of(MONDAY, MONDAY + 7 * DAY, "UTC", "00:00")


def made(experiment: Experiment, seed=1, who="E1", activity=None):
    return masks_of(
        experiment, seed=seed, enrollment_id=who, days=DAYS, timezone="UTC",
        activity=activity,
    )  # fmt: skip


def loss(pattern="distributed", retained=0.5, **more) -> Experiment:
    n = {"contiguous": 1, "repeated": 4}.get(pattern, 0)
    given = {"slot_ms": 300_000, "n_outages": n, **more}
    return Experiment("s", "loss", pattern, retained, **given)


def runs_of_day(removed: np.ndarray, day: int) -> np.ndarray:
    start = MONDAY + day * DAY
    inside = np.clip(removed, start, start + DAY)
    return inside[inside[:, 1] > inside[:, 0]]


def test_patterns_differ_and_remove_equally_much():
    outages = {}
    for pattern in ("distributed", "contiguous", "repeated"):
        removed = made(loss(pattern, 0.7))[GPS].removed
        for day in range(7):
            own = runs_of_day(removed, day)
            # 288 slots of five minutes, 30 of 100 rounded: 86.
            assert (own[:, 1] - own[:, 0]).sum() == 86 * 300_000
        outages[pattern] = len(runs_of_day(removed, 0))
    assert outages["contiguous"] == 1 and outages["repeated"] == 4
    assert outages["distributed"] > 20


def test_masks_rest_on_who_they_are_for():
    one = made(loss())
    assert np.array_equal(one[GPS].removed, made(loss())[GPS].removed)
    others = [
        made(loss(), seed=2)[GPS],
        made(loss(), who="E2")[GPS],
        made(loss(replicate=1))[GPS],
        one[ACC],
    ]
    assert not any(np.array_equal(one[GPS].removed, m.removed) for m in others)
    both = made(loss(synchronized=True))
    assert all(np.array_equal(both[GPS].removed, both[s].removed) for s in both)
    assert loss().is_random and not loss("contiguous", placement="08:00").is_random


def test_a_mask_does_not_depend_on_chunks():
    times = np.sort(np.random.default_rng(0).integers(MONDAY, MONDAY + DAY, 5000))
    mask = made(loss())[ACC]
    whole = mask.keep(times)
    parts = np.concatenate([mask.keep(p) for p in np.array_split(times, 77)])
    assert np.array_equal(whole, parts) and 0 < whole.sum() < 5000
    odd = np.array([np.nan, np.inf, MONDAY], dtype=float)
    assert mask.keep(odd)[:2].all()  # Undated rows are for the sensor to refuse.


def test_an_outage_is_placed_in_known_hours_only():
    # Busy at noon and quiet at 4; the hours from 20 on have no value at all.
    hours = {
        MONDAY + d * DAY + h * HOUR: 10.0 if 11 <= h < 14 else 1.0 if h != 4 else 0.0
        for d in range(7)
        for h in range(20)
    }
    activity = Activity(hours)
    share = 1 - 3 / 24
    busy = made(loss("contiguous", share, placement="active"), activity=activity)
    start = busy[ACC].removed[0] - MONDAY
    assert start.tolist() == [11 * HOUR, 14 * HOUR]
    quiet = made(loss("contiguous", share, placement="quiet"), activity=activity)
    start = quiet[ACC].removed[0] - MONDAY
    assert start[0] <= 4 * HOUR and start[1] >= 5 * HOUR
    clock = made(loss("contiguous", share, placement="08:00"))
    assert (clock[ACC].removed[0] - MONDAY).tolist() == [8 * HOUR, 11 * HOUR]
    with pytest.raises(NotIdentifiable, match="no_activity_known"):
        made(loss("contiguous", share, placement="active"))


def test_mechanisms_differ_only_in_the_days():
    hours = {
        MONDAY + d * DAY + h * HOUR: float(v)
        for d, v in enumerate([1, 9, 2, 8, 3, 7, 4])
        for h in range(24)
    }
    lost = {}
    for kind in ("random", "calendar", "activity"):
        e = Experiment("s", "mechanism", "distributed", 0.2, mechanism=kind,
                       slot_ms=300_000, low_share=0.4)  # fmt: skip
        removed = made(e, activity=Activity(hours))[ACC].removed
        lost[kind] = {d for d in range(7) if len(runs_of_day(removed, d))}
        assert len(lost[kind]) == 3
    assert lost["calendar"] == {5, 6} | (lost["calendar"] - {5, 6})
    assert lost["activity"] == {1, 3, 5}


# Reference windows and pairs --------------------------------------------------------------


def test_a_window_exactly_at_a_limit_passes():
    rows = pd.DataFrame(
        {
            "n_observations": pd.array([30, 29, None], dtype="Int64"),
            "supported_fraction": [0.1 + 0.2, 0.3, np.nan],
            "longest_gap_ms": pd.array([1000, 1001, None], dtype="Int64"),
        }
    )
    asked = Criteria(min_observations=30, min_supported_fraction=0.3, max_gap_ms=1000)
    assert reliability.failed_criteria(rows, asked).tolist() == [
        "",
        "min_observations|max_gap_ms",
        "min_observations|min_supported_fraction|max_gap_ms",
    ]
    with pytest.raises(ValueError, match="points"):
        ValidationStudy(name="x", output_dir=".", studies={"a": "a"},
                        reference_windows={**CRITERIA, LIGHT: {"max_gap_ms": 5}})  # fmt: skip


OWNER = {
    "study_label": "s",
    "study_id": "S",
    "participant_id": "P",
    "enrollment_id": "E",
}


def outcome(values: dict, unit="mg", device="a", decision="eligible") -> dict:
    """Outcome tables of windows with these values of one measure."""
    keys = [{**OWNER, "window_id": w, "window_key": w, "stream": ACC} for w in values]
    windows = [
        {**k, "evidence_state": "observed", "removed_ms": 0, "member_ms": 1000,
         "n_observations": 0 if v is None else 10,
         "supported_ms": 0 if v is None else 1000, "longest_gap_ms": 0,
         "n_hours_observed": 1, "n_quarters_observed": 1, "n_days_observed": 1,
         "n_days_supported": 1}
        for k, v in zip(keys, values.values(), strict=True)
    ]  # fmt: skip
    measured = [
        {**k, "source_participant_id": "A", "measure_id": "m", "unit": unit,
         "device_id": "unknown" if v is None else device, "value": v,
         "reason": "no_available_epoch" if v is None else None}
        for k, v in zip(keys, values.values(), strict=True)
    ]  # fmt: skip
    rules = [
        {**{k: r[k] for k in r if k not in ("value", "unit", "reason")},
         "rule_set": "in_use", "decision": decision}
        for r in measured
    ]  # fmt: skip
    return {
        "outcome_windows": pd.DataFrame(windows).astype({"supported_ms": "Int64"}),
        "outcome_measures": pd.DataFrame(measured).astype({"value": float}),
        "outcome_rules": pd.DataFrame(rules),
    }


def paired(before: dict, after: dict, **more) -> pd.DataFrame:
    one = outcome(before, **more)
    return reliability.pair_outcomes("x", one, outcome(after, **more), {}, [])[1]


def test_lost_values_have_no_error_and_stay_in_sight():
    pairs = paired(
        {"w1": 4.0, "w2": 5.0, "w3": None}, {"w1": 5.0, "w2": None, "w3": None}
    )
    assert pairs["error"].tolist()[0] == 1.0 and pairs["error"].isna().tolist()[1:] == [
        True,
        True,
    ]
    assert pairs["computability"].tolist() == ["kept", "lost", "never"]
    # The device is no longer named after a complete loss, and the reason is found.
    assert pairs["device_id"].tolist() == ["a", "a", "unknown"]
    assert pd.isna(pairs["reason"][0])
    assert pairs["reason"].tolist()[1:] == ["no_available_epoch"] * 2
    rows = pairs.assign(observations_retained=1.0, support_retained=1.0)
    found = pd.DataFrame(reliability.summarize_errors(rows, ("x",), sampler()))
    found = found[found["weighting"] == "participant"].set_index("statistic")[
        "estimate"
    ]
    assert found["mean_absolute_error"] == 1.0
    assert found["computability_lost"] == 0.5  # Of the two that had a value.


def test_zero_and_constant_references():
    pairs = paired({"w1": 0.0, "w2": 2.0}, {"w1": 1.0, "w2": 1.0})
    assert pairs["error"].tolist() == [1.0, -1.0]
    assert np.isnan(pairs["relative_error"][0]) and pairs["relative_error"][1] == -0.5
    shares = paired({"w1": 0.5}, {"w1": 0.25}, unit="ratio")
    assert shares["relative_error"].isna().all()
    same = paired({"w1": 3.0, "w2": 3.0}, {"w1": 3.0, "w2": 3.0})
    rows = same.assign(observations_retained=1.0, support_retained=1.0)
    found = pd.DataFrame(reliability.summarize_errors(rows, ("x",), sampler()))
    assert found.set_index("statistic").loc["bias", "estimate"].eq(0).all()
    row = found[found["statistic"] == "agreement_of_person_means"].iloc[0]
    assert pd.isna(row["estimate"]) and row["reason"] == "too_few_participants"


def test_a_lost_window_is_refused():
    with pytest.raises(RuntimeError, match="lost a requested window"):
        paired({"w1": 1.0, "w2": 1.0}, {"w1": 1.0})


# Two periods ------------------------------------------------------------------------------


def hourly_people(value_of, recorded_of, n_people=9, n_days=14):
    """Windows and values of clock hours for people who follow two functions."""
    windows, values = [], []
    for p in range(n_people):
        for day in range(n_days):
            for hour in range(24):
                key = f"{p}-{day}-{hour}"
                start = MONDAY + day * DAY + hour * HOUR
                row = {
                    "window_key": key, "study_id": "S", "participant_id": f"P{p}",
                    "enrollment_id": f"E{p}", "start_ms": start, "end_ms": start + HOUR,
                    "study_day": day + 1, "local_hour": hour,
                    "weekday": missingness.WEEKDAYS[day % 7],
                }  # fmt: skip
                windows.append(row)
                if recorded_of(p, day, hour):
                    values.append(
                        {"window_key": key, "enrollment_id": f"E{p}", "stream": ACC,
                         "study_day": day + 1, "device_id": "a", "measure_id": "m",
                         "value": value_of(p, day, hour)}
                    )  # fmt: skip
    return pd.DataFrame(windows), pd.DataFrame(values)


def two_weeks(value_of, recorded_of, **more) -> pd.DataFrame:
    windows, values = hourly_people(value_of, recorded_of, **more)
    rows = reliability.stability_pairs(
        "s", values, windows, [(ACC, "m", "mg")], ReliabilitySettings(), sampler(200)
    )
    return pd.DataFrame(rows).set_index(["method", "participant_id"])


def test_ranks_that_change_with_the_schedule_alone():
    """Everybody does the same in both weeks; one is recorded at other hours."""

    def recorded(p, day, hour):
        if p == 0:  # Mornings in the first week and evenings in the second.
            return hour < 14 if day < 7 else hour >= 10
        return True

    found = two_weeks(lambda p, day, hour: 9 * p + 2.0 * hour, recorded)
    one = found.loc[("unadjusted", "P0")]
    assert (one["value_a"], one["value_b"]) == (13.0, 33.0)
    assert (one["rank_a"], one["rank_b"]) == (1, 2)  # P1 has 32 in both.
    same = found.loc[("matched", "P0")]
    assert same["n_cells"] == 4 * 7  # Hours 10 to 13 on every weekday.
    assert same["value_a"] == same["value_b"] == 23.0 and same["change"] == 0
    assert (found.loc["matched"]["rank_a"] == found.loc["matched"]["rank_b"]).all()


def test_a_real_change_survives_matching():
    def value(p, day, hour):
        return (3.0 if p == 2 and day >= 7 else 1.0) * (p + 1) * (hour + 1)

    found = two_weeks(value, lambda p, day, hour: (hour + day) % 3 > 0)
    row = found.loc[("matched", "P2")]
    assert row["value_b"] == pytest.approx(3 * row["value_a"])
    assert row["ci_low"] > 0
    others = found.loc["matched"].drop("P2")
    assert np.allclose(others["change"].astype(float), 0)


def test_two_devices_are_never_joined_and_few_windows_are_told():
    windows, values = hourly_people(lambda *_: 1.0, lambda *_: True, n_people=2)
    late = values["study_day"] > 7
    values.loc[(values["enrollment_id"] == "E1") & late, "device_id"] = "b"
    values = values[
        (values["enrollment_id"] == "E1") | ~late | (values.index % 168 == 0)
    ]
    rows = reliability.stability_pairs(
        "s", values, windows, [(ACC, "m", "mg")], ReliabilitySettings(), sampler(200)
    )
    found = pd.DataFrame(rows).set_index(["participant_id", "method"])
    assert found.loc[("P1", "unadjusted"), "reason"] == (
        "no_device_with_values_in_both_periods"
    )
    assert found.loc[("P0", "unadjusted"), "reason"] == "too_few_windows_in_a_period"
    assert found["value_a"].isna().all()


def test_the_summary_shows_agreement_beside_rank():
    found = two_weeks(lambda p, day, hour: p + (5.0 if day >= 7 else 0.0),
                      lambda *_: True).reset_index()  # fmt: skip
    rows = pd.DataFrame(reliability.stability_summary(found, sampler(200)))
    rows = rows[rows["method"] == "unadjusted"]
    rows = rows[rows["weighting"] == "participant"].set_index("statistic")["estimate"]
    assert rows["rank_correlation"] == pytest.approx(1.0)
    # 9 persons 0 to 8 and a shift of 5: between 15, periods 112.5, rest 0.
    assert rows["agreement_icc_a1"] == pytest.approx(15 / (15 + 2 / 9 * 112.5))
    assert (rows["mean_change"], rows["mean_rank_change"]) == (5.0, 0.0)
    assert rows["sd_within_person"] == 0.0 and rows["windows_retained"] == 1.0


def test_the_figure_of_two_periods_shows_who_changed_places(tmp_path):
    def recorded(p, day, hour):
        return p > 0 or (hour < 14 if day < 7 else hour >= 10)

    pairs = two_weeks(lambda p, day, hour: 9 * p + 2.0 * hour, recorded).reset_index()
    tables = {
        "stability_pairs": pairs[pairs["is_ranked"]],
        "stability_summary": pd.DataFrame(
            reliability.stability_summary(pairs, sampler(200))
        ),
    }
    study = ValidationStudy(name="x", output_dir=".", studies={"a": "a"},
                            reference_windows=CRITERIA, is_synthetic=True)  # fmt: skip
    own = Figures(tmp_path, lambda name, **_: tables[name], study)
    own.stability()
    assert sorted(own.files) == [
        "1_stability_ranks_s_m_1_2.svg",
        "1_stability_values_s_m_1_2.svg",
    ]
    text = (tmp_path / "1_stability_ranks_s_m_1_2.svg").read_text()
    lines = re.findall(r'<polyline points="[\d.]+,([\d.]+) [\d.]+,([\d.]+)"', text)
    # Nine persons on each side; only the two that changed places are not level.
    assert len(lines) == 18
    level = [a == b for a, b in lines]
    assert level[:9].count(False) == 2 and all(level[9:])
    assert "Synthetic example" in text and "9 persons" in own.captions[0][2]


# Missing hours ----------------------------------------------------------------------------


def hours_of(states: dict[str, str], people="P") -> pd.DataFrame:
    """Hours from midnight on Monday; o observed, e empty, u unknown."""
    words = {"o": "observed", "e": "empty", "u": "unknown"}
    rows = []
    for stream, text in states.items():
        for i, c in enumerate(text):
            start = MONDAY + i * HOUR
            rows.append(
                {"window_key": f"{people}{i}", "study_id": "S", "participant_id": people,
                 "enrollment_id": people, "stream": stream, "start_ms": start,
                 "end_ms": start + HOUR, "local_hour": i % 24, "weekday": "monday",
                 "is_weekend": False, "study_day": 1 + i // 24, "state": words[c],
                 "n_observations": 5.0 * (c == "o"), "phone_platform": "ios",
                 "cadence": "not_given"}
            )  # fmt: skip
    return pd.DataFrame(rows)


def test_outages_by_hand():
    row = missingness.outage_rows("s", hours_of({LIGHT: "ooeeoeuoee"}))[0]
    assert (row["n_hours_known"], row["n_hours_unknown"], row["n_hours_empty"]) == (
        9,
        1,
        5,
    )
    assert (row["n_outages"], row["n_outages_cut"]) == (3, 2)
    assert (row["mean_length_h"], row["longest_h"]) == (pytest.approx(5 / 3), 2)
    # Observed hours with a known next one: 1, 2, 5 and 8; an empty one follows three.
    assert row["p_stop"] == 3 / 4
    # Empty ones with a known next one: 3, 4 and 9; an observed one follows one.
    assert row["p_resume"] == pytest.approx(1 / 3)
    assert row["clustering"] == pytest.approx((2 / 3) / (5 / 9))


def test_hours_add_up_and_the_unknown_are_no_part_of_the_share():
    hours = pd.concat([hours_of({GPS: "oeu"}), hours_of({GPS: "eeu"}, "Q")])
    rows = pd.DataFrame(missingness.missingness_profile("s", hours))
    own = rows[rows["dimension"] == "phone_platform"].iloc[0]
    assert (own["n_hours"], own["n_unknown"], own["n_empty"]) == (6, 2, 3)
    assert own["empty_fraction_of_known"] == 3 / 4
    assert own["participant_mean"] == 3 / 4
    third = rows[(rows["local_hour"] == 2)].iloc[0]
    assert pd.isna(third["empty_fraction_of_known"]) and third["n_unknown"] == 2


def test_missing_together_against_what_each_person_would_give_by_chance():
    row = missingness.co_missingness("s", hours_of({GPS: "eeoo", ACC: "eeou"}))[0]
    # The last hour is unknown for one of the two.
    assert (row["n_hours"], row["n_both"], row["n_only_a"], row["n_only_b"]) == (
        3,
        2,
        0,
        0,
    )
    assert row["expected_both"] == pytest.approx(4 / 3)


def features_of(hours: pd.DataFrame, value_of) -> pd.DataFrame:
    own = hours[(hours["stream"] == ACC) & (hours["state"] == "observed")]
    return pd.DataFrame(
        {"window_key": own["window_key"], "stream": ACC, "device_id": "a",
         "measure_id": "m", "value": value_of(own), "n_base": 1}
    )  # fmt: skip


def related(states_of, value_of, n_people=10, n_days=20) -> pd.DataFrame:
    parts = []
    for p in range(n_people):
        parts.append(hours_of({ACC: states_of(p, n_days)}, f"P{p:02d}-"))
    hours = pd.concat(parts, ignore_index=True)
    rows = missingness.associations("s", hours, features_of(hours, value_of), "m",
                                    sampler(300))  # fmt: skip
    return pd.DataFrame(rows).set_index(["level", "adjusted_for"])


def test_a_clock_hour_alone_is_no_association_within_a_person():
    """Busy and lost at the same clock hours: one goes with the other only by time."""
    found = related(
        lambda p, n: "".join("e" if h in (13, 14) else "o" for h in range(24)) * n,
        lambda own: own["local_hour"].astype(float) + own["study_day"] % 3,
    )
    within = (
        found.loc[("within", None)]
        if ("within", None) in found.index
        else found.iloc[0]
    )
    assert within["estimate"] == pytest.approx(0, abs=1e-12)
    assert within["n_pairs"] == 10 * (20 * 24 - 1 - 20 * 2)
    assert within["n_excluded_no_value"] == 10 * (1 + 20 * 2)


def test_what_follows_a_busy_hour_is_found_within_persons():
    """On every second day hour 9 is busy, and hour 10 is then lost."""
    found = related(
        lambda p, n: "".join(
            "o" * 10 + ("e" if d % 2 else "o") + "o" * 13 for d in range(n)
        ),
        lambda own: 1.0 + ((own["local_hour"] == 9) & (own["study_day"] % 2 == 0)),
    )
    assert found.iloc[0]["estimate"] < 0
    # Persons do the same on average, so nothing can be said between them.
    assert pd.isna(found.iloc[2]["estimate"])
    assert found.iloc[2]["reason"] == "no_variation_between_participants"


def judged_frame(rows) -> pd.DataFrame:
    names = ["person", "window_key", "state", "reference_value", "value", "rule"]
    out = pd.DataFrame(rows, columns=names)
    return out.assign(device_id="a", replicate=0, experiment_id="x", pattern="p")


def test_selection_and_measurement_add_up():
    """Busy windows are lost, and the others read half a unit too high."""
    rows = [
        (p, f"{p}{i}", "unavailable" if v > 2 else "kept", v, np.nan if v > 2 else v + 0.5,
         "computable")
        for p in "ab" for i, v in enumerate([1.0, 2.0, 3.0, 6.0])
    ]  # fmt: skip
    found = pd.DataFrame(
        missingness.selection_effects(
            {"study_label": "s"}, judged_frame(rows), sampler(), "mg"
        )
    ).set_index("part")
    assert found.loc["selection", "estimate"] == 1.5 - 3.0
    assert found.loc["measurement", "estimate"] == 0.5
    assert found.loc["total", "estimate"] == -1.0
    assert found["complete_mean"].unique().tolist() == [3.0]


# Rules ------------------------------------------------------------------------------------


def test_a_person_is_on_one_side_with_everything():
    people = [f"P{i}" for i in range(20)]
    parts = thresholds.split(people + people[::-1], 0.5, 1)
    assert sorted(parts) == sorted(people)
    assert sum(v == "development" for v in parts.values()) == 10
    assert thresholds.split(people[::-1], 0.5, 1) == parts
    assert thresholds.split(people, 0.5, 2) != parts
    assert thresholds.split(["only"], 0.5, 1) == {"only": "development"}


def judged_windows(errors_by_readings: dict[int, float], people=4) -> pd.DataFrame:
    """Judges a rule of 30 readings in windows with these readings and errors."""
    measures, windows, rules = [], [], []
    for p in range(people):
        for n, error in errors_by_readings.items():
            key = f"{p}-{n}"
            for e, value in (("control", 10.0), ("x", 10.0 + error)):
                owner = {**OWNER, "participant_id": f"P{p}", "experiment_id": e,
                         "window_key": key}  # fmt: skip
                measures.append(
                    {**owner, "device_id": "a", "value": value, "n_base": 1}
                )
                windows.append({**owner, "stream": LIGHT, "window_id": key,
                                "evidence_state": "observed", "removed_ms": 0,
                                "member_ms": 100, "supported_ms": None,
                                "n_observations": n})  # fmt: skip
                rules.append({**owner, "device_id": "a", "rule_set": "day", "value": None,
                              "decision": "unassessed", "epoch_coverage": None})  # fmt: skip
    grid = ThresholdSettings(candidates={
        "thirty": {"stream": LIGHT, "measures": ["m"], "require": {"min_observations": 30}},
        "ten": {"stream": LIGHT, "measures": ["m"], "require": {"min_observations": 10}},
    })  # fmt: skip
    judged = thresholds.judge(LIGHT, "m", *map(pd.DataFrame, (measures, rules, windows)),
                              {"control"}, grid)  # fmt: skip
    return judged.assign(pattern="distributed")


def test_a_rule_looks_better_only_because_of_what_it_leaves_out():
    judged = judged_windows({30: 1.0, 29: 5.0, 10: 9.0, 9: 13.0})
    states = judged.groupby("rule")["state"].value_counts()
    assert states["thirty", "kept"] == 4 and states["thirty", "failed"] == 12
    assert states["ten", "kept"] == 12
    assert set(judged.loc[judged["rule"] == "shipped:day", "state"]) == {"unassessed"}
    parts = thresholds.split(["P0", "P1", "P2", "P3"], 0.5, 1)
    keys = {"study_label": "s", "stream": LIGHT, "measure_id": "m"}
    rows = pd.DataFrame(
        thresholds.threshold_results(keys, judged, parts, "-", sampler())
    )
    rows = rows[rows["pattern"].eq("all") & rows["part"].eq("evaluation")]
    rows = rows[rows["weighting"].eq("participant")]
    error = rows[rows["statistic"].eq("mean_absolute_error")]
    error = error.set_index(["rule", "subset"])["estimate"]
    assert error["computable", "own"] == 7.0 and error["ten", "own"] == 5.0
    assert error["thirty", "own"] == 1.0 and error["thirty", "discarded"] == 9.0
    # In the windows that every rule keeps, no rule is better than another.
    assert {error[r, "common"] for r in ("computable", "ten", "thirty")} == {1.0}
    kept = rows[rows["statistic"].eq("windows_retained")].set_index("rule")["estimate"]
    assert kept[["computable", "ten", "thirty"]].tolist() == [1.0, 0.75, 0.25]
    assert kept["shipped:day"] == 0.0


def chosen(is_synthetic=False, **grid) -> dict:
    judged = judged_windows({30: 1.0, 29: 5.0, 10: 9.0, 9: 13.0})
    grid = {"max_error": {"m": 6.0}, "min_participants": 2, **grid}
    grid["candidates"] = {
        n: {"stream": LIGHT, "measures": ["m"]} for n in ("thirty", "ten")
    }
    study = ValidationStudy(name="x", output_dir=".", studies={"a": "a"},
                            reference_windows=CRITERIA, thresholds=grid,
                            is_synthetic=is_synthetic)  # fmt: skip
    keys = {"study_label": "s", "stream": LIGHT, "measure_id": "m"}
    parts = thresholds.split(["P0", "P1", "P2", "P3"], 0.5, 1)
    rows = thresholds.threshold_results(keys, judged, parts, "-", sampler())
    return thresholds.choose(keys, rows, study)


def test_a_choice_is_made_in_development_and_never_adopted():
    found = chosen()
    assert (found["chosen_in_development"], found["development_error"]) == ("ten", 5.0)
    assert found["meets_max_error"] and found["recommendation"] == "for_review"
    assert (found["n_development"], found["n_evaluation"]) == (2, 2)
    few = chosen(min_participants=3)
    assert few["recommendation"] == "withheld"
    assert few["reason"] == "exploratory:too_few_participants"
    assert chosen(is_synthetic=True)["reason"] == "made_up_recordings"
    assert chosen(max_error={"m": 0.5})["chosen_in_development"] is None
    assert chosen(max_error={})["reason"] == "no_largest_error_in_the_study_file"


def test_held_out_errors_play_no_part_in_the_choice():
    judged = judged_windows({30: 1.0, 29: 5.0, 10: 9.0, 9: 13.0})
    parts = thresholds.split(["P0", "P1", "P2", "P3"], 0.5, 1)
    held = judged["person"].map(parts).eq("evaluation")
    judged.loc[held, "value"] += 1000
    keys = {"study_label": "s", "stream": LIGHT, "measure_id": "m"}
    study = ValidationStudy(
        name="x", output_dir=".", studies={"a": "a"}, reference_windows=CRITERIA,
        thresholds={"max_error": {"m": 6.0}, "min_participants": 2, "candidates": {
            n: {"stream": LIGHT, "measures": ["m"]} for n in ("thirty", "ten")}},
    )  # fmt: skip
    rows = thresholds.threshold_results(keys, judged, parts, "-", sampler())
    found = thresholds.choose(keys, rows, study)
    assert (found["chosen_in_development"], found["development_error"]) == ("ten", 5.0)
    assert found["meets_max_error"] is False
    assert found["reason"] == "not_confirmed_in_the_evaluation_part"


# Resolutions ------------------------------------------------------------------------------


def test_known_bins_are_the_denominator():
    rows = pd.DataFrame(
        {
            "study_label": "s", "window_kind": "day", "experiment_group": "",
            "variant": "published", "pattern": "none", "retained_target": 1.0,
            "bin_ms": HOUR, "bin_anchor": "window_start", "partial_bins": "exclude",
            "combination": "gps+ambient_light", "participant_id": ["a", "a", "b"],
            "window_key": ["1", "2", "3"], "n_bins": [10, 10, 10],
            "n_occupied": [5, 5, 1], "n_unknown": [0, 0, 8], "member_ms": 100,
            "supported_ms": pd.array([None] * 3, dtype="Int64"),
            "support_unknown_ms": pd.array([None] * 3, dtype="Int64"),
            "n_light_in_support": pd.array([4, 0, 1], dtype="Int64"),
            "state": ["observed_together", "insufficient_evidence", "different_times"],
            "basis": ["light_in_support", "shared_bins_only", "separate_times"],
        }
    )  # fmt: skip
    row = resolution.resolution_rows(rows)[0]
    assert row["occupied_fraction"] == 11 / 22 and row["participant_mean"] == 0.5
    assert (row["supported_ms"], row["n_light_in_support"]) == (None, 5)
    together = ("n_observed_together", "n_shared_bins_only", "n_different_times")
    assert [row[k] for k in together] == [1, 1, 1]
