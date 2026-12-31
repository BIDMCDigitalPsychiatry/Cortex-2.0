"""Observed counts, fractions, gaps, windows and eligibility.

Every expected number is worked out by hand or by a slow direct calculation.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
from ambient_light_synthetic import (
    HOUR,
    SECOND,
    episode_reader,
    messy_day,
    ms,
    settings,
    write_light,
)

from cortex2_engine.quality.ambient_light_pipeline import run_episode
from cortex2_engine.quality.ambient_light_tables import TABLES

NOON = ms("2024-01-10 12:00")
DAY = 24 * HOUR
GOOD, BAD = (0.33, 0.35), (0.5, 0.5)
ALL = ["hour", "time_of_day", "calendar_day", "day", "week", "episode"]


def run(root, times, lux, lo, hi, xy=GOOD, *, asked=None, declared=None, **changes):
    """Runs one episode [lo, hi). ``asked``: name -> (start, end[, days])."""
    write_light(root, times, lux, xy)
    tables = {}
    if asked is not None:
        tables["supplied_windows"] = pd.DataFrame(
            {
                "episode_id": "E1",
                "window_id": list(asked),
                "start_ms": [int(w[0]) for w in asked.values()],
                "end_ms": [int(w[1]) for w in asked.values()],
                "min_eligible_days": pd.array(
                    [w[2] if len(w) > 2 else None for w in asked.values()], "Int64"
                ),
            }
        )
    if declared is not None:
        tables["source_intervals"] = pd.DataFrame(
            {
                "episode_id": ["E1"],
                "stream": ["ambient_light"],
                "boundary_source": ["export log"],
                "source_start_ms": pd.array([declared[0]], "Int64"),
                "source_end_ms": pd.array([declared[1]], "Int64"),
            }
        )
    config = settings(context=..., **changes)
    reader = episode_reader(root, lo, hi)
    return run_episode(reader, "E1", config, root / "store", **tables).tables


def one(tables, resolution="episode", **where):
    table = tables[f"quality_{resolution}"].astype({"window_id": str})
    for column, value in where.items():
        table = table[table[column] == value]
    assert len(table) == 1
    return table.iloc[0]


# The reference window -------------------------------------------------------------


def reference(root, keep=(0, 1, 2, 3)):
    at = np.array([0, 1, 2, 60]) * SECOND + NOON
    lux, xy = np.array([0, 10, 20, 30]), [GOOD, BAD, GOOD, BAD]
    keep = list(keep)
    return run(
        root,
        at[keep],
        lux[keep],
        NOON,
        NOON + 61 * SECOND,
        [xy[i] for i in keep],
        asked={"silent": (NOON + 3 * SECOND, NOON + 60 * SECOND, 1)},
        eligibility__min_hour_readings=1,
    )


def test_the_61_second_window(tmp_path):
    tables = reference(tmp_path)
    whole = one(tables)
    assert (whole["n_valid"], whole["zero_n"], whole["color_valid_n"]) == (4, 1, 2)
    assert (whole["zero_fraction"], whole["color_valid_fraction"]) == (0.25, 0.5)
    timing = tables["timing"].iloc[0]
    assert pd.isna(timing["supported_ms"]) and pd.isna(timing["n_supported_intervals"])
    common = tables["common_window"]
    assert set(common["support_status"]) <= {"not_identifiable", "not_assessed"}
    assert common["supported_ms"].isna().all() and common["estimated_ms"].isna().all()
    # Nothing between the third and the fourth reading.
    silent = one(tables, "window", window_id="silent")
    assert (silent["n_valid"], silent["n_observed"], silent["zero_n"]) == (0, 0, 0)
    assert pd.isna(silent["zero_fraction"]) and pd.isna(silent["color_valid_fraction"])
    assert silent["observation_state"] == "no_observation"
    judged = tables["eligibility_window"].iloc[0]
    assert (judged["rule_result"], judged["is_eligible"]) == ("unavailable", False)
    assert judged["n_usable_hours"] == 0
    row = common[common["window_id"].astype(str) == "silent"].iloc[0]
    assert (row["n_valid"], row["category"]) == (0, "no_observation")


def test_nothing_replaces_a_deleted_reading(tmp_path):
    before = one(reference(tmp_path / "a"))
    after = one(reference(tmp_path / "b", keep=(0, 1, 3)))
    assert after["n_valid"] == 3 == before["n_valid"] - 1
    assert after["zero_fraction"] == 1 / 3
    assert after["color_valid_fraction"] == 1 / 3
    assert after["last_reading_ms"] == before["last_reading_ms"]
    # The gap reaches from the last reading that is left.
    assert (before["gap_longest_ms"], after["gap_longest_ms"]) == (58_000, 59_000)


def test_a_last_zero_is_one_reading_and_not_a_dark_period(tmp_path):
    times = NOON + np.array([0, 1]) * SECOND
    tables = run(tmp_path, times, [5, 0], NOON, NOON + 10 * HOUR)
    whole = one(tables)
    assert (whole["zero_n"], whole["n_valid"]) == (1, 2)
    assert whole["zero_run_longest_readings"] == 1
    # The rest of the ten hours is silence, in this hour and in every later one.
    assert whole["edge_silence_ms"] == 10 * HOUR - SECOND
    hours = tables["quality_hour"]
    assert hours["n_valid"].tolist() == [2] + [0] * 9
    assert hours["zero_fraction"].isna().tolist() == [False] + [True] * 9


def test_no_output_claims_measured_time():
    words = ("recorded", "credit", "zero_s", "zero_ms", "color_valid_s", "coverage")
    names = {f"{t}.{c}" for t, fields in TABLES.items() for c in fields}
    assert not [n for n in names if any(w in n for w in words)]
    # The two shared fields for elapsed support exist and stay null.
    assert {n.split(".")[1] for n in names if "supported" in n} <= {
        "supported_ms",
        "n_supported_intervals",
    }


# Gaps -----------------------------------------------------------------------------


def test_exactly_ten_seconds_continue_a_bout_and_more_end_it(tmp_path):
    times = NOON + np.array([0, 10_000, 20_001, 21_000])
    tables = run(tmp_path, times, [1] * 4, NOON, NOON + 30 * SECOND)
    whole = one(tables)
    assert (whole["n_bouts_started"], whole["n_gaps_started"]) == (2, 1)
    assert whole["gap_ms"] == whole["gap_longest_ms"] == 10_001
    assert whole["bout_longest_ms"] == 10_000
    assert whole["edge_silence_ms"] == 9_000
    assert (whole["interval_n"], whole["interval_mean_ms"]) == (2, 10_999 / 2)


def test_a_gap_over_an_edge_belongs_to_the_windows_by_parts(tmp_path):
    times = NOON + np.array([0, 50, 70]) * SECOND
    edge = NOON + 60 * SECOND
    tables = run(
        tmp_path,
        times,
        [1] * 3,
        NOON,
        NOON + 80 * SECOND,
        asked={"a": (NOON, edge), "b": (edge, NOON + 80 * SECOND)},
        observation_time__bout_gap_s=15,
    )
    a, b = (one(tables, "window", window_id=w) for w in "ab")
    # 0 to 50 is a gap. 50 to 70 is one too: 10 seconds on each side.
    assert (a["gap_ms"], b["gap_ms"]) == (60_000, 10_000)
    assert (a["n_gaps_started"], b["n_gaps_started"]) == (2, 0)
    assert (a["edge_silence_ms"], b["edge_silence_ms"]) == (0, 10_000)
    assert (a["n_valid"], b["n_valid"]) == (2, 1)


def direct(rows, gap=10_000):
    """An independent, slow calculation, one reading at a time."""
    at = {}
    for t, lux, x, y in rows.itertuples(index=False):
        if lux >= 0:
            color = (x, y) if x > 0 and y > 0 and x + y < 1 else None
            at.setdefault(int(t), set()).add((lux, color))
    kept = {t: next(iter(v)) for t, v in at.items() if len(v) == 1}
    times = sorted(kept)
    hours, bouts, zeros = {}, [], []
    for i, t in enumerate(times):
        lux, color = kept[t]
        cell = hours.setdefault(t // HOUR * HOUR, [0, 0, 0])
        cell[0] += 1
        cell[1] += lux == 0
        cell[2] += color is not None
        before = times[i - 1] if i else None
        new_bout = before is None or t - before > gap
        if new_bout:
            bouts.append([t, t])
        bouts[-1][1] = t
        if lux == 0:
            if new_bout or kept[before][0] != 0:
                zeros.append(0)
            zeros[-1] += 1
    return hours, bouts, zeros, times


def test_a_messy_recording_equals_the_direct_calculation(tmp_path):
    rows = messy_day()
    lo = ms("2024-01-09 04:00")
    xy = list(zip(rows["x"], rows["y"], strict=True))
    tables = run(
        tmp_path, rows["t"], rows["lux"], lo, lo + 4 * DAY, xy, time__resolutions=ALL
    )
    hours, bouts, zeros, times = direct(rows)
    table = tables["quality_hour"].set_index("start_ms")
    found = table.loc[
        table["n_valid"] > 0, ["n_valid", "zero_n", "color_valid_n"]
    ].astype(int)
    assert {int(k): v for k, v in zip(found.index, found.to_numpy().tolist())} == hours
    whole = one(tables)
    gaps = [b[0] - a[1] for a, b in itertools.pairwise(bouts)]
    length = [b - a for a, b in bouts]
    assert whole["n_valid"] == len(times)
    assert whole["n_bouts_started"] == len(bouts)
    assert whole["bout_median_ms"] == np.median(length)
    assert whole["bout_longest_ms"] == max(length)
    assert whole["gap_median_ms"] == np.median(gaps)
    assert whole["gap_ms"] == sum(gaps)
    assert whole["n_zero_runs_started"] == len(zeros)
    assert whole["zero_run_longest_readings"] == max(zeros)
    near = np.diff(times)[np.diff(times) <= 10_000]
    assert whole["interval_mean_ms"] == pytest.approx(near.mean())
    assert whole["interval_sd_ms"] == pytest.approx(near.std(ddof=1))
    assert tables["sampling"]["interval_p50_ms"][0] == np.median(near)
    # Windows of every kind add their numerators and denominators.
    for name in ("day", "week", "calendar_day"):
        for column in ("n_valid", "zero_n", "color_valid_n", "gap_ms"):
            assert tables[f"quality_{name}"][column].sum() == whole[column]
    assert whole["zero_fraction"] == whole["zero_n"] / len(times)


def test_occupied_bins_need_a_reading_inside(tmp_path):
    bin_ms = 15 * 60 * SECOND
    # Readings at the first and the last millisecond of a bin; none in bin 1.
    times = [NOON, NOON + 2 * bin_ms, NOON + 3 * bin_ms - 1]
    end = NOON + 3 * bin_ms + 60 * SECOND  # the fourth bin is cut
    whole = one(run(tmp_path, times, [0, 1, 1], NOON, end))
    assert whole["occupancy_bin_ms"] == bin_ms
    assert (whole["n_occupancy_bins"], whole["n_occupancy_bins_cut"]) == (4, 1)
    assert whole["n_occupancy_bins_occupied"] == 2
    assert whole["occupancy_fraction"] == 0.5
    assert (whole["n_empty_bin_runs"], whole["longest_empty_bin_run"]) == (2, 1)


def test_repeats_and_boundary_values_are_counted_not_removed(tmp_path):
    lux = [5, 5, 5, 0, 0, 150_000, 150_000, 7]
    times = NOON + np.arange(8) * SECOND
    tables = run(tmp_path, times, lux, NOON, NOON + HOUR)
    row = one(tables)
    assert (row["n_valid"], row["adjacent_n"], row["repeat_n"]) == (8, 7, 4)
    assert (row["repeat_nonzero_n"], row["repeat_run_longest_n"]) == (3, 3)
    assert (row["boundary_n"], row["boundary_fraction"]) == (2, 0.25)
    row = tables["sampling"].iloc[0]
    assert row["at_own_maximum_n"] == 2 and row["own_maximum_is_boundary"]
    assert row["most_common_positive_fraction"] == 3 / 6
    assert tables["boundaries"]["n"].tolist() == [2]


# Windows --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "date, hours", [("2024-03-09", [23, 24]), ("2024-11-02", [25, 24])]
)
def test_clock_changes_give_days_of_23_and_25_hours(tmp_path, date, hours):
    lo = ms(f"{date} 04:00")
    hi = int((pd.Timestamp(f"{date} 04:00") + pd.Timedelta(days=2))
             .tz_localize("America/New_York").timestamp() * 1000)  # fmt: skip
    times = np.arange(lo, hi, 600 * SECOND)
    tables = run(tmp_path, times, np.ones(len(times)), lo, hi)
    days = tables["quality_day"]
    assert (days["window_ms"] / HOUR).tolist() == hours
    assert days["n_hours"].tolist() == hours
    assert days["n_valid"].tolist() == [h * 6 for h in hours]
    # The repeated hour is two windows, each with its own readings.
    assert tables["quality_hour"]["n_valid"].tolist() == [6] * sum(hours)


def test_supplied_windows_keep_their_exact_bounds(tmp_path):
    times = NOON + np.arange(4 * 3600) * SECOND
    a = NOON + 1800_250
    asked = {
        "odd": (a, NOON + 2 * HOUR + 2000, 1),
        "before": (NOON - 5 * DAY, NOON - 4 * DAY, 1),
        "one_ms": (NOON + SECOND, NOON + SECOND + 1),
        "over": (NOON + 3 * HOUR, NOON + 9 * HOUR),
    }
    tables = run(
        tmp_path,
        times,
        np.ones(len(times)),
        NOON,
        NOON + 4 * HOUR,
        asked=asked,
        eligibility__min_hour_readings=100,
    )
    table = tables["quality_window"].astype({"window_id": str}).set_index("window_id")
    assert set(table.index) == set(asked)
    for name, (start, end, *_) in asked.items():
        assert table.loc[name, ["nominal_start_ms", "nominal_end_ms"]].tolist() == [
            start,
            end,
        ]
    # From 12:30:00.250: the reading of 12:30:00 is outside.
    assert table.loc["odd", "n_valid"] == 5400 + 2 - 1
    assert table.loc["one_ms", "n_valid"] == 1
    assert table.loc["over", "n_valid"] == 3600 and table.loc["over", "is_clipped"]
    assert table.loc["before", "observation_state"] == "outside_episode"
    assert pd.isna(table.loc["before", "n_valid"])
    judged = tables["eligibility_window"].astype({"window_id": str})
    judged = judged.set_index("window_id")
    # Two hours pass; the two seconds of the third hold 2 of 100 readings.
    assert judged.loc["odd", "n_usable_hours"] == 2
    hours = tables["usable_hours"]
    assert not hours.empty


def test_a_first_reading_anchor_is_reported_and_not_made_up(tmp_path):
    changes = {
        "time__resolutions": ["week"],
        "time__week_start": "first_observation",
    }
    lo, hi = ms("2024-01-08 04:00"), ms("2024-01-22 04:00")
    first = ms("2024-01-10 15:00")
    tables = run(tmp_path / "a", [first], [1], lo, hi, **changes)
    weeks = tables["quality_week"]
    assert set(weeks["anchor"]) == {"first_observation"}
    assert set(weeks["anchor_state"]) == {"established"}
    assert ms("2024-01-10 04:00") in weeks["nominal_start_ms"].tolist()
    # Without a reading there is no such day.
    tables = run(tmp_path / "b", [hi + DAY], [1], lo, hi, **changes)
    weeks = tables["quality_week"]
    assert set(weeks["anchor_state"]) == {"not_established"}
    assert weeks["n_valid"].sum() == 0


@pytest.mark.parametrize(
    "declared, states, status",
    [
        ((None, None), {"boundary_unknown"}, "no_observation"),
        ((None, NOON + HOUR), None, None),
        ((NOON, NOON + 3 * HOUR), None, None),
    ],
)
def test_declared_bounds_are_reported_and_never_remove_a_reading(
    tmp_path, declared, states, status
):
    # Hour 0 and hour 2 have a reading.
    times = [NOON + 5, NOON + 2 * HOUR + 5]
    tables = run(tmp_path, times, [0, 3], NOON, NOON + 4 * HOUR, declared=declared)
    hours = tables["quality_hour"]
    assert hours["n_valid"].sum() == 2  # nothing is dropped
    if states is not None:
        assert set(hours["source_status"]) == states
        assert hours["observation_state"].tolist()[1] == status
    if declared[1] == NOON + HOUR:
        # A reading after the declared end is kept and flagged.
        assert hours["n_valid_outside_declared"].fillna(0).sum() == 1
        assert hours["observation_state"].tolist() == [
            "observed",
            "outside_declared_source",
            "observed_outside_declared_source",
            "outside_declared_source",
        ]
    if declared[0] == NOON:
        assert hours["source_available_ms"].tolist() == [HOUR] * 3 + [0]


# Eligibility ----------------------------------------------------------------------


def daytime(hours, n=10):
    """n readings in each of the given local hours of 2024-01-10."""
    return np.concatenate(
        [ms(f"2024-01-10 {h:02d}:10") + np.arange(n) * SECOND for h in hours]
    )


def judge(root, times, lux=1.0, xy=GOOD, days=1, **changes):
    lo = ms("2024-01-10 04:00")
    lux = np.full(len(times), lux) if np.isscalar(lux) else lux
    return run(root, times, lux, lo, lo + days * DAY, xy, **changes)


def test_an_undecided_hour_rule_leaves_everything_unassessed(tmp_path):
    tables = judge(tmp_path, daytime(range(6, 18)))
    for name in ("hour", "time_of_day", "day", "week"):
        table = tables[f"eligibility_{name}"]
        read = table[table["is_computable"].fillna(False).astype(bool)]
        assert len(read) and set(read["rule_result"]) == {"unassessed"}
        assert set(read["reasons"]) == {"hour_rule_not_decided"}
        assert read["is_eligible"].isna().all()
    # What was observed is there all the same.
    assert one(tables, "day")["n_valid"] == 120
    # No source state is hidden behind the undecided rule.
    hours = tables["eligibility_hour"]
    assert (hours["rule_result"] == "unavailable").sum() == 12


@pytest.mark.parametrize("n, usable", [(9, False), (10, True)])
def test_an_hour_needs_its_count_of_readings(tmp_path, n, usable):
    tables = judge(tmp_path, daytime([12], n), eligibility__min_hour_readings=10)
    hour = tables["eligibility_hour"].query(f"start_ms == {NOON}").iloc[0]
    assert hour["is_eligible"] == usable and hour["is_computable"]
    assert hour["rule_result"] == ("passed" if usable else "failed")
    if usable:
        assert pd.isna(hour["reasons"])
    else:
        assert hour["reasons"] == "insufficient_readings"
        assert one(tables, "hour", start_ms=NOON)["n_valid"] == 9


@pytest.mark.parametrize("hours, eligible", [((6, 7, 8), False), ((6, 7, 8, 17), True)])
def test_a_day_needs_four_usable_daytime_hours(tmp_path, hours, eligible):
    # Usable hours at 04:00 and 20:00 lie outside daytime and do not help.
    times = daytime((4, *hours, 20))
    tables = judge(tmp_path, times, 0.0, eligibility__min_hour_readings=10)
    day = tables["eligibility_day"].iloc[0]
    assert day["n_usable_hours"] == len(hours) + 2
    assert day["is_eligible"] == eligible
    assert tables["eligibility_time_of_day"].iloc[0]["is_eligible"] == eligible
    part = tables["usable_hours"].query("resolution == 'day'").iloc[0]
    assert (part["n_usable_hours"], part["n_needed"]) == (len(hours), 4)
    # A dark day is observed, not missing.
    assert one(tables, "day")["zero_fraction"] == 1


@pytest.mark.parametrize("n_days, eligible", [(3, False), (4, True)])
def test_a_week_needs_four_eligible_days(tmp_path, n_days, eligible):
    one_day = daytime((10, 11, 12, 13))
    times = np.concatenate([one_day + d * DAY for d in range(n_days)])
    tables = judge(tmp_path, times, days=7, eligibility__min_hour_readings=10)
    week = tables["eligibility_week"].iloc[0]
    assert (week["n_eligible_days"], week["is_eligible"]) == (n_days, eligible)
    assert (one(tables, "week")["n_days"], one(tables, "week")["n_valid"]) == (
        7,
        40 * n_days,
    )


def test_a_color_rule_counts_readings(tmp_path):
    xy = [GOOD] * 5 + [BAD] * 5
    for limit, usable in ((0.5, True), (0.51, False)):
        tables = judge(
            tmp_path,
            daytime([12]),
            xy=xy,
            eligibility__min_hour_readings=10,
            eligibility__min_hour_color_fraction=limit,
        )
        hour = tables["eligibility_hour"].query(f"start_ms == {NOON}").iloc[0]
        assert hour["is_eligible"] == usable
        assert one(tables, "hour", start_ms=NOON)["n_valid"] == 10


def test_a_cut_hour_is_judged_by_its_own_readings(tmp_path):
    times = NOON + np.arange(20) * 60 * SECOND  # 12:00 to 12:19
    half = NOON + 600 * SECOND
    tables = judge(
        tmp_path,
        times,
        asked={"cut": (half, NOON + HOUR, 1), "whole": (NOON, NOON + HOUR, 1)},
        eligibility__min_hour_readings=15,
    )
    found = tables["eligibility_window"].astype({"window_id": str})
    found = found.set_index("window_id")["n_usable_hours"].to_dict()
    assert found == {"cut": 0, "whole": 1}
