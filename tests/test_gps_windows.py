"""GPS rules on examples small enough to work out by hand.

One degree of longitude on the equator is taken as 2 pi R / 360 of the radius the
engine uses; every other expected number is written out here.
"""

import math

import gps_synthetic as made
import numpy as np
import pandas as pd
import pytest

from cortex2_engine.features import gps_windows as features
from cortex2_engine.features.gps_intervals import haversine_km
from cortex2_engine.features.gps_trip_daily_allocation import allocate_trips_to_days
from cortex2_engine.quality.gps_quality import DAY_STATES, allocation_row, day_state

DATE = "2025-06-02"
START = made.ms(DATE)
END = START + made.DAY_MS
MINUTE, HOUR = 60_000, 3_600_000
WEEKLY, DAILY = made.profile_of("weekly"), made.profile_of("daily")


def fixes(*rows) -> pd.DataFrame:
    """``(ms after midnight, latitude, longitude, accuracy)`` in source order."""
    table = pd.DataFrame(rows, columns=features.FIX_COLUMNS, dtype=float)
    table["timestamp"] = (table["timestamp"] + START).astype(np.int64)
    return table


def day(*rows, config=WEEKLY):
    return features.describe_day(fixes(*rows), DATE, START, END, config)


# Timing and support -------------------------------------------------------------------


@pytest.mark.parametrize("config", [WEEKLY, DAILY], ids=["weekly", "daily"])
def test_a_gap_counts_up_to_the_limit_and_not_a_millisecond_more(config):
    times = np.cumsum([0, 59_999, 60_000, 60_001, 1_000])
    row = day(*[(t, 0, 0, 5) for t in times], config=config).row
    assert (row["n_intervals"], row["n_supported_edges"]) == (4, 3)
    assert row["supported_duration_ms"] == 59_999 + 60_000 + 1_000
    assert row["supported_fraction_of_day"] == 120_999 / 86_400_000


def test_the_day_is_the_denominator_whatever_was_recorded():
    # Half an hour at one fix a minute: 1,800,000 / 86,400,000 = 1/48.
    row = day(*[(k * MINUTE, 0, 0, 5) for k in range(31)]).row
    assert row["supported_fraction_of_day"] == 1 / 48


def test_a_day_without_two_fixes_is_told_from_a_day_without_any():
    words = {
        "no_fix": day(),
        "no_valid_fix": day((0, 95, 0, 5)),
        "single_fix": day((0, 0, 0, 5)),
        "no_supported_interval": day((0, 0, 0, 5), (MINUTE + 1, 0, 0, 5)),
        "supported": day((0, 0, 0, 5), (MINUTE, 0, 0, 5)),
    }
    for word, work in words.items():
        assert day_state(work, "readable") == word
        assert word in DAY_STATES
    # Without a readable file nothing is known: this is no empty day.
    assert day_state(day(), "source_unreadable") == "source_unreadable"
    assert day_state(day(), "partly_readable") == "no_fix_in_readable_files"


# Which fixes count --------------------------------------------------------------------

AWKWARD = [
    (0, 0, 0, 5),
    (0, 0, 0, 5),  # the same once more
    (10_000, 95, 0, 5),  # no latitude
    (10_000, 0, 0, 7),  # valid, at the time of the one before
    (20_000, 0, 0, 0),  # accuracy not above zero
    (30_000, np.nan, 0, 5),
    (40_000, 0, 0, 5),
    (40_000, 1, 1, 5),  # another place at a known time
]


def test_quality_control_comes_before_the_repeated_time():
    """Weekly: the invalid fix is refused first, so the valid one of its time stays."""
    work = day(*AWKWARD)
    assert {k: v for k, v in work.outcomes.items() if v} == {
        "kept": 3,
        "invalid_lat_lon": 1,
        "nonpositive_accuracy": 1,
        "missing_field": 1,
        "duplicate_timestamp": 2,
    }
    assert (work.times - START).tolist() == [0, 10_000, 40_000]
    assert work.row["n_raw_rows"] == 8  # the exact repeat still counts as raw
    assert work.row["supported_duration_ms"] == 40_000


def test_the_daily_workflow_has_no_quality_control():
    """Daily: exact repeats go, then the first fix of a time counts, even at 95 N."""
    work = day(*AWKWARD, config=DAILY)
    assert {k: v for k, v in work.outcomes.items() if v} == {
        "kept": 2,
        "kept_out_of_range": 2,
        "exact_repeat": 1,
        "missing_field": 1,
        "duplicate_timestamp": 2,
    }
    assert (work.times - START).tolist() == [0, 10_000, 20_000, 40_000]
    assert work.row["n_raw_rows"] == 7


@pytest.mark.parametrize("config", [WEEKLY, DAILY], ids=["weekly", "daily"])
def test_the_first_fix_of_the_source_counts_at_a_repeated_time(config):
    one, other = (0, 0, 0, 5), (0, 0.5, 0, 5)
    for first, second in ((one, other), (other, one)):
        work = day(first, second, (1_000, 0, 0, 5), config=config)
        assert work.edges["start_latitude"].tolist() == [first[1]]


# Distance -----------------------------------------------------------------------------


def test_distance_counts_only_beyond_both_accuracies_and_below_the_speed_limit():
    degree = haversine_km(0, 0, 0, 1) * 1000
    assert degree == pytest.approx(2 * math.pi * 6371_000 / 360, rel=1e-5)
    step = 0.001  # about 111 m
    row = day(
        (0, 0, 0, 5),
        (MINUTE, 0, step, 5),  # 111 m > 5 + 5: counts whole, 6.7 km/h
        (2 * MINUTE, 0, step + 0.00005, 5),  # 5.6 m <= 10: within the accuracies
        (3 * MINUTE, 0, 1, 5),  # 111 km in a minute: too fast
        (5 * MINUTE, 0, 2, 5),  # over the gap: no pair with support
    ).row
    assert row["supported_displacement_distance_m"] == pytest.approx(step * degree)
    assert row["displacement_edge_count"] == 1
    assert row["implausible_transition_count"] == 1
    assert row["implausible_transition_fraction"] == 0.5
    assert row["supported_duration_ms"] == 3 * MINUTE


def test_a_day_at_rest_has_a_true_zero_and_an_empty_day_has_none():
    rest = day(*[(k * MINUTE, 0, 0, 5) for k in range(5)]).row
    assert rest["supported_displacement_distance_m"] == 0.0
    assert rest["supported_radius_of_gyration_m"] == 0.0
    assert math.isnan(day().row["supported_displacement_distance_m"])


# Entropy ------------------------------------------------------------------------------


def stays(*rows) -> pd.DataFrame:
    """``(date, place, hours)``, one after the other."""
    at, out = START, []
    for date, place, hours in rows:
        end = at + round(hours * HOUR)
        out.append((date, place, float(end - at), at, end))
        at = end
    names = ["date", "place_candidate_id", "duration_ms"]
    return pd.DataFrame(out, columns=[*names, "episode_start_ms", "episode_end_ms"])


KNOWN = {"home_place_candidate_id": 0, "home_status": features.HOME_KNOWN}


def test_entropy_of_time_over_places_and_its_two_parts():
    # 1, 1 and 2 hours of 4: p = 1/4, 1/4, 1/2.
    own = stays((DATE, 0, 2), (DATE, 1, 1), (DATE, 2, 1))
    row = features.shared_day(own, 4 * HOUR, KNOWN, 6 * HOUR)
    total = 0.5 * math.log(2) + 2 * 0.25 * math.log(4)
    assert row["shared_location_entropy_nats"] == pytest.approx(total)
    # Away from home: two places with the same time.
    assert row["away_location_entropy_nats"] == pytest.approx(math.log(2))
    assert row["home_stationary_fraction"] == 0.5
    assert row["home_away_binary_entropy_nats"] == pytest.approx(math.log(2))
    # H = H(home or not) + P(away) H(away)
    assert row["entropy_decomposition_residual"] == pytest.approx(0, abs=1e-12)
    # Four supported hours are fewer than six: a value, but not eligible.
    assert row["shared_entropy_coverage_status"] == "insufficient_supported_time"
    assert math.isnan(row["shared_eligible_location_entropy_nats"])
    enough = features.shared_day(own, 6 * HOUR, KNOWN, 6 * HOUR)
    assert enough["shared_eligible_location_entropy_nats"] == pytest.approx(total)


def test_a_pooled_figure_is_no_mean_of_days():
    """Two days at one place each have entropy 0; together they have ln 2."""
    dates = ["2025-06-02", "2025-06-03"]
    own = stays((dates[0], 0, 8), (dates[1], 1, 8))
    places = pd.DataFrame(
        {
            "place_candidate_id": [0, 1],
            "representative_latitude": [0.0, 0.0],
            "representative_longitude": [0.0, 0.01],
        }
    )
    support = {dates[0]: 8.0 * HOUR, dates[1]: 5.0 * HOUR}
    out = features.pooled_window(own, places, KNOWN, support, dates[:1], 600_000)
    assert out["pooled_location_entropy_nats"] == pytest.approx(math.log(2))
    assert out["pooled_place_time_fraction"] == 16 / 13
    assert out["pooled_eligible_days"] == 1
    assert out["pooled_eligible_location_entropy_nats"] == 0.0
    hundredth = haversine_km(0, 0, 0, 0.01) * 1000
    assert out["pooled_geographic_diameter_m"] == pytest.approx(hundredth)
    assert out["pooled_max_distance_from_home_m"] == pytest.approx(hundredth)


@pytest.mark.parametrize("multiplier,n_places", [(1.0, 2), (2.0, 1)])
def test_the_multiplier_of_the_workflow_decides_what_is_one_place(multiplier, n_places):
    """Two stays 90 m apart, each with an accuracy of 30 m.

    90 > 1 x (30 + 30) and 90 < 2 x (30 + 30). In between is a place far away.
    """
    settings = {1.0: WEEKLY, 2.0: DAILY}[multiplier]
    assert settings.places.compatibility_multiplier == multiplier
    near = 90 / (haversine_km(0, 0, 0, 1) * 1000)
    rows = [(k * MINUTE, 0, 0, 30) for k in range(5)]
    rows += [(HOUR + k * MINUTE, 0, 1, 30) for k in range(5)]
    rows += [(2 * HOUR + k * MINUTE, 0, near, 30) for k in range(5)]
    work = day(*rows, config=settings)
    _, places = features.window_places([work.stays], settings)
    assert len(places) == n_places + 1


# Trips and their dates ----------------------------------------------------------------


def one_trip(start: str, end: str, path_m=1000.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trip_start_ms": [made.ms(start)],
            "trip_end_ms": [made.ms(end)],
            "path_distance_smooth_obs_m": [path_m],
            "path_distance_raw_obs_m": [path_m],
            "place_displacement_obs_m": [700.0],
            "endpoint_displacement_obs_m": [690.0],
            "smoothing_coverage_fraction": [1.0],
        }
    )


@pytest.mark.parametrize(
    "start,end,expected",
    [
        # Over UTC midnight, on one New York date (EDT is UTC-4).
        ("2025-06-02 23:30", "2025-06-03 00:30", {"2025-06-02": 1.0}),
        # Over New York midnight, 04:00 UTC, on one UTC date: a quarter before it.
        ("2025-06-02 03:45", "2025-06-02 04:45", {"2025-06-01": 0.25, "2025-06-02": 0.75}),
        # The night before the clocks go forward: midnight is still 05:00 UTC.
        ("2025-03-09 04:30", "2025-03-09 05:30", {"2025-03-08": 0.5, "2025-03-09": 0.5}),
        # And the night after: 04:00 UTC. That date has 23 hours.
        ("2025-03-10 03:30", "2025-03-10 04:30", {"2025-03-09": 0.5, "2025-03-10": 0.5}),
        ("2025-03-09 05:00", "2025-03-10 04:00", {"2025-03-09": 1.0}),
        # The clocks go back on 2 November: a date of 25 hours, 04:00 to 05:00 UTC.
        ("2025-11-02 04:00", "2025-11-03 05:00", {"2025-11-02": 1.0}),
        ("2025-11-03 04:30", "2025-11-03 05:30", {"2025-11-02": 0.5, "2025-11-03": 0.5}),
    ],
)  # fmt: skip
def test_a_trip_is_divided_on_the_new_york_calendar(start, end, expected):
    zone = WEEKLY.trips.allocation_timezone
    assert zone == "America/New_York"
    out = allocate_trips_to_days(one_trip(start, end), edges=None, timezone=zone)
    assert dict(zip(out["date"], out["trip_path_length_obs_m"], strict=True)) == {
        d: 1000.0 * share for d, share in expected.items()
    }
    # The trip and its displacement are counted once, on departure.
    assert out["trip_count_obs"].tolist() == [1, *[0] * (len(expected) - 1)]
    assert out["trip_displacement_obs_m"].sum() == 700.0
    method = "whole_trip" if len(expected) == 1 else "time_proportional_proxy"
    assert set(out["trip_allocation_proxy_method"]) == {method}


def test_the_part_outside_the_window_is_reported_and_not_moved():
    """02:00 UTC on the first date of a window is the evening before in New York."""
    first = "2025-06-02"
    daily = allocate_trips_to_days(
        one_trip("2025-06-02 02:00", "2025-06-02 06:00"),
        edges=None,
        timezone="America/New_York",
    )
    values = {row.pop("date"): row for row in daily.to_dict("records")}
    trips = features.Trips(1, values, 1000.0)
    # Two of the four hours are before New York midnight.
    row = allocation_row(trips, {first: 0.0})
    assert row["n_trips"] == row["n_trips_outside_window"] == 1
    assert row["path_length_in_window_m"] == row["path_length_outside_window_m"] == 500
    assert row["n_dates_without_support"] == 1
    # The date keeps what it was given, as before: a length without a departure.
    kept = features.trip_day(trips, first, 0.0, True)
    assert (kept["trip_count_obs"], kept["trip_path_length_obs_m"]) == (0, 500.0)


def test_no_trip_is_zero_only_where_a_trip_could_have_been_seen():
    none = features.Trips()
    assert features.trip_day(none, DATE, 1.0, True)["trip_count_obs"] == 0
    for supported, places in ((0.0, True), (1.0, False)):
        out = features.trip_day(none, DATE, supported, places)
        assert all(math.isnan(out[name]) for name in features.TRIP_VALUES)


def test_a_short_stay_ends_no_trip():
    """Nine minutes at a place are no endpoint; ten are."""
    a, b = (0.0, 0.0), (0.0, 0.01)
    for minutes, expected in ((9, 1), (10, 2)):
        rows, t = [], 0
        for place, stay in ((a, 20), (b, minutes), (a, 20)):
            rows += [(t + k * MINUTE, *place, 5) for k in range(stay + 1)]
            t += (stay + 1) * MINUTE
        work = day(*rows)
        where, places = features.window_places([work.stays], WEEKLY)
        trips = features.window_trips([work.edges], where, places, WEEKLY)
        # With the short stay it is one way out and back to the same place.
        assert trips.n == expected


# Weekly figures -----------------------------------------------------------------------


def test_every_day_has_one_vote_and_a_sum_needs_a_value():
    rows = []
    for k in range(7):
        known = k < 2
        rows.append(
            {
                "clinical_window_id": "w",
                "participant_id": "p",
                "mindlamp_uid": "s",
                "cohort": "c",
                "assessment_date": pd.Timestamp("2025-06-07"),
                "date": f"2025-06-0{k + 1}",
                "has_raw_gps": known,
                "feature_day_usable": known,
                "supported_fraction_of_day": [0.7, 0.0, 0, 0, 0, 0, 0][k],
                "location_entropy_nats": [1.0, 0.0, *[np.nan] * 5][k],
                "effective_number_places": np.nan,
                "dominant_place_fraction": np.nan,
                "n_observed_places": 1,
                "supported_displacement_distance_m": [100.0, 300.0, *[np.nan] * 5][k],
                "supported_radius_of_gyration_m": np.nan,
                "trip_count_obs": [2, 0, *[np.nan] * 5][k],
                "trip_path_length_obs_m": np.nan,
                "trip_path_raw_obs_m": [50.0, *[np.nan] * 6][k],
                "trip_displacement_obs_m": np.nan,
                "trip_smoothing_coverage": np.nan,
            }
        )
    pooled = pd.DataFrame({"clinical_window_id": ["w"]})
    (row,) = features.weekly_table(pd.DataFrame(rows), pooled).to_dict("records")
    assert (row["requested_days"], row["days_with_raw"]) == (7, 2)
    assert row["mean_supported_fraction"] == pytest.approx(0.1)  # over all seven
    assert row["location_entropy_mean"] == 0.5  # over the two with a value
    assert row["displacement_distance_mean_m"] == 200.0
    assert row["trip_count_obs_weekly"] == 2
    assert row["trip_path_raw_obs_weekly_m"] == 50.0
    assert math.isnan(row["trip_path_length_obs_weekly_m"])  # no value is no zero
