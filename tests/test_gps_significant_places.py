"""Tests for gps_significant_places.

Layout mirrors the module's two place definitions:

1. Significant places (qualifying visits, via _qualifying_place_sequence)
   - the shared sequence helper
   - n_significant_places
   - n_significant_transitions
   - a worked one-day scenario tying them together

2. Candidate places (no dwell filter)
   - max_place_diameter_m
   - max_distance_from_home_m

Distances use places on the equator at longitude 0, where
0.001 deg latitude ~= 111.2 m, so expected values can be checked by hand.
"""

import numpy as np
import pandas as pd
import pytest

from cortex2_engine.features.gps_significant_places import (
    _qualifying_place_sequence,
    max_distance_from_home_m,
    max_place_diameter_m,
    n_significant_places,
    n_significant_transitions,
)

M_PER_MILLIDEG = 111.195

HOME, WORK, GYM, GAS = 0, 1, 2, 5
HOUR_MS = 3_600_000


def _places(lats, ids=None):
    ids = list(range(len(lats))) if ids is None else ids
    return pd.DataFrame({
        "place_candidate_id": ids,
        "representative_latitude": lats,
        "representative_longitude": [0.0] * len(lats),
    })


def _visits(places, qualifying, starts=None):
    """Visits in the given row order; starts default to row order."""
    starts = list(range(len(places))) if starts is None else starts
    return pd.DataFrame({
        "place_candidate_id": places,
        "visit_start_ms": starts,
        "qualifies_as_trip_endpoint": qualifying,
    })


def _seq(visits):
    return _qualifying_place_sequence(visits).tolist()


# ============================================================
# 1a. _qualifying_place_sequence: the shared definition
# ============================================================

def test_sequence_keeps_only_qualifying_visits():
    visits = _visits([HOME, GAS, WORK], [True, False, True])

    assert _seq(visits) == [HOME, WORK]


def test_sequence_is_ordered_by_visit_start_not_row_order():
    visits = _visits(
        [WORK, HOME, GYM], [True, True, True], starts=[20, 0, 10]
    )

    assert _seq(visits) == [HOME, GYM, WORK]


def test_sequence_ties_keep_row_order():
    visits = _visits([WORK, HOME], [True, True], starts=[5, 5])

    assert _seq(visits) == [WORK, HOME]


def test_sequence_keeps_repeat_visits():
    visits = _visits([HOME, WORK, HOME], [True, True, True])

    assert _seq(visits) == [HOME, WORK, HOME]


def test_sequence_null_qualifying_is_false():
    visits = _visits([HOME, WORK], [True, None])

    assert _seq(visits) == [HOME]


def test_sequence_drops_unusable_place_or_start():
    visits = _visits(
        [HOME, np.nan, "junk", WORK],
        [True, True, True, True],
        starts=[0, 1, 2, np.nan],
    )

    assert _seq(visits) == [HOME]


def test_sequence_coerces_numeric_strings():
    visits = _visits(["0", "1"], [True, True], starts=["10", "20"])

    assert _seq(visits) == [HOME, WORK]


def test_sequence_empty_visits():
    assert _seq(_visits([], [])) == []


@pytest.mark.parametrize(
    "missing", ["place_candidate_id", "qualifies_as_trip_endpoint", "visit_start_ms"]
)
def test_sequence_missing_column_raises(missing):
    visits = _visits([HOME], [True]).drop(columns=missing)

    with pytest.raises(ValueError, match=f"visits missing.*{missing}"):
        _qualifying_place_sequence(visits)


# ============================================================
# 1b. n_significant_places
# ============================================================

def test_n_places_counts_distinct_qualifying_places():
    visits = _visits([HOME, WORK, HOME], [True, True, True])

    assert n_significant_places(visits) == 2


def test_n_places_ignores_place_with_only_short_visits():
    visits = _visits([HOME, GAS, GAS, GAS], [True, False, False, False])

    assert n_significant_places(visits) == 1


def test_n_places_one_qualifying_visit_is_enough():
    visits = _visits([GYM, GYM, GYM], [False, True, False])

    assert n_significant_places(visits) == 1


def test_n_places_no_visits_is_zero():
    assert n_significant_places(_visits([], [])) == 0


def test_n_places_no_qualifying_visits_is_zero():
    assert n_significant_places(_visits([HOME, WORK], [False, False])) == 0


# ============================================================
# 1c. n_significant_transitions
# ============================================================

@pytest.mark.parametrize(
    "places, qualifying, expected",
    [
        ([HOME, WORK], [True, True], 1),
        ([HOME, WORK, HOME], [True, True, True], 2),
        ([HOME, WORK, GYM, HOME], [True, True, True, True], 3),
        # consecutive stays at the same place are not a change
        ([HOME, HOME, WORK], [True, True, True], 1),
        # short stop between two places is skipped: HOME -> WORK
        ([HOME, GAS, WORK], [True, False, True], 1),
        # short trip out and back: no change
        ([HOME, GAS, HOME], [True, False, True], 0),
    ],
    ids=[
        "home-work",
        "home-work-home",
        "loop-of-three",
        "repeat-stay",
        "short-stop-skipped",
        "same-place-excursion",
    ],
)
def test_transitions(places, qualifying, expected):
    assert n_significant_transitions(_visits(places, qualifying)) == expected


def test_transitions_use_time_order_not_row_order():
    # time order HOME(0) -> HOME(10) -> WORK(20): one change, not two
    visits = _visits(
        [HOME, WORK, HOME], [True, True, True], starts=[0, 20, 10]
    )

    assert n_significant_transitions(visits) == 1


def test_transitions_not_constrained_by_time_between_visits():
    visits = _visits(
        [HOME, WORK], [True, True], starts=[0, 20 * HOUR_MS]
    )

    assert n_significant_transitions(visits) == 1


@pytest.mark.parametrize(
    "places, qualifying",
    [([], []), ([HOME], [True]), ([HOME, WORK], [True, False])],
    ids=["no-visits", "one-visit", "one-qualifying"],
)
def test_transitions_fewer_than_two_qualifying_visits_is_zero(
    places, qualifying
):
    assert n_significant_transitions(_visits(places, qualifying)) == 0


# ============================================================
# 1d. Worked scenario: one day
# ============================================================

def test_one_day_scenario():
    """Rows arrive out of time order and include a short gas stop.

    Time order: HOME 00:00 (9h) -> GAS 09:10 (4 min) -> WORK 09:30 (8h)
                -> GYM 18:00 (1h) -> HOME 19:30 (overnight)
    Qualifying sequence: HOME, WORK, GYM, HOME
    """
    visits = _visits(
        [WORK, HOME, GAS, HOME, GYM],
        [True, True, False, True, True],
        starts=[
            9.5 * HOUR_MS,
            0,
            (9 + 10 / 60) * HOUR_MS,
            19.5 * HOUR_MS,
            18 * HOUR_MS,
        ],
    )

    assert _seq(visits) == [HOME, WORK, GYM, HOME]
    assert n_significant_places(visits) == 3
    assert n_significant_transitions(visits) == 3


def test_features_agree_with_shared_sequence():
    """Both features are derived from the same sequence."""
    visits = _visits(
        [GYM, HOME, GAS, WORK, HOME, WORK],
        [True, True, False, True, True, None],
        starts=[30, 0, 5, 10, 20, 40],
    )
    seq = _qualifying_place_sequence(visits)

    assert n_significant_places(visits) == len(set(seq))
    assert n_significant_transitions(visits) == int(
        np.count_nonzero(seq[1:] != seq[:-1])
    )


# ============================================================
# 2a. max_place_diameter_m (candidate places)
# ============================================================

def test_diameter_is_max_pairwise_distance():
    places = _places([0.0, 0.001, 0.002])

    assert max_place_diameter_m(places) == pytest.approx(
        2 * M_PER_MILLIDEG, rel=1e-3
    )


def test_diameter_independent_of_row_order():
    places = _places([0.002, 0.0, 0.001])

    assert max_place_diameter_m(places) == pytest.approx(
        2 * M_PER_MILLIDEG, rel=1e-3
    )


def test_diameter_one_place_is_zero():
    assert max_place_diameter_m(_places([0.0])) == 0.0


def test_diameter_no_places_is_nan():
    assert np.isnan(max_place_diameter_m(_places([])))


def test_diameter_ignores_nonfinite_coordinates():
    places = _places([0.0, np.nan, 0.001])

    assert max_place_diameter_m(places) == pytest.approx(
        M_PER_MILLIDEG, rel=1e-3
    )


def test_diameter_missing_columns_raises():
    places = pd.DataFrame({"place_candidate_id": [0]})

    with pytest.raises(ValueError, match="places missing"):
        max_place_diameter_m(places)


# ============================================================
# 2b. max_distance_from_home_m (candidate places)
# ============================================================

def test_max_from_home_is_farthest_place():
    places = _places([0.0, 0.001, 0.003])

    d = max_distance_from_home_m(places, HOME)

    assert d == pytest.approx(3 * M_PER_MILLIDEG, rel=1e-3)


def test_max_from_home_home_not_at_edge():
    places = _places([-0.002, 0.0, 0.001])

    d = max_distance_from_home_m(places, 1)

    assert d == pytest.approx(2 * M_PER_MILLIDEG, rel=1e-3)


def test_max_from_home_differs_from_diameter():
    # home in the middle: diameter spans both ends, home reaches only one
    places = _places([-0.001, 0.0, 0.002])

    assert max_place_diameter_m(places) == pytest.approx(
        3 * M_PER_MILLIDEG, rel=1e-3
    )
    assert max_distance_from_home_m(places, 1) == pytest.approx(
        2 * M_PER_MILLIDEG, rel=1e-3
    )


def test_max_from_home_only_home_is_zero():
    assert max_distance_from_home_m(_places([0.0]), HOME) == 0.0


def test_max_from_home_accepts_float_id():
    d = max_distance_from_home_m(_places([0.0, 0.001]), 0.0)

    assert d == pytest.approx(M_PER_MILLIDEG, rel=1e-3)


@pytest.mark.parametrize("home_id", [None, np.nan, "not-an-id"])
def test_max_from_home_unknown_home_is_nan(home_id):
    assert np.isnan(max_distance_from_home_m(_places([0.0, 0.001]), home_id))


def test_max_from_home_id_not_in_places_is_nan():
    assert np.isnan(max_distance_from_home_m(_places([0.0, 0.001]), 99))


def test_max_from_home_no_places_is_nan():
    assert np.isnan(max_distance_from_home_m(_places([]), HOME))


def test_max_from_home_missing_columns_raises():
    places = pd.DataFrame({
        "representative_latitude": [0.0],
        "representative_longitude": [0.0],
    })

    with pytest.raises(ValueError, match="place_candidate_id"):
        max_distance_from_home_m(places, HOME)
