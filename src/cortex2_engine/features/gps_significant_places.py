"""
Place-based spatial features for one window.

Two place definitions are used, deliberately:

1. Candidate places (distance features)
    Places from 'build_place_candidates', with no dwell filter.

2. Significant places (count and transition features)
    Candidate places with at least one qualifying endpoint visit from
    'build_place_visits', i.e. a single stay of at least
    'min_endpoint_dwell_ms'.

Features:
    max_place_diameter_m: max pairwise distance between candidate places
    max_distance_from_home_m: max distance from home to any candidate place
    n_significant_places: distinct significant places visited
    n_significant_transitions: place changes between consecutive qualifying visits

Transition definition:
    Qualifying visits are ordered by 'visit_start_ms'. A transition is
    counted each time a qualifying visit is at a different place from the
    previous qualifying visit.

Missingness conventions:
    0 places       -> diameter NaN, max_from_home NaN
    1 place        -> diameter 0
    home unknown   -> max_from_home NaN
    no visits      -> n_significant_places 0, n_significant_transitions 0
"""

from __future__ import annotations
from itertools import combinations
import numpy as np
import pandas as pd
from cortex2_engine.features.gps_intervals import haversine_km

PLACE_ID_COL = "place_candidate_id"
LAT_COL = "representative_latitude"
LON_COL = "representative_longitude"
QUALIFYING_COL = "qualifies_as_trip_endpoint"
VISIT_START_COL = "visit_start_ms"


def _check_columns(
    df: pd.DataFrame,
    required: set,
    name: str = "places",
) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing columns {sorted(missing)}")


def _coords(places: pd.DataFrame) -> np.ndarray:
    """
    Return an (n, 2) array of finite (lat, lon) rows.
    """
    lat = pd.to_numeric(places[LAT_COL], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(places[LON_COL], errors="coerce").to_numpy(float)
    ok = np.isfinite(lat) & np.isfinite(lon)
    return np.column_stack((lat[ok], lon[ok]))

def _qualifying_place_sequence(visits: pd.DataFrame) -> np.ndarray:
    """
    Place IDs of qualifying visits in order of time.
    """
    _check_columns(
        visits, {PLACE_ID_COL, QUALIFYING_COL, VISIT_START_COL}, "visits"
    )

    v = pd.DataFrame({
        "place": pd.to_numeric(visits[PLACE_ID_COL], errors="coerce"),
        "start": pd.to_numeric(visits[VISIT_START_COL], errors="coerce"),
        "qualifying": visits[QUALIFYING_COL].fillna(False).astype(bool),
    })

    v = v.loc[v.qualifying].dropna(subset=["place", "start"])

    sequence = v.sort_values("start", kind="mergesort")["place"].to_numpy(float)

    return sequence

# Max distance between locations (diameter)
def max_place_diameter_m(places: pd.DataFrame) -> float:
    """
    Maximum great-circle distance between any two places.

    Returns NaN for 0 places, 0.0 for 1 place.
    """
    _check_columns(places, {LAT_COL, LON_COL})
    pts = _coords(places)
    if len(pts) == 0:
        return np.nan
    if len(pts) == 1:
        return 0.0
    
    diam = float(max(
        haversine_km(a[0], a[1], b[0], b[1])
        for a, b in combinations(pts, 2)
    ) * 1000.0)

    return diam

# Max distances from home or main location
def max_distance_from_home_m(
    places: pd.DataFrame,
    home_place_candidate_id,
) -> float:
    """
    Maximum great-circle distance from home to any place.

    Returns NaN if home is unknown or not found in 'places'.
    """
    _check_columns(places, {PLACE_ID_COL, LAT_COL, LON_COL})

    home_id = pd.to_numeric(
        pd.Series([home_place_candidate_id]), errors="coerce"
    ).iloc[0]

    if not np.isfinite(home_id):
        return np.nan

    ids = pd.to_numeric(places[PLACE_ID_COL], errors="coerce")
    home = _coords(places.loc[ids == home_id])

    if len(home) == 0:
        return np.nan
    
    home_lat, home_lon = home[0]
    pts = _coords(places)

    dist = float(max(
        haversine_km(home_lat, home_lon, lat, lon) for lat, lon in pts
    ) * 1000.0)
    
    return dist

# Number of clusters / unique or significant places
def n_significant_places(visits: pd.DataFrame) -> int:
    """
    Number of distinct places with at least one qualifying visit.
    """
    return int(len(np.unique(_qualifying_place_sequence(visits))))

# Number of transitions / cluster changes
def n_significant_transitions(visits: pd.DataFrame) -> int:
    """
    Number of changes of place between consecutive qualifying visits.
    """
    seq = _qualifying_place_sequence(visits)
    return int(np.count_nonzero(seq[1:] != seq[:-1]))