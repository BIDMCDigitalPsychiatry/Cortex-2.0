"""GPS features of UTC days and clinical windows, as both workflows define them.

The calculations are those of the weekly and the daily builder at commit 555bce2,
as functions without files. ``tests/reference/gps_reference.json`` holds what those
builders returned.

* :func:`describe_day`: fixes of one UTC day -> counts, support, mobility,
  edges and stays.
* :func:`window_places`: stays of a window -> its own places.
* :func:`window_trips`: edges and places of a window -> trips by date.
* :func:`shared_day`, :func:`pooled_window`: the person's reference places.
* :func:`weekly_table`: days of windows -> one row for each window.

Nothing is interpolated. Smoothing evaluates observed times only. A length
divided over dates is an allocation proxy and says so in
``trip_allocation_proxy_method``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.features.gps_anchor_episodes import (
    build_anchor_compatible_location_episodes,
)
from cortex2_engine.features.gps_intervals import build_gps_intervals
from cortex2_engine.features.gps_location_features import (
    compute_daily_location_features,
    compute_home_away_location_entropy,
)
from cortex2_engine.features.gps_mobility_features import (
    compute_daily_mobility_features,
)
from cortex2_engine.features.gps_observability import (
    compute_gps_temporal_observability,
)
from cortex2_engine.features.gps_pipeline_qc import (
    QC_REASON_INVALID_LAT_LON,
    QC_REASON_KEPT,
    QC_REASON_MISSING_FIELD,
    QC_REASON_NONPOSITIVE_ACCURACY,
    QC_REASON_ORDER,
    annotate_gps_fixes,
)
from cortex2_engine.features.gps_place_candidates import build_place_candidates
from cortex2_engine.features.gps_significant_places import (
    max_distance_from_home_m,
    max_place_diameter_m,
    n_significant_places,
    n_significant_transitions,
)
from cortex2_engine.features.gps_spatial_semantics import add_gps_spatial_semantics
from cortex2_engine.features.gps_trajectory_plausibility import (
    add_gps_trajectory_plausibility,
)
from cortex2_engine.features.gps_trip_daily_allocation import allocate_trips_to_days
from cortex2_engine.features.gps_trip_features import (
    add_smoothed_trip_path_distances,
    build_observed_trips,
    build_place_visits,
)

FIX_COLUMNS = ["timestamp", "latitude", "longitude", "accuracy"]
HOME_KNOWN = "observed_or_reconstructed"
MOBILITY = (
    "supported_displacement_distance_m",
    "supported_radius_of_gyration_m",
    "displacement_edge_count",
    "implausible_transition_count",
    "implausible_transition_fraction",
    "spatially_supported_duration_ms",
)
#: What each value of a day without a fix is in the weekly workflow.
_NO_FIX = dict(zip(MOBILITY, (np.nan, np.nan, 0, 0, 0.0, 0.0), strict=True))
#: And of a day with fixes and no supported pair.
_NO_SUPPORT = dict(
    zip(MOBILITY, (np.nan, np.nan, np.nan, 0, np.nan, np.nan), strict=True)
)
TRIP_VALUES = (
    "trip_count_obs",
    "trip_path_length_obs_m",
    "trip_path_raw_obs_m",
    "trip_displacement_obs_m",
    "trip_endpoint_displacement_obs_m",
)
#: What a day's fixes are counted as, besides the reasons of ``gps_pipeline_qc``.
EXACT_REPEAT = "exact_repeat"
KEPT_OUT_OF_RANGE = "kept_out_of_range"
FIX_OUTCOMES = (QC_REASON_KEPT, KEPT_OUT_OF_RANGE, EXACT_REPEAT, *QC_REASON_ORDER)


@dataclass
class DayWork:
    """One UTC day.

    ``edges`` and ``stays`` hold coordinates. They are kept in memory only.

    Attributes:
        row: Counts and features.
        outcomes: :data:`FIX_OUTCOMES` -> rows; they add up to the rows given.
        times: Times of the fixes that intervals were made from, in order.
        n_times: Distinct times of all rows given.
        edges: Every pair of consecutive fixes.
        stays: Stays of the day with their ``date``.
    """

    row: dict[str, Any]
    outcomes: dict[str, int]
    times: np.ndarray
    n_times: int
    edges: pd.DataFrame = field(default_factory=pd.DataFrame)
    stays: pd.DataFrame = field(default_factory=pd.DataFrame)


def _admit(fixes: pd.DataFrame, config) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The rows that count as raw, those that make intervals, and all outcomes."""
    rules, outcomes = config.fixes, dict.fromkeys(FIX_OUTCOMES, 0)
    raw = fixes
    if rules.drop_exact_repeats:
        raw = fixes.drop_duplicates(FIX_COLUMNS)
        outcomes[EXACT_REPEAT] = len(fixes) - len(raw)
        # Rows of one time stay in the order in which they were given.
        raw = raw.sort_values("timestamp", kind="stable").reset_index(drop=True)
    noted = annotate_gps_fixes(raw, config.qc)
    if rules.quality_control:
        used = noted[noted["qc_keep"]]
        reasons = noted["qc_reason"]
    else:
        # Only what cannot make an interval is left out: no coordinates, or a
        # time that an earlier row already has.
        placed = noted["latitude"].notna() & noted["longitude"].notna()
        first = placed.to_numpy(dtype=bool, copy=True)
        first[first] = ~noted.loc[placed, "timestamp"].duplicated().to_numpy()
        odd = noted["qc_reason"].isin(
            [QC_REASON_INVALID_LAT_LON, QC_REASON_NONPOSITIVE_ACCURACY]
        )
        reasons = pd.Series(QC_REASON_KEPT, index=noted.index, dtype=object)
        reasons[odd] = KEPT_OUT_OF_RANGE
        reasons[~first] = "duplicate_timestamp"
        reasons[~placed] = QC_REASON_MISSING_FIELD
        used = noted[first]
    for word, n in reasons.value_counts().items():
        outcomes[word] += int(n)
    used = used[FIX_COLUMNS].sort_values("timestamp", kind="mergesort")
    return raw, used.reset_index(drop=True), outcomes


def describe_day(
    fixes: pd.DataFrame, date: str, start_ms: int, end_ms: int, config
) -> DayWork:
    """Counts, support, mobility and stays of one UTC day.

    Args:
        fixes: :data:`FIX_COLUMNS` of the day, the first of one time first; may be
            empty.
        date: The UTC date.
        start_ms, end_ms: Its bounds. They are the denominator of the supported
            fraction whether or not the recording covers them.
        config: ``quality.gps_config.GPSConfig``.
    """
    weekly = config.trips is not None
    row: dict[str, Any] = {"n_raw_rows": 0, "n_unique_timestamps": 0}
    if not len(fixes):
        row |= {"n_intervals": 0, "n_supported_edges": 0}
        row |= {"supported_duration_ms": 0.0, "supported_fraction_of_day": 0.0}
        row |= _NO_FIX
        return DayWork(
            row, dict.fromkeys(FIX_OUTCOMES, 0), np.zeros(0, dtype=np.int64), 0
        )
    raw, used, outcomes = _admit(fixes, config)
    n_times = int(fixes["timestamp"].nunique())
    row["n_raw_rows"] = len(raw)
    row["n_unique_timestamps"] = int(used["timestamp"].nunique())
    if not weekly:
        row["observability"] = compute_gps_temporal_observability(
            raw["timestamp"].tolist(),
            window_start_ms=start_ms,
            window_end_ms=end_ms,
            max_gap_ms=config.support.max_gap_ms,
        )
    edges = build_gps_intervals(
        used,
        window_start_ms=start_ms,
        window_end_ms=end_ms,
        max_gap_ms=config.support.max_gap_ms,
    )
    supported = edges[edges["supported"].astype(bool)].copy()
    supported_ms = float(supported["duration_ms"].sum())
    row |= {
        "n_intervals": len(edges),
        "n_supported_edges": len(supported),
        "supported_duration_ms": supported_ms,
        "supported_fraction_of_day": supported_ms / float(end_ms - start_ms),
        **_NO_SUPPORT,
    }
    times = used["timestamp"].to_numpy(np.int64)
    work = DayWork(row, outcomes, times, n_times, edges)
    if supported.empty:
        return work
    spatial = add_gps_spatial_semantics(supported)
    trajectory = add_gps_trajectory_plausibility(
        spatial, max_plausible_speed_kmh=config.support.max_speed_kmh
    )
    row |= compute_daily_mobility_features(trajectory)
    row["spatial"] = {
        str(word): int(n)
        for word, n in spatial["spatial_status"].value_counts().items()
    }
    stays = build_anchor_compatible_location_episodes(spatial)
    row["n_stays"] = len(stays)
    if not stays.empty:
        work.stays = stays.assign(date=date)
    return work


# A window's own places ----------------------------------------------------------------


def no_assignments() -> pd.DataFrame:
    return pd.DataFrame(columns=["date", "place_candidate_id", "duration_ms"])


def window_places(stays: list[pd.DataFrame], config) -> tuple[pd.DataFrame, Any]:
    """Places made from the stays of one window or day alone."""
    stays = [s for s in stays if not s.empty]
    if not stays:
        return no_assignments(), pd.DataFrame()
    return build_place_candidates(
        pd.concat(stays, ignore_index=True),
        compatibility_multiplier=config.places.compatibility_multiplier,
    )


def on_date(assignments: pd.DataFrame, date: str) -> pd.DataFrame:
    """The part of one date."""
    if assignments.empty:
        return assignments
    return assignments[assignments["date"].astype(str).eq(date)]


@dataclass
class Trips:
    """Trips of one window, divided over dates.

    ``daily`` has the dates of the allocation calendar, also those that are no
    date of the window. ``n`` counts whole trips.
    """

    n: int = 0
    daily: dict[str, dict] = field(default_factory=dict)
    path_m: float = np.nan


def window_trips(
    edges: list[pd.DataFrame], assignments: pd.DataFrame, places, config
) -> Trips:
    """Trips between the window's places and their length by date.

    A length is divided on the calendar of ``trips.allocation_timezone``. Its
    dates are later matched to UTC dates by name, as they always were.
    """
    edges = [e for e in edges if not e.empty]
    if not edges or assignments.empty or places.empty:
        return Trips()
    rules = config.trips
    joined = add_gps_trajectory_plausibility(
        add_gps_spatial_semantics(pd.concat(edges, ignore_index=True)),
        max_plausible_speed_kmh=config.support.max_speed_kmh,
    )
    visits = build_place_visits(
        assignments, min_endpoint_dwell_ms=rules.min_endpoint_dwell_ms
    )
    trips = build_observed_trips(joined, visits, places)
    if trips.empty:
        return Trips()
    trips = add_smoothed_trip_path_distances(
        joined, trips, acceleration_noise_density_m_s1p5=rules.acceleration_noise
    )
    allocated = allocate_trips_to_days(
        trips, edges=joined, timezone=rules.allocation_timezone
    )
    daily = {item.pop("date"): item for item in allocated.to_dict("records")}
    path = trips["path_distance_smooth_obs_m"].sum(min_count=1)
    return Trips(len(trips), daily, float(path))


def trip_day(trips: Trips, date: str, supported_ms: float, has_places: bool) -> dict:
    """The trip values of one date.

    A date without a trip has zero only when time was supported on it and the
    window has places to travel between; otherwise nothing is known.
    """
    found = trips.daily.get(date)
    if found is not None:
        return dict(found)
    zero = supported_ms > 0 and has_places
    return {
        **{
            name: (0 if name == "trip_count_obs" else 0.0) if zero else np.nan
            for name in TRIP_VALUES
        },
        "trip_smoothing_coverage": np.nan,
        "trip_allocation_proxy_method": "no_trips",
        "cross_midnight_trip": False,
    }


# The person's reference places --------------------------------------------------------


def shared_day(
    assignments: pd.DataFrame, supported_ms: float, home: Mapping, min_supported_ms
) -> dict:
    """Entropy of one day over the person's reference places.

    Args:
        assignments: The reference's stays on that date.
        supported_ms: Supported time of the day; 0 for a day without any.
        home: Home of the reference.
        min_supported_ms: Supported time that makes the day eligible.
    """
    total = compute_daily_location_features(
        assignments, supported_duration_ms=supported_ms
    )
    away = compute_home_away_location_entropy(
        assignments,
        home_place_candidate_id=home["home_place_candidate_id"],
        home_status=home["home_status"],
    )
    enough = np.isfinite(supported_ms) and supported_ms >= min_supported_ms
    eligible = bool(enough and total["assigned_place_time_ms"] > 0)
    word = "no_assigned_place_time" if enough else "insufficient_supported_time"
    return {
        "shared_location_entropy_nats": total["location_entropy_nats"],
        "shared_effective_number_places": total["effective_number_places"],
        "shared_n_observed_places": total["n_observed_places"],
        "shared_assigned_place_time_ms": total["assigned_place_time_ms"],
        "shared_place_time_fraction": total["place_time_fraction_of_supported"],
        **away,
        "shared_entropy_day_eligible": eligible,
        "shared_entropy_coverage_status": "eligible" if eligible else word,
        "shared_eligible_location_entropy_nats": total["location_entropy_nats"]
        if eligible
        else np.nan,
        "shared_eligible_away_entropy_nats": away["away_location_entropy_nats"]
        if eligible
        else np.nan,
    }


def pooled_window(
    assignments: pd.DataFrame,
    places: pd.DataFrame,
    home: Mapping,
    support: Mapping[str, float],
    eligible: list[str],
    min_endpoint_dwell_ms: int,
) -> dict:
    """Figures of one window over the reference places, from pooled time.

    They are computed from the summed stays of the window. None is a mean of
    daily values.

    Args:
        assignments, places: The reference: its stays in the window, and all its
            places.
        home: Home of the reference.
        support: Date of the window -> supported time.
        eligible: Dates with enough supported time and a stay.
        min_endpoint_dwell_ms: Shortest stay that makes a place significant.
    """
    asked = {
        "home_place_candidate_id": home["home_place_candidate_id"],
        "home_status": home["home_status"],
    }
    total = compute_daily_location_features(
        assignments, supported_duration_ms=sum(support.values())
    )
    away = compute_home_away_location_entropy(assignments, **asked)
    of_eligible = assignments.loc[assignments["date"].astype(str).isin(eligible)]
    eligible_ms = sum(support[d] for d in eligible)
    e_total = compute_daily_location_features(
        of_eligible, supported_duration_ms=eligible_ms
    )
    e_away = compute_home_away_location_entropy(of_eligible, **asked)

    number = pd.to_numeric(places["place_candidate_id"], errors="coerce")
    seen = pd.to_numeric(assignments["place_candidate_id"], errors="coerce")
    own = places.loc[number.isin(seen.dropna().unique())]
    from_home = np.nan
    if home["home_status"] == HOME_KNOWN and not own.empty:
        at_home = places.loc[number.eq(home["home_place_candidate_id"])]
        from_home = max_distance_from_home_m(
            pd.concat([own, at_home]), home["home_place_candidate_id"]
        )
    n_places = n_transitions = np.nan
    if not assignments.empty:
        visits = build_place_visits(
            assignments, min_endpoint_dwell_ms=min_endpoint_dwell_ms
        )
        n_places = n_significant_places(visits)
        n_transitions = n_significant_transitions(visits)
    return {
        "pooled_location_entropy_nats": total["location_entropy_nats"],
        "pooled_away_location_entropy_nats": away["away_location_entropy_nats"],
        "pooled_home_stationary_fraction": away["home_stationary_fraction"],
        "pooled_geographic_diameter_m": max_place_diameter_m(own),
        "pooled_max_distance_from_home_m": from_home,
        "pooled_n_significant_places": n_places,
        "pooled_n_significant_transitions": n_transitions,
        "pooled_away_place_count": away["away_place_count"],
        "pooled_away_effective_number_places": away["away_effective_number_places"],
        "pooled_entropy_decomposition_residual": away["entropy_decomposition_residual"],
        "pooled_away_location_entropy_status": away["away_location_entropy_status"],
        "pooled_place_time_fraction": total["place_time_fraction_of_supported"],
        **home_facts(home),
        "pooled_eligible_days": len(eligible),
        "pooled_eligible_supported_duration_ms": eligible_ms,
        "pooled_eligible_location_entropy_nats": e_total["location_entropy_nats"],
        "pooled_eligible_place_count": e_total["n_observed_places"],
        "pooled_eligible_effective_number_places": e_total["effective_number_places"],
        "pooled_eligible_away_place_count": e_away["away_place_count"],
        "pooled_eligible_away_effective_number_places": e_away[
            "away_effective_number_places"
        ],
        "pooled_eligible_entropy_decomposition_residual": e_away[
            "entropy_decomposition_residual"
        ],
        "pooled_eligible_away_location_entropy_nats": e_away[
            "away_location_entropy_nats"
        ],
        "pooled_eligible_home_stationary_fraction": e_away["home_stationary_fraction"],
        "pooled_eligible_away_entropy_status": e_away["away_location_entropy_status"],
        "pooled_eligible_place_time_fraction": e_total[
            "place_time_fraction_of_supported"
        ],
    }


def home_facts(home: Mapping) -> dict:
    """What every row says about the home of the reference."""
    return {
        "shared_home_status": home["home_status"],
        "shared_home_place_candidate_id": home["home_place_candidate_id"],
        "shared_home_confidence": home.get("home_confidence", np.nan),
        "shared_place_reference_scope": "retrospective_union_of_configured_raw_sources",
    }


# One row for each window --------------------------------------------------------------

WINDOW_KEYS = [
    "clinical_window_id",
    "participant_id",
    "mindlamp_uid",
    "cohort",
    "assessment_date",
]
_USABLE = [
    "location_entropy_nats",
    "effective_number_places",
    "dominant_place_fraction",
]
_MEAN_AND_MEDIAN = (
    ("location_entropy", "", "location_entropy_nats"),
    ("effective_places", "", "effective_number_places"),
    ("dominant_place_fraction", "", "dominant_place_fraction"),
    ("observed_places", "", "n_observed_places"),
    ("displacement_distance", "_m", "supported_displacement_distance_m"),
    ("radius_of_gyration", "_m", "supported_radius_of_gyration_m"),
)
_SUMMED = {
    "trip_count_obs_weekly": "trip_count_obs",
    "trip_path_length_obs_weekly_m": "trip_path_length_obs_m",
    "trip_path_raw_obs_weekly_m": "trip_path_raw_obs_m",
    "trip_displacement_obs_weekly_m": "trip_displacement_obs_m",
}


def day_is_usable(days: pd.DataFrame) -> pd.Series:
    """Whether a day has the place figures that make it usable."""
    return days[_USABLE].notna().all(axis=1)


def weekly_table(days: pd.DataFrame, pooled: pd.DataFrame) -> pd.DataFrame:
    """One row for each window, from its days and its pooled figures.

    Means and medians give every day with a value the same weight, whatever its
    supported time. Sums need one value; a window without one has none.

    Args:
        days: Rows of windows and dates, with ``feature_day_usable``.
        pooled: :func:`pooled_window` with ``clinical_window_id``.
    """
    figures = {
        "requested_days": ("date", "size"),
        "days_with_raw": ("has_raw_gps", "sum"),
        "usable_feature_days": ("feature_day_usable", "sum"),
        "mean_supported_fraction": ("supported_fraction_of_day", "mean"),
        "median_supported_fraction": ("supported_fraction_of_day", "median"),
    }
    for name, unit, column in _MEAN_AND_MEDIAN:
        for figure in ("mean", "median"):
            figures[f"{name}_{figure}{unit}"] = (column, figure)
    weekly = days.groupby(WINDOW_KEYS, as_index=False).agg(**figures)
    summed = days.groupby("clinical_window_id", as_index=False).agg(
        **{
            name: (column, lambda x: x.sum(min_count=1))
            for name, column in _SUMMED.items()
        },
        trip_days_with_estimates=("trip_path_length_obs_m", "count"),
        trip_smoothing_coverage_mean=("trip_smoothing_coverage", "mean"),
    )
    for more in (pooled, summed):
        weekly = weekly.merge(
            more, on="clinical_window_id", how="left", validate="one_to_one"
        )
    return weekly
