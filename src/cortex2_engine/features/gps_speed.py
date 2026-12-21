"""Per-trip GPS speed features.

Inputs are a window's trajectory edge table (one row per interval between
consecutive cleaned fixes) and the trips for the same window. Build the
trajectory with ``clean_gps_fixes`` -> ``build_gps_intervals`` ->
``add_gps_spatial_semantics`` -> ``add_gps_trajectory_plausibility``, or take
``trajectory`` and ``trips`` from
``recompute_timeline(..., return_intermediates=True)``.

Only edges inside a trip are used. Unlike ``compute_literature_gps_features``,
speed is only taken from edges the pipeline trusts: temporally supported
(gap <= max_gap_ms), observed (not imputed), with a valid duration and not
flagged ``implausible_speed``. Gaps therefore never count as slow, stationary
samples. An edge counts as moving only when its displacement exceeds the
combined GPS accuracy of its endpoints, so jitter while still is not motion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cortex2_engine.features.gps_spatial_semantics import (
    SPATIAL_STATUS_DISPLACEMENT_EXCEEDS_ACCURACY,
)
from cortex2_engine.features.gps_trajectory_plausibility import (
    TRAJECTORY_STATUS_IMPLAUSIBLE_SPEED,
    TRAJECTORY_STATUS_INVALID_DURATION,
)

TRIP_ID_COLUMNS = (
    "trip_id",
    "trip_type",
    "trip_observation_status",
    "origin_place_candidate_id",
    "destination_place_candidate_id",
)


def classify_edge_motion(trajectory: pd.DataFrame) -> pd.DataFrame:
    """Add ``speed_usable``, ``speed_kmh`` and ``is_moving`` to each edge.

    ``speed_usable``: supported, observed, valid duration, plausible speed.
    ``speed_kmh``: distance / duration for usable edges, else NaN.
    ``is_moving``: usable and displaced beyond combined GPS accuracy.
    """

    required = {
        "start_ms",
        "end_ms",
        "duration_ms",
        "distance_m",
        "supported",
        "spatial_status",
        "trajectory_status",
    }
    missing = required - set(trajectory.columns)
    if missing:
        raise ValueError(
            "trajectory needs spatial semantics and plausibility columns; missing: "
            + ", ".join(sorted(missing))
        )

    out = trajectory.copy()
    duration_ms = pd.to_numeric(out["duration_ms"], errors="coerce")
    distance_m = pd.to_numeric(out["distance_m"], errors="coerce")

    usable = (
        out["supported"].fillna(False).astype(bool)
        & duration_ms.gt(0)
        & np.isfinite(distance_m)
        & distance_m.ge(0)
        & ~out["trajectory_status"].isin(
            [TRAJECTORY_STATUS_IMPLAUSIBLE_SPEED, TRAJECTORY_STATUS_INVALID_DURATION]
        )
    )
    if "involves_imputation" in out.columns:
        usable &= ~out["involves_imputation"].fillna(False).astype(bool)

    out["speed_usable"] = usable.astype(bool)
    out["speed_kmh"] = (distance_m / (duration_ms / 1000.0) * 3.6).where(usable)
    out["is_moving"] = usable & out["spatial_status"].eq(
        SPATIAL_STATUS_DISPLACEMENT_EXCEEDS_ACCURACY
    )
    return out


def _time_weighted_speed_kmh(distance_m, duration_s):
    distance_m = np.asarray(distance_m, dtype=float)
    duration_s = np.asarray(duration_s, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(duration_s > 0, distance_m / duration_s * 3.6, np.nan)


def _trip_speeds(edges: pd.DataFrame, trips: pd.DataFrame) -> pd.DataFrame:
    """Per-trip speed from the edges lying inside each trip's time span."""
    keep = [c for c in TRIP_ID_COLUMNS if c in trips.columns]
    rows = trips[keep + ["trip_start_ms", "trip_end_ms"]].copy().reset_index(drop=True)

    # Edges are consecutive and non-overlapping, so start and end are both
    # sorted; cumulative sums give each trip's totals in O(log n).
    e = edges.sort_values("start_ms", kind="mergesort")
    start = e["start_ms"].to_numpy(dtype=float)
    end = e["end_ms"].to_numpy(dtype=float)
    if len(end) > 1 and (np.diff(end) < 0).any():
        raise ValueError("trajectory edges overlap in time; pass one window's edges")
    usable = e["speed_usable"].to_numpy(dtype=float)
    moving = e["is_moving"].to_numpy(dtype=float)
    dur_s = (
        pd.to_numeric(e["duration_ms"], errors="coerce").fillna(0).to_numpy() / 1000.0
    )
    dist_m = pd.to_numeric(e["distance_m"], errors="coerce").fillna(0).to_numpy()

    def csum(values):
        return np.concatenate([[0.0], np.cumsum(values, dtype=float)])

    sums = {
        "n_usable_edges": csum(usable),
        "n_moving_edges": csum(moving),
        "observed_duration_s": csum(dur_s * usable),
        "moving_duration_s": csum(dur_s * moving),
        "observed_distance_m": csum(dist_m * usable),
        "moving_distance_m": csum(dist_m * moving),
    }

    ts = pd.to_numeric(rows["trip_start_ms"], errors="coerce").to_numpy(dtype=float)
    te = pd.to_numeric(rows["trip_end_ms"], errors="coerce").to_numpy(dtype=float)
    # Same membership rule as the Cortex trip builder:
    # edge.start >= trip_start and edge.end <= trip_end.
    i0 = np.searchsorted(start, ts, side="left")
    i1 = np.maximum(np.searchsorted(end, te, side="right"), i0)

    rows["elapsed_duration_s"] = (te - ts) / 1000.0
    for name, c in sums.items():
        rows[name] = c[i1] - c[i0]
    for name in ("n_usable_edges", "n_moving_edges"):
        rows[name] = rows[name].round().astype(int)

    with np.errstate(divide="ignore", invalid="ignore"):
        rows["observed_fraction"] = np.where(
            rows["elapsed_duration_s"] > 0,
            rows["observed_duration_s"] / rows["elapsed_duration_s"],
            np.nan,
        )
        rows["moving_fraction"] = np.where(
            rows["observed_duration_s"] > 0,
            rows["moving_duration_s"] / rows["observed_duration_s"],
            np.nan,
        )
    # Observed distance / observed time: stops inside the trip are included.
    rows["mean_speed_kmh"] = _time_weighted_speed_kmh(
        rows["observed_distance_m"], rows["observed_duration_s"]
    )
    return rows


def compute_gps_speed_features(
    trajectory: pd.DataFrame,
    trips: pd.DataFrame,
) -> tuple[dict, pd.DataFrame]:
    """Per-trip speed, and a summary over all trips in the window.

    Parameters
    ----------
    trajectory
        Trajectory edges for one analysis window (see module notes).
    trips
        Trips for the same window, with ``trip_start_ms`` and ``trip_end_ms``
        (e.g. ``build_observed_trips`` output, or
        ``recompute_timeline(..., return_intermediates=True)[1]["trips"]``).

    Returns
    -------
    features: dict
        Totals over edges inside trips (edges between trips are ignored):
        ``speed_n_trips``, ``speed_n_trips_with_speed`` (trips with any
        observed time), ``speed_n_usable_edges``, ``speed_n_moving_edges``,
        ``speed_observed_duration_s``, ``speed_moving_duration_s``,
        ``speed_moving_time_fraction`` (moving / observed time), and
        ``speed_trip_mean_kmh``: all trips' observed distance / observed time,
        so each trip counts by how long it was observed and second-long
        artifact trips barely move it.
    trip_speeds: DataFrame
        One row per trip: edge counts, observed and moving duration and
        distance, ``observed_fraction`` (observed / elapsed time),
        ``moving_fraction`` (moving / observed time) and ``mean_speed_kmh``
        (observed distance / observed time, stops included). Speeds are NaN
        when the trip has no observed time.
    """
    edges = classify_edge_motion(trajectory)

    if trips is None or trips.empty:
        trip_speeds = pd.DataFrame()
    else:
        missing = {"trip_start_ms", "trip_end_ms"} - set(trips.columns)
        if missing:
            raise ValueError("trips missing: " + ", ".join(sorted(missing)))
        trip_speeds = _trip_speeds(edges, trips)

    def total(column):
        return float(trip_speeds[column].sum()) if len(trip_speeds) else 0.0

    observed_s = total("observed_duration_s")
    moving_s = total("moving_duration_s")
    features = {
        "speed_n_trips": len(trip_speeds),
        "speed_n_trips_with_speed": int(trip_speeds["mean_speed_kmh"].notna().sum())
        if len(trip_speeds)
        else 0,
        "speed_n_usable_edges": int(total("n_usable_edges")),
        "speed_n_moving_edges": int(total("n_moving_edges")),
        "speed_observed_duration_s": observed_s,
        "speed_moving_duration_s": moving_s,
        "speed_moving_time_fraction": moving_s / observed_s if observed_s > 0 else np.nan,
        "speed_trip_mean_kmh": float(
            _time_weighted_speed_kmh(total("observed_distance_m"), observed_s)
        ),
    }
    return features, trip_speeds
