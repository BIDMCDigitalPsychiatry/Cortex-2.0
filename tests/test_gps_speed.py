import numpy as np
import pandas as pd
import pytest

from cortex2_engine.features.gps_intervals import build_gps_intervals
from cortex2_engine.features.gps_pipeline_qc import clean_gps_fixes
from cortex2_engine.features.gps_spatial_semantics import (
    SPATIAL_STATUS_ACCURACY_OVERLAP,
    SPATIAL_STATUS_DISPLACEMENT_EXCEEDS_ACCURACY,
    SPATIAL_STATUS_TEMPORAL_GAP,
    add_gps_spatial_semantics,
)
from cortex2_engine.features.gps_speed import (
    classify_edge_motion,
    compute_gps_speed_features,
)
from cortex2_engine.features.gps_trajectory_plausibility import (
    TRAJECTORY_STATUS_IMPLAUSIBLE_SPEED,
    TRAJECTORY_STATUS_NOT_DISPLACEMENT,
    TRAJECTORY_STATUS_PLAUSIBLE_DISPLACEMENT,
    add_gps_trajectory_plausibility,
)

MIN = 60_000


def _edges(rows):
    """rows: (duration_min, distance_m, kind); edges are back to back from t=0."""
    out, t = [], 0
    for minutes, distance, kind in rows:
        spatial = {
            "gap": SPATIAL_STATUS_TEMPORAL_GAP,
            "still": SPATIAL_STATUS_ACCURACY_OVERLAP,
            "jitter": SPATIAL_STATUS_ACCURACY_OVERLAP,
            "move": SPATIAL_STATUS_DISPLACEMENT_EXCEEDS_ACCURACY,
            "jump": SPATIAL_STATUS_DISPLACEMENT_EXCEEDS_ACCURACY,
        }[kind]
        status = {
            "move": TRAJECTORY_STATUS_PLAUSIBLE_DISPLACEMENT,
            "jump": TRAJECTORY_STATUS_IMPLAUSIBLE_SPEED,
        }.get(kind, TRAJECTORY_STATUS_NOT_DISPLACEMENT)
        d = int(minutes * MIN)
        out.append({
            "start_ms": t, "end_ms": t + d, "duration_ms": d,
            "distance_m": float(distance), "supported": kind != "gap",
            "spatial_status": spatial, "trajectory_status": status,
            "involves_imputation": False,
        })
        t += d
    return pd.DataFrame(out)


def _trips(*spans_min):
    return pd.DataFrame({
        "trip_id": range(len(spans_min)),
        "trip_start_ms": [s * MIN for s, _ in spans_min],
        "trip_end_ms": [e * MIN for _, e in spans_min],
    })


def test_moving_requires_displacement_beyond_accuracy():
    # Jitter: 20 m in 1 min is 1.2 km/h but within GPS accuracy, so not moving.
    edges = _edges([(1, 0, "still"), (1, 20, "jitter"), (1, 1_000, "move")])
    out = classify_edge_motion(edges)
    assert out["speed_usable"].tolist() == [True, True, True]
    assert out["speed_kmh"].tolist() == pytest.approx([0.0, 1.2, 60.0])
    assert out["is_moving"].tolist() == [False, False, True]


def test_gaps_jumps_and_imputed_edges_are_not_usable():
    edges = _edges([
        (120, 50_000, "gap"),    # unsupported: must not look like slow travel
        (1, 1_000_000, "jump"),  # implausible speed
        (10, 5_000, "move"),     # imputed below
    ])
    edges.loc[2, "involves_imputation"] = True
    out = classify_edge_motion(edges)
    assert not out["speed_usable"].any()
    assert not out["is_moving"].any()
    assert out["speed_kmh"].isna().all()


def test_per_trip_speeds():
    edges = _edges([
        (10, 0, "still"),      # 0-10 min: at origin
        (20, 20_000, "move"),  # 10-30: 60 km/h
        (10, 0, "still"),      # 30-40: stop inside the trip
        (10, 5_000, "move"),   # 40-50: 30 km/h
        (60, 0, "gap"),        # 50-110: no data
        (10, 0, "still"),      # 110-120
    ])
    trips = _trips((10, 50), (50, 110))
    trips["trip_observation_status"] = ["observed_trip", "unsupported_transition"]
    f, t = compute_gps_speed_features(edges, trips)

    first = t.iloc[0]
    assert first["trip_observation_status"] == "observed_trip"
    assert first["n_usable_edges"] == 3
    assert first["n_moving_edges"] == 2
    assert first["observed_duration_s"] == pytest.approx(40 * 60)
    assert first["moving_duration_s"] == pytest.approx(30 * 60)
    assert first["observed_fraction"] == pytest.approx(1.0)
    assert first["moving_fraction"] == pytest.approx(0.75)
    assert first["mean_speed_kmh"] == pytest.approx(25.0 / (40 / 60))

    gap = t.iloc[1]
    assert gap["n_usable_edges"] == 0
    assert gap["observed_duration_s"] == 0
    assert np.isnan(gap["mean_speed_kmh"])

    assert f["speed_n_trips"] == 2
    assert f["speed_n_trips_with_speed"] == 1


def test_summary_ignores_edges_outside_trips():
    edges = _edges([
        (60, 0, "still"),       # 0-60: at home, not a trip
        (30, 30_000, "move"),   # 60-90: trip, 60 km/h
        (60, 500, "jitter"),    # 90-150: at destination, not a trip
    ])
    f, _ = compute_gps_speed_features(edges, _trips((60, 90)))
    assert f["speed_n_usable_edges"] == 1
    assert f["speed_n_moving_edges"] == 1
    assert f["speed_observed_duration_s"] == pytest.approx(30 * 60)
    assert f["speed_moving_duration_s"] == pytest.approx(30 * 60)
    assert f["speed_moving_time_fraction"] == pytest.approx(1.0)
    assert f["speed_trip_mean_kmh"] == pytest.approx(60.0)


def test_trip_mean_is_weighted_by_observed_time():
    # A 30 min trip at 30 km/h and a 1 min artifact trip at 600 km/h.
    edges = _edges([(30, 15_000, "move"), (10, 0, "still"), (1, 10_000, "move")])
    f, t = compute_gps_speed_features(edges, _trips((0, 30), (40, 41)))
    assert t["mean_speed_kmh"].tolist() == pytest.approx([30.0, 600.0])
    assert f["speed_trip_mean_kmh"] == pytest.approx(25_000 / 31 * 60 / 1000)


def test_no_trips_gives_empty_table():
    f, t = compute_gps_speed_features(_edges([(10, 1_000, "move")]), None)
    assert t.empty
    assert f["speed_n_trips"] == 0
    assert f["speed_n_usable_edges"] == 0
    assert np.isnan(f["speed_moving_time_fraction"])
    assert np.isnan(f["speed_trip_mean_kmh"])
    assert np.isnan(f["speed_trip_smoothed_mean_kmh"])


def test_overlapping_edges_rejected():
    edges = pd.concat([_edges([(10, 0, "still")]), _edges([(5, 0, "still")])])
    with pytest.raises(ValueError, match="overlap"):
        compute_gps_speed_features(edges, _trips((0, 10)))


def test_missing_columns_rejected():
    with pytest.raises(ValueError, match="missing"):
        compute_gps_speed_features(pd.DataFrame({"start_ms": [0]}), _trips((0, 1)))


def test_end_to_end_from_raw_fixes():
    # Fixes every 60 s: 5 min still, 5 min moving north ~1 km/min, 5 min still.
    deg_per_km = 1 / 111.195
    lat = (
        [42.0] * 6
        + [42.0 + deg_per_km * k for k in range(1, 6)]
        + [42.0 + deg_per_km * 5] * 5
    )
    fixes = pd.DataFrame({
        "timestamp": [i * MIN for i in range(len(lat))],
        "latitude": lat,
        "longitude": [-71.0] * len(lat),
        "accuracy": [10.0] * len(lat),
    })
    intervals = build_gps_intervals(
        clean_gps_fixes(fixes),
        window_start_ms=0,
        window_end_ms=len(lat) * MIN,
        max_gap_ms=2 * MIN,
    )
    traj = add_gps_trajectory_plausibility(add_gps_spatial_semantics(intervals))
    f, t = compute_gps_speed_features(traj, _trips((5, 10)))
    assert f["speed_n_moving_edges"] == 5
    assert f["speed_moving_time_fraction"] == pytest.approx(1.0)
    assert t.loc[0, "mean_speed_kmh"] == pytest.approx(60.0, rel=1e-3)
    assert t.loc[0, "smoothed_speed_kmh"] == pytest.approx(60.0, rel=0.02)


def _trajectory_from_fixes(fixes, end_ms):
    intervals = build_gps_intervals(
        clean_gps_fixes(fixes), window_start_ms=0, window_end_ms=end_ms, max_gap_ms=MIN
    )
    return add_gps_trajectory_plausibility(add_gps_spatial_semantics(intervals))


def test_smoothed_speed_removes_jitter_on_slow_dense_trip():
    # 10 min walk north at 1.4 m/s (5.04 km/h), one fix per second, 3 m jitter.
    rng = np.random.default_rng(0)
    n = 600
    noise = rng.normal(0, 3, (n, 2))
    fixes = pd.DataFrame({
        "timestamp": np.arange(n) * 1000,
        "latitude": 42 + (1.4 * np.arange(n) + noise[:, 1]) / 111_195.0,
        "longitude": -71 + noise[:, 0] / (111_195.0 * np.cos(np.deg2rad(42))),
        "accuracy": 10.0,
    })
    traj = _trajectory_from_fixes(fixes, n * 1000)
    f, t = compute_gps_speed_features(traj, pd.DataFrame({"trip_start_ms": [0], "trip_end_ms": [n * 1000]}))
    assert t.loc[0, "mean_speed_kmh"] > 2 * 5.04  # raw distance counts the jitter
    assert t.loc[0, "smoothed_speed_kmh"] == pytest.approx(5.04, rel=0.1)
    assert t.loc[0, "smoothed_duration_s"] == pytest.approx(t.loc[0, "observed_duration_s"])
    assert f["speed_trip_smoothed_mean_kmh"] == pytest.approx(t.loc[0, "smoothed_speed_kmh"])


def test_smoothed_distance_from_trips_is_reused():
    edges = _edges([(10, 5_000, "move"), (10, 5_000, "move")])
    trips = _trips((0, 20))
    trips["path_distance_smooth_obs_m"] = [4_000.0]
    trips["smoothing_coverage_fraction"] = [0.5]  # only half the time was smoothable
    f, t = compute_gps_speed_features(edges, trips)
    assert t.loc[0, "smoothed_duration_s"] == pytest.approx(10 * 60)
    assert t.loc[0, "smoothed_speed_kmh"] == pytest.approx(24.0)
    assert f["speed_trip_smoothed_mean_kmh"] == pytest.approx(24.0)


def test_smoothed_speed_is_nan_when_nothing_can_be_smoothed():
    # Edge tables without coordinates or accuracy cannot be smoothed.
    f, t = compute_gps_speed_features(_edges([(10, 5_000, "move")]), _trips((0, 10)))
    assert t.loc[0, "mean_speed_kmh"] == pytest.approx(30.0)
    assert np.isnan(t.loc[0, "smoothed_speed_kmh"])
    assert t.loc[0, "smoothed_duration_s"] == 0
    assert np.isnan(f["speed_trip_smoothed_mean_kmh"])
