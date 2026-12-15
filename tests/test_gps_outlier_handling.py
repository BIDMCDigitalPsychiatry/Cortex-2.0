import numpy as np
import pandas as pd
import pytest

from cortex2_engine.features.gps_intervals import haversine_km
from cortex2_engine.features.gps_outlier_handling import (
    GPSOutlierConfig,
    _bad_jumps,
    _find_flyouts,
    _haversine_m,
    _jumps,
    _snap_back,
    detect_gps_outliers,
)

CONFIG = GPSOutlierConfig(max_flyout_speed_kmh=250)
HOME, FAR, OTHER = 42.0, 42.05, 42.08   # FAR/OTHER are ~5.6 / ~8.9 km north


def day(lats, step_ms=30_000, accuracy=10.0, index=None):
    n = len(lats)
    return pd.DataFrame(
        {
            "timestamp": np.arange(n) * step_ms,
            "latitude": lats,
            "longitude": 0.0,
            "accuracy": accuracy,
        },
        index=index,
    )


def status(fixes, config=CONFIG):
    return detect_gps_outliers(fixes, config).outlier_status.tolist()


# ---------------------------------------------------------------- config

@pytest.mark.parametrize("field, value", [
    ("max_flyout_speed_kmh", 0),
    ("max_flyout_speed_kmh", float("nan")),
    ("max_flyout_speed_kmh", float("inf")),
    ("snap_back_floor_m", -1),
    ("max_flyout_duration_ms", 0),
])
def test_config_rejects_invalid(field, value):
    with pytest.raises(ValueError, match=field):
        GPSOutlierConfig(**{field: value})


# ---------------------------------------------------------------- helpers

def test_haversine_matches_pipeline_distance():
    assert np.isclose(
        _haversine_m(42.0, -71.0, 42.01, -71.02) / 1000,
        haversine_km(42.0, -71.0, 42.01, -71.02),
    )


def test_jumps_distance_and_speed():
    dist_m, speed_kmh = _jumps(
        np.array([0.0, 60_000.0]), np.array([0.0, 0.0089932]), np.array([0.0, 0.0])
    )
    assert np.isclose(dist_m[0], 1000, atol=1)
    assert np.isclose(speed_kmh[0], 60, atol=0.1)


def test_jumps_requires_strictly_increasing_time():
    with pytest.raises(ValueError, match="strictly increasing"):
        _jumps(np.array([0.0, 0.0]), np.zeros(2), np.zeros(2))


def test_bad_jumps_needs_both_far_and_fast():
    dist_m = np.array([5000.0, 15.0, 5000.0, 20.0, 5000.0])
    speed_kmh = np.array([600.0, 600.0, 100.0, 600.0, 250.0])
    accuracy = np.full(6, 10.0)
    bad = _bad_jumps(speed_kmh, dist_m, accuracy, 250)
    # far+fast, within accuracy, too slow, exactly at accuracy, exactly at cutoff
    assert bad.tolist() == [True, False, False, False, False]


def test_bad_jumps_length_mismatch_raises():
    with pytest.raises(ValueError):
        _bad_jumps(np.ones(3), np.ones(3), np.ones(3), 250)


def test_snap_back_uses_accuracy_and_floor():
    lat = np.array([0.0, 1.0, 0.000225])   # A to C is ~25 m
    lon = np.zeros(3)
    acc = np.full(3, 10.0)
    assert not _snap_back(lat, lon, acc, 0, 2, 0.0)    # 25 m > 20 m
    assert _snap_back(lat, lon, acc, 0, 2, 10.0)       # 25 m <= 30 m


# ---------------------------------------------------------------- _find_flyouts

def find(lats, bad, step_ms=30_000):
    n = len(lats)
    return _find_flyouts(
        np.arange(n) * float(step_ms), np.array(lats, float), np.zeros(n),
        np.full(n, 10.0), np.array(bad), 0.0, 600_000,
    )


@pytest.mark.parametrize("lats, bad, expected", [
    ([HOME, FAR, HOME], [1, 1], ([(1, 1)], [])),                    # single spike
    ([HOME, FAR, FAR, FAR, HOME], [1, 0, 0, 1], ([(1, 3)], [])),    # clustered
    ([HOME, FAR, OTHER, HOME], [1, 1, 1], ([(1, 2)], [])),          # scattered
    ([HOME, FAR, FAR, FAR], [1, 0, 0], ([], [])),                   # real relocation
    ([HOME, FAR, OTHER, OTHER], [1, 1, 0], ([], [(1, 1)])),         # ambiguous
    ([HOME, FAR, HOME, FAR, HOME], [1, 1, 1, 1], ([(1, 1), (3, 3)], [])),  # back to back
    ([HOME, HOME, FAR], [0, 1], ([], [])),                          # bad jump at the end
])
def test_find_flyouts(lats, bad, expected):
    assert find(lats, bad) == expected


def test_find_flyouts_respects_time_cap():
    assert find([HOME, FAR, HOME], [1, 1], step_ms=1_800_000) == ([], [])


# ---------------------------------------------------------------- detect_gps_outliers

def test_detect_single_spike():
    assert status(day([HOME, HOME, FAR, HOME, HOME])) == [
        "none", "none", "flyout", "none", "none",
    ]


def test_detect_preserves_index():
    out = detect_gps_outliers(day([HOME, FAR, FAR, HOME], index=[10, 20, 30, 40]), CONFIG)
    assert list(out.index) == [10, 20, 30, 40]
    assert out.outlier_status.tolist() == ["none", "flyout", "flyout", "none"]


def test_detect_keeps_normal_drive():
    drive = day(np.linspace(42.0, 42.1, 8), step_ms=60_000)   # ~95 km/h
    assert set(status(drive)) == {"none"}


def test_detect_ambiguous_is_flagged_not_flyout():
    assert status(day([HOME, FAR, OTHER, OTHER])) == ["none", "ambiguous", "none", "none"]


def test_detect_short_and_empty_input():
    assert status(day([HOME, FAR])) == ["none", "none"]
    assert detect_gps_outliers(day([]), CONFIG).empty


def test_detect_missing_column_raises():
    with pytest.raises(ValueError, match="Missing GPS fields"):
        detect_gps_outliers(day([HOME, FAR, HOME]).drop(columns="accuracy"), CONFIG)


def test_detect_unsorted_raises():
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_gps_outliers(day([HOME, FAR, HOME]).iloc[::-1], CONFIG)


def test_detect_rerun_on_cleaned_output_finds_nothing():
    fixes = day([HOME, HOME, FAR, HOME, FAR, FAR, HOME, HOME])
    kept = fixes[detect_gps_outliers(fixes, CONFIG).outlier_status.ne("flyout")]
    assert set(status(kept.reset_index(drop=True))) == {"none"}
