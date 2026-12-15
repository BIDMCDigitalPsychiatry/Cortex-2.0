import numpy as np
import pandas as pd
import pytest

from cortex2_engine.features.gps_intervals import build_gps_intervals
from cortex2_engine.features.gps_outlier_handling import GPSOutlierConfig
from cortex2_engine.features.gps_pipeline_qc import (
    GPSQCConfig,
    annotate_gps_fixes,
    clean_gps_fixes,
)


def fixes(rows):
    return pd.DataFrame(
        rows, columns=["timestamp", "latitude", "longitude", "accuracy"]
    )


def legacy_clean(f, config=GPSQCConfig()):
    """Pre-annotation clean_gps_fixes, kept as the parity reference."""
    required = ["timestamp", "latitude", "longitude", "accuracy"]
    f = f.copy()
    for c in required:
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f = f.dropna(subset=required)
    f = f.loc[
        f.latitude.between(-90, 90)
        & f.longitude.between(-180, 180)
        & (f.accuracy > 0)
    ]
    if config.max_accuracy_m is not None:
        f = f.loc[f.accuracy <= config.max_accuracy_m]
    return (
        f.sort_values("timestamp", kind="mergesort")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )


def test_reasons_first_failure_wins():
    f = fixes([
        [1, 0.0, 0.0, 5.0],        # kept
        [2, np.nan, 0.0, -1.0],    # missing beats nonpositive accuracy
        [3, 91.0, 0.0, 5.0],       # invalid lat
        [4, 0.0, 181.0, 5.0],      # invalid lon
        [5, 0.0, 0.0, 0.0],        # nonpositive accuracy
        [6, 0.0, 0.0, 500.0],      # above max
        [1, 0.0, 0.0, 5.0],        # duplicate of row 0
    ])
    a = annotate_gps_fixes(f, GPSQCConfig(max_accuracy_m=100))
    assert a.qc_reason.tolist() == [
        "kept", "missing_field", "invalid_lat_lon", "invalid_lat_lon",
        "nonpositive_accuracy", "accuracy_above_max", "duplicate_timestamp",
    ]
    assert a.qc_keep.tolist() == [True] + [False] * 6


def test_boundary_coordinates_kept():
    f = fixes([[1, 90.0, 180.0, 5.0], [2, -90.0, -180.0, 5.0]])
    assert annotate_gps_fixes(f).qc_keep.all()


def test_non_numeric_is_missing_field():
    f = fixes([[1, "x", 0.0, 5.0]])
    assert annotate_gps_fixes(f).qc_reason.iloc[0] == "missing_field"


def test_duplicate_judged_only_among_valid_fixes():
    f = fixes([[1, 0.0, 0.0, -1.0], [1, 0.0, 0.0, 5.0]])
    a = annotate_gps_fixes(f)
    assert a.qc_reason.tolist() == ["nonpositive_accuracy", "kept"]


def test_annotate_preserves_rows_order_and_index():
    f = fixes([[3, 0.0, 0.0, 5.0], [1, 0.0, 0.0, -1.0]])
    f.index = [10, 20]
    a = annotate_gps_fixes(f)
    assert list(a.index) == [10, 20]
    assert a.timestamp.tolist() == [3, 1]


def test_duplicate_index_labels():
    f = pd.concat([
        fixes([[1, 0.0, 0.0, 5.0], [2, 0.0, 0.0, 5.0]]),
        fixes([[2, 1.0, 1.0, 5.0], [3, 1.0, 1.0, 5.0]]),
    ])
    out = clean_gps_fixes(f)
    assert out.timestamp.tolist() == [1, 2, 3]
    assert out.latitude.tolist() == [0.0, 0.0, 1.0]


def test_missing_column_raises():
    with pytest.raises(ValueError, match="Missing GPS fields"):
        annotate_gps_fixes(fixes([[1, 0.0, 0.0, 5.0]]).drop(columns="accuracy"))


@pytest.mark.parametrize("col", ["qc_keep", "qc_reason"])
def test_already_annotated_raises(col):
    f = fixes([[1, 0.0, 0.0, 5.0]])
    f[col] = None
    with pytest.raises(ValueError, match="already annotated"):
        annotate_gps_fixes(f)


def test_empty_input():
    assert clean_gps_fixes(fixes([])).empty


def test_clean_sorts_drops_qc_columns_and_keeps_extras():
    f = fixes([[2, 0.0, 0.0, 5.0], [1, 0.0, 0.0, 5.0]])
    f["extra"] = ["b", "a"]
    out = clean_gps_fixes(f)
    assert out.timestamp.tolist() == [1, 2]
    assert out.extra.tolist() == ["a", "b"]
    assert "qc_keep" not in out and "qc_reason" not in out
    assert list(out.index) == [0, 1]


@pytest.mark.parametrize("max_acc", [None, 100.0])
def test_clean_matches_legacy_on_random_frames(max_acc):
    rng = np.random.default_rng(0)
    config = GPSQCConfig(max_accuracy_m=max_acc)
    for _ in range(200):
        n = int(rng.integers(0, 30))
        ts = rng.integers(0, 15, n).astype(object)
        ts[rng.random(n) < 0.1] = np.nan
        f = pd.DataFrame({
            "timestamp": ts,
            "latitude": rng.choice([0.0, 45.0, 90.0, 91.0, np.nan, "x"], n),
            "longitude": rng.choice([0.0, 180.0, -181.0, np.nan], n),
            "accuracy": rng.choice([5.0, 0.0, -1.0, 500.0, np.nan], n),
            "extra": np.arange(n),
        })
        pd.testing.assert_frame_equal(
            clean_gps_fixes(f, config), legacy_clean(f, config)
        )


def test_build_gps_intervals_drops_nothing_after_cleaning():
    f = clean_gps_fixes(fixes([
        [0, 0.0, 0.0, 5.0], [0, 0.0, 0.0, 5.0],
        [30_000, 0.0, 0.001, 5.0], [90_000, np.nan, 0.0, 5.0],
        [120_000, 0.0, 0.002, 5.0],
    ]))
    edges = build_gps_intervals(
        f, window_start_ms=0, window_end_ms=200_000, max_gap_ms=60_000
    )
    assert len(edges) == len(f) - 1


# ---------------------------------------------------------------- fly-out integration

OUTLIERS_ON = GPSQCConfig(outliers=GPSOutlierConfig(max_flyout_speed_kmh=250))
HOME, FAR = 42.0, 42.05   # FAR is ~5.6 km north


def test_flyout_detected_in_unsorted_input_keeps_order_and_index():
    f = fixes([
        [60_000, HOME, 0.0, 10.0],
        [0, HOME, 0.0, 10.0],
        [30_000, FAR, 0.0, 10.0],     # spike
        [90_000, HOME, 0.0, 10.0],
    ])
    f.index = [5, 5, 6, 7]            # repeated labels too
    a = annotate_gps_fixes(f, OUTLIERS_ON)
    assert list(a.index) == [5, 5, 6, 7]
    assert a.qc_reason.tolist() == ["kept", "kept", "flyout", "kept"]
    assert clean_gps_fixes(f, OUTLIERS_ON).timestamp.tolist() == [0, 60_000, 90_000]


def test_earlier_reason_wins_and_flyout_found_among_remaining():
    f = fixes([
        [0, HOME, 0.0, 10.0],
        [30_000, FAR, 0.0, 10.0],     # spike
        [45_000, HOME, 0.0, 0.0],     # invalid accuracy, removed first
        [60_000, HOME, 0.0, 10.0],
    ])
    assert annotate_gps_fixes(f, OUTLIERS_ON).qc_reason.tolist() == [
        "kept", "flyout", "nonpositive_accuracy", "kept",
    ]


def test_flyout_off_by_default():
    f = fixes([[0, HOME, 0.0, 10.0], [30_000, FAR, 0.0, 10.0], [60_000, HOME, 0.0, 10.0]])
    assert annotate_gps_fixes(f).qc_keep.all()


def test_flyout_with_everything_removed():
    f = fixes([[0, np.nan, 0.0, 10.0], [1, 0.0, 0.0, -1.0]])
    assert not annotate_gps_fixes(f, OUTLIERS_ON).qc_keep.any()
