"""Shared Cortex-2.0 point-level GPS quality control."""
from dataclasses import dataclass
from cortex2_engine.features.gps_outlier_handling import (
    GPSOutlierConfig,
    detect_gps_outliers,
    OUTLIER_STATUS_FLYOUT
)
import numpy as np
import pandas as pd

# Reason codes for kept/removed GPS fixes
QC_REASON_KEPT = "kept"
QC_REASON_MISSING_FIELD = "missing_field"
QC_REASON_INVALID_LAT_LON = "invalid_lat_lon"
QC_REASON_NONPOSITIVE_ACCURACY = "nonpositive_accuracy"
QC_REASON_ACCURACY_ABOVE_MAX = "accuracy_above_max"
QC_REASON_DUPLICATE_TIMESTAMP = "duplicate_timestamp"
QC_REASON_FLYOUT = "flyout"

QC_REASON_ORDER = (
    QC_REASON_MISSING_FIELD,
    QC_REASON_INVALID_LAT_LON,
    QC_REASON_NONPOSITIVE_ACCURACY,
    QC_REASON_ACCURACY_ABOVE_MAX,
    QC_REASON_DUPLICATE_TIMESTAMP,
    QC_REASON_FLYOUT,
)

REQUIRED_COLUMNS = (
    "timestamp",
    "latitude",
    "longitude",
    "accuracy",
)

@dataclass(frozen=True)
class GPSQCConfig:
    max_accuracy_m: float | None = None
    max_speed_kmh: float = 1000.0
    max_gap_ms: int = 60_000
    min_coverage_fraction: float | None = None
    outliers: GPSOutlierConfig | None = None

def annotate_gps_fixes(fixes, config: GPSQCConfig = GPSQCConfig()):
    """
    Classifies every GPS fix as either kept or removed based
    on the quality control criteria defined in the config. For removed
    fixes, the reason for the classification is also provided in the
    following order:


    1. "missing_field"
    2. "invalid_lat_lon"
    3. "nonpositive_accuracy"
    4. "accuracy_above_max"
    5. "duplicate_timestamp"
    6. "flyout" (only when config.outliers is set)

    Adds columns "qc_reason" and "qc_keep"
    """
    missing = set(REQUIRED_COLUMNS) - set(fixes.columns)

    if missing:
        raise ValueError(f"Missing GPS fields: {sorted(missing)}")

    if {"qc_keep", "qc_reason"} & set(fixes.columns):
        raise ValueError("Input fixes already annotated")

    f = fixes.copy()

    # Numeric conversion and NaN handling
    for col in REQUIRED_COLUMNS:
        f[col] = pd.to_numeric(f[col], errors="coerce")

    # Track reasons positionally
    reasons = np.full(len(f), QC_REASON_KEPT, dtype=object)

    def mark_reason(condition, reason):
        condition = np.asarray(condition, dtype=bool)
        reasons[condition & (reasons == QC_REASON_KEPT)] = reason

    # Missing
    mark_reason(f[list(REQUIRED_COLUMNS)].isna().any(axis=1), QC_REASON_MISSING_FIELD)

    # Invalid latitude/longitude
    mark_reason(~(f.latitude.between(-90, 90) & f.longitude.between(-180, 180)), QC_REASON_INVALID_LAT_LON)

    # Non-positive accuracy
    mark_reason(~(f.accuracy > 0), QC_REASON_NONPOSITIVE_ACCURACY)

    # Accuracy above max
    if config.max_accuracy_m is not None:
        mark_reason(~(f.accuracy <= config.max_accuracy_m), QC_REASON_ACCURACY_ABOVE_MAX)

    # Duplicate timestamps, among fixes still kept
    remaining = np.flatnonzero(reasons == QC_REASON_KEPT)
    duplicates = np.zeros(len(f), dtype=bool)
    duplicates[remaining] = (
        pd.Series(f["timestamp"].to_numpy()[remaining])
        .duplicated(keep="first")
        .to_numpy()
    )
    mark_reason(duplicates, QC_REASON_DUPLICATE_TIMESTAMP)

    # Fly-out/outlier detection, among fixes still kept
    remaining = np.flatnonzero(reasons == QC_REASON_KEPT)
    if config.outliers is not None:
        order = np.argsort(
            f["timestamp"].to_numpy()[remaining],
            kind="mergesort"
        )
        sorted_positions = remaining[order]
        kept_fixes = f.iloc[sorted_positions].reset_index(drop=True)

        outlier_fixes = detect_gps_outliers(
            kept_fixes,
            config.outliers
        )["outlier_status"].to_numpy()

        # Map back to positions
        flyout = np.zeros(len(f), dtype=bool)
        flyout[sorted_positions[outlier_fixes == OUTLIER_STATUS_FLYOUT]] = True
        mark_reason(flyout, QC_REASON_FLYOUT)

    f["qc_reason"] = reasons
    f["qc_keep"] = reasons == QC_REASON_KEPT

    return f

def clean_gps_fixes(fixes, config: GPSQCConfig = GPSQCConfig()):
    """
    Wrapper for annotate_gps_fixes that returns only the supported fixes.
    """
    annotated = annotate_gps_fixes(fixes, config=config)

    return (
        annotated.loc[annotated.qc_keep]
        .drop(columns=["qc_reason", "qc_keep"])
        .sort_values("timestamp", kind="mergesort")
        .reset_index(drop=True)
    )