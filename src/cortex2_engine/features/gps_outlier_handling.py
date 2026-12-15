"""
Plan:

1. Define statuses of each outlier detection type
2. Define a GPSOutlierConfig dataclass to hold config params
3. Top -> Down functions:
  a. Detect outliers function [(fixes, config) -> DF with outliers flagged]
  b. Define jumps and their speeds (one jump per fix pair)
  c. Define bad jumps under 2 conditions where BOTH hold
    c1. Accuracy is beyond limits AND
    c2. Speed is too fast
  d. Snap back detection (A congruent to C)
  e. Find flyouts (some output should define ambiguous/unresolved)
4. Back up with literature
5. Define tests
6. Implement into annotation funtion in GPS QC pipeline
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_008.8

REQUIRED_COLUMNS = ("timestamp", "latitude", "longitude", "accuracy")

OUTLIER_STATUS_NONE = "none"
OUTLIER_STATUS_FLYOUT = "flyout"
OUTLIER_STATUS_AMBIGUOUS = "ambiguous"

@dataclass(frozen=True)
class GPSOutlierConfig:
    """
    ----------------------------------------------------------------------
    Field                   | Purpose
    ----------------------------------------------------------------------
    max_flyout_speed_kmh    | Max speed cutoff for plausibility
                            | i.e. min speed for detecting outlier spike
    snap_back_floor_m       | Allowance for additional accuracy congruency
    max_flyout_duration_ms  | Time cutoff for flyout interval
    ----------------------------------------------------------------------
    """
    max_flyout_speed_kmh: float = 1000.0
    snap_back_floor_m: float = 0.0
    max_flyout_duration_ms: int = 600_000

    def __post_init__(self):
        if not (np.isfinite(self.max_flyout_speed_kmh) and self.max_flyout_speed_kmh > 0):
            raise ValueError(
                f"max_flyout_speed_kmh must be finite and > 0, got {self.max_flyout_speed_kmh}"
            )
        if not (np.isfinite(self.snap_back_floor_m) and self.snap_back_floor_m >= 0):
            raise ValueError(
                f"snap_back_floor_m must be finite and >= 0, got {self.snap_back_floor_m}"
            )
        if not (np.isfinite(self.max_flyout_duration_ms) and self.max_flyout_duration_ms > 0):
            raise ValueError(
                f"max_flyout_duration_ms must be finite and > 0, got {self.max_flyout_duration_ms}"
            )

def _haversine_m(lat1, lon1, lat2, lon2):
    """
    Lat/lon distances positionally relative to Earth's radius

    Returns:
     - great-circle (i.e. haversine) distance in meters
    """
    a = np.deg2rad(lat1)
    b = np.deg2rad(lat2)
    dlat = b - a
    dlon = np.deg2rad(lon2 - lon1)
    h = (
        np.sin(dlat / 2) ** 2
        + np.cos(a) * np.cos(b) * np.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0, 1)))

def _jumps(time, lat, lon):
    """
    Distance, time step, and speed for each pair of consecutive fixes

    NumPy runs through each jump i, computing haversine -> speed

    Returns:
     - dist_m: haversine distance in meters between 2 consecutive fixes
     - speed_kmh: speed in kmh between 2 consecutive fixes
    """
    time_diff_ms = np.diff(time)

    if np.any(time_diff_ms <= 0):
        raise ValueError("Timestamps must be strictly increasing")
    
    dist_m = _haversine_m(
        lat[:-1],
        lon[:-1],
        lat[1:],
        lon[1:],
    )

    speed_kmh = dist_m / (time_diff_ms / 1000.0) * 3.6

    return dist_m, speed_kmh

def _bad_jumps(speed_kmh, dist_m, accuracy, max_flyout_speed_kmh):
    """
    Flags jumps where BOTH of the following hold:
      1. dist_m[i] > accuracy[i] + accuracy[i+1]
      2. speed_kmh[i] > max_flyout_speed_kmh
    
    Returns:
     - bad: boolean array fixed to _jumps output
    """
    if len(dist_m) + 1 != len(accuracy):
        raise ValueError("Accuracy array must have one more value than distance array")
    
    combined_accuracy_m = accuracy[:-1] + accuracy[1:]

    # Bad conditionals
    bad_accuracy = dist_m > combined_accuracy_m
    bad_speed = speed_kmh > max_flyout_speed_kmh
    bad = bad_accuracy & bad_speed

    return bad

def _snap_back(lat, lon, accuracy, a, c, snap_back_floor_m):
    """
    Check that C returns around the fix location (i.e. it snapped back)

        A ---------> B ---------> C

    Where A->B and B->C are bad jumps, but A->C is a good jump (A≈C)

    'snap_back_floor_m' covers the optimistic report of real movement while
    the fly-out occured. This is the additional allowance A and C have for
    consistency during outliers:

        dist(A, C) <= accuracy[a] + accuracy[c] + snap_back_floor_m

    Returns:
     - True if C is consistent with A
     - Else, False
    """
    displacement_m = _haversine_m(lat[a], lon[a], lat[c], lon[c])
    total_limit_m = accuracy[a] + accuracy[c] + snap_back_floor_m
    snap = bool(displacement_m <= total_limit_m)

    return snap

def _find_flyouts(time, lat, lon, accuracy, bad, snap_back_floor_m, max_flyout_duration_ms):
    """
    Finds fly-outs within the fixes. These are runs of fixes that start
    at a good fix, A, and jump to a bad fix/outlier, B, and then snap back
    to a good fix, C, where A≈C.

    Guidelines:
     - Entry from any bad jump
     - Exit from the next bad jump that exhibits a snap back
     - Bad jumps within fly-out also allowed
     - Time is capped at time[C] - time[A] <= max_flyout_duration_ms
     - If there was a bad exit within the time cap but it did not snap back,
       then the fixes in the jump are labeled 'ambiguous' (downstream might
       not be treated as an outlier)
     - If there is no bad exit recorded in the time cap, then it is treated
       as a real relocation (i.e. gets status 'none')
     - Scanning resumes at C after fly-out recorded

    Returns:
     - flyouts: list of start/end flyout positions (inclusive)
     - ambiguous: list of start/end ambiguous positions (inclusive)
    """
    n_jumps = len(bad)
    flyouts = []
    ambiguous = []

    # i = entry candidate
    # j = exit candidate
    i = 0
    while i < n_jumps:
        if not bad[i]:
            i += 1
            continue

        a = i
        first_exit = None
        exit_snap_found = False

        # Look for an exit
        for j in range(i+1, n_jumps):
            c = j + 1

            # Time constraint
            if time[c] - time[a] > max_flyout_duration_ms:
                break

            # Must be bad jump
            if not bad[j]:
                continue

            if first_exit is None:
                first_exit = j

            # Record fly-out if snapback occurred
            if _snap_back(lat, lon, accuracy, a, c, snap_back_floor_m):
                # Record first points AFTER A and BEFORE C
                flyouts.append((a + 1, c - 1))
                i = c
                exit_snap_found = True
                break

        # When no exit snaps back
        # (i.e. time cap was hit, or no jumps left)
        if not exit_snap_found:
            if first_exit is not None:
                # Ambiguous when exit found but A≈C did not hold
                ambiguous.append((a + 1, first_exit))
            i += 1

    return flyouts, ambiguous

def detect_gps_outliers(fixes, config: GPSOutlierConfig = GPSOutlierConfig()):
    """
    Labels each fix as a fly-out, ambiguous, or neither. Expects
    clean fixes from gps_pipeline_qc.py (upstream cleaning).

    Steps:
     1. Compute all jumps
     2. Find which are bad jumps
     3. Using bad jumps, identify fly-outs by determining if the
        jumps followed a snap-back pattern
     4. If there are bad jump sequences that are not considered
        a snap-back (A≉C), labeled as ambiguous
    
    Returns:
     - outlier_fixes: DataFrame indexed with 'fixes'
    """
    missing = set(REQUIRED_COLUMNS) - set(fixes.columns)

    if missing:
        raise ValueError(f"Missing GPS fields: {sorted(missing)}")
    
    time = fixes["timestamp"].to_numpy(dtype=float)
    lat = fixes["latitude"].to_numpy(dtype=float)
    lon = fixes["longitude"].to_numpy(dtype=float)
    accuracy = fixes["accuracy"].to_numpy(dtype=float)

    max_flyout_speed_kmh = config.max_flyout_speed_kmh
    snap_back_floor_m = config.snap_back_floor_m
    max_flyout_duration_ms = config.max_flyout_duration_ms

    status = np.full(len(fixes), OUTLIER_STATUS_NONE, dtype=object)

    if len(fixes) >= 3:
        dist_m, speed_kmh = _jumps(
            time,
            lat,
            lon,
        )
        bad = _bad_jumps(
            speed_kmh,
            dist_m,
            accuracy,
            max_flyout_speed_kmh,
        )
        flyouts, ambiguous = _find_flyouts(
            time,
            lat,
            lon,
            accuracy,
            bad,
            snap_back_floor_m,
            max_flyout_duration_ms,
        )

        for start, end in ambiguous:
            status[start:end+1] = OUTLIER_STATUS_AMBIGUOUS

        for start, end in flyouts:
            status[start:end+1] = OUTLIER_STATUS_FLYOUT
    
    outlier_fixes = pd.DataFrame({"outlier_status": status}, index=fixes.index)

    return outlier_fixes