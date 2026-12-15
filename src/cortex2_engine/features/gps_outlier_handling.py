"""
Plan:

1. Define statuses of each outlier detection type
2. Define a GPSOutlierConfig dataclass to hold config params
3. Top -> Down functions:
  a. Detect outliers function [(fixes, config) -> DF with outliers flagged]
  b. Interval definition function (imports combined)
  c. Lift interval-level labels to fix-level
     (one label per interval -> two labels per fix)
  d. Snap back detection (A congruent to C)
  e. Find flyouts (some output should define ambiguous/unresolved)
4. Back up with literature
5. Define tests
6. Implement into annotation funtion in GPS QC pipeline
"""

from dataclasses import dataclass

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
    max_flyout_duration_ms  | Time cutoff for flyout interval (MUST be
                            | >= 2 * GPSQCConfig.max_gap_ms)
    ----------------------------------------------------------------------

    Passed in from GPSQCConfig: max_gap_ms
    """
    max_flyout_speed_kmh: float = 1000.0
    snap_back_floor_m: float = 0.0
    max_flyout_duration_ms: int = 600_000