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