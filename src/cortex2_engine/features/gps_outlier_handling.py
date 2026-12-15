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