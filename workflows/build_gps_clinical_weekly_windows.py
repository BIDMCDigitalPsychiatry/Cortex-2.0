"""Build 7-day GPS windows ending on weekly clinical assessments.

A window is the UTC date of an assessment and the six UTC dates before it.
Options: ``--help``. The work is in ``cortex2_engine.quality.gps_requests``.
"""

import sys

from cortex2_engine.quality.gps_cli import windows_main

if __name__ == "__main__":
    sys.exit(windows_main())
