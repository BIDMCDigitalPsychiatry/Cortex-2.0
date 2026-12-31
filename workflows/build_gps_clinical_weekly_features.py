"""Build Cortex 2.0 GPS features for the 7-day clinical windows.

Options: ``--help``. The settings are in ``configs/gps/clinical_weekly_v1.yaml``,
the work is in ``cortex2_engine.quality.gps_study`` and the policies are described
in ``docs/gps/README.md``.
"""

import sys

from cortex2_engine.quality.gps_cli import weekly_main

if __name__ == "__main__":
    sys.exit(weekly_main())
