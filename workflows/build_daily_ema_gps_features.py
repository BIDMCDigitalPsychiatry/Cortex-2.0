"""Build daily Cortex 2.0 GPS features for the dates of the daily survey.

Options: ``--help``. The settings are in ``configs/gps/daily_ema_v1.yaml``, the work
is in ``cortex2_engine.quality.gps_study`` and the policies are described in
``docs/gps/README.md``.
"""

import sys

from cortex2_engine.quality.gps_cli import daily_main

if __name__ == "__main__":
    sys.exit(daily_main())
