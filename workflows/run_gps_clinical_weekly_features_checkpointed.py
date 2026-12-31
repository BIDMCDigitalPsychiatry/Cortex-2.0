"""Build the weekly GPS features and go on where an earlier run stopped.

The same command as ``build_gps_clinical_weekly_features.py``: every person's
finished stages are saved and reused while nothing they rest on has changed. The
study is replaced only when every person is complete; otherwise the exit code is 2
and the next run goes on. ``--participant`` runs one person, ``--check`` tests the
published study. Options: ``--help``.
"""

import sys

from cortex2_engine.quality.gps_cli import weekly_main

if __name__ == "__main__":
    sys.exit(weekly_main())
