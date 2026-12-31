"""How far the measures of a study can be relied on, and on what recordings.

Published multimodal studies are the reference. Rows are taken away in memory and the
sensors' own workflows are run on the rest; nothing in the studies, their settings or
their rules is changed. ``docs/validation/README.md`` explains methods, study file,
tables and figures.
"""

from cortex2_engine.validation.config import ValidationStudy, load_validation_study
from cortex2_engine.validation.study import (
    check_validation,
    plan_validation,
    run_validation,
)
from cortex2_engine.validation.tables import read_table

__all__ = [
    "ValidationStudy",
    "check_validation",
    "load_validation_study",
    "plan_validation",
    "read_table",
    "run_validation",
]
