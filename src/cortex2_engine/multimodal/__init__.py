"""GPS, accelerometer and ambient light over the same exact windows.

One plan of windows is made from study tables. Every sensor is processed by its own
workflow over that plan, and joint figures are made from what was recorded at the same
time. ``docs/multimodal/README.md`` explains the method, the study file and the tables.
"""

from cortex2_engine.multimodal.config import MultimodalStudy, load_multimodal_study
from cortex2_engine.multimodal.plan import AnalysisPlan, make_plan
from cortex2_engine.multimodal.study import check_multimodal_study, run_multimodal_study
from cortex2_engine.multimodal.tables import read_table

__all__ = [
    "AnalysisPlan",
    "MultimodalStudy",
    "check_multimodal_study",
    "load_multimodal_study",
    "make_plan",
    "read_table",
    "run_multimodal_study",
]
