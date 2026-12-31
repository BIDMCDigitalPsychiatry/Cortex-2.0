"""Study inputs of the accelerometer workflow, checked before any sensor file.

The readers, clock rules, links and records are shared and know no sensor
(``cortex2_engine.io.study_inputs``). This module says what is particular here:
the stream, its platform and which optional fields have an effect.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cortex2_engine.accelerometer.study.ingest import STREAM
from cortex2_engine.accelerometer.study.profile import AccStudy, TimeSettings
from cortex2_engine.io import study_inputs as shared
from cortex2_engine.io.study_inputs import (
    FACTS,
    LINK_TABLE_VERSION,
    StudyInputs,
    clock_policy,
)
from cortex2_engine.io.study_tables import read_input_table

__all__ = [
    "FACTS",
    "LINK_TABLE_VERSION",
    "PLATFORM",
    "UNUSED_FIELDS",
    "StudyInputs",
    "clock_policy",
    "link_inputs",
    "load_inputs",
    "plan_episodes",
]

PLATFORM = "mindlamp"
#: Known window fields that this workflow keeps and does not apply.
UNUSED_FIELDS = ("min_eligible_days",)


def plan_episodes(windows, study: AccStudy) -> pd.DataFrame:
    """Episodes of study periods: ``io.study_inputs.plan_episodes``."""
    return shared.plan_episodes(
        windows,
        shared.PeriodSource(
            study_id=study.study.name,
            windows=study.study.windows,
            clock=clock_policy(study.profile.time),
            platform=PLATFORM,
            read=read_input_table,
        ),
    )


def link_inputs(
    episodes: pd.DataFrame,
    time: TimeSettings,
    *,
    study_id: str | None = None,
    all_episodes: pd.DataFrame | None = None,
    source_intervals: str | Path | pd.DataFrame | None = None,
    supplied_windows: str | Path | pd.DataFrame | None = None,
    episode_links: str | Path | pd.DataFrame | None = None,
) -> StudyInputs:
    """Links the optional tables: ``io.study_inputs.link_inputs``."""
    return shared.link_inputs(
        episodes,
        clock_policy(time),
        shared.InputUse(
            stream=STREAM,
            platform=PLATFORM,
            workflow="accelerometer",
            unused_fields=UNUSED_FIELDS,
            windows_not_used=None
            if "window" in time.resolutions
            else "time.resolutions does not hold 'window'.",
        ),
        study_id=study_id,
        all_episodes=all_episodes,
        source_intervals=source_intervals,
        supplied_windows=supplied_windows,
        episode_links=episode_links,
    )


def load_inputs(study: AccStudy) -> tuple[pd.DataFrame, StudyInputs]:
    """Reads every study table of a study file, before any sensor file."""
    episodes = plan_episodes(study.study.windows.path, study)
    return episodes, link_inputs(
        episodes,
        study.profile.time,
        source_intervals=study.source_intervals,
        supplied_windows=study.analysis_windows,
        episode_links=study.episode_links,
    )
