"""Unified 5 Hz accelerometer workflow for a study.

The signal path is the existing package, called in its supported order:
``preprocess`` -> ``quality_tables`` -> ``acc_missingness`` ->
``intensity_feature_names`` -> ``acc_intensity_features``. This subpackage adds
what a study needs around it: reading export files with full row accounting,
the historical jerk replay, saved stages, windows and eligibility.

Entry points:

* :func:`run_episode`: one episode.
* :func:`run_accelerometer_study`: a study file.
* ``python -m cortex2_engine.accelerometer.study --config <study.yaml>``.

See ``docs/accelerometer/study_pipeline.md``.
"""

from cortex2_engine.accelerometer.study.blocks import (
    BlockTooLargeError,
    MemoryBudgetError,
    process_block,
    process_partition,
)
from cortex2_engine.accelerometer.study.episode import (
    AccEpisodeRunner,
    EpisodeResult,
    run_episode,
)
from cortex2_engine.accelerometer.study.ingest import (
    AccelerometerExportAdapter,
    ExportFile,
    InventoryError,
    RawAccess,
    RawReadNotAllowed,
    SourceReadError,
    build_accelerometer_manifest,
)
from cortex2_engine.accelerometer.study.measures import (
    MEASURES,
    ORIGINAL_JERK,
    REPORTING_MEASURES,
    resolve_measures,
)
from cortex2_engine.accelerometer.study.memory import MemoryGuard
from cortex2_engine.accelerometer.study.profile import (
    AccStudy,
    AccStudyProfile,
    EligibilityProfile,
    SourceRoot,
    load_accelerometer_study,
    load_profile,
)
from cortex2_engine.accelerometer.study.replay import original_jerk_replay
from cortex2_engine.accelerometer.study.study import (
    read_epoch_table,
    read_measure_evidence,
    run_accelerometer_study,
    study_episodes,
)
from cortex2_engine.accelerometer.study.tables import (
    AccProductStore,
    list_study_schemas,
    read_study_table,
    study_schema,
)

__all__ = [
    "MEASURES",
    "ORIGINAL_JERK",
    "REPORTING_MEASURES",
    "AccEpisodeRunner",
    "AccProductStore",
    "AccStudy",
    "AccStudyProfile",
    "AccelerometerExportAdapter",
    "BlockTooLargeError",
    "EligibilityProfile",
    "EpisodeResult",
    "ExportFile",
    "InventoryError",
    "MemoryBudgetError",
    "MemoryGuard",
    "RawAccess",
    "RawReadNotAllowed",
    "SourceReadError",
    "SourceRoot",
    "build_accelerometer_manifest",
    "list_study_schemas",
    "load_accelerometer_study",
    "load_profile",
    "original_jerk_replay",
    "process_block",
    "process_partition",
    "read_epoch_table",
    "read_measure_evidence",
    "read_study_table",
    "resolve_measures",
    "run_accelerometer_study",
    "run_episode",
    "study_episodes",
    "study_schema",
]
