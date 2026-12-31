"""Settings of the accelerometer study workflow.

A profile has separate sections for ingestion, signal processing, time
windows, eligibility, optional context and computation, so a change in one
section invalidates only the stages that read it. Every threshold is a study
decision with a stated source (``docs/accelerometer/study_pipeline.md``), not
a general standard.

The shared ``StudyConfig`` is read unchanged. The ``accelerometer`` key of a
study file holds these settings or the path of a profile file; the shared
model ignores the key.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cortex2_engine.accelerometer.sampling import AccPreprocessConfig
from cortex2_engine.accelerometer.study.measures import (
    MEASURES,
    REPORTING_MEASURES,
    resolve_measures,
)
from cortex2_engine.config import StudyConfig, load_study_config
from cortex2_engine.windows.study_dates import date_mode

RESOLUTIONS = (
    "minute",
    "five_minute",
    "hour",
    "day",
    "elapsed_day",
    "study",
    "window",
)
BLOCK_POLICIES = ("episode", "utc_day", "historical_utc_day")
EPOCH_MS = 10_000


#: Settings of profile version 1 that only made sense with reconstructed samples.
RETIRED_SETTINGS = (
    "include_gap_filled",
    "gap_carry",
    "min_slot_coverage",
    "slot_coverage_scope",
)
MAD = "mad_native_5hz"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _not_retired(cls, data):
        found = [k for k in RETIRED_SETTINGS if isinstance(data, dict) and k in data]
        if found:
            raise ValueError(
                f"{found} are retired: no accelerometer sample is reconstructed any "
                "more, so there is nothing to include or carry. Occupancy rules are "
                "min_occupied_slots. See configs/accelerometer/four_measure_v2.yaml."
            )
        return data


class IngestionSettings(_Strict):
    """How export files are read.

    Attributes:
        device_column, unit_column, sampling_hz_column: Optional source
            columns carrying verified metadata. A missing column is recorded
            as unknown, never guessed. A device id is read as exact text.
        use_declared_columns: False ignores those columns and passes
            ``unit = "unknown"``, as the historical study did. Every file is
            then a source of its own.
        unreadable_files: ``skip_and_report`` counts an unreadable file and
            goes on; ``fail`` stops the episode.
        chunk_rows: Rows per read chunk.
    """

    device_column: str | None = "device_id"
    unit_column: str | None = "unit"
    sampling_hz_column: str | None = "sampling_hz"
    use_declared_columns: bool = True
    unreadable_files: Literal["skip_and_report", "fail"] = "skip_and_report"
    chunk_rows: int = Field(1_000_000, gt=0)


class SignalSettings(_Strict):
    """Signal settings passed to the existing package unchanged.

    Attributes:
        max_gap_ms, support_period_factor, range_fallback_g, exclude_batch,
        exclude_ambiguous_zero: ``AccPreprocessConfig`` fields, same defaults.
        device_metadata: Optional verified run-level description
            (``sampling.DEVICE_METADATA_KEYS``).
        block_policy: ``episode`` runs one call over the episode window.
            ``utc_day`` runs one call per UTC day inside the episode.
            ``historical_utc_day`` repeats the study: per UTC day, exact
            replays dropped, sub-day blocks above ``historical_max_block_rows``
            and a window inferred from each block's rows.
        historical_max_block_rows: Row count behind the historical sub-day
            split.
    """

    max_gap_ms: int = 1_000
    support_period_factor: float = 1.5
    range_fallback_g: float = 16.0
    exclude_batch: bool = True
    exclude_ambiguous_zero: bool = True
    device_metadata: dict[str, Any] | None = None
    block_policy: Literal["episode", "utc_day", "historical_utc_day"] = "episode"
    historical_max_block_rows: int = Field(520_000, gt=0)

    def preprocess_config(self) -> AccPreprocessConfig:
        return AccPreprocessConfig(
            max_gap_ms=self.max_gap_ms,
            support_period_factor=self.support_period_factor,
            range_fallback_g=self.range_fallback_g,
            exclude_batch=self.exclude_batch,
            exclude_ambiguous_zero=self.exclude_ambiguous_zero,
        )


class TimeSettings(_Strict):
    """Clock and windows.

    Attributes:
        timezone: IANA zone; the study zone when omitted.
        day_start: Local wall time at which a study day starts.
        study_dates: ``local_days`` reads the study window dates as local
            study days; ``utc`` (or ``utc_dates``) reads them as UTC dates and
            also takes instants with an offset.
        end_date_inclusive: Whether an end date belongs to the episode. An
            end instant is used as it is.
        naive_timestamps: ``reject`` refuses a time without an offset in a
            study table. ``utc`` reads it as UTC, for historical files, and
            counts it.
        resolutions: Window tables to build.
    """

    timezone: str | None = None
    day_start: str = "04:00"
    study_dates: Literal["local_days", "utc"] = "local_days"
    end_date_inclusive: bool = True
    naive_timestamps: Literal["reject", "utc"] = "reject"
    resolutions: list[str] = Field(default_factory=lambda: ["hour", "day", "study"])

    @field_validator("study_dates", mode="before")
    @classmethod
    def _alias(cls, value):
        return date_mode(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def _known(self):
        unknown = sorted(set(self.resolutions) - set(RESOLUTIONS))
        if unknown:
            raise ValueError(
                f"Unknown resolutions {unknown}. Choose from {RESOLUTIONS}"
            )
        if len(set(self.resolutions)) != len(self.resolutions):
            raise ValueError("A resolution is listed twice.")
        return self


class EligibilityProfile(_Strict):
    """One named eligibility rule set, applied to saved epoch summaries.

    An epoch is eligible for a measure when every rule that applies to the
    measure holds. ``common`` gives one mask: all ``measures`` eligible at
    once. ``per_feature`` gives one mask per measure.

    Attributes:
        kind: ``common`` or ``per_feature``.
        measures: Measure ids the rule set covers.
        rule_version: Label stored with every result.
        require_full_epoch: The whole epoch lies in the processed window.
        require_binned_rate: The whole epoch lies in a run with a binned rate.
        exclude_other_rate: No segment of another nominal rate touches it.
        rule_status: ``study_rule``: a decision of the study, applied as
            eligibility. ``candidate``: a rule under evaluation; it reports
            pass or fail and never eligibility. Neither is a validation.
        min_occupied_slots: Measure id -> least occupied 200 ms bins.
        min_n_used: Measure id -> least inputs (rows or pairs).
        min_pair_ms: Measure id -> least summed pair time.
        min_window_epoch_coverage: Passing epochs / expected epochs a window
            needs. None gives no window rule.
    """

    kind: Literal["common", "per_feature"]
    measures: list[str]
    rule_version: str = "1"
    rule_status: Literal["study_rule", "candidate"] = "study_rule"
    require_full_epoch: bool = True
    require_binned_rate: bool = True
    exclude_other_rate: bool = True
    min_occupied_slots: dict[str, int] = Field(default_factory=dict)
    min_n_used: dict[str, int] = Field(default_factory=dict)
    min_pair_ms: dict[str, int] = Field(default_factory=dict)
    min_window_epoch_coverage: float | None = None

    @model_validator(mode="after")
    def _known(self):
        self.measures = list(resolve_measures(self.measures))
        for name in (
            *self.min_occupied_slots,
            *self.min_n_used,
            *self.min_pair_ms,
        ):
            if name not in self.measures:
                raise ValueError(f"A threshold names {name!r}, not in measures.")
        if MAD in self.measures and self.rule_status != "candidate":
            raise ValueError(
                f"A rule set with {MAD} must have rule_status: candidate. Its "
                "occupancy and count thresholds are not validated."
            )
        return self


class ContextSettings(_Strict):
    """Optional context streams. They never change accelerometer results.

    Attributes:
        streams: Only ``screen`` is supported.
        screen_policy: ``explicit_screen_off``: an off interval opens only at
            a ``screen_off`` event. A lock alone never opens one.
        threshold_g_s, max_screen_gap_ms: ``inactive_duration`` arguments.
    """

    streams: list[Literal["screen"]] = Field(default_factory=lambda: ["screen"])
    screen_policy: Literal["explicit_screen_off"] = "explicit_screen_off"
    threshold_g_s: float = 0.5
    max_screen_gap_ms: int | None = None


class ComputationSettings(_Strict):
    """Bounds on work.

    Attributes:
        workers: Episodes processed at once.
        max_rows_per_block: Largest block passed to ``preprocess``.
        memory_fraction: Share of physical memory the run may use: the parent,
            its workers and their streaming children together. At most 0.5.
    """

    workers: int = Field(1, ge=1)
    max_rows_per_block: int = Field(6_000_000, gt=0)
    memory_fraction: float = Field(0.5, gt=0, le=0.5)


def _default_eligibility() -> dict[str, EligibilityProfile]:
    three = [m for m in REPORTING_MEASURES if m != MAD]
    counts = dict.fromkeys(three, 45)
    candidate = {
        "rule_status": "candidate",
        "min_occupied_slots": {MAD: 45},
    }
    return {
        "per_feature_v2": EligibilityProfile(
            kind="per_feature", rule_version="2", measures=three, min_n_used=counts
        ),
        "three_measure_common_v1": EligibilityProfile(
            kind="common", measures=three, min_n_used=counts
        ),
        "mad_candidate_v1": EligibilityProfile(
            kind="per_feature", measures=[MAD], min_n_used={MAD: 45}, **candidate
        ),
        "four_measure_common_candidate_v2": EligibilityProfile(
            kind="common",
            rule_version="2",
            measures=list(REPORTING_MEASURES),
            min_n_used={**counts, MAD: 45},
            **candidate,
        ),
    }


_RELEASED = ("four_measure", "digital_clinic_historical")


class AccStudyProfile(_Strict):
    """All settings of one accelerometer study run."""

    profile: str = "four_measure"
    profile_version: str = "2"
    measures: list[str] | None = None
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    signal: SignalSettings = Field(default_factory=SignalSettings)
    time: TimeSettings = Field(default_factory=TimeSettings)
    eligibility: dict[str, EligibilityProfile] = Field(
        default_factory=_default_eligibility
    )
    context: ContextSettings | None = None
    computation: ComputationSettings = Field(default_factory=ComputationSettings)

    @model_validator(mode="after")
    def _check(self):
        if self.measures is not None:
            self.measures = list(resolve_measures(self.measures))
        if self.profile in _RELEASED and self.profile_version == "1":
            raise ValueError(
                f"Profile {self.profile!r} version 1 is retired: it used "
                "reconstructed samples. Use version 2 in configs/accelerometer/."
            )
        for name, rules in self.eligibility.items():
            if "four_measure" in name and set(rules.measures) != set(
                REPORTING_MEASURES
            ):
                raise ValueError(
                    f"Rule set {name!r} does not hold the four reporting measures, "
                    "so it must not be named four_measure."
                )
        return self

    def requested_measures(self, request=None) -> tuple[str, ...]:
        """Measures of a run: the request, else the profile's, else the four."""
        return resolve_measures(request if request is not None else self.measures)


def load_profile(path: str | Path) -> dict:
    """Reads the ``accelerometer`` section of a profile file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Accelerometer profile not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or "accelerometer" not in raw:
        raise ValueError(f"{path.name} has no 'accelerometer' section.")
    return raw["accelerometer"]


class SourceRoot(_Strict):
    """One export folder of the accelerometer stream.

    The study file lists the folders in ``accelerometer_sources``, the
    preferred export first. Files are read folder by folder in that order, by
    export number inside a folder and by row inside a file. Where two exports
    give one timestamp different values, the first one read is kept.

    Attributes:
        path: Folder of the export.
        filename_pattern: Pattern under it; may name subfolders.
        exports_without_axes: Export numbers known to be derived files. Such a
            file is left out when its header has no axes, and read otherwise.
    """

    path: Path
    filename_pattern: str = "acc_*.csv"
    exports_without_axes: list[int] = Field(default_factory=list)


class AccStudy(BaseModel):
    """A study file read for the accelerometer workflow.

    Attributes:
        sources: Export folders in order of preference: the study file's
            ``accelerometer_sources``, else its one accelerometer stream.
        study: The shared study configuration, as ``load_study_config`` reads it.
        profile: The accelerometer settings, with the study zone filled in.
        analysis_windows, source_intervals, episode_links: Optional
            sensor-neutral tables, CSV or Parquet, named at the top level of
            the study file (``docs/accelerometer/study_inputs.md``).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    study: StudyConfig
    profile: AccStudyProfile
    sources: list[SourceRoot] = Field(default_factory=list)
    analysis_windows: Path | None = None
    source_intervals: Path | None = None
    episode_links: Path | None = None


def load_accelerometer_study(path: str | Path) -> AccStudy:
    """Reads a study file with an ``accelerometer`` section or profile path."""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    section = raw.get("accelerometer", {})
    if isinstance(section, str):
        section = load_profile(path.parent / section)
    profile = AccStudyProfile.model_validate(section or {})
    study = load_study_config(path)
    if profile.time.timezone is None:
        profile.time.timezone = study.timezone
    extra = {}
    for name in ("analysis_windows", "source_intervals", "episode_links"):
        # A shared configuration that knows the field has resolved it already.
        value = getattr(study, name, None) or raw.get(name)
        if value is not None:
            value = Path(value)
            extra[name] = (
                value if value.is_absolute() else (path.parent / value).resolve()
            )
    sources = [
        SourceRoot.model_validate(item)
        for item in raw.get("accelerometer_sources") or []
    ]
    for source in sources:
        if not source.path.is_absolute():
            source.path = (path.parent / source.path).resolve()
    if len({s.path for s in sources}) != len(sources):
        raise ValueError("An accelerometer source folder is listed twice.")
    stream = study.streams.get("accelerometer")
    if not sources and stream is not None:
        sources = [
            SourceRoot(path=stream.path, filename_pattern=stream.filename_pattern)
        ]
    return AccStudy(study=study, profile=profile, sources=sources, **extra)


__all__ = [
    "BLOCK_POLICIES",
    "EPOCH_MS",
    "MEASURES",
    "RESOLUTIONS",
    "AccStudy",
    "AccStudyProfile",
    "ComputationSettings",
    "ContextSettings",
    "EligibilityProfile",
    "IngestionSettings",
    "SignalSettings",
    "SourceRoot",
    "TimeSettings",
    "load_accelerometer_study",
    "load_profile",
]
