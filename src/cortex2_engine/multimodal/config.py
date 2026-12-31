"""The study file of a multimodal run.

One file names the people, whose source is whose and when, the requested windows,
one profile for each sensor and how joint figures are counted. Nothing in it is
taken from the recordings. ``docs/multimodal/README.md`` describes every setting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cortex2_engine.accelerometer.study.profile import (
    AccStudyProfile,
    SourceRoot,
    load_profile,
)
from cortex2_engine.config import load_ambient_light_profile
from cortex2_engine.quality.ambient_light_config import AmbientLightConfig
from cortex2_engine.quality.gps_config import GPSConfig, load_gps_profile
from cortex2_engine.windows.study_dates import ClockPolicy

GPS, ACC, LIGHT = "gps", "accelerometer", "ambient_light"
#: The sensors, in the order of every table and combination.
STREAMS = (GPS, ACC, LIGHT)
#: Sensors whose pairs of readings can support time. Light readings are points.
WITH_DURATION = (GPS, ACC)

LIGHT_MEASURES = ("n_valid", "zero_fraction", "color_valid_fraction")
GPS_MEASURES = {
    "clinical_weekly": (
        "location_entropy_mean",
        "pooled_eligible_location_entropy_nats",
        "displacement_distance_mean_m",
        "radius_of_gyration_mean_m",
        "trip_count_obs_weekly",
        "trip_path_length_obs_weekly_m",
    ),
    "daily_ema": (
        "location_entropy_nats",
        "shared_eligible_location_entropy_nats",
        "supported_displacement_distance_m",
        "supported_radius_of_gyration_m",
    ),
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class WindowSettings(_Strict):
    """Which windows are asked for, before any recording is looked at.

    Attributes:
        kind: ``daily``: every study day of every enrollment. ``weekly``: the seven
            days that end with the day of each assessment. ``supplied``: the bounds
            in ``table``.
        timezone, day_start: Where a day begins. UTC and 00:00 give UTC days.
        assessments: For ``weekly``: ``window_id``, owner and ``assessment_date``.
        table: For ``supplied``: ``window_id``, owner and exact bounds.
        parts: Intervals that a window consists of, when it is not one piece:
            ``window_id``, owner and exact bounds, one row for each.
        partial: A window that reaches beyond its enrollment is cut there (``clip``)
            or listed and left out of every joint figure (``exclude``).
        enrollment_dates: How dates of the enrollment table are read. ``local_days``
            are study days of the clock above; ``utc`` are UTC dates or instants.
            Left out, UTC days read UTC dates and any other clock its own.
    """

    kind: Literal["daily", "weekly", "supplied"]
    timezone: str = "UTC"
    day_start: str = "00:00"
    assessments: Path | None = None
    table: Path | None = None
    parts: Path | None = None
    partial: Literal["clip", "exclude"] = "clip"
    enrollment_dates: Literal["utc", "local_days"] | None = None

    @field_validator("timezone")
    @classmethod
    def _known_zone(cls, name):
        try:
            ZoneInfo(name)
        except Exception as error:
            raise ValueError(f"unknown time zone {name!r}") from error
        return name

    @model_validator(mode="after")
    def _complete(self):
        if (self.kind == "weekly") != (self.assessments is not None):
            raise ValueError("weekly windows, and no others, need assessments")
        if (self.kind == "supplied") != (self.table is not None):
            raise ValueError("supplied windows, and no others, need a table")
        self.clock  # noqa: B018 - checks the start of the day
        return self

    @property
    def utc_days(self) -> bool:
        return self.timezone == "UTC" and self.day_start == "00:00"

    @property
    def clock(self) -> ClockPolicy:
        mode = self.enrollment_dates or ("utc" if self.utc_days else "local_days")
        return ClockPolicy(mode, self.timezone, self.day_start)


class SensorSource(_Strict):
    """Where a sensor's export files are and how they are processed.

    Attributes:
        profile: Path of the sensor's own profile, or its settings.
        path, filename_pattern: Folder of the export and its files.
        measures: Measures wanted from this sensor. Left out, those of the profile.
        references: GPS only: folder of the persons' place references. Without it
            GPS has evidence of observation and no feature.
    """

    profile: Any
    path: Path
    filename_pattern: str | None = None
    measures: list[str] | None = Field(None, min_length=1)
    references: Path | None = None


class BinSettings(_Strict):
    """Bins in which sensors are compared.

    Attributes:
        widths_ms: Widths, each counted on its own.
        anchor: Bin 0 starts with the window, or at midnight UTC of 1970.
        partial: ``exclude``: a bin counts only when all of it is requested.
            ``clip``: a bin that is cut counts with the part inside.
    """

    widths_ms: list[int] = Field(default_factory=lambda: [3_600_000], min_length=1)
    anchor: Literal["window_start", "utc_epoch"] = "window_start"
    partial: Literal["exclude", "clip"] = "exclude"

    @field_validator("widths_ms")
    @classmethod
    def _widths(cls, widths):
        if min(widths) < 1000 or len(set(widths)) != len(widths):
            raise ValueError("bin widths are different whole numbers from 1000 ms")
        return sorted(widths, reverse=True)


class Requirement(_Strict):
    """What makes one sensor eligible: a measure and an existing rule set for it.

    ``rules`` names an accelerometer rule set. Light and GPS have one rule each.
    """

    measure: str
    rules: str | None = None


class ComputationSettings(_Strict):
    """How the work is done. No result depends on it."""

    workers: int = Field(1, ge=1)
    memory_fraction: float = Field(0.5, gt=0, le=0.5)


class MultimodalStudy(_Strict):
    """A study with up to three sensors.

    Attributes:
        name: The study.
        profile: Name of this set of choices; the results have a folder of this name.
        enrollments: ``participant_id``, ``enrollment_id``, ``period_start`` and
            ``period_end``; one row for each enrollment.
        source_links: Whose a source is: ``participant_id``, ``enrollment_id``,
            ``stream``, ``source_participant_id``, ``evidence`` and optionally
            ``effective_start_ms``/``_utc``, ``effective_end_ms``/``_utc``,
            ``source_platform``, ``phone_platform`` and ``cadence``.
        aliases: Other names of a person: ``participant_id`` is the other name,
            ``alias_of`` the one of the enrollment table, with ``evidence``.
        source_intervals: Declared times of the sources, as for every sensor.
        sensor_windows: Stream -> windows that sensor was asked for elsewhere. They
            must be the windows of this plan.
        devices: ``union``: several devices or sources of a sensor count as one, and
            time that two of them cover counts once. ``single``: a window with more
            than one has device results and no combined one.
        eligibility: Name -> stream -> what makes the sensor eligible.
        light_in_support: Count light readings inside the time that GPS and the
            accelerometer both support.
    """

    name: str = Field(min_length=1)
    profile: str = Field("aligned", pattern=r"^[A-Za-z0-9_-]+$")
    output_dir: Path
    enrollments: Path
    source_links: Path
    aliases: Path | None = None
    source_intervals: Path | None = None
    sensor_windows: dict[Literal["gps", "accelerometer", "ambient_light"], Path] = (
        Field(default_factory=dict)
    )
    windows: WindowSettings
    sensors: dict[Literal["gps", "accelerometer", "ambient_light"], SensorSource] = (
        Field(min_length=1)
    )
    bins: BinSettings = Field(default_factory=BinSettings)
    devices: Literal["union", "single"] = "union"
    eligibility: dict[
        str, dict[Literal["gps", "accelerometer", "ambient_light"], Requirement]
    ] = Field(default_factory=dict)
    light_in_support: bool = True
    computation: ComputationSettings = Field(default_factory=ComputationSettings)

    @model_validator(mode="after")
    def _check(self):
        other = [s for s in self.sensors if s != GPS and self.sensors[s].references]
        if other:
            raise ValueError("references belong to gps")
        for rules in self.eligibility.values():
            for stream, rule in rules.items():
                if rule.rules is not None and stream != ACC:
                    raise ValueError(f"{stream} has one rule and takes no rules name")
        return self

    @property
    def root(self) -> Path:
        """The study folder of this set of choices."""
        return self.output_dir / "multimodal" / self.profile


class SensorSettings:
    """The checked settings of every configured sensor, made for this use.

    The rules of a profile stay as they are. Only what a multimodal run has no use
    for is left out: windows of the sensor's own and context streams.
    """

    def __init__(self, study: MultimodalStudy):
        self.gps: GPSConfig | None = None
        self.accelerometer: AccStudyProfile | None = None
        self.ambient_light: AmbientLightConfig | None = None
        for stream, source in study.sensors.items():
            setattr(self, stream, _settings(stream, source, study))
        self.measures = {
            stream: _measures(stream, source, getattr(self, stream))
            for stream, source in study.sensors.items()
        }
        _check_rules(study, self)

    def memory_fraction(self, study: MultimodalStudy) -> float:
        """The lowest limit that any of the settings asks for."""
        own = [getattr(self, s).computation.memory_fraction for s in study.sensors]
        return min(study.computation.memory_fraction, *own)


def _settings(stream: str, source: SensorSource, study: MultimodalStudy):
    raw = source.profile
    if stream == GPS:
        if isinstance(raw, dict):
            return GPSConfig.model_validate(raw)
        return load_gps_profile(raw)
    clock = {"timezone": study.windows.timezone, "naive_timestamps": "reject"}
    if stream == ACC:
        raw = raw if isinstance(raw, dict) else load_profile(raw)
        own = AccStudyProfile.model_validate(raw)
        time = own.time.model_copy(
            update={
                "resolutions": ["window"],
                "naive_timestamps": "reject",
                "timezone": own.time.timezone or clock["timezone"],
            }
        )
        return own.model_copy(update={"time": time, "context": None})
    raw = raw if isinstance(raw, dict) else load_ambient_light_profile(raw)
    own = AmbientLightConfig.model_validate(raw)
    zone = own.time.timezone or clock["timezone"]
    # Windows of the plan are always added. Days have a rule of their own.
    changes = {"resolutions": ["day"], "timezone": zone, "rolling_days": None}
    time = own.time.model_copy(update={**changes, "naive_timestamps": "reject"})
    return own.model_copy(update={"time": time, "context": None})


def _measures(stream: str, source: SensorSource, settings) -> tuple[str, ...]:
    """What is wanted. A name that a sensor does not have is reported as such."""
    if stream == ACC:
        # A profile's measures are known ones, so this only orders them.
        own = settings.requested_measures()
    elif stream == GPS:
        own = GPS_MEASURES[settings.workflow]
    else:
        own = LIGHT_MEASURES
    return tuple(dict.fromkeys(source.measures or own))


def _check_rules(study: MultimodalStudy, settings: SensorSettings) -> None:
    for name, rules in study.eligibility.items():
        missing = [s for s in rules if s not in study.sensors]
        if missing:
            raise ValueError(f"Eligibility {name!r} names sensors without a source.")
        rule = rules.get(ACC)
        if rule is not None and rule.rules is not None:
            known = settings.accelerometer.eligibility
            if rule.rules not in known:
                raise ValueError(
                    f"Eligibility {name!r} names an unknown accelerometer rule set. "
                    f"Choose from {sorted(known)}."
                )


def acc_root(source: SensorSource) -> SourceRoot:
    return SourceRoot(
        path=source.path, filename_pattern=source.filename_pattern or "acc_*.csv"
    )


_TABLES = ("output_dir", "enrollments", "source_links", "aliases", "source_intervals")


def load_multimodal_study(path: str | Path) -> MultimodalStudy:
    """Reads a study file. Paths in it are relative to the file.

    Raises:
        ValueError: A setting is missing, unknown or invalid.
    """
    path = Path(path).resolve()
    study = MultimodalStudy.model_validate(yaml.safe_load(path.read_text()))
    base = path.parent

    def place(value):
        return value if value is None else (base / value).resolve()

    for name in _TABLES:
        setattr(study, name, place(getattr(study, name)))
    for name in ("assessments", "table", "parts"):
        setattr(study.windows, name, place(getattr(study.windows, name)))
    study.sensor_windows = {k: place(v) for k, v in study.sensor_windows.items()}
    for source in study.sensors.values():
        source.path, source.references = place(source.path), place(source.references)
        if isinstance(source.profile, str):
            source.profile = place(source.profile)
    return study
