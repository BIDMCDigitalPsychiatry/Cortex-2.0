"""Settings of the two GPS workflows.

``clinical_weekly`` describes the assessment date and the six UTC dates before
it. ``daily_ema`` describes the UTC date of a daily survey. They differ on
purpose, and every difference is a setting that a profile states
(``configs/gps/``); none has a default here, so none is taken over unseen.

Two clocks are at work and are kept apart:

* ``time`` gives the bounds of days and windows: UTC midnight, half-open;
* ``trips.allocation_timezone`` gives the calendar on which the length of a trip
  is divided over dates. It never moves a bound.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cortex2_engine.features.gps_pipeline_qc import GPSQCConfig

SETTINGS_VERSION = 1
WEEKLY, DAILY = "clinical_weekly", "daily_ema"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class IngestionSettings(_Strict):
    """What a file that cannot be read means for a person.

    ``fail``: no result for that person. ``skip_and_report``: go on without the
    file and count it. A read that breaks off after rows were used always fails.
    """

    unreadable_files: Literal["fail", "skip_and_report"]


class TimeSettings(_Strict):
    """Days are UTC dates, midnight to midnight. Nothing here can be changed."""

    study_dates: Literal["utc"] = "utc"
    timezone: Literal["UTC"] = "UTC"
    day_start: Literal["00:00"] = "00:00"
    end_date_inclusive: Literal[True] = True
    naive_timestamps: Literal["reject"] = "reject"


class FixSettings(_Strict):
    """Which fixes count.

    Attributes:
        quality_control: Apply ``gps_pipeline_qc`` (missing field, coordinates
            out of range, accuracy not above zero, accuracy limit, repeated
            time) before intervals are made. Without it, only a fix without
            coordinates or at a time already taken is left out.
        drop_exact_repeats: Remove rows that repeat time, coordinates and
            accuracy before anything is counted.
        max_accuracy_m: Largest accuracy radius; null for no limit.
    """

    quality_control: bool
    drop_exact_repeats: bool
    max_accuracy_m: float | None = Field(gt=0)

    @model_validator(mode="after")
    def _limit_needs_control(self):
        if self.max_accuracy_m is not None and not self.quality_control:
            raise ValueError("max_accuracy_m needs quality_control")
        return self


class SupportSettings(_Strict):
    """``max_gap_ms``: a pair of fixes at most this far apart supports its time."""

    max_gap_ms: int = Field(gt=0)
    max_speed_kmh: float = Field(gt=0)


class PlaceSettings(_Strict):
    """``compatibility_multiplier`` of the places of one window or day."""

    compatibility_multiplier: float = Field(gt=0)


class TripSettings(_Strict):
    """Trips between places, and the calendar their length is divided on."""

    min_endpoint_dwell_ms: int = Field(ge=0)
    acceleration_noise: float = Field(gt=0)
    allocation_timezone: str

    @field_validator("allocation_timezone")
    @classmethod
    def _known_zone(cls, name: str) -> str:
        ZoneInfo(name)
        return name


class ReferenceSettings(_Strict):
    """The person's own places, made beforehand and never here.

    Attributes:
        scope: What the reference must say it was made from.
        compatibility_multiplier: The one it must have been made with.
        min_daily_supported_ms: Supported time a day needs for the eligible
            entropy figures.
    """

    scope: str
    compatibility_multiplier: float = Field(gt=0)
    min_daily_supported_ms: int = Field(ge=0)


class ComputationSettings(_Strict):
    """How the work is done. No result depends on it."""

    workers: int = Field(1, ge=1)
    chunk_rows: int = Field(250_000, ge=1)
    memory_fraction: float = Field(0.5, gt=0, le=0.5)


class GPSConfig(_Strict):
    """One GPS profile."""

    settings_version: Literal[1]
    profile: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    profile_version: str
    workflow: Literal["clinical_weekly", "daily_ema"]
    ingestion: IngestionSettings
    time: TimeSettings = TimeSettings()
    fixes: FixSettings
    support: SupportSettings
    places: PlaceSettings
    trips: TripSettings | None
    reference: ReferenceSettings
    computation: ComputationSettings = ComputationSettings()

    @model_validator(mode="after")
    def _trips_need_a_window(self):
        if (self.trips is None) == (self.workflow == WEEKLY):
            raise ValueError(
                "trips are part of clinical_weekly and of no other workflow"
            )
        return self

    @property
    def qc(self) -> GPSQCConfig:
        """The settings of ``gps_pipeline_qc``."""
        return GPSQCConfig(
            max_accuracy_m=self.fixes.max_accuracy_m,
            max_speed_kmh=self.support.max_speed_kmh,
            max_gap_ms=self.support.max_gap_ms,
        )

    def with_computation(self, **changes) -> GPSConfig:
        """A copy with other computation settings; None leaves one as it is."""
        changes = {k: v for k, v in changes.items() if v is not None}
        new = ComputationSettings(**{**self.computation.model_dump(), **changes})
        return self.model_copy(update={"computation": new})


def load_gps_profile(path: str | Path) -> GPSConfig:
    """Reads the ``gps`` section of a profile file.

    Raises:
        ValueError: There is none, or a setting is missing or invalid.
    """
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or "gps" not in raw:
        raise ValueError(f"{Path(path).name} has no 'gps' section.")
    return GPSConfig.model_validate(raw["gps"])
