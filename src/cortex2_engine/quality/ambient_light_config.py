"""Settings of the ambient light quality pipeline.

Settings that are research decisions have no default. A study must state
them, so that no choice is made without being seen.

Rules that protect the data are fixed and cannot be switched off:

* a reading needs a time and a finite lux of zero or more;
* zero lux is a reading; no reading is never zero lux;
* exact repeats count once; readings that share a time but differ are all
  left out;
* a color point needs x > 0, y > 0 and x + y < 1. Without one, lux is kept;
* a reading is one point in time. It stands for no time around it, and no value
  is ever filled in, carried on or estimated between readings.

Settings of version 1 credited each reading with time. They are refused here with
what to use instead (:data:`RETIRED`). No old number is translated: 300 credited
seconds are not 300 readings.
"""

from __future__ import annotations

import re
from itertools import pairwise
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from cortex2_engine.windows.local_time import WEEKDAYS, clock_minutes
from cortex2_engine.windows.study_dates import date_mode

#: Version of the settings. Version 1 rested on credited time.
SETTINGS_VERSION = 2
STREAM = "ambient_light"

RESOLUTIONS = [
    "minute",
    "hour",
    "time_of_day",
    "calendar_day",
    "day",
    "week",
    "rolling",
    "episode",
]
READINGS = "readings"
WINDOWS = "windows"
ELIGIBILITY = "eligibility"
CONTEXT = "context"


def _clock_time(value: str) -> str:
    if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", str(value)):
        raise ValueError(f"{value!r} is not a clock time such as '04:00'")
    return value


def _whole_milliseconds(value: float) -> float:
    if abs(value * 1000 - round(value * 1000)) > 1e-6:
        raise ValueError("must be a whole number of milliseconds")
    return value


ClockTime = Annotated[str, AfterValidator(_clock_time)]
Seconds = Annotated[float, AfterValidator(_whole_milliseconds)]


def _field(
    description: str,
    *,
    units: str,
    why: str,
    stages: str,
    redo: str,
    default=...,
    **limits,
):
    """A setting with the facts that the configuration reference prints."""
    return Field(
        default,
        description=description,
        json_schema_extra={
            "units": units,
            "why": why,
            "stages": stages,
            "redo": redo,
        },
        **limits,
    )


_RAW = "Raw data must be read again"
_REGROUP = "Reuses saved segments; raw data only if a new edge is off the grid"
_CHECK = "Reuses all window tables"
_NOTHING = "Nothing: results do not depend on it"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class ObservationTimeSettings(_Strict):
    """When recording is interrupted, and how intervals are counted."""

    bout_gap_s: Seconds = _field(
        "A silence longer than this ends a recording bout. An interval of "
        "exactly this length does not.",
        units="seconds",
        why="Separates normal spacing from interruptions. It does not say that "
        "shorter silences were covered. Digital Clinic: intervals were rarest "
        "at 5 to 15 seconds",
        stages=READINGS,
        redo=_RAW,
        gt=0,
        le=3600,
    )
    interval_edges_s: list[float] = _field(
        "Lower edges of the sampling interval classes. The last class is open.",
        units="seconds",
        why="Fixed classes can be added over any windows and people",
        stages=READINGS,
        redo=_RAW,
        min_length=2,
    )
    duration_edges_s: list[float] = _field(
        "Lower edges of the classes for the lengths of bouts and gaps. The "
        "last class is open.",
        units="seconds",
        why="As above",
        stages=WINDOWS,
        redo="Reuses saved bouts",
        min_length=2,
    )

    @field_validator("interval_edges_s", "duration_edges_s")
    @classmethod
    def _increasing(cls, edges):
        if edges[0] != 0 or any(b <= a for a, b in pairwise(edges)):
            raise ValueError("edges must start at 0 and increase")
        return edges


class MeasurementSettings(_Strict):
    """What to report about the measured values."""

    candidate_boundary_lux: list[float] = _field(
        "Values at which readings are counted, because they may be a limit "
        "of the source. Readings are never removed or changed.",
        units="lux",
        why="Reports concentration only. It does not show that the sensor "
        "was saturated",
        stages=READINGS,
        redo=_RAW,
        default=[],
    )

    @field_validator("candidate_boundary_lux")
    @classmethod
    def _positive(cls, values):
        if any(not 0 < v < float("inf") for v in values):
            raise ValueError("boundary values must be above 0 and finite")
        if len(set(values)) != len(values):
            raise ValueError("boundary values must differ")
        return values


class ClockWindow(_Strict):
    start: ClockTime
    end: ClockTime

    @model_validator(mode="after")
    def _some_length(self):
        if self.start == self.end:
            raise ValueError("a time-of-day window needs a start and an end")
        return self

    def inside_day(self, day_start: str) -> bool:
        """Says whether the window ends before the next day starts."""
        begins = clock_minutes(day_start)
        opens = (clock_minutes(self.start) - begins) % 1440
        return opens + self.hours() * 60 <= 1440

    def hours(self) -> float:
        return (clock_minutes(self.end) - clock_minutes(self.start)) % 1440 / 60


class TimeSettings(_Strict):
    """How time is grouped."""

    timezone: str | None = _field(
        "IANA time zone for grouping. Left out, the study's zone is used.",
        units="IANA name",
        why="Stored times stay in UTC; only grouping is local",
        stages=WINDOWS,
        redo=_REGROUP,
        default=None,
    )
    day_start: ClockTime = _field(
        "Clock time at which a study day starts.",
        units="HH:MM",
        why="A start in the early morning keeps one night in one day",
        stages=WINDOWS,
        redo=_REGROUP,
    )
    study_dates: Literal["utc", "local_days"] = _field(
        "How dates in the study window file become times. utc (or utc_dates): "
        "midnight UTC, or instants with an offset. local_days: the local study "
        "day that starts on that date.",
        units="–",
        why="Local days avoid a cut first and last day",
        stages="all",
        redo=_RAW,
        default="utc",
    )
    naive_timestamps: Literal["reject", "utc"] = _field(
        "A time without an offset in a study table. reject refuses it, utc "
        "reads it as UTC and counts it.",
        units="–",
        why="Same rule as for every other sensor",
        stages="all",
        redo=_RAW,
        default="reject",
    )
    end_date_inclusive: bool = _field(
        "Whether the end date itself belongs to the study period.",
        units="–",
        why="Existing Cortex convention is true",
        stages="all",
        redo=_RAW,
        default=True,
    )
    resolutions: list[
        Literal[
            "minute",
            "hour",
            "time_of_day",
            "calendar_day",
            "day",
            "week",
            "rolling",
            "episode",
        ]
    ] = _field(
        "Windows to summarize. Windows supplied in a file are always added.",
        units="–",
        why="Fewer resolutions make smaller output",
        stages=WINDOWS,
        redo=_REGROUP,
        default=["hour", "day", "week", "episode"],
        min_length=1,
    )
    time_of_day: dict[str, ClockWindow] = _field(
        "Named daily clock windows, used to describe recording only. They "
        "may pass midnight.",
        units="HH:MM",
        why="Shows at which times of day the sensor recorded",
        stages=WINDOWS,
        redo=_REGROUP,
        default={},
    )
    week_start: Literal[
        "episode_start",
        "first_observation",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ] = _field(
        "Where weeks begin: the first study day, the day of the first valid "
        "reading, or a weekday.",
        units="–",
        why="Digital Clinic counted weeks from the first day with light",
        stages=WINDOWS,
        redo=_REGROUP,
        default="episode_start",
    )
    rolling_days: int | None = _field(
        "Length of the rolling window that ends with each study day.",
        units="days",
        why="Needed only for the rolling resolution",
        stages=WINDOWS,
        redo=_REGROUP,
        default=None,
        ge=2,
        le=366,
    )
    segment_minutes: Literal[1, 5, 15, 30, 60] = _field(
        "Length of the saved segments, and of the UTC bins that occupancy "
        "counts. Windows whose edges lie on this grid can be formed without "
        "reading raw data again.",
        units="minutes",
        why="15 minutes fits every current time zone offset. Smaller "
        "segments take more storage",
        stages=READINGS,
        redo=_RAW,
        default=15,
    )

    @field_validator("study_dates", mode="before")
    @classmethod
    def _alias(cls, value):
        return date_mode(value) if isinstance(value, str) else value

    @field_validator("timezone")
    @classmethod
    def _known_zone(cls, value):
        if value is not None:
            try:
                ZoneInfo(value)
            except Exception as error:
                raise ValueError(f"unknown time zone {value!r}") from error
        return value

    @field_validator("time_of_day")
    @classmethod
    def _plain_names(cls, windows):
        for name in windows:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
                raise ValueError(
                    f"window name {name!r} must be lower case letters, "
                    "digits and underscores"
                )
        return windows

    @model_validator(mode="after")
    def _complete(self):
        if "minute" in self.resolutions and self.segment_minutes != 1:
            raise ValueError("the minute resolution needs segment_minutes: 1")
        if "time_of_day" in self.resolutions and not self.time_of_day:
            raise ValueError("the time_of_day resolution needs named windows")
        if ("rolling" in self.resolutions) != (self.rolling_days is not None):
            raise ValueError(
                "rolling_days and the rolling resolution must be used together"
            )
        return self


class EligibilitySettings(_Strict):
    """When a window has enough recording for later research.

    These are study decisions, not general standards of data quality. An hour is
    judged by the number of its valid readings, never by time that a reading
    might stand for.
    """

    rule_version: str = _field(
        "Label stored with every result.",
        units="–",
        why="Tells two rule sets apart",
        stages=ELIGIBILITY,
        redo=_CHECK,
        default="1",
    )
    rule_status: Literal["study_rule", "candidate"] = _field(
        "study_rule: a decision of the study, applied as eligibility. "
        "candidate: under evaluation. It reports passed or failed and never "
        "eligibility.",
        units="–",
        why="A number that nobody approved must not decide",
        stages=ELIGIBILITY,
        redo=_CHECK,
    )

    min_hour_readings: Annotated[int, Field(ge=1)] | None = _field(
        "Valid readings that make a clock hour usable. Exactly this many are "
        "enough. null: not decided. Then no hour, and nothing that is built "
        "from hours, is assessed.",
        units="readings",
        why="Digital Clinic: not decided. The former 300 credited seconds say "
        "nothing about a number of readings",
        stages=ELIGIBILITY,
        redo=_CHECK,
    )
    min_hour_color_fraction: float = _field(
        "Share of an hour's valid readings that must have a valid color "
        "point. 0 asks for none.",
        units="proportion",
        why="For studies whose later work needs color. Zero lux usually has "
        "no color point, so a high value removes dark hours",
        stages=ELIGIBILITY,
        redo=_CHECK,
        default=0.0,
        ge=0,
        le=1,
    )
    min_usable_hours: dict[str, int] = _field(
        "Usable hours that an eligible day needs inside each named time-of-day window.",
        units="hours",
        why="Digital Clinic reference: daytime 4",
        stages=ELIGIBILITY,
        redo=_CHECK,
        default={},
    )
    min_day_usable_hours: int = _field(
        "Usable hours that an eligible day needs at any time. 0 asks for none.",
        units="hours",
        why="Alternative or addition to the rule by time of day",
        stages=ELIGIBILITY,
        redo=_CHECK,
        default=0,
        ge=0,
        le=25,
    )
    min_week_eligible_days: int = _field(
        "Eligible days that an eligible week needs.",
        units="days",
        why="Digital Clinic reference: 4",
        stages=ELIGIBILITY,
        redo=_CHECK,
        ge=1,
        le=7,
    )
    min_rolling_eligible_days: int | None = _field(
        "Eligible days that a rolling window needs.",
        units="days",
        why="Required with the rolling resolution",
        stages=ELIGIBILITY,
        redo=_CHECK,
        default=None,
        ge=1,
    )
    min_window_eligible_days: int | None = _field(
        "Eligible days that a supplied window needs, unless the window file "
        "states its own number. Left out, no such rule applies.",
        units="days",
        why="Digital Clinic reference for seven-day windows: 4",
        stages=ELIGIBILITY,
        redo=_CHECK,
        default=None,
        ge=1,
    )

    @model_validator(mode="after")
    def _some_day_rule(self):
        if any(n < 1 for n in self.min_usable_hours.values()):
            raise ValueError("min_usable_hours must be at least 1")
        if not self.min_usable_hours and not self.min_day_usable_hours:
            raise ValueError(
                "state what makes a day eligible: min_usable_hours, "
                "min_day_usable_hours, or both"
            )
        return self


class ContextSettings(_Strict):
    """Optional screen context. It never changes a light result."""

    streams: list[Literal["screen"]] = _field(
        "Streams to read beside light. Only screen is supported.",
        units="–",
        why="Comparison with other sensors needs a common alignment and is not "
        "part of this workflow",
        stages=CONTEXT,
        redo="Raw light and screen events",
        min_length=1,
        max_length=1,
    )
    max_screen_on_s: Seconds = _field(
        "A longer screen-on state is treated as unknown.",
        units="seconds",
        why="A very long state usually means a missing event. Digital Clinic: 2 hours",
        stages=CONTEXT,
        redo="Raw light and screen events",
        gt=0,
    )
    max_screen_off_s: Seconds = _field(
        "A longer screen-off state is treated as unknown.",
        units="seconds",
        why="As above. Digital Clinic: 12 hours",
        stages=CONTEXT,
        redo="Raw light and screen events",
        gt=0,
    )


class IngestionSettings(_Strict):
    """How source files are taken."""

    unreadable_files: Literal["fail", "skip_and_report"] = _field(
        "What to do with an episode if one of its files cannot be read.",
        units="–",
        why="Skipping understates recording, so it must be chosen",
        stages="all",
        redo=_RAW,
        default="fail",
    )
    unidentified_files: Literal["separate", "one_device"] = _field(
        "Files whose rows have no device id. separate: every such file is a "
        "source of its own, never joined with another. one_device: the study "
        "states that all of them come from one phone.",
        units="–",
        why="A missing id is no evidence of a common device. With one_device, "
        "repeats and conflicts are also found across these files",
        stages="all",
        redo=_RAW,
        default="separate",
    )


class ComputationSettings(_Strict):
    """How the work is done. None of these can change a number."""

    chunk_rows: int = _field(
        "Raw rows read at once.",
        units="rows",
        why="Lower values use less memory",
        stages="none",
        redo=_NOTHING,
        default=250_000,
        ge=1,
    )
    max_buffered_rows: int = _field(
        "Most rows that may wait for overlapping files. More stops the run "
        "with an error instead of using up the memory.",
        units="rows",
        why="About 60 bytes each",
        stages="none",
        redo=_NOTHING,
        default=20_000_000,
        ge=1,
    )
    workers: int = _field(
        "Episodes processed at the same time, each in its own process.",
        units="processes",
        why="Memory use grows with it",
        stages="none",
        redo=_NOTHING,
        default=1,
        ge=1,
        le=64,
    )
    memory_fraction: float = _field(
        "Share of physical memory that the run may use: the parent, its "
        "workers and their children together.",
        units="proportion",
        why="At most one half. A step that would not fit is refused",
        stages="none",
        redo=_NOTHING,
        default=0.5,
        gt=0,
        le=0.5,
    )


#: Settings of version 1 -> what to do instead.
RETIRED = {
    "observation_time.max_credit_s": "Remove it. A reading stands for no time.",
    "observation_time.terminal_sample": "Remove it. A reading stands for no time.",
    "eligibility.min_hour_recorded_s": "Decide eligibility.min_hour_readings, a "
    "number of valid readings. Credited seconds cannot be converted into it.",
    "eligibility.min_hour_samples": "Use eligibility.min_hour_readings.",
    "eligibility.min_hour_color_share": "Use eligibility.min_hour_color_fraction, a "
    "share of valid readings, not of time.",
    "context.screen_assignment": "Remove it. Readings are counted by the screen "
    "state at their own time.",
    "computation.unreadable_files": "Use ingestion.unreadable_files.",
    "computation.read_retries": "Remove it. A read that fails ends the episode "
    "without a saved result; run the study again.",
}
MIGRATION = "docs/ambient_light/migration.md"


class RetiredSettingsError(ValueError):
    """Settings of version 1, which rested on credited time."""


def refuse_retired(raw: Any) -> None:
    """Refuses settings of version 1 by name, with what to use instead.

    Raises:
        RetiredSettingsError: The settings hold a retired one, name other
            context streams than the screen, or are not of this version.
    """
    if not isinstance(raw, dict):
        return
    found = []
    for name, instead in RETIRED.items():
        section, key = name.split(".")
        if isinstance(raw.get(section), dict) and key in raw[section]:
            found.append(f"{name}: {instead}")
    context = raw.get("context")
    if isinstance(context, dict):
        other = [s for s in context.get("streams") or [] if s != "screen"]
        if other:
            found.append(
                f"context.streams: remove {other}. Comparison with other sensors "
                "than the screen is not part of this workflow."
            )
    version = raw.get("settings_version")
    if version != SETTINGS_VERSION:
        found.insert(
            0,
            f"settings_version: this version reads {SETTINGS_VERSION}, and the "
            f"settings say {version!r}.",
        )
    if found:
        raise RetiredSettingsError(
            "The ambient light settings are not of the observed-only version. "
            f"See {MIGRATION}. " + " | ".join(found)
        )


class AmbientLightConfig(_Strict):
    """All settings of one ambient light profile."""

    settings_version: Literal[2] = Field(description="Version of the settings.")
    profile: str = Field(description="Name of the profile.", pattern=r"^[\w.-]+$")
    profile_version: str = Field(description="Version of the profile.")
    observation_time: ObservationTimeSettings
    measurement: MeasurementSettings = MeasurementSettings()
    time: TimeSettings
    eligibility: EligibilitySettings
    context: ContextSettings | None = None
    ingestion: IngestionSettings = IngestionSettings()
    computation: ComputationSettings = ComputationSettings()

    @model_validator(mode="before")
    @classmethod
    def _this_version(cls, raw):
        refuse_retired(raw)
        return raw

    @model_validator(mode="after")
    def _consistent(self):
        rules, time = self.eligibility, self.time
        for name, hours in rules.min_usable_hours.items():
            if name not in time.time_of_day:
                raise ValueError(
                    f"eligibility uses the time-of-day window {name!r}, "
                    "which is not defined"
                )
            if hours > time.time_of_day[name].hours():
                raise ValueError(
                    f"{hours} usable hours cannot fit in the window {name!r}"
                )
            starts = [time.day_start]
            if "calendar_day" in time.resolutions:
                starts.append("00:00")
            for start in starts:
                if not time.time_of_day[name].inside_day(start):
                    raise ValueError(
                        f"the window {name!r} passes the day start {start}, "
                        "so it cannot decide whether one day is eligible"
                    )
        needed = rules.min_rolling_eligible_days
        if (time.rolling_days is None) != (needed is None):
            raise ValueError(
                "rolling_days and min_rolling_eligible_days must be used together"
            )
        if needed is not None and needed > time.rolling_days:
            raise ValueError("min_rolling_eligible_days cannot exceed rolling_days")
        return self


assert set(WEEKDAYS) < set(TimeSettings.model_fields["week_start"].annotation.__args__)
