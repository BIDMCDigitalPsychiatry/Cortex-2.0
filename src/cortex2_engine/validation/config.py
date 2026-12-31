"""The study file of a validation run.

It names published multimodal studies, which are the unmodified reference, and says
which experiments are carried out and how they are judged. All criteria are fixed here,
before any error is looked at. ``docs/validation/README.md`` describes every setting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cortex2_engine.accelerometer.study.profile import EligibilityProfile
from cortex2_engine.multimodal.config import ACC, GPS, LIGHT, STREAMS
from cortex2_engine.windows.local_time import clock_minutes

Stream = Literal["gps", "accelerometer", "ambient_light"]
#: Questions in the order of the documentation.
QUESTIONS = {
    1: "reliability",
    2: "sampling",
    3: "missingness",
    4: "thresholds",
    5: "resolution",
}
PLACES = ("random", "active", "quiet")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class Criteria(_Strict):
    """What a window must have. Every criterion that is given must hold.

    ``min_n_base`` counts what a value rests on: epochs for the accelerometer. For
    ``min_epoch_coverage`` a candidate also names a rule for epochs. Longest gap and
    supported time are not defined for light, whose readings are points.
    """

    min_observations: int | None = Field(None, ge=0)
    min_supported_fraction: float | None = Field(None, ge=0, le=1)
    max_gap_ms: int | None = Field(None, ge=0)
    min_hours_observed: int | None = Field(None, ge=0)
    min_quarters_observed: int | None = Field(None, ge=0, le=4)
    min_days_observed: int | None = Field(None, ge=0)
    min_days_supported: int | None = Field(None, ge=0)
    min_n_base: int | None = Field(None, ge=0)
    min_epoch_coverage: float | None = Field(None, ge=0, le=1)

    @property
    def given(self) -> dict[str, float]:
        """The criteria with a limit."""
        own = {k: getattr(self, k) for k in Criteria.model_fields}
        return {k: v for k, v in own.items() if v is not None}

    def only(self, names) -> dict[str, float]:
        return {k: v for k, v in self.given.items() if k in names}


#: Criteria that need time supported by pairs of readings.
OF_SUPPORT = ("min_supported_fraction", "max_gap_ms", "min_days_supported")
#: Criteria that a window meets for each measure, source and device on its own.
OF_MEASURE = ("min_n_base", "min_epoch_coverage")
SHIPPED = "shipped:"


class ReferenceCriteria(Criteria):
    """What makes a window a reference window.

    ``min_n_base`` and ``min_epoch_coverage`` are decided for every measure, source and
    device of a window. A share of epochs exists only under one named rule for epochs.

    Attributes:
        epoch_rules: Rule for epochs that ``min_epoch_coverage`` is about: the name of
            a set of ``thresholds.epoch_rules``, or ``shipped:`` and the name of a rule
            set of the accelerometer's profile.
    """

    epoch_rules: str | None = None

    @model_validator(mode="after")
    def _one_rule(self):
        if (self.min_epoch_coverage is None) != (self.epoch_rules is None):
            raise ValueError("min_epoch_coverage and epoch_rules need each other")
        return self


def epoch_rule_set(name: str, profile: EligibilityProfile) -> str:
    """The name under which the accelerometer reports a rule for epochs."""
    return name if profile.kind == "per_feature" else f"{name}:common"


def _fits_sensor(stream: str, criteria: Criteria) -> None:
    odd = [k for k in criteria.given if k in OF_SUPPORT]
    if stream == LIGHT and odd:
        raise ValueError(f"light readings are points, so {odd} have no meaning")
    if stream == GPS and criteria.min_n_base is not None:
        raise ValueError("gps does not say how much a value rests on: no min_n_base")
    if stream != ACC and criteria.min_epoch_coverage is not None:
        raise ValueError("only the accelerometer has epochs")


class ReliabilitySettings(_Strict):
    """Periods that are compared within a person.

    Attributes:
        studies: Studies whose windows are compared; all by default.
        period_days: Length of a period in study days.
        n_periods: Periods from the start of each enrollment, one after the other.
        gap_days: Days left out between two periods.
        block_days: Length of the blocks of days that are drawn together for the
            uncertainty within a person.
        min_windows: Fewest windows with a value in a period.
    """

    studies: list[str] | None = None
    period_days: int = Field(7, ge=1)
    n_periods: int = Field(2, ge=2, le=12)
    gap_days: int = Field(0, ge=0)
    block_days: int = Field(2, ge=1)
    min_windows: int = Field(3, ge=1)


class LossSettings(_Strict):
    """Controlled loss of recorded rows.

    The time of each study day is divided into slots, and the same number of slots is
    removed under every pattern.

    Attributes:
        studies: Studies that are computed again; all but the hourly one by default.
        slot_ms: Width of a slot.
        retained: Shares of the day that are kept.
        patterns: ``distributed``: single slots. ``contiguous``: one outage a day.
            ``repeated``: ``n_outages`` outages a day.
        replicates: Random masks of one kind. They are repeats of one recording and
            never count as persons or windows of their own.
        placements: Where one contiguous outage a day of ``placement_retained``
            lies: ``active`` or ``quiet`` hours, or a local clock time ``HH:MM``.
        thin: Stream -> keep one of so many readings; ``nominal_ms`` is the step
            in which they are counted.
    """

    studies: list[str] | None = None
    slot_ms: int = Field(300_000, ge=1000, le=3_600_000)
    retained: list[float] = Field(default_factory=lambda: [0.9, 0.7, 0.5, 0.3])
    patterns: list[Literal["distributed", "contiguous", "repeated"]] = Field(
        default_factory=lambda: ["distributed", "contiguous", "repeated"]
    )
    n_outages: int = Field(4, ge=2)
    replicates: int = Field(2, ge=1, le=100)
    placements: list[str] = Field(default_factory=lambda: ["active", "quiet"])
    placement_retained: float = Field(0.7, gt=0, lt=1)
    thin: dict[Stream, int] = Field(default_factory=dict)
    nominal_ms: dict[Stream, int] = Field(
        default_factory=lambda: {"accelerometer": 200}
    )

    @field_validator("retained")
    @classmethod
    def _shares(cls, shares):
        if any(not 0 < s < 1 for s in shares) or len(set(shares)) != len(shares):
            raise ValueError("retained shares are different numbers between 0 and 1")
        return sorted(shares, reverse=True)

    @field_validator("placements")
    @classmethod
    def _known_places(cls, places):
        for place in places:
            if place not in PLACES[1:]:
                clock_minutes(place)
        return places

    @model_validator(mode="after")
    def _steps(self):
        for stream, keep in self.thin.items():
            if keep < 2 or stream not in self.nominal_ms:
                raise ValueError("thin keeps one of two or more and needs nominal_ms")
        return self


class SynchronySettings(_Strict):
    """The same loss for each sensor on its own, or for all at the same time."""

    retained: list[float] = Field(default_factory=lambda: [0.5])
    patterns: list[Literal["distributed", "contiguous", "repeated"]] = Field(
        default_factory=lambda: ["contiguous"]
    )
    replicates: int = Field(2, ge=1, le=100)


class MechanismSettings(_Strict):
    """Loss that depends on chance, on the calendar or on activity.

    ``low_share`` of the days of each enrollment keep only ``low_retained`` of their
    time and the others all. The number of such days is the same for each kind, which
    decides only which days they are.
    """

    kinds: list[Literal["random", "calendar", "activity"]] = Field(
        default_factory=lambda: ["random", "calendar", "activity"]
    )
    low_share: float = Field(0.4, gt=0, lt=1)
    low_retained: float = Field(0.2, gt=0, lt=1)
    replicates: int = Field(2, ge=1, le=100)


class TimingSettings(_Strict):
    """How recorded times are described.

    Attributes:
        nominal_ms: Stream -> declared time between two readings. A sensor without
            an entry has no schedule, so nothing is called missing. Light takes none.
        burst_ms: Shorter intervals count as a burst.
        gap_ms: Longer ones count as a gap.
        jitter_strata: Limits of the strata of jitter: the spread of the middle half
            of the intervals over their median.
        known_motion: Also sample one known motion at several schedules.
        known_motion_minutes: Its length.
    """

    nominal_ms: dict[Literal["gps", "accelerometer"], int] = Field(
        default_factory=lambda: {"accelerometer": 200}
    )
    burst_ms: dict[Stream, int] = Field(
        default_factory=lambda: {
            "gps": 1000, "accelerometer": 100, "ambient_light": 500,
        }
    )  # fmt: skip
    gap_ms: dict[Stream, int] = Field(
        default_factory=lambda: {
            "gps": 60_000, "accelerometer": 250, "ambient_light": 600_000,
        }
    )  # fmt: skip
    jitter_strata: list[float] = Field(default_factory=lambda: [0.05, 0.25])
    known_motion: bool = True
    known_motion_minutes: int = Field(5, ge=1, le=60)


class Candidate(_Strict):
    """A rule that is compared with the shipped ones. It never decides anything.

    ``epoch_rules`` names a set of ``ThresholdSettings.epoch_rules``. The value is then
    the mean over the epochs that pass it.
    """

    stream: Stream
    measures: list[str] = Field(min_length=1)
    version: str = "1"
    require: Criteria = Field(default_factory=Criteria)
    epoch_rules: str | None = None

    @model_validator(mode="after")
    def _fits(self):
        _fits_sensor(self.stream, self.require)
        needs = self.require.min_epoch_coverage is not None
        if (needs or self.epoch_rules) and self.stream != "accelerometer":
            raise ValueError("only the accelerometer has epochs")
        if needs and self.epoch_rules is None:
            raise ValueError("min_epoch_coverage needs epoch_rules")
        return self


class ThresholdSettings(_Strict):
    """Candidate rules and how they are judged.

    Attributes:
        version: Version of this grid.
        candidates: Name -> rule.
        epoch_rules: Name -> rule for accelerometer epochs, always a candidate.
        development_share: Share of the persons in whom a rule may be chosen.
        max_error: Measure -> largest mean absolute error that is accepted. In
            development the rule with the most windows left among those within it is
            chosen. Without an entry nothing is chosen.
        min_participants: Fewest persons in each part for a recommendation.
    """

    version: str = "1"
    candidates: dict[str, Candidate] = Field(default_factory=dict)
    epoch_rules: dict[str, dict[str, Any]] = Field(default_factory=dict)
    development_share: float = Field(0.5, gt=0, lt=1)
    max_error: dict[str, float] = Field(default_factory=dict)
    min_participants: int = Field(20, ge=2)

    @model_validator(mode="after")
    def _known(self):
        for name, rule in self.candidates.items():
            if name.startswith("shipped:"):
                raise ValueError("shipped: is the prefix of the rules in use")
            if rule.epoch_rules not in (None, *self.epoch_rules):
                raise ValueError(f"{name} names an unknown rule for epochs")
        for name, rule in self.candidates.items():
            if rule.epoch_rules is None:
                continue
            covered = self.profiles[rule.epoch_rules].measures
            if not set(rule.measures) <= set(covered):
                raise ValueError(f"{name} asks for a measure its epoch_rules lack")
        self.profiles  # noqa: B018 - checks them
        return self

    @property
    def profiles(self) -> dict[str, EligibilityProfile]:
        """The rules for epochs. Whatever is written, they are candidates."""
        return {
            name: EligibilityProfile.model_validate(
                {**raw, "rule_status": "candidate", "min_window_epoch_coverage": None}
            )
            for name, raw in self.epoch_rules.items()
        }


#: Lengths of windows that are compared, shortest first.
SCALES = ("1_minute", "5_minutes", "1_hour", "1_day", "1_week", "whole_enrollment")
ScaleName = Literal[
    "1_minute", "5_minutes", "1_hour", "1_day", "1_week", "whole_enrollment"
]


class ScaleSettings(_Strict):
    """Where windows of each of the six lengths come from.

    A reference study whose windows have a length is used for it without being named.

    Attributes:
        published: Length -> label of the study to take, when several have it.
        compute: Lengths that the sensors' own workflows make of the recordings of
            ``base``, in a folder of this validation study.
        base: Label of the study whose recordings are read for that; the first one that
            is not ``hourly`` by default.
        days: Windows shorter than a day are made for so many study days from the start
            of each enrollment. None: for all of it.
    """

    published: dict[ScaleName, str] = Field(default_factory=dict)
    compute: list[ScaleName] = Field(default_factory=list)
    base: str | None = None
    days: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def _one_source(self):
        if len(set(self.compute)) != len(self.compute):
            raise ValueError("compute names a length twice")
        both = sorted(set(self.published) & set(self.compute))
        if both:
            raise ValueError(f"{both} are both published and to be computed")
        return self


class ResolutionSettings(_Strict):
    """Lengths of windows, and bins that are counted again.

    ``anchors`` and ``partial`` count the bins of the same windows with every other
    anchor and way to treat cut bins. ``scales`` compares windows of six lengths with one
    rule for bins.
    """

    scales: ScaleSettings = Field(default_factory=ScaleSettings)

    anchors: list[Literal["window_start", "utc_epoch"]] = Field(
        default_factory=lambda: ["window_start", "utc_epoch"]
    )
    partial: list[Literal["exclude", "clip"]] = Field(
        default_factory=lambda: ["exclude", "clip"]
    )
    studies: list[str] | None = None


class StatisticsSettings(_Strict):
    """Uncertainty. Persons are drawn, with all their windows and repeats.

    Below ``min_participants`` there is no interval, and the reason is given.
    """

    n_bootstrap: int = Field(1000, ge=100, le=10_000)
    confidence: float = Field(0.95, gt=0.5, lt=1)
    min_participants: int = Field(8, ge=3)


class ComputationSettings(_Strict):
    """How the work is done. No result depends on it."""

    workers: int = Field(1, ge=1)
    memory_fraction: float = Field(0.5, gt=0, le=0.5)


class ValidationStudy(_Strict):
    """A validation run.

    Attributes:
        name: Its folder.
        version: Version of the choices in the file.
        is_synthetic: The studies are made up. Every figure then says so.
        seed: Start of all random choices.
        studies: Label -> study file of a published multimodal study.
        hourly: Label of the one whose windows are local clock hours.
        correspondence: Table of enrollments that are the same in two studies although
            their names or studies differ, each with evidence.
        activity_measure: Accelerometer measure that tells active from quiet hours.
        day_support_fraction: Supported share from which a day counts as supported.
        reference_windows: Stream -> what makes a window a reference window.
        analyses: Questions to answer; all by default.
        figures: Measures that get figures of their own; all by default.
    """

    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    version: str = "1"
    output_dir: Path
    is_synthetic: bool = False
    seed: int = Field(0, ge=0)
    studies: dict[str, Path] = Field(min_length=1)
    hourly: str | None = None
    correspondence: Path | None = None
    activity_measure: str = "mad_native_5hz"
    day_support_fraction: float = Field(0.25, gt=0, le=1)
    reference_windows: dict[Stream, ReferenceCriteria]
    analyses: list[
        Literal["reliability", "sampling", "missingness", "thresholds", "resolution"]
    ] = Field(default_factory=lambda: list(QUESTIONS.values()))
    figures: list[str] | None = None
    reliability: ReliabilitySettings = Field(default_factory=ReliabilitySettings)
    loss: LossSettings = Field(default_factory=LossSettings)
    synchrony: SynchronySettings = Field(default_factory=SynchronySettings)
    mechanisms: MechanismSettings = Field(default_factory=MechanismSettings)
    timing: TimingSettings = Field(default_factory=TimingSettings)
    thresholds: ThresholdSettings = Field(default_factory=ThresholdSettings)
    resolution: ResolutionSettings = Field(default_factory=ResolutionSettings)
    statistics: StatisticsSettings = Field(default_factory=StatisticsSettings)
    computation: ComputationSettings = Field(default_factory=ComputationSettings)

    @model_validator(mode="after")
    def _labels(self):
        named = [self.hourly] if self.hourly else []
        for own in (self.reliability, self.loss, self.resolution):
            named += own.studies or []
        unknown = sorted(set(named) - set(self.studies))
        if unknown:
            raise ValueError(f"no study is called {unknown}")
        own = self.resolution.scales
        named = {*own.published.values(), own.base} - {None, *self.studies}
        if named:
            raise ValueError(f"no study is called {sorted(named)}")
        if self.hourly in (self.loss.studies or []):
            raise ValueError("the hourly study describes hours; loss needs another")
        for stream in STREAMS:
            if stream not in self.reference_windows:
                raise ValueError(f"reference_windows lacks {stream}")
            _fits_sensor(stream, self.reference_windows[stream])
        rule = self.reference_windows[ACC].epoch_rules
        if (
            rule
            and not rule.startswith(SHIPPED)
            and rule not in (self.thresholds.epoch_rules)
        ):
            raise ValueError("reference_windows names an unknown rule for epochs")
        return self

    @property
    def root(self) -> Path:
        """The folder of this run. No multimodal or sensor study writes there."""
        return self.output_dir / "validation" / self.name

    def wants(self, question: str) -> bool:
        return question in self.analyses

    def studies_of(self, part) -> list[str]:
        """The studies that a part of the run uses."""
        if part.studies is not None:
            return list(part.studies)
        return [s for s in self.studies if s != self.hourly]


def load_validation_study(path: str | Path) -> ValidationStudy:
    """Reads a study file. Paths in it are relative to the file.

    Raises:
        ValueError: A setting is missing, unknown or invalid.
    """
    path = Path(path).resolve()
    study = ValidationStudy.model_validate(yaml.safe_load(path.read_text()))
    base = path.parent
    study.output_dir = (base / study.output_dir).resolve()
    study.studies = {k: (base / p).resolve() for k, p in study.studies.items()}
    if study.correspondence is not None:
        study.correspondence = (base / study.correspondence).resolve()
    return study
