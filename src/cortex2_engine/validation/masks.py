"""Which recorded times an experiment takes away.

A mask is a set of times, made without looking at the recording. Rows whose time lies in
it are left out before the sensor's own workflow sees them; the others keep their times
and values. The result cannot depend on how a file is read.

Each study day is divided into slots, and every pattern removes the same number of them.

A placed outage lies at one time of every study day. A clock time means its place in the
study day: with days from 04:00, 02:00 is on the next date. The outage starts with the
first slot that starts then or later, so never earlier. Where the clock shows the time
twice, the first counts. A time that the clock skips means the moment after the skip, as
for the start of a day. An outage that would reach past the end of its study day is not
moved: the experiment is then not made for the enrollment. :func:`placements_of` says
what was asked for and where the outage came to lie.

The patterns are those of ``features/gps_degradation.py`` and
``features/missingness_simulation.py``. They use times alone and so hold for any sensor.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from cortex2_engine.features.gps_degradation import make_missing_bin_mask
from cortex2_engine.features.missingness_simulation import (
    make_balanced_k_run_missing_bin_mask,
)
from cortex2_engine.io.products import digest
from cortex2_engine.multimodal.config import STREAMS
from cortex2_engine.validation.config import PLACES, ValidationStudy
from cortex2_engine.windows.interval_sets import contains, intersect, interval_set
from cortex2_engine.windows.local_time import LocalClock, clock_minutes

HOUR_MS = 3_600_000
_EVER = 2**61


class NotIdentifiable(ValueError):
    """What an experiment asks for cannot be told from the recordings."""


@dataclass(frozen=True)
class Experiment:
    """One way to take rows away, or to count bins.

    Attributes:
        study_label: Study it is applied to.
        family: control, loss, placement, thinning, mechanism, synchrony or bins.
        pattern: none, distributed, contiguous, repeated, complete or thinned.
        retained: Share of a day's slots that is kept.
        n_outages: Outages a day.
        placement: Where one outage lies: random, active, quiet or a clock time.
        mechanism: What decides which days are affected; empty: all of them are.
        synchronized: All sensors lose the same slots.
        replicate: Number of the random mask.
        anchor, partial: Bins, where they differ from the study's.
    """

    study_label: str
    family: str
    pattern: str = "none"
    retained: float = 1.0
    n_outages: int = 0
    placement: str = "random"
    mechanism: str = ""
    synchronized: bool = False
    replicate: int = 0
    slot_ms: int = 0
    low_share: float = 0.0
    anchor: str = ""
    partial: str = ""
    keep_one_of: tuple[tuple[str, int, int], ...] = ()

    @property
    def is_random(self) -> bool:
        """Whether a seed has any part in it."""
        placed = self.pattern == "contiguous" and self.placement != "random"
        return self.pattern in ("distributed", "contiguous", "repeated") and not (
            placed and not self.mechanism
        )

    @property
    def id(self) -> str:
        """Names the experiment by what it is, not by its place in a list."""
        return digest(asdict(self))[:16]

    @property
    def group(self) -> str:
        """The same for all repeats."""
        return digest({**asdict(self), "replicate": 0})[:16]


def experiments_of(study: ValidationStudy) -> list[Experiment]:
    """All experiments of a run that need rows, controls first."""
    loss = study.loss
    out: list[Experiment] = []
    for label in study.studies_of(loss):
        out.append(Experiment(label, "control"))
        if not any(study.wants(q) for q in ("reliability", "sampling", "thresholds")):
            continue
        out.append(Experiment(label, "loss", "complete", 0.0))
        for pattern in loss.patterns:
            n = {"distributed": 0, "contiguous": 1}.get(pattern, loss.n_outages)
            out += [
                Experiment(
                    label, "loss", pattern, share, n, replicate=r, slot_ms=loss.slot_ms
                )
                for share in loss.retained
                for r in range(loss.replicates)
            ]
        out += [
            Experiment(
                label, "placement", "contiguous", loss.placement_retained, 1,
                placement=place, slot_ms=loss.slot_ms,
            )
            for place in loss.placements
        ]  # fmt: skip
        if loss.thin:
            thin = tuple((s, loss.nominal_ms[s], n) for s, n in loss.thin.items())
            out.append(Experiment(label, "thinning", "thinned", keep_one_of=thin))
    if study.wants("missingness"):
        own = study.mechanisms
        for label in study.studies_of(loss):
            out += [
                Experiment(
                    label, "mechanism", "distributed", own.low_retained,
                    mechanism=kind, replicate=r, slot_ms=loss.slot_ms,
                    low_share=own.low_share,
                )
                for kind in own.kinds
                for r in range(own.replicates)
            ]  # fmt: skip
    if study.wants("resolution"):
        own = study.synchrony
        for label in study.studies_of(loss):
            out += [
                Experiment(
                    label, "synchrony", pattern, share,
                    {"distributed": 0, "contiguous": 1}.get(pattern, loss.n_outages),
                    synchronized=both, replicate=r, slot_ms=loss.slot_ms,
                )
                for pattern in own.patterns
                for share in own.retained
                for both in (False, True)
                for r in range(own.replicates)
            ]  # fmt: skip
        for label in study.studies_of(study.resolution):
            out += [
                Experiment(label, "bins", anchor=anchor, partial=partial)
                for anchor in study.resolution.anchors
                for partial in study.resolution.partial
            ]
        # Bins are compared with the same windows counted as the study does.
        with_bins = {e.study_label for e in out if e.family == "bins"}
        out += [Experiment(label, "control") for label in sorted(with_bins)]
    first = [e for e in out if e.family == "control"]
    return list(dict.fromkeys([*first, *out]))


def seed_of(start: int, *identity) -> int:
    """A seed that rests on what it is for, and on nothing else.

    The order of the work, the number of workers and what was done before cannot
    change it.
    """
    return int(digest([start, *map(str, identity)])[:15], 16)


@dataclass(frozen=True)
class Day:
    """A study day with its slots.

    Attributes:
        date: The local date on which it starts, YYYY-MM-DD.
        opens_min: Minutes from that midnight to the start of a day by the clock.
    """

    start_ms: int
    end_ms: int
    weekday: int
    date: str
    opens_min: int


def days_of(start_ms: int, end_ms: int, timezone: str, day_start: str) -> list[Day]:
    """The study days that an enrollment touches, whole."""
    table = LocalClock(start_ms, end_ms, timezone).days(day_start)
    return [
        Day(
            int(r.start_ms),
            int(r.end_ms),
            int(r.day.weekday()),
            f"{r.day:%Y-%m-%d}",
            clock_minutes(day_start),
        )
        for r in table.itertuples()
    ]


class Activity:
    """The accelerometer's published value of each whole clock hour.

    An hour without a value is not known to be quiet, so it is never ranked. The value of
    an hour says nothing of the time before its start or after its end.

    Args:
        hours: Start of a whole hour -> its value.
    """

    def __init__(self, hours: Mapping[int, float]):
        known = {int(k): float(v) for k, v in hours.items() if np.isfinite(v)}
        self.starts = np.array(sorted(known), dtype=np.int64)
        self.values = np.array([known[s] for s in self.starts.tolist()], dtype=float)

    def at(self, times: np.ndarray) -> np.ndarray:
        """The value of the hour that holds each time; NaN where there is none."""
        times = np.asarray(times, dtype=np.int64)
        out = np.full(len(times), np.nan)
        if not len(self.starts):
            return out
        place = np.searchsorted(self.starts, times, "right") - 1
        found = (place >= 0) & (times - self.starts[np.maximum(place, 0)] < HOUR_MS)
        out[found] = self.values[place[found]]
        return out

    def between(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Mean over intervals of an hour at most; NaN where any part is not known."""
        starts, ends = (np.asarray(v, dtype=np.int64) for v in (starts, ends))
        first, last = self.at(starts), self.at(ends - 1)
        if not len(self.starts):
            return first
        place = np.maximum(np.searchsorted(self.starts, starts, "right") - 1, 0)
        edge = self.starts[place] + HOUR_MS
        share = (np.minimum(ends, edge) - starts) / (ends - starts)
        # An interval over an edge needs the hour that starts there.
        joined = first * share + last * (1 - share)
        follows = np.isin(edge, self.starts)
        return np.where(share >= 1, first, np.where(follows, joined, np.nan))

    def of_day(self, day: Day) -> float:
        """Mean over the hours inside a day that have a value; NaN without any."""
        inside = (self.starts >= day.start_ms) & (self.starts + HOUR_MS <= day.end_ms)
        return float(self.values[inside].mean()) if inside.any() else np.nan

    def fingerprint(self) -> str:
        return digest([self.starts.tolist(), self.values.tolist()])


def n_removed(n_slots: int, retained: float) -> int:
    """Slots that every pattern removes of a day."""
    return min(max(round((1.0 - retained) * n_slots), 0), n_slots)


#: Why a placed outage is not where the clock time was asked for.
ROUNDED, SKIPPED, TWICE = "rounded_up_to_a_slot", "clock_time_skipped", "first_of_two"
NO_ROOM = "outage_does_not_fit_between_its_clock_time_and_the_end_of_the_day"


def wanted_time(place: str, day: Day, timezone: str) -> tuple[pd.Timestamp, int, str]:
    """A clock time in a study day: the local time, its moment, and what was special.

    Returns:
        Local time without a zone, UTC milliseconds, and :data:`SKIPPED`,
        :data:`TWICE` or an empty text.
    """
    minute = clock_minutes(place)
    if minute < day.opens_min:  # After midnight, on the date after the day began.
        minute += 24 * 60
    local = pd.Timestamp(day.date) + pd.Timedelta(minutes=minute)
    first, last = (
        local.tz_localize(timezone, ambiguous=dst, nonexistent="shift_forward")
        for dst in (True, False)
    )
    word = ""
    if first.tz_localize(None) != local:
        word = SKIPPED
    elif first != last:
        word = TWICE
    return local, int(min(first, last).value // 10**6), word


def _placed(experiment, day: Day, starts, ends, n: int, activity, timezone) -> int:
    """First slot of an outage that is placed on purpose."""
    place = experiment.placement
    if place not in PLACES:
        _, moment, _ = wanted_time(place, day, timezone)
        first = int(np.searchsorted(starts, moment, "left"))
        if first + n > len(starts):
            raise NotIdentifiable(NO_ROOM)
        return first
    values = None if activity is None else activity.between(starts, ends)
    if values is None or not np.isfinite(values).any():
        raise NotIdentifiable("no_activity_known")
    # Only outages whose every slot lies in an hour with a value can be compared.
    sums = np.convolve(np.nan_to_num(values), np.ones(n), "valid")
    known = np.convolve(np.isfinite(values), np.ones(n), "valid") > n - 0.5
    if not known.any():
        raise NotIdentifiable("activity_not_known_for_any_outage_of_this_length")
    order = np.where(known, sums if place == "quiet" else -sums, np.inf)
    return int(np.argmin(order))


def placements_of(
    experiment: Experiment, masks: dict[str, Mask] | None, days: list[Day], timezone
) -> list[dict]:
    """What a placed outage was asked to be on each day, and where it lies.

    Args:
        masks: From :func:`masks_of`; None when it could not be made.
    """
    out = []
    for day in days:
        row = {
            "study_date": day.date,
            "requested": experiment.placement,
            "requested_local": None,
            "start_ms": None,
            "end_ms": None,
            "start_local": None,
            "note": None,
        }
        moment, note = None, ""
        if experiment.placement not in PLACES:
            local, moment, note = wanted_time(experiment.placement, day, timezone)
            row["requested_local"] = f"{local:%Y-%m-%dT%H:%M}"
        if masks is not None:
            removed = next(iter(masks.values())).removed
            own = intersect(removed, interval_set([day.start_ms], [day.end_ms]))
            if len(own):
                start = int(own[0, 0])
                shown = pd.Timestamp(start, unit="ms", tz="UTC").tz_convert(timezone)
                row |= {"start_ms": start, "end_ms": int(own[-1, 1])}
                row["start_local"] = shown.isoformat()
                if moment is not None and start != moment:
                    note = "|".join(filter(None, (note, ROUNDED)))
        out.append(row | {"note": note or None})
    return out


def _of_day(experiment: Experiment, day: Day, seed: int, activity, timezone):
    """The removed slots of one day as an array of starts, and their width."""
    width = experiment.slot_ms
    starts = np.arange(day.start_ms, day.end_ms, width, dtype=np.int64)
    n = n_removed(len(starts), experiment.retained)
    if n == 0:
        return starts[:0]
    if n == len(starts):
        return starts
    bounds = {
        "window_start_ms": day.start_ms,
        "window_end_ms": day.end_ms,
        "target_coverage": experiment.retained,
        "bin_size_ms": width,
        "seed": seed,
    }
    if experiment.pattern == "repeated":
        if experiment.n_outages > min(n, len(starts) - n + 1):
            raise NotIdentifiable("too_few_slots_for_so_many_outages")
        mask, _ = make_balanced_k_run_missing_bin_mask(
            **bounds, n_runs=experiment.n_outages
        )
    elif experiment.placement == "random":
        mask, _ = make_missing_bin_mask(**bounds, pattern=experiment.pattern)
    else:
        mask = np.zeros(len(starts), dtype=bool)
        ends = np.minimum(starts + width, day.end_ms)
        first = _placed(experiment, day, starts, ends, n, activity, timezone)
        mask[first : first + n] = True
    if int(mask.sum()) != n:
        raise RuntimeError("A pattern removed another number of slots.")
    return starts[mask]


def _affected(experiment: Experiment, days: list[Day], seed: int, activity):
    """The days that lose time, by what decides about it. Always equally many."""
    if not experiment.mechanism:
        return days
    n = round(experiment.low_share * len(days))
    if not n:
        raise NotIdentifiable("too_few_days")
    # Ties, and everything under ``random``, are broken by chance.
    chance = np.random.default_rng(seed).permutation(len(days))
    if experiment.mechanism == "calendar":
        first = np.array([d.weekday < 5 for d in days], dtype=float)
    elif experiment.mechanism == "activity":
        values = np.array(
            [np.nan if activity is None else activity.of_day(d) for d in days]
        )
        if np.isfinite(values).sum() < max(n, 2):
            raise NotIdentifiable("activity_not_known_for_enough_days")
        first = np.where(np.isfinite(values), -values, np.inf)
    else:
        first = np.zeros(len(days))
    chosen = np.lexsort([chance, first])[:n]
    return [days[i] for i in sorted(chosen.tolist())]


@dataclass(frozen=True)
class Mask:
    """What one source loses.

    Attributes:
        removed: The time that is taken away.
        step_ms, keep_one_of: For thinning: of the steps numbered from 1970, only
            each so many-th is kept.
    """

    removed: np.ndarray
    step_ms: int = 0
    keep_one_of: int = 1

    def keep(self, times: np.ndarray) -> np.ndarray:
        """Which rows stay. A row without a usable time is none of its business."""
        times = np.asarray(times, dtype=np.float64)
        dated = np.abs(times) < 2.0**53
        whole = np.where(dated, times, 0).astype(np.int64)
        gone = contains(self.removed, whole)
        if self.keep_one_of > 1:
            gone |= (whole // self.step_ms) % self.keep_one_of != 0
        return ~(gone & dated)

    @property
    def is_empty(self) -> bool:
        return not len(self.removed) and self.keep_one_of == 1


def masks_of(
    experiment: Experiment,
    *,
    seed: int,
    enrollment_id: str,
    days: list[Day],
    timezone: str,
    activity: Activity | None = None,
) -> dict[str, Mask]:
    """The mask of every sensor in one enrollment.

    Raises:
        NotIdentifiable: The recordings do not say where the loss would lie.
    """
    nothing = interval_set([], [])
    if experiment.pattern == "complete":
        return {s: Mask(interval_set([-_EVER], [_EVER])) for s in STREAMS}
    if experiment.pattern == "thinned":
        own = {s: Mask(nothing, step, n) for s, step, n in experiment.keep_one_of}
        return {s: own.get(s, Mask(nothing)) for s in STREAMS}
    if experiment.pattern == "none":
        return {s: Mask(nothing) for s in STREAMS}
    out = {}
    for stream in STREAMS:
        whose = "all" if experiment.synchronized else stream
        identity = (
            experiment.family, experiment.pattern, experiment.retained,
            experiment.placement, experiment.replicate, enrollment_id,
        )  # fmt: skip
        affected = _affected(
            experiment,
            days,
            seed_of(seed, "days", experiment.replicate, enrollment_id),
            activity,
        )
        starts = [
            _of_day(
                experiment, d, seed_of(seed, *identity, whose, d.start_ms), activity,
                timezone,
            )
            for d in affected
        ]  # fmt: skip
        ends = [
            np.minimum(s + experiment.slot_ms, d.end_ms)
            for s, d in zip(starts, affected, strict=True)
        ]
        if starts:
            removed = interval_set(np.concatenate(starts), np.concatenate(ends))
        else:
            removed = nothing
        out[stream] = Mask(removed)
    return out
