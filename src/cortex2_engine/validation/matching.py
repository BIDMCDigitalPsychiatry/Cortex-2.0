"""Windows of several lengths over the same time of the same enrollments and sources.

A comparison names its lengths. It uses an enrollment only when the studies of all these
lengths are verified to have it, and of that enrollment only time that whole windows of
every length fill exactly. Such time comes in stretches: a stretch lies between two
moments at which windows of every length begin or end, without such a moment inside, and
every length covers all of it. The windows of each length in a stretch are therefore whole
and cover the same milliseconds. One pass over the bounds finds the most time for which
this holds, so nothing has to be repeated until it is stable, and no window is cut.

A stretch is then checked for each sensor: the studies link the same sources over all of
it, were given the same rows of them (``proofs.py``) and read them by the same rules, no
window of it has several devices that its study does not join, and at every length the
windows hold the same number of observations. For each measure the values of a stretch must
rest on the same evidence of the same device at every length. A stretch that fails is left out at every length at once, with the reason, so that
the time of all lengths stays the same.

Values are compared within an enrollment first. A person with several enrollments has the
mean of these comparisons and counts once.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import reduce

import numpy as np
import pandas as pd

from cortex2_engine.io.products import digest
from cortex2_engine.multimodal.config import STREAMS
from cortex2_engine.validation.config import SCALES
from cortex2_engine.validation.ownership import Ownership
from cortex2_engine.validation.proofs import (
    OTHER_VERSION,
    UNCLEAR,
    UNPROVEN,
    Proof,
    changes,
    gap_of,
    holding,
    touching,
)
from cortex2_engine.validation.references import Reference, is_blocked
from cortex2_engine.windows.interval_sets import (
    intersect_all,
    interval_set,
    length_within,
    subtract,
    unite,
)

MATCHING_VERSION = "2.0"
MINUTE, FIVE, HOUR, DAY, WEEK, WHOLE = SCALES
#: Length that the others are held against. Every comparison has it.
COMMON_SCALE = DAY

# Why a comparison, an enrollment or a stretch is left out. Reasons of ownership.py come
# before these.
NO_MEMBER = "a_length_of_this_comparison_has_no_windows"
NOT_ONE = "the_studies_match_this_enrollment_to_different_ones"
OTHER_BOUNDS = "a_whole_enrollment_has_other_bounds_in_another_study"
NO_WINDOW = "the_enrollment_has_no_window_of_one_of_the_lengths"
NO_COMMON = "no_window_of_this_length_in_the_time_that_all_scales_have"
NOT_HERE = "sensor_not_in_every_study"
OTHER_SETTINGS = "the_studies_read_the_sensor_by_different_rules"
OTHER_SOURCES = "the_studies_link_different_sources_at_this_time"
BLOCKED = "several_devices_that_a_study_does_not_join"
OTHER_READINGS = "the_studies_do_not_have_the_same_observations"
NOT_MEASURED = "measure_not_defined_at_every_length"
OTHER_MEASURE = "the_studies_define_the_measure_differently"
NOTHING = "no_value_at_any_length"
MISSING = "no_value_at_one_of_the_lengths"
OTHER_EVIDENCE = "values_rest_on_different_evidence"


@dataclass(frozen=True)
class Comparison:
    """Lengths that are compared at once, all over the same time."""

    name: str
    members: tuple[str, ...]


#: Every comparison that is made. The first has all lengths at once, the next two are
#: groups of lengths, and the others are pairs. None stands for another.
COMPARISONS = (
    Comparison("all_six_lengths", tuple(SCALES)),
    Comparison("minutes_to_day", (MINUTE, FIVE, HOUR, DAY)),
    Comparison("hour_day_week", (HOUR, DAY, WEEK)),
    *(
        Comparison(f"{s}_with_{DAY}", tuple(k for k in SCALES if k in (s, DAY)))
        for s in SCALES
        if s != DAY
    ),
)


def tally(reasons: Sequence[str | None], amounts: Sequence[int]) -> str | None:
    """Reasons with how much each took away, joined by ``|``. None: there is none."""
    reasons = np.array(reasons, dtype=object)
    found = pd.Series(amounts, dtype="int64").groupby(reasons).sum()
    return "|".join(f"{k}:{n}" for k, n in found.items()) or None


def most_common(reasons: Iterable[str | None]) -> str | None:
    found = Counter(r for r in reasons if r is not None)
    return min(found, key=lambda r: (-found[r], r)) if found else None


@dataclass
class Values:
    """One measure at one length, added up over every stretch of a comparison."""

    n_asked: int
    n_with_value: int
    why_without: str | None
    unit: str | None
    definitions: frozenset
    n_rows: np.ndarray
    n: np.ndarray
    total: np.ndarray
    base: np.ndarray
    has_base: np.ndarray
    device: tuple[np.ndarray, np.ndarray]


@dataclass
class Match:
    """The enrollments and stretches of one comparison.

    Attributes:
        members: Length -> its windows, as ``scales.py`` counts them.
        reason: Why there is no comparison at all.
        persons, why: Of every enrollment: whose it is, and why it is left out.
        place: Label -> enrollment there -> its number in ``persons``.
        apart: Label -> enrollment that is none of these -> why.
        unit, start, end: Of every stretch.
        block: Length -> for each of its windows the stretch it lies in, or -1.
        refused: Sensor -> for each stretch why it is left out for that sensor.
        versions: Sensor -> for each length how many enrollments its study has with the
            recording of the study of the common length.
    """

    comparison: Comparison
    members: dict[str, object]
    reason: str | None = None
    persons: np.ndarray = field(default_factory=lambda: np.empty(0, object))
    why: np.ndarray = field(default_factory=lambda: np.empty(0, object))
    place: dict[str, dict[str, int]] = field(default_factory=dict)
    apart: dict[str, dict[str, str]] = field(default_factory=dict)
    unit: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    start: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    end: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    block: dict[str, np.ndarray] = field(default_factory=dict)
    refused: dict[str, np.ndarray] = field(default_factory=dict)
    values: dict[str, dict[tuple[str, str], Values]] = field(default_factory=dict)
    versions: dict[str, list[dict]] = field(default_factory=dict)
    _seen: dict[tuple[str, str], tuple] = field(default_factory=dict)

    # Which windows ----------------------------------------------------------------------

    @property
    def streams(self) -> list[str]:
        """Sensors that any of the studies has."""
        known = {s for w in self.members.values() for s in w.reference.study.sensors}
        return [s for s in STREAMS if s in known]

    def stretches(self, streams: Iterable[str]) -> np.ndarray:
        """Why each stretch is left out for some sensors together; None: it is not."""
        out = np.full(len(self.unit), None, dtype=object)
        for stream in streams if self.reason is None else ():
            free = np.equal(out, None)
            out[free] = self.refused[stream][free]
        return out

    def windows(self, scale: str, stretches: np.ndarray) -> np.ndarray:
        """Why each window of a length is left out; None: it is in the comparison."""
        table = self.members[scale].table
        out = np.full(len(table), self.reason or NO_COMMON, dtype=object)
        if self.reason is not None:
            return out
        block = self.block[scale]
        out[block >= 0] = stretches[block[block >= 0]]
        for enrollment, rows in self.members[scale].rows_of.items():
            why = self._why_not(scale, enrollment)
            if why is not None:
                out[rows] = why
        return out

    def enrollments(self, scale: str, windows: np.ndarray) -> list[str | None]:
        """Why each enrollment of the study of a length is left out; None: it is not."""
        own = self.members[scale]
        out = []
        for enrollment in own.reference.enrollments:
            rows = own.rows_of.get(enrollment)
            found = [] if rows is None else windows[rows]
            if any(w is None for w in found):
                out.append(None)
                continue
            why = self.reason or self._why_not(scale, enrollment)
            out.append(why or most_common(found) or NO_WINDOW)
        return out

    def _why_not(self, scale: str, enrollment: str) -> str | None:
        label = self.members[scale].scale.label
        at = self.place[label].get(enrollment)
        return self.apart[label][enrollment] if at is None else self.why[at]

    # Of the sensors ----------------------------------------------------------------------

    def observe(self, scale: str, seen: Mapping[str, tuple]) -> None:
        """Takes what a study says of its windows: observations, support and devices."""
        if self.reason is not None:
            return
        block = self.block[scale]
        inside = block >= 0
        for stream, columns in seen.items():
            self._seen[scale, stream] = tuple(
                np.bincount(block[inside], column[inside], len(self.unit))
                for column in columns
            )

    def evidence(self, scale: str, stream: str, kept: np.ndarray) -> dict:
        """Observations and supported time of a sensor in the stretches of ``kept``."""
        n, supported, has_support, _ = self._seen[scale, stream]
        return {
            "n_observations": int(n[kept].sum()),
            "supported_ms": int(supported[kept].sum())
            if has_support[kept].any()
            else None,
        }

    def judge_sensor(
        self, stream: str, ownership: Ownership, proofs: Mapping[str, Proof]
    ) -> None:
        """Decides for every stretch whether all lengths have the same of a sensor.

        Args:
            proofs: Length -> what its study read of the sensor.
        """
        if self.reason is not None or stream not in self.streams:
            return
        references = {k: w.reference for k, w in self.members.items()}
        out = np.full(len(self.unit), None, dtype=object)
        self.refused[stream] = out
        if any(stream not in r.study.sensors for r in references.values()):
            out[:] = NOT_HERE
            return
        versions = self._other_versions(stream, proofs)
        if len({_reading(r, stream) for r in references.values()}) > 1:
            out[:] = OTHER_SETTINGS
            return
        seen = [self._seen[k, stream] for k in self.members]
        for other in seen[1:]:
            out[other[0] != seen[0][0]] = OTHER_READINGS
        known = ~np.equal(versions, None)
        out[known] = versions[known]
        out[np.any([s[3] > 0 for s in seen], axis=0)] = BLOCKED
        out[self._other_sources(ownership, stream)] = OTHER_SOURCES

    def _other_versions(self, stream: str, proofs: Mapping[str, Proof]) -> np.ndarray:
        """Why the studies are not known to have read the same rows in each stretch."""
        out = np.full(len(self.unit), None, dtype=object)
        told = self.versions[stream] = []
        changed: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        unproven = np.zeros(len(self.unit), dtype=bool)
        for scale in self.members:
            proof = proofs[scale]
            place = self.place[self.members[scale].scale.label]
            lacking = [u for e, u in place.items() if proof.lacks(e)]
            without = np.isin(self.unit, lacking)
            unproven |= without
            if id(proof) not in changed:
                held = touched = np.zeros(len(self.unit), dtype=bool)
                if proof is not proofs[COMMON_SCALE]:
                    held, touched = self._changed(stream, scale, proofs)
                changed[id(proof)] = held, touched
            held, touched = changed[id(proof)]
            out[touched & ~held & np.equal(out, None)] = UNCLEAR
            out[held] = OTHER_VERSION
            told.append(
                {
                    "scale": scale,
                    "n_enrollments": len(np.unique(self.unit)),
                    "n_without_proof": len(np.unique(self.unit[without])),
                    "n_other_version": len(np.unique(self.unit[touched & ~without])),
                    "problem": proof.problem,
                }
            )
        out[unproven] = UNPROVEN
        return out

    def _changed(
        self, stream: str, scale: str, proofs: Mapping[str, Proof]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stretches that hold a changed hour, and those that one may reach."""
        keys, both = ["unit", "source"], (COMMON_SCALE, scale)

        def numbered(name: str, table: pd.DataFrame) -> pd.DataFrame:
            place = self.place[self.members[name].scale.label]
            unit = table["enrollment_id"].map(place)
            own = table[unit.notna()].drop(columns="enrollment_id")
            return own.assign(unit=unit.dropna().astype("int64"))

        tables = [
            (numbered(k, proofs[k].cells), numbered(k, proofs[k].links)) for k in both
        ]
        gap = gap_of([self.members[k].reference for k in both], stream)
        hours, times = changes(*tables, keys, stream, gap)
        where = self.unit, self.start, self.end
        return holding(*where, hours), touching(*where, times)

    def _other_sources(self, ownership: Ownership, stream: str) -> np.ndarray:
        """Stretches in which two studies do not link the same sources all the time."""
        out = np.zeros(len(self.unit), dtype=bool)
        labels = list(self.place)
        if len(labels) < 2:
            return out
        names = {k: {i: e for e, i in own.items()} for k, own in self.place.items()}
        for unit in np.unique(self.unit):
            linked = [ownership.linked(k, names[k][unit], stream) for k in labels]
            nothing = interval_set([], [])
            differ = []
            for source in set().union(*linked):
                first, *others = (own.get(source, nothing) for own in linked)
                for other in others:
                    differ += [subtract(first, other), subtract(other, first)]
            rows = np.flatnonzero(self.unit == unit)
            out[rows] = (
                length_within(unite(differ), self.start[rows], self.end[rows]) > 0
            )
        return out

    # Of the measures ---------------------------------------------------------------------

    def gather(self, scale: str, features: pd.DataFrame, at, codes: dict) -> None:
        """Adds up every measure of a length over each stretch.

        Args:
            features: One row for each window, sensor and measure.
            at: The place of the window of each row in the table of the length, or -1.
            codes: Device -> its number. It is the same dictionary for every length.
        """
        self.values[scale] = {}
        if self.reason is not None:
            return
        block = np.where(at >= 0, self.block[scale][at], -1)
        size = len(self.unit)
        for (stream, measure), rows in features.groupby(
            ["stream", "measure_id"], observed=True
        ).indices.items():
            unit = features["unit"].iloc[rows].dropna()
            rows = rows[block[rows] >= 0]
            own, where = features.iloc[rows], block[rows]
            value = own["value"].to_numpy(float)
            base = own["n_base"].astype("Float64").to_numpy(float, na_value=np.nan)
            has = np.isfinite(value)
            is_kept = np.equal(self.refused[stream], None)[where]
            why = own["reason"].to_numpy(object)[is_kept & ~has]
            named = own["source_participant_id"].astype(str) + "\n"
            named += own["device_id"].astype(str)
            device = np.array(
                [codes.setdefault(d, len(codes)) for d in named[has]], dtype=float
            )
            low, high = np.full(size, np.inf), np.full(size, -np.inf)
            np.minimum.at(low, where[has], device)
            np.maximum.at(high, where[has], device)

            def added(weights, mask, where=where):
                return np.bincount(where[mask], weights[mask], size)

            ones = np.ones(len(rows))
            self.values[scale][stream, measure] = Values(
                int(is_kept.sum()), int((is_kept & has).sum()),
                most_common(None if pd.isna(w) else str(w) for w in why),
                str(unit.iloc[0]) if len(unit) else None,
                frozenset(own["definition"].dropna().astype(str)),
                added(ones, np.ones(len(rows), bool)), added(ones, has),
                added(value, has), added(np.nan_to_num(base), has),
                added(np.isfinite(base).astype(float), has), (low, high),
            )  # fmt: skip

    def compared(self, stream: str, measure: str) -> np.ndarray:
        """Why each stretch is left out for a measure; None: every length has it."""
        out = self.refused[stream].copy()
        found = [self.values[k].get((stream, measure)) for k in self.members]
        free = np.equal(out, None)
        if any(v is None for v in found):
            out[free] = NOT_MEASURED
            return out
        if len(set().union(*(v.definitions for v in found))) > 1:
            out[free] = OTHER_MEASURE
            return out
        first = found[0]
        n = np.array([v.n for v in found])
        same = np.ones(len(out), dtype=bool)
        for v in found:
            same &= (v.device[0] == first.device[0]) & (v.device[1] == first.device[1])
            # A sensor says how much a value rests on. Where it does not, no window may
            # be without a value.
            counted = (v.has_base == v.n) & (first.has_base == first.n)
            same &= np.where(counted, v.base == first.base, v.n == v.n_rows)
        out[free & ~same] = OTHER_EVIDENCE
        out[free & (n == 0).any(axis=0)] = MISSING
        out[free & (n == 0).all(axis=0)] = NOTHING
        return out

    def by_enrollment(self, scale: str, key: tuple[str, str], kept: np.ndarray):
        """Sum and number of the values of every enrollment in the stretches kept."""
        own = self.values[scale][key]
        size = len(self.persons)
        return tuple(
            np.bincount(self.unit[kept], x[kept], size) for x in (own.total, own.n)
        )


def _reading(reference: Reference, stream: str) -> str:
    """What decides which observations of a sensor count, and what they support."""
    own = getattr(reference.settings, stream).model_dump(mode="json")
    own = {k: own[k] for k in _OF_READING if k in own}
    for name in ("chunk_rows", "unreadable_files"):  # A lost file shows in the counts.
        own["ingestion"].pop(name, None)
    return digest(own)


#: Parts of the settings of the sensors that say how readings become observations.
_OF_READING = (
    "ingestion", "signal", "observation_time", "measurement", "fixes", "support",
)  # fmt: skip


def match(
    comparison: Comparison, found: Mapping[str, object], ownership: Ownership
) -> Match:
    """Finds the enrollments and stretches that a comparison rests on.

    Args:
        found: Length -> its windows, for the lengths that have any.
    """
    out = Match(comparison, {k: found[k] for k in comparison.members if k in found})
    if len(out.members) < len(comparison.members):
        out.reason = NO_MEMBER
        return out
    label_of = {k: w.scale.label for k, w in out.members.items()}
    first = label_of[COMMON_SCALE]
    labels = [first, *sorted(set(label_of.values()) - {first})]
    out.place = {k: {} for k in labels}
    bounds = {
        k: tuple(w.table[c].to_numpy(np.int64) for c in ("start_ms", "end_ms"))
        for k, w in out.members.items()
    }
    out.block = {k: np.full(len(w.table), -1) for k, w in out.members.items()}
    names = out.members[COMMON_SCALE].reference.plan.enrollments
    persons, why, stretches, n = [], [], [], 0
    for unit, row in enumerate(names.itertuples()):
        own = {first: str(row.enrollment_id)}
        persons.append(ownership.person(first, row.participant_id))
        reason = _mates(ownership, labels, own)
        for label, enrollment in own.items():
            out.place[label][enrollment] = unit
        rows = {}
        if reason is None:
            if WHOLE in out.members and _differ_in_bounds(ownership, own):
                reason = OTHER_BOUNDS
            rows = {
                k: w.rows_of.get(own[label_of[k]], ()) for k, w in out.members.items()
            }
            if reason is None and any(not len(r) for r in rows.values()):
                reason = NO_WINDOW
        if reason is None:
            windows = {k: tuple(b[rows[k]] for b in bounds[k]) for k in rows}
            low, high = _stretches(list(windows.values()), _common(ownership, own))
            if len(low):
                for k, (start, end) in windows.items():
                    at = np.searchsorted(low, start, "right") - 1
                    inside = (at >= 0) & (end <= high[np.maximum(at, 0)])
                    out.block[k][rows[k][inside]] = n + at[inside]
                stretches.append((np.full(len(low), unit), low, high))
                n += len(low)
            else:
                reason = NO_COMMON
        why.append(reason)
    out.persons = np.array(persons, dtype=object)
    out.why = np.array(why, dtype=object)
    if stretches:
        out.unit, out.start, out.end = (
            np.concatenate(part) for part in zip(*stretches, strict=True)
        )
    out.apart = {
        k: {
            e: ownership.counterpart(k, e, first).reason or NOT_ONE
            for w in out.members.values()
            if w.scale.label == k
            for e in w.reference.enrollments
            if e not in out.place[k]
        }
        for k in labels
    }
    return out


def _mates(ownership: Ownership, labels: list[str], own: dict[str, str]) -> str | None:
    """Adds the same enrollment in every other study to ``own``, or says why not."""
    first, *others = labels
    reason = None
    for label in others:
        found = ownership.counterpart(first, own[first], label)
        if found.enrollment_id is None:
            reason = reason or found.reason
        else:
            own[label] = found.enrollment_id
    if reason is not None:
        return reason
    for i, one in enumerate(others):
        for other in others[i + 1 :]:
            # Both are the enrollment of the first study. They may not say otherwise.
            found = ownership.counterpart(one, own[one], other).enrollment_id
            if found not in (None, own[other]):
                return NOT_ONE
    return None


def _common(ownership: Ownership, own: dict[str, str]) -> np.ndarray:
    """The time for which the enrollment is in every study."""
    each = [ownership.counterpart(k, e, k) for k, e in own.items()]
    return intersect_all([interval_set([c.start_ms], [c.end_ms]) for c in each])


def _differ_in_bounds(ownership: Ownership, own: dict[str, str]) -> bool:
    each = [ownership.counterpart(k, e, k) for k, e in own.items()]
    return len({(c.start_ms, c.end_ms) for c in each}) > 1


def _stretches(windows: list[tuple[np.ndarray, np.ndarray]], common: np.ndarray):
    """Starts and ends of the stretches that whole windows of every length fill.

    Args:
        windows: Of each length the starts and ends of its windows, which share no time.
        common: Time outside of which nothing counts.
    """
    edges = reduce(np.intersect1d, [np.concatenate(w) for w in windows])
    low, high = edges[:-1], edges[1:]
    covered = intersect_all([common, *(interval_set(*w) for w in windows)])
    whole = length_within(covered, low, high) == high - low
    return low[whole], high[whole]


def observations(reference: Reference, table: pd.DataFrame, memory) -> dict:
    """Sensor -> for every window its observations, supported time, whether it has any
    such time to give, and whether it has devices that its study does not join."""
    names = [
        "window_key",
        "stream",
        "scope",
        "reason",
        "n_observations",
        "supported_ms",
    ]
    rows = reference.read("sensor_windows", names, memory=memory)
    rows = rows[rows["scope"].eq("combined")]
    out = {}
    for stream, own in rows.groupby("stream", observed=True):
        own = own.set_index("window_key").reindex(table["window_key"])
        n, supported = (
            own[k].astype("Float64").to_numpy(float, na_value=np.nan)
            for k in ("n_observations", "supported_ms")
        )
        out[str(stream)] = (
            np.nan_to_num(n), np.nan_to_num(supported),
            np.isfinite(supported).astype(float), is_blocked(own).to_numpy(float),
        )  # fmt: skip
    return out
