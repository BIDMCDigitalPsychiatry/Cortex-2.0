"""Whose an enrollment is when several studies are used together.

Every study names persons and enrollments for itself, so one enrollment id can belong
to different persons in two studies. Nothing is therefore carried from one study to
another by an enrollment id. Two enrollments are the same only when

* the file ``correspondence`` of the validation study says so, with its evidence, or
* person and enrollment have the same names in both, and both studies either have the
  same ``name`` or read one source of that person in one folder at the same time.

What two studies say of the same time must also agree. The run stops before any recording
is listed or opened when one enrollment, or one source at one time, belongs to two
persons, or when a sensor of one enrollment has other sources in the other study.

An enrollment that another study does not have is no contradiction. What needs it is
then not available, with the reason, and everything else goes on.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from cortex2_engine.io.products import digest
from cortex2_engine.io.study_tables import (
    StudyInputError,
    identity,
    read_input_table,
    require_columns,
)
from cortex2_engine.windows.interval_sets import (
    EMPTY,
    intersect,
    interval_set,
    subtract,
    unite,
)

#: Part of what rests on another study. Increment when the rules here change.
OWNERSHIP_VERSION = "1.0"
NO_SUCH = "no_verified_counterpart_in_the_other_study"
OTHER_STUDY = "same_names_in_another_study_without_shared_evidence"
OTHER_DATES = "no_time_in_common_with_the_counterpart"
_SIDES = (
    ("study_label", "participant_id", "enrollment_id"),
    ("other_study_label", "other_participant_id", "other_enrollment_id"),
)
_STOPPED = " No recording was listed or opened."


class OwnershipError(StudyInputError):
    """Two studies contradict each other about whose something is."""


@dataclass(frozen=True)
class Counterpart:
    """The same enrollment in another study.

    Attributes:
        enrollment_id: Its name there; None when there is none.
        start_ms, end_ms: The time that both studies have for it.
        reason: Why there is none.
    """

    enrollment_id: str | None = None
    start_ms: int = 0
    end_ms: int = 0
    reason: str | None = None


@dataclass(frozen=True)
class _Enrollment:
    label: str
    study_id: str
    participant_id: str
    enrollment_id: str
    start_ms: int
    end_ms: int
    #: Sensor -> source -> the time it holds for. The folder is part of a source.
    sources: Mapping[str, Mapping[tuple[str, str], np.ndarray]]

    @property
    def key(self) -> tuple[str, str]:
        return self.label, self.enrollment_id

    @property
    def person(self) -> tuple[str, str]:
        return self.label, self.participant_id


@dataclass
class Ownership:
    """What is known of the persons of all references.

    Attributes:
        pairs: Label and enrollment, other label -> its counterpart there.
        persons: Label and ``participant_id`` -> one name for each different person.
    """

    pairs: dict[tuple[str, str, str], Counterpart] = field(default_factory=dict)
    persons: dict[tuple[str, str], str] = field(default_factory=dict)
    _enrollments: dict[tuple[str, str], _Enrollment] = field(default_factory=dict)

    def counterpart(self, label: str, enrollment_id: str, other: str) -> Counterpart:
        """The enrollment in ``other`` that this one of ``label`` is."""
        if label == other:
            own = self._enrollments[label, enrollment_id]
            return Counterpart(enrollment_id, own.start_ms, own.end_ms)
        return self.pairs.get(
            (label, enrollment_id, other), Counterpart(reason=NO_SUCH)
        )

    def put(self, a, b, start_ms=0, end_ms=0, reason=None) -> None:
        """Writes for both sides that they are one enrollment, or why they are not."""
        for one, other in ((a, b), (b, a)):
            name = other.enrollment_id if reason is None else None
            self.pairs[(one.label, one.enrollment_id, other.label)] = Counterpart(
                name, start_ms, end_ms, reason
            )

    def person(self, label: str, participant_id: str) -> str:
        return self.persons[label, str(participant_id)]

    def linked(self, label: str, enrollment_id: str, stream: str):
        """Source id -> the time a study links it to an enrollment for, one sensor."""
        own = self._enrollments[label, enrollment_id].sources.get(stream, {})
        out: dict[str, np.ndarray] = {}
        for (_, source), time in own.items():
            out[source] = unite([out.get(source, EMPTY), time])
        return out


def read_correspondence(path) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """The verified pairs of enrollments, each with evidence.

    Raises:
        StudyInputError: A cell is empty, or a pair is named twice.
    """
    if path is None:
        return []
    what = "correspondence"
    raw = read_input_table(path, what)
    require_columns(raw, [*_SIDES[0], *_SIDES[1], "evidence"], what)
    names = {c: identity(raw, c, what, required=True) for c in (*_SIDES[0], *_SIDES[1])}
    identity(raw, "evidence", what, required=True)
    sides = [list(zip(*(names[c] for c in side), strict=True)) for side in _SIDES]
    rows = [tuple(sorted(pair)) for pair in zip(*sides, strict=True)]
    if len(set(rows)) != len(rows):
        raise StudyInputError("The correspondence table names a pair twice.")
    if any(a[0] == b[0] for a, b in rows):
        raise StudyInputError(
            "The correspondence table joins two enrollments of one study. It is for "
            "enrollments of different studies."
        )
    return sorted(rows)


def correspondence_digest(path) -> str:
    return digest([OWNERSHIP_VERSION, read_correspondence(path)])


def _enrollments_of(label: str, reference) -> list[_Enrollment]:
    plan, study = reference.plan, reference.study
    folders = {s: str(own.path.resolve()) for s, own in study.sensors.items()}
    sources: dict[str, dict] = {}
    for link in plan.links.itertuples():
        if link.stream not in folders:
            continue
        own = sources.setdefault(str(link.enrollment_id), {}).setdefault(
            link.stream, {}
        )
        name = (folders[link.stream], str(link.source_participant_id))
        time = interval_set([link.start_ms], [link.end_ms])
        own[name] = unite([own.get(name, EMPTY), time])
    return [
        _Enrollment(
            label, str(r.study_id), str(r.participant_id), str(r.enrollment_id),
            int(r.start_ms), int(r.end_ms), sources.get(str(r.enrollment_id), {}),
        )
        for r in plan.enrollments.itertuples()
    ]  # fmt: skip


def _share_a_source(a: _Enrollment, b: _Enrollment) -> bool:
    """Whether both read one source of one folder for the same time."""
    return any(
        len(intersect(time, b.sources.get(stream, {}).get(name, EMPTY)))
        for stream, own in a.sources.items()
        for name, time in own.items()
    )


def _disagree(a: _Enrollment, b: _Enrollment) -> bool:
    """Whether a sensor has sources in both at some time and none of them in common."""
    for stream in set(a.sources) & set(b.sources):
        # A folder can be a copy. Within a verified pair the source id decides.
        one, other = ({}, {})
        for side, own in ((one, a), (other, b)):
            for (_, source), time in own.sources[stream].items():
                side[source] = unite([side.get(source, EMPTY), time])
        both = intersect(unite(one.values()), unite(other.values()))
        shared = [intersect(one[s], other[s]) for s in set(one) & set(other)]
        if len(subtract(both, unite(shared or [EMPTY]))):
            return True
    return False


class _Groups:
    """Joins what is the same."""

    def __init__(self, items):
        self.of = {i: i for i in items}

    def first(self, item):
        while self.of[item] != item:
            item = self.of[item]
        return item

    def join(self, a, b) -> None:
        a, b = sorted((self.first(a), self.first(b)))
        self.of[b] = a


def verify_ownership(
    references: Mapping[str, object], correspondence=None
) -> Ownership:
    """Compares what the references say of persons, enrollments and sources.

    Args:
        references: Label -> :class:`~cortex2_engine.validation.references.Reference`.
        correspondence: The table of verified pairs, or None.

    Raises:
        OwnershipError: Two studies contradict each other. The text names no one.
        StudyInputError: The correspondence table cannot be used.
    """
    own = {k: _enrollments_of(k, references[k]) for k in sorted(references)}
    known = {e.key: e for rows in own.values() for e in rows}
    named: dict[tuple[str, str], dict[str, str]] = {}
    for a, b in read_correspondence(correspondence):
        if a[0] not in references or b[0] not in references:
            raise StudyInputError(
                "The correspondence table names a study that this run does not use."
            )
        for label, person, enrollment in (a, b):
            found = known.get((label, enrollment))
            if found is None or found.participant_id != person:
                raise StudyInputError(
                    "The correspondence table names a person or an enrollment that its "
                    "study does not have."
                )
        for one, other in ((a, b), (b, a)):
            if (
                named.setdefault((one[0], one[2]), {}).setdefault(other[0], other[2])
                != other[2]
            ):
                raise OwnershipError(
                    "The correspondence table joins one enrollment to two of another "
                    "study." + _STOPPED
                )
    people = _Groups(e.person for e in known.values())
    out = Ownership(_enrollments=known)
    # Verified pairs come first: they can show that two names are one person.
    for (label, enrollment), others in sorted(named.items()):
        for other, name in others.items():
            people.join(known[label, enrollment].person, known[other, name].person)
    labels = sorted(own)
    pairs = [(a, b) for i, a in enumerate(labels) for b in labels[i + 1 :]]
    for one, other in pairs:
        by_name = {e.enrollment_id: e for e in own[other]}
        for a in own[one]:
            b = by_name.get(a.enrollment_id)
            chosen = named.get(a.key, {}).get(other)
            if chosen is not None:
                if b is not None and b.enrollment_id != chosen:
                    _no_second(a, b)
                _decide(out, people, a, known[other, chosen], True)
            elif b is not None:
                if one in named.get(b.key, {}):  # It is that of another one here.
                    _no_second(a, b)
                    continue
                _decide(out, people, a, b, False)
        _one_person_for_a_source(people, own[one], own[other])
    out.persons = _names(people, known)
    return out


def _no_second(a: _Enrollment, b: _Enrollment) -> None:
    """The table of pairs may not say otherwise than equal names that hold."""
    if a.participant_id != b.participant_id:
        return
    if a.study_id == b.study_id or _share_a_source(a, b):
        raise OwnershipError(
            "The correspondence table joins an enrollment to another one than the "
            "studies do." + _STOPPED
        )


def _decide(out: Ownership, people: _Groups, a, b, is_named: bool) -> None:
    """Whether ``b``, the candidate for ``a`` in another study, is the same one."""
    if not is_named:
        same_study = a.study_id == b.study_id
        if a.participant_id != b.participant_id:
            if same_study and people.first(a.person) != people.first(b.person):
                raise OwnershipError(
                    "One enrollment of one study belongs to two persons in two "
                    "references. Correct the enrollment tables, or say in the "
                    "correspondence table that both are one person." + _STOPPED
                )
            if people.first(a.person) != people.first(b.person):
                return  # Another person of another study who has the same number.
        elif not same_study and not _share_a_source(a, b):
            out.put(a, b, reason=OTHER_STUDY)
            return
    people.join(a.person, b.person)
    start, end = max(a.start_ms, b.start_ms), min(a.end_ms, b.end_ms)
    if start >= end:
        out.put(a, b, reason=OTHER_DATES)
        return
    if _disagree(a, b):
        raise OwnershipError(
            "Two references read a sensor of one enrollment from different sources at "
            "the same time. Correct the source links." + _STOPPED
        )
    out.put(a, b, start, end)


def _one_person_for_a_source(people: _Groups, one, other) -> None:
    """A source of one folder has one person at a time, whatever the study."""
    held: dict[tuple, list[tuple[_Enrollment, np.ndarray]]] = {}
    for e in other:
        for own in e.sources.values():
            for name, time in own.items():
                held.setdefault(name, []).append((e, time))
    for a in one:
        for own in a.sources.values():
            for name, time in own.items():
                for b, theirs in held.get(name, ()):
                    if not len(intersect(time, theirs)):
                        continue
                    if a.participant_id == b.participant_id:
                        people.join(a.person, b.person)
                    elif people.first(a.person) != people.first(b.person):
                        raise OwnershipError(
                            "One source belongs to two persons at the same time in two "
                            "references. Correct the source links, or say in the "
                            "correspondence table that both are one person." + _STOPPED
                        )


def _names(people: _Groups, known) -> dict[tuple[str, str], str]:
    """One name for each person: the shortest that no other person has."""
    first: dict[tuple[str, str], tuple[str, str]] = {}
    for e in known.values():  # One study has one person of a name.
        people.join(
            e.person, first.setdefault((e.study_id, e.participant_id), e.person)
        )
    members: dict[tuple, list[_Enrollment]] = {}
    for e in known.values():
        members.setdefault(people.first(e.person), []).append(e)
    plain = {k: min(e.participant_id for e in own) for k, own in members.items()}
    out = {}
    for key, own in members.items():
        name = plain[key]
        if sum(n == name for n in plain.values()) > 1:
            name = f"{name}@{min(e.study_id for e in own)}"
        for e in own:
            out[e.person] = name
    return out
