"""Whether two published studies were given the same recording.

Every study publishes a fingerprint of the rows it read, for each source and UTC hour
(``recordings``). Only these are compared. The files of today are never looked at: they do
not say what a study read before.

* Different fingerprints in an hour: the studies read different versions.
* The same fingerprint in an hour is not all that its results rest on. The unit and the
  rate of the accelerometer come from more readings than one, and support ends where the
  next reading is far. Time that a changed hour can reach is not compared either
  (:func:`reached`).
* No fingerprint, or fingerprints that do not fit together: it is not known what a study
  read. Then nothing of that source is compared, also where the results look alike.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.timing import RATE_BORROW_MAX_MS
from cortex2_engine.io.recordings import CELL_MS, differing
from cortex2_engine.multimodal.config import ACC, GPS
from cortex2_engine.multimodal.provenance import HOUR, SOURCE, inconsistent
from cortex2_engine.multimodal.study import RECORDINGS
from cortex2_engine.validation.references import Reference
from cortex2_engine.windows.interval_sets import EMPTY, unite
from cortex2_engine.windows.local_time import DAY_MS

UNPROVEN = "a_study_has_no_proof_of_the_recording_it_read"
OTHER_VERSION = "the_studies_read_different_versions_of_the_recording"
UNCLEAR = "a_different_version_of_other_hours_may_reach_into_this_time"
#: More than any time in milliseconds, so that enrollments can share one axis.
_AXIS = 2**43


@dataclass(frozen=True, eq=False)
class Proof:
    """What one study says of the recordings of one sensor.

    Attributes:
        cells: ``enrollment_id``, ``source``, ``start_ms``, ``end_ms`` and
            ``fingerprint`` of every hour with rows.
        links: ``enrollment_id``, ``source``, ``start_ms`` and ``end_ms`` of every link,
            and ``read_in``, the unit of its rows or None.
        without: Enrollments with a source that has no usable fingerprint.
        problem: Why no source has one, or None.
    """

    cells: pd.DataFrame
    links: pd.DataFrame
    without: frozenset[str] = frozenset()
    problem: str | None = None

    def lacks(self, enrollment_id: str) -> bool:
        return self.problem is not None or enrollment_id in self.without


_COLUMNS = ["enrollment_id", "source", "start_ms", "end_ms", "fingerprint"]
_LINKS = ["enrollment_id", "source", "start_ms", "end_ms", "read_in"]


def proof_of(
    reference: Reference, stream: str, memory=None, enrollment_id: str | None = None
) -> Proof:
    """The fingerprints of a sensor in a study, or in one enrollment of it."""
    links = reference.plan.links
    links = links[links["stream"].eq(stream)]
    if enrollment_id is not None:
        links = links[links["enrollment_id"].eq(enrollment_id)]
    if reference.recordings_problem is not None:
        nothing = pd.DataFrame({c: [] for c in [*_COLUMNS, "read_in"]})
        problem = reference.recordings_problem
        return Proof(nothing[_COLUMNS], nothing[_LINKS], problem=problem)
    rows = reference.read(
        RECORDINGS, enrollment_id=enrollment_id, stream=stream, memory=memory
    )
    without = {name for name, _, _ in inconsistent(rows)}
    names = ["enrollment_id", "source_participant_id", "start_ms", "end_ms"]
    whole = rows[rows["scope"].eq(SOURCE)]
    told = set(whole[names].itertuples(index=False, name=None))
    for link in links[names].itertuples(index=False, name=None):
        if link not in told:
            without.add(str(link[0]))
    called = {"source_participant_id": "source", "unit": "read_in"}
    cells = rows[rows["scope"].eq(HOUR)].rename(columns=called)[_COLUMNS]
    told = whole.rename(columns=called)[_LINKS]
    return Proof(
        cells.reset_index(drop=True), told.reset_index(drop=True), frozenset(without)
    )


def _within(cells: pd.DataFrame, links: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The hours of which the other study was to read a part."""
    pairs = cells[[*keys, "start_ms", "end_ms"]].reset_index()
    pairs = pairs.merge(links, on=keys, suffixes=("", "_of_link"))
    meets = pairs["start_ms"].lt(pairs["end_ms_of_link"])
    meets &= pairs["end_ms"].gt(pairs["start_ms_of_link"])
    return cells.loc[np.unique(pairs.loc[meets, "index"])]


def changes(
    one: tuple[pd.DataFrame, pd.DataFrame], other: tuple[pd.DataFrame, pd.DataFrame],
    keys: list[str], stream: str, gap_ms: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Hours with other rows in two studies, and the time that these can reach.

    Hours of a source that the other study does not link then are left out. That the
    studies link different sources is found from the links.

    Args:
        one, other: ``cells`` and ``links`` of a :class:`Proof`, named by ``keys``.
        gap_ms: See :func:`gap_of`.
    """
    cells = [_within(one[0], other[1], keys), _within(other[0], one[1], keys)]
    hours = differing(*cells, keys)
    return hours, reached(hours, cells, [one[1], other[1]], keys, stream, gap_ms)


def time_of_other_versions(
    one: Reference, enrollment_id: str, other: Reference, name_there: str,
    stream: str, memory=None,
) -> tuple[np.ndarray, str | None]:  # fmt: skip
    """Time that hours of different versions reach in two studies of one enrollment.

    Returns:
        The time, and :data:`UNPROVEN` when that is not known, else None.
    """
    if one is other:
        return EMPTY, None
    here = proof_of(one, stream, memory, enrollment_id)
    there = proof_of(other, stream, memory, name_there)
    if here.lacks(enrollment_id) or there.lacks(name_there):
        return EMPTY, UNPROVEN
    _, times = changes(
        (here.cells, here.links), (there.cells, there.links), ["source"], stream,
        gap_of([one, other], stream),
    )  # fmt: skip
    return unite([r[None] for r in times[["start_ms", "end_ms"]].to_numpy()]), None


def gap_of(references: Iterable[Reference], stream: str) -> int:
    """The longest time between two readings that a sensor's rules put together."""
    gaps = [0]
    for own in (getattr(r.settings, stream) for r in references):
        if stream == GPS:
            gaps.append(int(own.support.max_gap_ms))
        elif stream == ACC:
            gaps.append(int(own.signal.max_gap_ms))
        else:
            gaps.append(int(np.ceil(own.observation_time.bout_gap_s * 1000)))
    return max(gaps)


def reached(
    hours: pd.DataFrame, cells: list[pd.DataFrame], links: list[pd.DataFrame],
    keys: list[str], stream: str, gap_ms: int,
) -> pd.DataFrame:  # fmt: skip
    """The time in which a result can rest on one of the changed hours.

    A reading reaches the next within the longest gap that a sensor joins. The
    accelerometer has more: a day without a clear unit takes that of the whole source, a
    unit is found from a UTC day, and a rate from a run of readings or from the nearest
    run within an hour. So for it the time is that of the UTC day and of all hours with
    rows that follow one another without an empty one, with an hour on either side. It is
    all time of a source that the two studies did not read in one known unit.

    Args:
        hours: ``keys``, ``start_ms`` and ``end_ms`` of the changed hours.
        cells, links: Hours with rows and links of the source in each study.
    """
    out = hours.copy()
    if stream != ACC or out.empty:
        out["start_ms"] -= gap_ms
        out["end_ms"] += gap_ms
        return out
    reach = max(gap_ms, RATE_BORROW_MAX_MS)
    held = pd.concat(cells)[[*keys, "start_ms"]].drop_duplicates()
    held["cell"] = held["start_ms"] // CELL_MS
    held = held.drop_duplicates([*keys, "cell"]).sort_values([*keys, "cell"])
    follows = held.groupby(keys)["cell"].diff().eq(1)
    held["run"] = (~follows).cumsum()
    ends = held.groupby("run")["cell"].agg(["min", "max"])
    held = held.join(ends, on="run")[[*keys, "cell", "min", "max"]]
    out["cell"] = out["start_ms"] // CELL_MS
    out = out.merge(held, on=[*keys, "cell"], how="left", validate="many_to_one")
    low = np.minimum(out["min"] * CELL_MS - reach, out["start_ms"] // DAY_MS * DAY_MS)
    high = np.maximum(
        (out["max"] + 1) * CELL_MS + reach, (out["start_ms"] // DAY_MS + 1) * DAY_MS
    )
    read_in = pd.concat(links)
    read_in = read_in.assign(read_in=read_in["read_in"].fillna("unknown").astype(str))
    words = read_in.groupby(keys)["read_in"].agg(["min", "max"]).reset_index()
    words = out[keys].merge(words, on=keys, how="left", validate="many_to_one")
    known = (words["min"].eq(words["max"]) & words["min"].ne("unknown")).to_numpy()
    out["start_ms"] = np.where(known, low, 0).astype(np.int64)
    out["end_ms"] = np.where(known, high, _AXIS - 1).astype(np.int64)
    return out[[*keys, "start_ms", "end_ms"]]


def _on_axis(unit, start, end) -> tuple[np.ndarray, np.ndarray]:
    at = np.asarray(unit, dtype=np.int64) * _AXIS
    return at + np.asarray(start, np.int64), at + np.asarray(end, np.int64)


def holding(
    unit: np.ndarray, start: np.ndarray, end: np.ndarray, hours: pd.DataFrame
) -> np.ndarray:
    """Stretches of time that hold one of the hours wholly.

    Args:
        unit, start, end: Stretches, sorted and without common time in a unit.
        hours: ``unit``, ``start_ms`` and ``end_ms``.
    """
    low, high = _on_axis(unit, start, end)
    first, last = _on_axis(*(hours[c] for c in ("unit", "start_ms", "end_ms")))
    held = np.zeros(len(low), dtype=bool)
    at = np.searchsorted(low, first, "right") - 1
    inside = at >= 0
    inside[inside] = last[inside] <= high[at[inside]]
    held[at[inside]] = True
    return held


def touching(
    unit: np.ndarray, start: np.ndarray, end: np.ndarray, times: pd.DataFrame
) -> np.ndarray:
    """Stretches that have time in common with one of ``times``."""
    low, high = _on_axis(unit, start, end)
    first, last = _on_axis(*(times[c] for c in ("unit", "start_ms", "end_ms")))
    begun = np.searchsorted(np.sort(first), high, "left")
    return begun > np.searchsorted(np.sort(last), low, "right")


__all__ = [
    "OTHER_VERSION",
    "UNCLEAR",
    "UNPROVEN",
    "Proof",
    "changes",
    "gap_of",
    "holding",
    "proof_of",
    "reached",
    "time_of_other_versions",
    "touching",
]
