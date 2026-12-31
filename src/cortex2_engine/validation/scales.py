"""The same recordings at six lengths of windows.

A scale is an exact length on the study's own clock: 1 minute, 5 minutes, 1 clock hour, 1
study day, 7 study days one after the other, or a whole enrollment. A window that was cut,
has gaps or lies elsewhere on the clock is of no scale. Every scale comes from published
windows: those of a reference study, or, where the study file asks for it, those that the
sensors' own workflows make of the same recordings in a folder of this validation study.
No value of one scale is made from values of another. What a sensor does not define at a
scale, such as GPS measures over an hour, stays undefined; its bins and its supported time
are shown there as at every other scale.

Windows of one scale that share time are not added up. They are taken in order of their
start, and one that overlaps a window that was taken is left out, so that every sum of
time is elapsed time that is counted once.

Two populations describe the lengths and compare nothing: ``own``, all windows of the
scale, and ``same_persons``, those of the persons who have windows at every scale that is
there. Their windows can be of other times, enrollments and sources, so no difference is
made from them. Differences come from ``same_time`` alone: for each comparison of
:mod:`~cortex2_engine.validation.matching` the whole windows of all its lengths over the
same time of the same verified enrollments and sources.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from cortex2_engine.multimodal.config import STREAMS, MultimodalStudy, WindowSettings
from cortex2_engine.multimodal.joint import COMBINATIONS
from cortex2_engine.multimodal.plan import AnalysisPlan
from cortex2_engine.validation.config import SCALES, ValidationStudy
from cortex2_engine.validation.matching import (
    COMMON_SCALE,
    COMPARISONS,
    NO_COMMON,
    Match,
    match,
    most_common,
    observations,
    tally,
)
from cortex2_engine.validation.ownership import Ownership
from cortex2_engine.validation.proofs import proof_of
from cortex2_engine.validation.references import (
    Reference,
    combined_states,
    mark_blocked,
    widest_device,
)
from cortex2_engine.validation.resolution import published_joint, resolution_rows
from cortex2_engine.validation.statistics import Estimate, Sampler
from cortex2_engine.windows.interval_sets import interval_set, length, length_within
from cortex2_engine.windows.local_time import HOUR_MS, MINUTE_MS, LocalClock

MINUTE, FIVE, HOUR, DAY, WEEK, WHOLE = SCALES
#: Scales whose windows the setting ``days`` limits.
SHORT = (MINUTE, FIVE, HOUR)
POPULATIONS = ("own", "same_persons", "same_time")
#: What windows of a scale are, for the text of what is missing.
MEANING = {
    MINUTE: "whole minutes",
    FIVE: "whole five minutes of the clock",
    HOUR: "whole local clock hours",
    DAY: "whole study days",
    WEEK: "seven whole study days one after the other",
    WHOLE: "whole enrollments",
}
NO_WINDOWS = "no_reference_study_has_windows_of_this_length"
NAMED_WITHOUT = "the_named_study_has_no_window_of_this_length"
NAMED_REFUSED = "the_named_study_cannot_be_used"
TOO_SHORT = "no_enrollment_is_long_enough"
NOBODY = "nobody_has_windows_at_every_scale"
_OF_LENGTH = {MINUTE: MINUTE_MS, FIVE: 5 * MINUTE_MS}


# Windows of an exact length -------------------------------------------------------------


def _edges(scale: str, start: int, end: int, settings: WindowSettings):
    """Starts and ends of every window of a scale that lies wholly in a time."""
    if scale == WHOLE:
        return np.array([start]), np.array([end])
    if scale in _OF_LENGTH:
        # Zones differ from UTC by whole quarters of an hour, so these are also minutes
        # and five minutes of the local clock.
        step = _OF_LENGTH[scale]
        first = np.arange(-(-start // step) * step, end - step + 1, step)
        return first, first + step
    clock = LocalClock(start, end, settings.timezone)
    if scale == HOUR:
        own = clock.hours()
        first, last = own["start_ms"].to_numpy(), own["end_ms"].to_numpy()
        whole = last - first == HOUR_MS
        # An hour that the time zone cut has a neighbour that belongs to it.
        whole &= _on_the_hour(first, settings.timezone)
        return first[whole], last[whole]
    own = clock.days(settings.day_start)
    first, last = own["start_ms"].to_numpy(), own["end_ms"].to_numpy()
    whole = (first >= start) & (last <= end)
    first, last = first[whole], last[whole]
    if scale == WEEK:
        return first[: max(len(first) - 6, 0)], last[6:]
    return first, last


def _on_the_hour(times: np.ndarray, timezone: str) -> np.ndarray:
    local = pd.to_datetime(times, unit="ms", utc=True).tz_convert(timezone)
    return np.asarray(local.minute) == 0


def is_of(scale: str, plan: AnalysisPlan, settings: WindowSettings) -> np.ndarray:
    """For every window of a plan whether it is exactly one of this scale."""
    windows = plan.windows
    out = np.zeros(len(windows), dtype=bool)
    whole = windows["n_parts"].eq(1) & ~windows["is_partial"].astype(bool)
    whole &= windows["is_included"].astype(bool)
    bounds = plan.enrollments.set_index("enrollment_id")
    place = pd.Series(np.arange(len(windows)), index=windows.index)
    for enrollment, own in windows[whole].groupby("enrollment_id", observed=True):
        start, end = (int(bounds.at[enrollment, k]) for k in ("start_ms", "end_ms"))
        first, last = _edges(scale, start, end, settings)
        known = pd.MultiIndex.from_arrays([first, last])
        found = pd.MultiIndex.from_arrays(
            [own[k].to_numpy(np.int64) for k in ("start_ms", "end_ms")]
        )
        out[place[own.index]] = found.isin(known)
    return out


def kinds(plan: AnalysisPlan, settings: WindowSettings) -> np.ndarray:
    """The scale of every window; ``other`` when it is of none.

    A window can be of two scales, as in an enrollment of one day. It is named by the
    length on the clock, and counts at both scales.
    """
    out = np.full(len(plan.windows), "other", dtype=object)
    for scale in (WHOLE, WEEK, DAY, HOUR, FIVE, MINUTE):
        out[is_of(scale, plan, settings)] = scale
    return out


def windows_for(
    scale: str, plan: AnalysisPlan, settings: WindowSettings, days: int | None
) -> pd.DataFrame:
    """The table of windows of a scale for every enrollment of a study.

    Weeks follow each other from the first whole study day. Days that are left over make
    no week.

    Args:
        days: Windows shorter than a day are made for so many whole study days from the
            start of each enrollment; None for all of it.
    """
    rows = []
    for e in plan.enrollments.itertuples():
        start, end = int(e.start_ms), int(e.end_ms)
        if days is not None and scale in SHORT:
            _, last = _edges(DAY, start, end, settings)
            end = int(last[:days][-1]) if len(last) else end
        first, last = _edges(scale, start, end, settings)
        if scale == WEEK:
            first, last = first[::7], last[::7]
        rows.append(
            pd.DataFrame(
                {
                    "participant_id": str(e.participant_id),
                    "enrollment_id": str(e.enrollment_id),
                    "window_id": [f"{scale}-{i:06d}" for i in range(1, len(first) + 1)],
                    "start_ms": first.astype(np.int64),
                    "end_ms": last.astype(np.int64),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


# Where a scale comes from ----------------------------------------------------------------


class ScaleFailed(RuntimeError):
    """The windows of a length could not be made. The text names nobody."""


@dataclass(frozen=True)
class Scale:
    """Where the windows of one scale come from.

    Attributes:
        label: Reference study with these windows, or whose recordings are read for
            them; None when the scale is missing.
        is_computed: The sensors' workflows are run for it.
        reason: Why it is missing.
    """

    name: str
    label: str | None = None
    is_computed: bool = False
    reason: str | None = None

    @property
    def required_input(self) -> str | None:
        if self.reason is None:
            return None
        if self.reason == TOO_SHORT:
            return f"an enrollment that holds {MEANING[self.name]}"
        return (
            f"a published multimodal study whose windows are {MEANING[self.name]}, or "
            f"{self.name} in resolution.scales.compute"
        )


def choose_scales(
    study: ValidationStudy, references: Mapping[str, Reference]
) -> dict[str, Scale]:
    """For every scale the study that has it, or why none has. It reads no table."""
    own = study.resolution.scales
    base = own.base or next(
        (k for k in study.studies if k in references and k != study.hourly),
        next((k for k in study.studies if k in references), None),
    )
    out = {}
    for name in SCALES:
        if name in own.compute:
            reference = references.get(base)
            if reference is None:
                out[name] = Scale(name, reason=NAMED_REFUSED)
                continue
            made = windows_for(name, reference.plan, reference.study.windows, own.days)
            out[name] = (
                Scale(name, base, True) if len(made) else Scale(name, reason=TOO_SHORT)
            )
            continue
        named = own.published.get(name)
        found = [
            k
            for k in ([named] if named else study.studies)
            if k in references
            and is_of(name, references[k].plan, references[k].study.windows).any()
        ]
        if found:
            out[name] = Scale(name, found[0])
        elif named is None:
            out[name] = Scale(name, reason=NO_WINDOWS)
        else:
            why = NAMED_WITHOUT if named in references else NAMED_REFUSED
            out[name] = Scale(name, reason=why)
    return out


def study_for(
    scale: Scale, reference: Reference, folder: Path, fraction: float, workers: int
) -> MultimodalStudy:
    """The reference study with the windows of a scale and a folder of its own.

    Sensors, profiles, links, bins, treatment of devices and rules stay as they are.
    """
    own = reference.study
    windows = WindowSettings(
        kind="supplied",
        table=folder / "windows.csv",
        timezone=own.windows.timezone,
        day_start=own.windows.day_start,
        partial=own.windows.partial,
        enrollment_dates=own.windows.enrollment_dates,
    )
    computation = own.computation.model_copy(
        update={"memory_fraction": fraction, "workers": workers}
    )
    return own.model_copy(
        update={
            "output_dir": folder,
            "windows": windows,
            "sensor_windows": {},
            "computation": computation,
        }
    )


# Comparison --------------------------------------------------------------------------------


@dataclass
class _Windows:
    """The windows of one scale that are counted, one row for each."""

    scale: Scale
    reference: Reference
    table: pd.DataFrame
    n_other: int
    n_overlapping: int

    @cached_property
    def rows_of(self) -> dict[str, np.ndarray]:
        """Enrollment -> the rows of its windows."""
        return self.table.groupby("enrollment_id").indices


def _counted(scale: Scale, reference: Reference, separate, ownership) -> _Windows:
    plan, settings = reference.plan, reference.study.windows
    fits = is_of(scale.name, plan, settings)
    own = plan.windows[fits]
    kept = separate(own.reset_index(drop=True)).reset_index(drop=True)
    kept = kept[["window_key", "participant_id", "enrollment_id", "start_ms", "end_ms"]]
    kept = kept.astype({"window_key": object, "enrollment_id": object})
    kept = kept.assign(
        person=[ownership.person(scale.label, p) for p in kept["participant_id"]]
    )
    return _Windows(scale, reference, kept, int((~fits).sum()), len(own) - len(kept))


def _of_same_persons(found: dict[str, _Windows]) -> dict[str, np.ndarray]:
    """Scale -> which windows are of a person who has windows at every scale."""
    persons = [set(w.table["person"]) for w in found.values()]
    everywhere = set.intersection(*persons) if persons else set()
    return {k: w.table["person"].isin(everywhere).to_numpy() for k, w in found.items()}


def _row_of(own: _Windows | None, scale: Scale, keys: dict, table, why=None) -> dict:
    row = {
        "scale": scale.name,
        **keys,
        "source": "missing"
        if own is None
        else ("computed" if scale.is_computed else "published"),
        "study_label": scale.label,
        "gps_workflow": None if own is None else own.reference.workflow,
        "n_participants": 0,
        "n_participants_requested": 0,
        "n_enrollments": 0,
        "n_enrollments_requested": 0,
        "n_windows": 0,
        "n_other_windows": 0,
        "n_overlapping_windows": 0,
        "elapsed_ms": 0,
        "requested_ms": 0,
        "n_clock_hours": 0,
        "reason": scale.reason,
        "required_input": scale.required_input,
    }
    if own is None:
        return row
    plan = own.reference.plan.enrollments
    hours = 0
    for _, rows in table.groupby("person"):
        time = interval_set(rows["start_ms"], rows["end_ms"])
        clock = LocalClock(
            int(time[0, 0]), int(time[-1, 1]), own.reference.study.windows.timezone, 1
        ).hours()
        touched = length_within(
            time, clock["start_ms"].to_numpy(), clock["end_ms"].to_numpy()
        )
        hours += int((touched > 0).sum())
        row["elapsed_ms"] += int(length(time))
    row |= {
        "n_participants": table["person"].nunique(),
        "n_participants_requested": plan["participant_id"].nunique(),
        "n_enrollments": table["enrollment_id"].nunique(),
        "n_enrollments_requested": len(plan),
        "n_windows": len(table),
        "n_other_windows": own.n_other,
        "n_overlapping_windows": own.n_overlapping,
        "requested_ms": int((plan["end_ms"] - plan["start_ms"]).sum()),
        "n_clock_hours": hours,
    }
    if not len(table):
        row["reason"] = why or NOBODY
        row["required_input"] = (
            "persons with windows at every scale"
            if why is None
            else f"the same enrollments, sources and time over {MEANING[scale.name]}"
        )
    return row


def scale_tables(
    scales: Mapping[str, Scale],
    references: Mapping[str, Reference],
    ownership: Ownership,
    separate,
    sampler: Sampler,
    memory,
) -> dict[str, list[dict]]:
    """Rows of the tables in :data:`SCALE_TABLES`.

    Args:
        references: Scale -> the published windows it is taken from.
        ownership: What is verified of persons, enrollments and sources in all studies.
        separate: Leaves out windows that overlap others.
    """
    found = {
        k: _counted(scales[k], own, separate, ownership)
        for k, own in references.items()
    }
    n_windows = sum(len(w.table) for w in found.values())
    memory.require(
        n_windows * len(COMPARISONS) * BYTES_PER_MATCH,
        "matching windows of all lengths",
    )
    matches = [match(c, found, ownership) for c in COMPARISONS]
    for name, own in found.items():
        seen = observations(own.reference, own.table, memory)
        for one in matches:
            if name in one.members:
                one.observe(name, seen)
        memory.check("the observations of the next scale")
    for stream in STREAMS:
        by_study = {
            id(own.reference): proof_of(own.reference, stream, memory)
            for own in found.values()
            if stream in own.reference.study.sensors
        }
        proofs = {k: by_study.get(id(own.reference)) for k, own in found.items()}
        for one in matches:
            one.judge_sensor(stream, ownership, proofs)
        memory.check("the recordings of the next sensor")
    out: dict[str, list[dict]] = {n: [] for n in SCALE_TABLES}
    out["scale_recordings"] = [r for one in matches for r in _recording_rows(one)]
    same_persons = _of_same_persons(found)
    for name, scale in scales.items():
        own = found.get(name)
        for population in ("own", "same_persons"):
            keys = {"population": population, "comparison": None}
            table = None if own is None else _described(own, population, same_persons)
            out["scales"].append(_row_of(own, scale, keys, table))
        for one in matches:
            if name in one.comparison.members:
                keys = {"population": "same_time", "comparison": one.comparison.name}
                table, why = (None, None) if own is None else _of_any_sensor(one, name)
                out["scales"].append(_row_of(own, scale, keys, table, why))
                out["scale_comparisons"] += _comparison_rows(one, scale)
    codes: dict[str, int] = {}
    for name, own in found.items():
        features = _features(own.reference, memory)
        joint = _joint(own.reference, memory)
        for population in ("own", "same_persons"):
            table = _described(own, population, same_persons)
            if not len(table):
                continue
            keys = {"scale": name, "population": population, "comparison": None,
                    "study_label": own.scale.label}  # fmt: skip
            out["scale_features"] += _feature_rows(keys, features, table, sampler)
            out["scale_occupancy"] += _occupancy_rows(keys, joint, table)
        at = pd.Index(own.table["window_key"]).get_indexer(features["window_key"])
        for one in matches:
            if name in one.members and one.reason is None:
                one.gather(name, features, at, codes)
                keys = {"scale": name, "population": "same_time",
                        "comparison": one.comparison.name,
                        "study_label": own.scale.label}  # fmt: skip
                out["scale_occupancy"] += _matched_occupancy(keys, joint, one)
        del features, joint
        memory.check("the next scale")
    for one in matches:
        out["scale_features"] += _matched_rows(one, sampler)
    place = {k: i for i, k in enumerate(SCALES)}
    for name in ("scale_features", "scale_occupancy"):
        out[name].sort(key=lambda r: place[r["scale"]])
    return out


#: The tables that compare lengths of windows.
SCALE_TABLES = (
    "scales", "scale_comparisons", "scale_recordings", "scale_features",
    "scale_occupancy",
)  # fmt: skip
#: Of one window in one comparison: its stretch and why it is left out.
BYTES_PER_MATCH = 64


def _described(own: _Windows, population: str, same_persons) -> pd.DataFrame:
    if population == "own":
        return own.table
    return own.table[same_persons[own.scale.name]]


def _combinations(one: Match) -> list[tuple[str, ...]]:
    """Every sensor and combination of sensors that one of the studies has."""
    return [c for c in COMBINATIONS if set(c) <= set(one.streams)]


def _of_any_sensor(one: Match, scale: str):
    """The windows that are compared for a sensor at least, or why there is none."""
    whys = [one.windows(scale, one.stretches([s])) for s in one.streams]
    table = one.members[scale].table
    kept = np.zeros(len(table), dtype=bool)
    for why in whys:
        kept |= np.equal(why, None)
    reasons = [r for why in whys for r in one.enrollments(scale, why)]
    return table[kept], most_common(reasons) or NO_COMMON


def _recording_rows(one: Match) -> list[dict]:
    """For each sensor and length whether its study read the recording of the others."""
    out = []
    label_of = {k: w.scale.label for k, w in one.members.items()}
    for stream, told in one.versions.items():
        for row in told:
            state = "same_recording"
            if not row["n_enrollments"]:
                state = "nothing_to_compare"
            elif row["n_without_proof"]:
                state = "not_proven"
            elif row["n_other_version"]:
                state = "different_versions"
            out.append(
                {
                    "comparison": one.comparison.name,
                    "stream": stream,
                    "study_label": label_of[row["scale"]],
                    "compared_with": label_of[COMMON_SCALE],
                    "state": state,
                    **row,
                }
            )
    return out


def _comparison_rows(one: Match, asked: Scale) -> list[dict]:
    """What a comparison was asked for, has, and leaves out, for each combination."""
    scale = asked.name
    members = "+".join(one.comparison.members)
    keys = {"comparison": one.comparison.name, "members": members, "scale": scale}
    own = one.members.get(scale)
    out = []
    for combination in _combinations(one):
        row = {**keys, "combination": "+".join(combination)}
        nothing = {
            "n_participants_requested": 0, "n_participants": 0,
            "n_enrollments_requested": 0, "n_enrollments": 0, "n_windows_requested": 0,
            "n_windows": 0, "requested_ms": 0, "elapsed_ms": 0, "n_observations": None,
            "supported_ms": None, "enrollments_left_out": None,
            "windows_left_out": None, "state": "unavailable", "reason": one.reason,
        }  # fmt: skip
        if own is None:
            nothing["reason"] = asked.reason
            out.append({**row, "study_label": None, **nothing})
            continue
        table, plan = own.table, own.reference.plan.enrollments
        stretches = one.stretches(combination)
        why = one.windows(scale, stretches)
        by_enrollment = one.enrollments(scale, why)
        kept = np.equal(why, None)
        long = (table["end_ms"] - table["start_ms"]).to_numpy(np.int64)
        row |= {
            "study_label": own.scale.label,
            **nothing,
            "n_participants_requested": plan["participant_id"].nunique(),
            "n_participants": table["person"][kept].nunique(),
            "n_enrollments_requested": len(plan),
            "n_enrollments": sum(w is None for w in by_enrollment),
            "n_windows_requested": len(table),
            "n_windows": int(kept.sum()),
            "requested_ms": int(long.sum()),
            "elapsed_ms": int(long[kept].sum()),
            "enrollments_left_out": tally(by_enrollment, [1] * len(by_enrollment)),
            "windows_left_out": tally(why, [1] * len(why)),
        }
        if kept.any():
            row |= {"state": "available", "reason": None}
            if len(combination) == 1:
                stretch = np.equal(stretches, None)
                row |= one.evidence(scale, combination[0], stretch)
        else:
            row["reason"] = one.reason or most_common(by_enrollment) or NO_COMMON
        out.append(row)
    return out


def _features(reference: Reference, memory) -> pd.DataFrame:
    """One answer for each window and measure, of several devices the widest."""
    names = ["window_key", "stream", "source_participant_id", "device_id", "measure_id"]
    names += ["unit", "value", "n_base", "feature_status", "reason", "definition"]
    rows = reference.read("sensor_features", names, memory=memory)
    states = combined_states(reference, memory=memory)
    rows = mark_blocked(rows, states, "feature_status")
    rows["value"] = rows["value"].where(rows["feature_status"].eq("available"))
    keys = ["window_key", "stream", "measure_id"]
    has = rows["value"].notna()
    best = widest_device(rows[has], keys)
    rest = rows[~has].sort_values([*keys, "reason"], kind="stable")
    return pd.concat([best, rest]).drop_duplicates(keys)


def _feature_rows(keys, features, table, sampler) -> list[dict]:
    """Means of the windows of a population that compares nothing."""
    out = []
    own = features.merge(
        table[["window_key", "person", "enrollment_id"]], on="window_key"
    )
    for (stream, measure), rows in own.groupby(["stream", "measure_id"], observed=True):
        value = rows["value"].to_numpy(float)
        has = np.isfinite(value)
        why = rows.loc[~has, "reason"].dropna().astype(str)
        unit = rows["unit"].dropna()
        unit = str(unit.iloc[0]) if len(unit) else None
        row = {
            **keys,
            "stream": stream,
            "measure_id": measure,
            "n_windows_asked": len(rows),
            "n_windows_with_value": int(has.sum()),
            "why_without_value": most_common(why),
            "n_enrollments": rows.loc[has, "enrollment_id"].nunique(),
            "compared_ms": None,
            "not_compared_ms": None,
        }
        name = (keys["scale"], keys["population"], keys["study_label"], stream, measure)
        found = sampler.means(value, rows["person"].to_numpy(object), name)
        n = rows.loc[has, "window_key"].nunique()
        for weighting, estimate in found.items():
            out.append({**row, **estimate.row("mean_of_windows", weighting, unit, n)})
    return out


def _matched_rows(one: Match, sampler: Sampler) -> list[dict]:
    """Means and changes of every measure over the stretches that all lengths have.

    A change is made within each enrollment. Enrollments of a person are then averaged,
    and persons after that, so the change is the difference of the means that are shown.
    """
    if one.reason is not None:
        return []
    out = []
    long = one.end - one.start
    measures = dict.fromkeys(k for own in one.values.values() for k in own)
    for key in measures:
        why = one.compared(*key)
        kept = np.equal(why, None)
        # What no enrollment got as far as a stretch for has the enrollment's reason.
        reason = most_common(why) or most_common(one.why) or NO_COMMON
        sums = {
            k: one.by_enrollment(k, key, kept)
            for k, own in one.values.items()
            if key in own
        }
        with np.errstate(invalid="ignore"):
            means = {k: total / n for k, (total, n) in sums.items()}
        shared = {
            "compared_ms": int(long[kept].sum()),
            "not_compared_ms": tally(why, long),
        }
        for scale, (total, n) in sums.items():
            own = one.values[scale][key]
            row = {
                "scale": scale, "population": "same_time",
                "comparison": one.comparison.name,
                "study_label": one.members[scale].scale.label,
                "stream": key[0], "measure_id": key[1],
                "n_windows_asked": own.n_asked, "n_windows_with_value": own.n_with_value,
                "why_without_value": own.why_without,
                "n_enrollments": int((n > 0).sum()), **shared,
            }  # fmt: skip
            name = (scale, "same_time", one.comparison.name, *key)
            found = sampler.means(means[scale], one.persons, name)["participant"]
            pooled = sampler.pooled(total, n, one.persons, name)
            shown = [("mean_of_windows", "participant", found),
                     ("mean_of_windows", "pooled", pooled)]  # fmt: skip
            if scale != COMMON_SCALE:
                change = np.full(len(n), np.nan)
                if COMMON_SCALE in means:
                    change = means[scale] - means[COMMON_SCALE]
                found = sampler.means(change, one.persons, (*name, "change"))
                shown.append((CHANGE, "participant", found["participant"]))
            for statistic, weighting, estimate in shown:
                if estimate.value is None:
                    estimate = Estimate(None, reason=reason)
                given = estimate.row(statistic, weighting, own.unit, int(n.sum()))
                out.append({**row, **given})
    return out


#: Statistic of the difference from the common scale. Only ``same_time`` has it.
CHANGE = f"mean_change_from_{COMMON_SCALE}"


def _joint(reference: Reference, memory) -> pd.DataFrame:
    names = ("joint_occupancy", "joint_support", "co_observation", "joint_eligibility")
    return published_joint({n: reference.read(n, memory=memory) for n in names})


def _occupancy_rows(keys, joint: pd.DataFrame, table: pd.DataFrame) -> list[dict]:
    own = joint.drop(columns=["participant_id"]).merge(
        table[["window_key", "person"]].rename(columns={"person": "participant_id"}),
        on="window_key",
    )
    shown = {"window_kind": keys["scale"], "experiment_group": "", "pattern": "none"}
    own = own.assign(**shown, variant="published", retained_target=1.0,
                     study_label=keys["study_label"])  # fmt: skip
    left_out = [*shown, "variant", "retained_target", "study_label"]
    return [
        {**keys, **{k: v for k, v in row.items() if k not in left_out}}
        for row in resolution_rows(own)
    ]


def _matched_occupancy(keys, joint: pd.DataFrame, one: Match) -> list[dict]:
    """Bins of each combination in the windows compared for all sensors in it."""
    out, table = [], one.members[keys["scale"]].table
    for combination in _combinations(one):
        why = one.windows(keys["scale"], one.stretches(combination))
        kept = table[np.equal(why, None)]
        if len(kept):
            rows = joint[joint["combination"].eq("+".join(combination))]
            out += _occupancy_rows(keys, rows, kept)
    return out


__all__ = [
    "CHANGE",
    "POPULATIONS",
    "SCALE_TABLES",
    "Scale",
    "ScaleFailed",
    "choose_scales",
    "is_of",
    "kinds",
    "scale_tables",
    "study_for",
    "windows_for",
]
