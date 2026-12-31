"""Joint figures of the windows of one enrollment.

Three questions, answered apart for every sensor, pair and the triple:

* *occupancy*: in how many bins did every sensor have an observation?
* *support*: for how many milliseconds did every sensor support the time at once?
* *eligibility*: does every sensor pass its own existing rule for this window?

An hour in which all sensors recorded need not hold a moment that they share, and
neither says whether a measure may be used. ``docs/multimodal/README.md`` has the
time line of such an hour. None is worked out from another: two observations support
the time between them, also in a window that lies there and holds neither.

Each sensor's time is first brought together: what is supported or occupied by any
of its devices, and what is unknown. Unknown is time without a verified link, time a
source is declared absent, and all time of a source that could not be fully read.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.multimodal.config import (
    GPS,
    LIGHT,
    STREAMS,
    WITH_DURATION,
    MultimodalStudy,
)
from cortex2_engine.multimodal.evidence import (
    IN_REACH,
    IN_SUPPORT,
    Asked,
    AskedWindow,
    Evidence,
)
from cortex2_engine.multimodal.sensors import (
    NO_LINK,
    NOT_CHOSEN,
    NOT_CONFIGURED,
    SEVERAL,
    SEVERAL_SOURCES,
)
from cortex2_engine.windows.interval_sets import (
    EMPTY,
    BinRule,
    Known,
    intersect,
    intersect_all,
    interval_set,
    length,
    length_within,
    runs_of_numbers,
    shared,
    subtract,
    unite,
)
from cortex2_engine.windows.local_time import HOUR_MS, LocalClock

JOINT_VERSION = "2.2"
#: Every single sensor, pair and the triple, in a fixed order.
COMBINATIONS = tuple(
    c for n in range(1, len(STREAMS) + 1) for c in combinations(STREAMS, n)
)
#: What is known of a sensor in a window.
OBSERVED, ABSENT, INSUFFICIENT = "observed", "absent", "insufficient_evidence"
UNAVAILABLE, FAILED = "unavailable", "failed"
#: No observation in the window, and time in it that observations around it support.
SUPPORTED_ONLY = "supported_only"
#: What a word on several sensors together rests on.
SHARED_SUPPORT, LIGHT_INSIDE = "shared_support", "light_in_support"
SEPARATE, BINS_ONLY = "separate_times", "shared_bins_only"
UNDECIDED = "no_decisive_evidence"
POINTS = "light_readings_are_points"
LINK_ELSEWHERE = "link_holds_at_another_time"
OUTSIDE_LINK = "partly_outside_the_link"
DECLARED_ABSENT = "source_declared_absent"
#: Reasons with which every file of the linked time was still read in full.
COMPLETE = (None, OUTSIDE_LINK, DECLARED_ABSENT)
#: Order in which a combined decision is taken: what rules it out for certain first.
DECISIONS = ("ineligible", FAILED, UNAVAILABLE, "unassessed")


def name_of(combination: Sequence[str]) -> str:
    return "+".join(combination)


# What to count ------------------------------------------------------------------------


def bin_rules(study: MultimodalStudy, start_ms: int) -> tuple[BinRule, ...]:
    """The bins of a window that starts at ``start_ms``."""
    origin = int(start_ms) if study.bins.anchor == "window_start" else 0
    whole = study.bins.partial == "exclude"
    return tuple(BinRule(w, origin, whole) for w in study.bins.widths_ms)


@dataclass(frozen=True)
class Hours:
    """Pieces of the local clock hours that an enrollment's windows ask for.

    An hour is cut at every edge of a window and where a study day starts, so a piece
    lies wholly inside or outside of any window, and times can be added up for any
    choice of windows. Each moment is in one piece. Pieces are never counted as hours:
    those of one ``clock`` are one hour. The repeated hour in autumn is two.

    Attributes:
        bounds: Rows of start and end.
        labels: ``study_day`` (from 1), ``local_hour`` and ``weekday``.
        clock: Which clock hour each piece belongs to.
    """

    bounds: np.ndarray
    labels: pd.DataFrame
    clock: np.ndarray


def clock_hours(study: MultimodalStudy, enrollment, members: list[np.ndarray]) -> Hours:
    """The hours of all ``members``, the interval sets of the windows."""
    time = unite(members)
    if not len(time):
        names = ["study_day", "local_hour", "weekday"]
        labels = pd.DataFrame(columns=names, dtype=object)
        return Hours(EMPTY, labels, np.empty(0, dtype=np.int64))
    zone, start = study.windows.timezone, study.windows.day_start
    low = min(int(time[0, 0]), int(enrollment.start_ms))
    high = max(int(time[-1, 1]), int(enrollment.end_ms))
    clock = LocalClock(low, high, zone)
    days = clock.days(start)
    edges = [m.ravel() for m in members]
    cuts = np.concatenate([*edges, days["start_ms"].to_numpy(np.int64)])
    cuts = np.unique(cuts[(cuts > low) & (cuts < high)])
    hours = clock.hours(extra_cuts=cuts)
    bounds = hours[["start_ms", "end_ms"]].to_numpy(np.int64)
    inside = length_within(time, bounds[:, 0], bounds[:, 1]) > 0
    bounds = bounds[inside]
    first = np.searchsorted(days["start_ms"], enrollment.start_ms, "right")
    day = np.searchsorted(days["start_ms"], bounds[:, 0], "right") - first + 1
    local = pd.to_datetime(bounds[:, 0], unit="ms", utc=True).tz_convert(zone)
    labels = pd.DataFrame(
        {
            "study_day": [f"{d:04d}" for d in day.tolist()],
            "local_hour": [f"{h:02d}" for h in hours["clock_hour"][inside]],
            "weekday": [f"{d.weekday() + 1}_{d.day_name().lower()}" for d in local],
        }
    )
    # One hour is one hour of the local calendar at one offset from UTC.
    shown = local.tz_localize(None).to_numpy().astype("datetime64[ms]").astype("int64")
    hour = np.column_stack([shown // HOUR_MS, shown - bounds[:, 0]])
    clock_id = np.unique(hour, axis=0, return_inverse=True)[1].reshape(-1)
    return Hours(bounds, labels, clock_id)


def asked_of(link, windows, plan, study, hours: Hours, others=None) -> Asked:
    """What the pass over one source counts."""
    own = interval_set([link.start_ms], [link.end_ms])
    asked = []
    for window in windows:
        members = intersect(plan.members(window.window_key), own)
        if len(members):
            rules = bin_rules(study, window.start_ms)
            asked.append(AskedWindow(window.window_key, members, rules))
    touches = length_within(own, hours.bounds[:, 0], hours.bounds[:, 1]) > 0
    if others is not None:
        others = {w.key: others[w.key] for w in asked}
    return Asked(tuple(asked), hours.bounds[touches], others)


# One sensor in one window -------------------------------------------------------------


@dataclass
class SensorWindow:
    """What is known of one sensor in one window, all its devices together.

    Attributes:
        state: observed, supported_only, absent, insufficient_evidence, unavailable
            or failed.
        reason: Why the evidence is not complete, or None.
        support: Supported and unknown time; None without any duration.
        unknown: Time of which nothing is known.
        bins: Width -> occupied and unknown bins, as runs of their numbers.
        rows: ``sensor_windows`` rows, the combined one first.
        blocked: Several devices recorded, and the policy combines none.
        reach: Time outside of which it has neither an observation nor support. It
            may be too much and is never too little.
    """

    state: str
    reason: str | None
    support: Known | None
    unknown: np.ndarray
    bins: dict[int, Known]
    rows: list[dict[str, Any]]
    blocked: bool = False
    reach: np.ndarray = field(default_factory=lambda: EMPTY)


def _state(sources: list[Evidence], n: int, supports: bool, unknown_ms: int):
    """One word for the sensor and the reason, from what its sources say."""
    reasons = []
    for evidence in sources:
        if evidence.state == FAILED:
            reasons.append(f"failed:{type(evidence.error).__name__}")
        elif evidence.state != "readable":
            reasons.append(evidence.state)
    reason = "+".join(sorted(set(reasons))) or None
    if n:
        return OBSERVED, reason
    if supports:
        return SUPPORTED_ONLY, reason
    if any(e.state == FAILED for e in sources):
        return FAILED, reason
    if not any(e.was_read for e in sources):
        return UNAVAILABLE, reason
    return (INSUFFICIENT if unknown_ms else ABSENT), reason


def _reach(owned, runs, n_alone: int | None, bins: dict[int, np.ndarray], rules):
    """Where one device can have observations or support in its part of a window.

    Observations lie in occupied bins. When each is in a supported pair they also lie
    on the supported stretches, both ends included.

    Args:
        owned: The part of the window that the source is linked for.
        runs: Supported time of the device, not only that of the window.
        n_alone: Observations in no supported pair; None for a sensor without pairs.
    """
    supported = intersect(owned, runs)
    out = owned
    if n_alone == 0:
        # A stretch that ends where the window starts still has its end in it.
        near = intersect(interval_set(owned[:, 0] - 1, owned[:, 1]), runs)
        out = intersect(owned, interval_set(near[:, 0], near[:, 1] + 1))
    for rule in rules:
        occupied = bins[rule.width] * rule.width + rule.origin
        out = intersect(out, unite([occupied, supported]))
    return out


def sensor_window(
    study: MultimodalStudy,
    stream: str,
    window,
    members: np.ndarray,
    evidence: list[Evidence],
) -> SensorWindow:
    """Brings the sources and devices of a sensor together for one window.

    Observations, occupied bins and supported time are taken each from its own
    evidence. A device takes part if it has any of them here.
    """
    rules = bin_rules(study, window.start_ms)
    member_ms = length(members)
    timed = stream in WITH_DURATION
    sources = [e for e in evidence if length(intersect(members, e.linked))]
    linked = intersect(members, unite(e.linked for e in sources))
    # Time without a link, and linked time of which its own source knows nothing.
    unknown = unite(
        [
            subtract(members, linked),
            *(intersect(members, subtract(e.linked, e.known)) for e in sources),
        ]
    )
    found: list[dict[str, Any]] = []
    for e in sources:
        counts = e.counts
        if counts is not None:
            counts = counts[counts["window_key"].astype(object) == window.window_key]
        for device in sorted(e.totals):
            own = counts[counts["device_id"].astype(object) == device]
            kinds = own.groupby("kind", observed=True)["n"].sum()
            owned, runs = intersect(members, e.linked), e.runs.get(device, EMPTY)
            supported = intersect(owned, runs)
            n_own = int(kinds.get("window", 0))
            if not n_own and not len(supported):
                continue
            numbers = own[own["kind"].astype(object) == "bin"]
            bins = {
                r.width: runs_of_numbers(
                    np.sort(numbers.loc[numbers["bin_ms"] == r.width, "number"])
                )
                for r in rules
            }
            n_alone = int(kinds.get("alone", 0)) if timed else None
            found.append(
                {
                    "source": e,
                    # GPS exports name no device.
                    "device": None if stream == GPS else device,
                    "n": n_own,
                    "outside": int(kinds.get("outside_declared", 0)),
                    "runs": supported,
                    "bins": bins,
                    "reach": _reach(owned, runs, n_alone, bins, rules),
                }
            )
    n = sum(d["n"] for d in found)
    supports = any(len(d["runs"]) for d in found)
    state, reason = _state(sources, n, supports, length(unknown))
    if stream not in study.sensors:
        state, reason = UNAVAILABLE, NOT_CONFIGURED
    elif not evidence:
        state, reason = UNAVAILABLE, NO_LINK
    elif not sources:
        state, reason = UNAVAILABLE, LINK_ELSEWHERE
    elif reason is None and len(unknown):
        outside = length(subtract(members, linked))
        reason = OUTSIDE_LINK if outside else DECLARED_ABSENT
    blocked = study.devices == "single" and len(found) > 1
    if blocked:
        # Neither device is preferred, so the sensor as such is not known.
        n_sources = len({id(d["source"]) for d in found})
        state, reason = INSUFFICIENT, SEVERAL_SOURCES if n_sources > 1 else SEVERAL
        unknown = members
    has = EMPTY if blocked else unite(d["runs"] for d in found)
    support = Known(has, subtract(unknown, has)) if timed else None
    bins = {}
    for rule in rules:
        wanted = rule.requested(members)
        occupied = EMPTY
        if not blocked:
            occupied = intersect(wanted, unite(d["bins"][rule.width] for d in found))
        open_ = subtract(intersect(wanted, rule.touched(unknown)), occupied)
        bins[rule.width] = Known(occupied, open_)

    was_read = any(e.was_read for e in sources)
    known_ms = member_ms - length(unknown)
    base = {"stream": stream, "member_ms": member_ms}

    def durations(time: np.ndarray, missing: np.ndarray, read: bool) -> dict:
        if not timed:
            return dict.fromkeys(_DURATIONS)
        ms, open_ms = length(time), length(missing)
        return {
            "supported_ms": ms if read else None,
            "support_unknown_ms": open_ms,
            "supported_fraction": ms / member_ms if read and not open_ms else None,
        }

    rows = [
        {
            **base,
            "source_participant_id": sources[0].link.source_participant_id
            if len(sources) == 1
            else None,
            "device_id": found[0]["device"] if len(found) == 1 else None,
            "scope": "combined",
            "evidence_state": state,
            "reason": reason,
            "n_sources": len(sources),
            "n_devices": len(found),
            "linked_ms": length(linked),
            "known_ms": known_ms,
            "n_observations": n if was_read and not blocked else None,
            "n_outside_declared": sum(d["outside"] for d in found)
            if was_read and not blocked
            else None,
            "contradicts_declaration": any(d["outside"] for d in found),
            **durations(has, subtract(unknown, has), was_read and not blocked),
        }
    ]
    for d in found:
        own = intersect(members, d["source"].linked)
        open_ = subtract(
            unite([subtract(members, own), subtract(own, d["source"].known)]),
            d["runs"],
        )
        rows.append(
            {
                **base,
                "source_participant_id": d["source"].link.source_participant_id,
                "device_id": d["device"],
                "scope": "device",
                "evidence_state": OBSERVED if d["n"] else SUPPORTED_ONLY,
                "reason": None
                if d["source"].state == "readable"
                else d["source"].state,
                "n_sources": 1,
                "n_devices": 1,
                "linked_ms": length(own),
                "known_ms": length(intersect(own, d["source"].known)),
                "n_observations": d["n"],
                "n_outside_declared": d["outside"],
                "contradicts_declaration": d["outside"] > 0,
                **durations(d["runs"], open_, True),
            }
        )
    reach = unite([unknown, *(d["reach"] for d in found)])
    return SensorWindow(state, reason, support, unknown, bins, rows, blocked, reach)


_DURATIONS = ("supported_ms", "support_unknown_ms", "supported_fraction")


# Several sensors in one window --------------------------------------------------------


def _ratio(top: int, below: int) -> float | None:
    return top / below if below else None


def occupancy_rows(study, window, members, sensors: dict[str, SensorWindow]):
    """Joint occupancy of every combination and width, and the patterns behind it."""
    joint, patterns = [], []
    for rule in bin_rules(study, window.start_ms):
        wanted = rule.requested(members)
        for combination in COMBINATIONS:
            own = [sensors[s].bins[rule.width] for s in combination]
            found = shared(wanted, own)
            known = found.requested - found.unknown
            joint.append(
                {
                    "combination": name_of(combination),
                    "n_sensors": len(combination),
                    "bin_ms": rule.width,
                    "bin_anchor": study.bins.anchor,
                    "partial_bins": study.bins.partial,
                    "n_bins": found.requested,
                    "n_occupied": found.shared,
                    "n_not_occupied": found.not_shared,
                    "n_unknown": found.unknown,
                    "occupied_fraction": None
                    if found.unknown
                    else _ratio(found.shared, found.requested),
                    "occupied_fraction_of_known": _ratio(found.shared, known),
                    "reason": None if found.requested else "no_bin_in_window",
                }
            )
        split = []
        for stream in STREAMS:
            own = sensors[stream].bins[rule.width]
            rest = subtract(wanted, unite([own.has, own.unknown]))
            split.append(
                {"occupied": own.has, "empty": rest, "unknown": own.unknown}.items()
            )
        for words in product(*split):
            n = length(intersect_all([wanted, *(runs for _, runs in words)]))
            if n:
                named = dict(zip(STREAMS, (word for word, _ in words), strict=True))
                patterns.append({"bin_ms": rule.width, **named, "n_bins": n})
    return joint, patterns


_NO_DURATION = (
    "supported_ms",
    "unknown_ms",
    "not_supported_ms",
    "supported_fraction",
    "supported_fraction_of_known",
    "union_ms",
    "shared_fraction_of_union",
)


def support_rows(members, sensors: dict[str, SensorWindow]) -> list[dict]:
    """Joint supported time of every combination.

    Light has readings and no duration, so neither has a combination with light.
    """
    rows = []
    for combination in COMBINATIONS:
        row = {
            "combination": name_of(combination),
            "n_sensors": len(combination),
            "member_ms": length(members),
        }
        if LIGHT in combination:
            rows.append({**row, **dict.fromkeys(_NO_DURATION), "reason": POINTS})
            continue
        own = [sensors[s].support for s in combination]
        found = shared(members, own)
        any_ms = length(intersect(members, unite(k.has for k in own)))
        known = found.requested - found.unknown
        rows.append(
            {
                **row,
                "supported_ms": found.shared,
                "unknown_ms": found.unknown,
                "not_supported_ms": found.not_shared,
                "supported_fraction": None
                if found.unknown
                else _ratio(found.shared, found.requested),
                "supported_fraction_of_known": _ratio(found.shared, known),
                "union_ms": any_ms,
                "shared_fraction_of_union": _ratio(found.shared, any_ms),
                "reason": None,
            }
        )
    return rows


def both_support(sensors: dict[str, SensorWindow]) -> np.ndarray:
    """Time that GPS and the accelerometer both support."""
    return intersect_all([sensors[s].support.has for s in WITH_DURATION])


def times_for_light(sensors: dict[str, SensorWindow]) -> dict[str, np.ndarray]:
    """The times of the other sensors in which light readings are counted."""
    out = {
        kind: intersect_all([sensors[s].support.has for s in names])
        for names, kind in IN_SUPPORT.items()
    }
    for names, kind in IN_REACH.items():
        out[kind] = intersect_all([sensors[s].reach for s in names])
    return out


def light_counts(study, window, light: list[Evidence]) -> dict[str, int] | None:
    """Kind -> light readings of the window, or None when they are not asked for."""
    if not study.light_in_support:
        return None
    out = dict.fromkeys(("window", *IN_SUPPORT.values(), *IN_REACH.values()), 0)
    for e in light:
        if e.counts is not None:
            own = e.counts[e.counts["window_key"].astype(object) == window.window_key]
            for kind in out:
                out[kind] += int(own.loc[own["kind"].astype(object) == kind, "n"].sum())
    return out


def light_row(sensors, counted: dict[str, int] | None) -> dict[str, Any]:
    """Light readings inside that time. They are counted and never timed.

    Args:
        counted: From :func:`light_counts`.
    """
    nothing = {
        "gps_accelerometer_supported_ms": None,
        "n_light_observations": None,
        "n_light_in_support": None,
        "is_lower_bound": False,
    }
    if counted is None:
        return {**nothing, "reason": "not_requested"}
    for stream in STREAMS:
        own = sensors[stream]
        if own.blocked or own.state in (UNAVAILABLE, FAILED):
            return {**nothing, "reason": f"{stream}:{own.reason}"}
    return {
        "gps_accelerometer_supported_ms": length(both_support(sensors)),
        "n_light_observations": counted["window"],
        "n_light_in_support": counted[IN_SUPPORT[WITH_DURATION]],
        "is_lower_bound": any(len(sensors[s].unknown) for s in STREAMS),
        "reason": None,
    }


# Eligibility --------------------------------------------------------------------------


def _device(row: dict[str, Any]) -> tuple[Any, Any]:
    return row["source_participant_id"], row["device_id"]


def _decide(sensor: SensorWindow, rule, rows: list[dict]) -> tuple[str, str]:
    """The decision of one sensor in an eligibility set."""
    if rule is None:
        return "unassessed", "sensor_not_in_set"
    if sensor.blocked:
        return UNAVAILABLE, str(sensor.reason)
    own = [r for r in rows if r["measure_id"] == rule.measure]
    if rule.rules is not None:
        named = [r for r in own if str(r["rule_set"]).split(":")[0] == rule.rules]
        # A row without a rule set says why the measure itself is missing.
        own = named or [r for r in own if r["rule_set"] is None]
        if not own:
            return "unassessed", "rule_set_does_not_cover_measure"
    if not own:
        return UNAVAILABLE, "measure_not_reported"
    # A device known to have no reading in this window has no recording to judge.
    if sensor.reason in COMPLETE:
        seen = {
            _device(r)
            for r in sensor.rows
            if r["scope"] == "device" and r.get("evidence_state") != SUPPORTED_ONLY
        }
        own = [r for r in own if _device(r) in seen] or own
    # Several that all have nothing to judge, for one reason, have one answer.
    same = {(r["decision"], str(r["reason"])) for r in own}
    agreed = len(same) == 1 and own[0]["decision"] == UNAVAILABLE
    if len({_device(r) for r in own}) > 1 and not agreed:
        # A rule judges one recording. No rule says what two of them are together.
        return "unassessed", SEVERAL
    if len(own) > 1 and not agreed:
        return "unassessed", NOT_CHOSEN
    return own[0]["decision"], str(own[0]["reason"])


def eligibility_rows(study, sensors, rules: dict[str, list[dict]]) -> list[dict]:
    """Every set and combination: the decision, and that of each sensor in it."""
    out = []
    for name, wanted in study.eligibility.items():
        each = {s: _decide(sensors[s], wanted.get(s), rules[s]) for s in STREAMS}
        for combination in COMBINATIONS:
            found = [each[s][0] for s in combination]
            decision = next((d for d in DECISIONS if d in found), "eligible")
            out.append(
                {
                    "eligibility_set": name,
                    "combination": name_of(combination),
                    "n_sensors": len(combination),
                    "decision": decision,
                    "reasons": "|".join(
                        f"{s}:{':'.join(each[s])}" for s in combination
                    ),
                }
            )
    return out


# Missingness --------------------------------------------------------------------------


def _together(
    combination, sensors, shared_ms, counted, bins: list[dict]
) -> tuple[str, str]:
    """Whether sensors that all recorded in a window ever did so at one moment.

    Only time that both support, or a light reading in supported time, shows that they
    did. Only times that nowhere meet show that they did not. A bin shows neither: its
    sensors can have recorded one after the other.

    Args:
        shared_ms: Time that all support; None with light.
        counted: Light readings by kind, or None when they were not counted.
        bins: ``joint_occupancy`` rows of the combination.
    """
    others = tuple(s for s in combination if s != LIGHT)
    light = LIGHT in combination and counted is not None
    if shared_ms:
        return "observed_together", SHARED_SUPPORT
    if light and counted[IN_SUPPORT[others]]:
        return "observed_together", LIGHT_INSIDE
    apart = not len(intersect_all([sensors[s].reach for s in combination]))
    if light and not apart:
        reach = intersect_all([sensors[s].reach for s in others])
        open_ = intersect(sensors[LIGHT].unknown, reach)
        apart = not counted[IN_REACH[others]] and not len(open_)
    if apart:
        return "different_times", SEPARATE
    shares_bin = any(r["n_occupied"] for r in bins)
    return INSUFFICIENT, BINS_ONLY if shares_bin else UNDECIDED


def co_observation_rows(sensors, joint, support, decisions, counted) -> list[dict]:
    """Whether the sensors recorded at one moment, and if not, what is known of why.

    The word describes what was recorded and names no cause. ``basis`` says what the
    word rests on; shared support, light readings in it and shared bins stand beside
    it, each on its own.

    Args:
        counted: From :func:`light_counts`.
    """
    timed = {r["combination"]: r for r in support}
    failed: dict[str, int] = {}
    for row in decisions:
        if row["decision"] == "ineligible":
            failed[row["combination"]] = failed.get(row["combination"], 0) + 1
    out = []
    for combination in COMBINATIONS:
        name = name_of(combination)
        states = [sensors[s].state for s in combination]
        bins = [r for r in joint if r["combination"] == name]
        shared_ms, basis = timed[name]["supported_ms"], None
        if len(states) == 1 and states[0] in (OBSERVED, SUPPORTED_ONLY, ABSENT):
            state = states[0]
        elif all(s in (OBSERVED, SUPPORTED_ONLY) for s in states):
            state, basis = _together(combination, sensors, shared_ms, counted, bins)
        elif FAILED in states:
            state = "processing_failed"
        elif UNAVAILABLE in states:
            state = "source_unavailable"
        elif INSUFFICIENT in states:
            state = INSUFFICIENT
        else:
            state = "some_absent" if set(states) != {ABSENT} else "all_absent"
        n_light = None
        if LIGHT in combination and len(combination) > 1 and counted is not None:
            unread = any(
                sensors[s].blocked or sensors[s].state in (UNAVAILABLE, FAILED)
                for s in combination
            )
            others = tuple(s for s in combination if s != LIGHT)
            n_light = None if unread else counted[IN_SUPPORT[others]]
        known = (OBSERVED, SUPPORTED_ONLY, ABSENT)
        out.append(
            {
                "combination": name,
                "n_sensors": len(combination),
                "pattern": "|".join(f"{s}:{sensors[s].state}" for s in combination),
                "state": state,
                "basis": basis,
                "shared_supported_ms": shared_ms,
                "n_light_in_support": n_light,
                "narrowest_shared_bin_ms": min(
                    (r["bin_ms"] for r in bins if r["n_occupied"]), default=None
                ),
                "n_observed": states.count(OBSERVED),
                "n_supported_only": states.count(SUPPORTED_ONLY),
                "n_absent": states.count(ABSENT),
                "n_unknown": sum(s not in known for s in states),
                "n_unavailable": states.count(UNAVAILABLE),
                "n_failed": states.count(FAILED),
                "n_ineligible_sets": failed.get(name, 0),
            }
        )
    return out


# Each moment once ---------------------------------------------------------------------


@dataclass
class Population:
    """The time that a choice of windows asks for.

    Attributes:
        time: What at least one of the windows covers.
        blocked: Stream -> the part of it in which every window that covers it has
            several devices of the stream, and the policy combines none.
    """

    time: np.ndarray
    blocked: dict[str, np.ndarray]


def population(windows: Iterable[tuple[np.ndarray, Collection[str]]]) -> Population:
    """The time of these windows, each with its members and its blocked streams.

    A window with several devices has no result of its own. That says nothing of a
    window inside it in which one device recorded alone, so what such a window covers
    is not blocked. Only the restriction is lifted there: time without a link, without
    support or that was not read stays what it is.
    """
    windows = list(windows)
    blocked = {}
    for stream in STREAMS:
        refused = unite(m for m, streams in windows if stream in streams)
        free = unite(m for m, streams in windows if stream not in streams)
        blocked[stream] = subtract(refused, free) if len(refused) else EMPTY
    return Population(unite(m for m, _ in windows), blocked)


@dataclass
class _HourEvidence:
    """What one sensor has in each piece of an hour."""

    occupied: np.ndarray
    unknown: np.ndarray
    support: Known | None


def _hours_of(stream, evidence, hours: Hours, time) -> _HourEvidence:
    """What one sensor has in each piece, all its devices together.

    No restriction to one device is applied yet: see :func:`_restricted`.
    """
    n = np.zeros(len(hours.bounds), dtype=np.int64)
    sources = [e for e in evidence if length(intersect(time, e.linked))]
    linked = intersect(time, unite(e.linked for e in sources))
    unknown = unite(
        [
            subtract(time, linked),
            *(intersect(time, subtract(e.linked, e.known)) for e in sources),
        ]
    )
    for e in sources:
        if e.counts is None:
            continue
        own = e.counts[e.counts["kind"].astype(object) == "hour"]
        place = np.searchsorted(hours.bounds[:, 0], own["number"].to_numpy(np.int64))
        np.add.at(n, place, own["n"].to_numpy(np.int64))
    low, high = hours.bounds[:, 0], hours.bounds[:, 1]
    support = None
    if stream in WITH_DURATION:
        has = unite(intersect(e.linked, r) for e in sources for r in e.runs.values())
        has = intersect(time, has)
        support = Known(has, subtract(unknown, has))
    return _HourEvidence(n > 0, length_within(unknown, low, high) > 0, support)


def _restricted(own: _HourEvidence, hours: Hours, blocked) -> _HourEvidence:
    """The same with nothing known of the sensor in ``blocked``."""
    if not len(blocked):
        return own
    # Pieces end at every edge of a window, so each is wholly inside or outside.
    inside = length_within(blocked, hours.bounds[:, 0], hours.bounds[:, 1]) > 0
    support = own.support
    if support is not None:
        support = Known(
            subtract(support.has, blocked), unite([support.unknown, blocked])
        )
    return _HourEvidence(own.occupied & ~inside, own.unknown | inside, support)


_TIMES = ["requested_ms", "supported_ms", "unknown_ms"]


def _levels(pieces: pd.DataFrame, dimension: str, n_sensors: int) -> pd.DataFrame:
    """Clock hours and time of every level, from the pieces that a population has.

    What each sensor has is first put together over the pieces of an hour. Two sensors
    seen in two pieces of one hour share that hour, as in any other bin.
    """
    hours = pieces.groupby([dimension, "clock"], sort=True)
    seen = hours[[f"occupied_{i}" for i in range(n_sensors)]].any()
    may = hours[[f"may_{i}" for i in range(n_sensors)]].any()
    occupied = seen.all(axis=1)
    counted = pd.DataFrame(
        {
            "n_hours": 1,
            "n_hours_occupied": occupied.astype(np.int64),
            "n_hours_unknown": (may.all(axis=1) & ~occupied).astype(np.int64),
        },
        index=occupied.index,
    )
    # Every moment is in one piece, so times are added up as they are.
    times = pieces.groupby(dimension, sort=True)[_TIMES].sum()
    return counted.groupby(level=0, sort=True).sum().join(times)


def profile_rows(
    evidence: dict[str, list[Evidence]],
    hours: Hours,
    requested: Population,
    eligible: dict[tuple[str, str], Population],
) -> list[dict[str, Any]]:
    """Shared hours and time of an enrollment, whatever its windows overlap.

    Args:
        requested: All included windows.
        eligible: ``(set, combination)`` -> the windows that are eligible for it.
    """
    each = {s: _hours_of(s, evidence[s], hours, requested.time) for s in STREAMS}
    low, high = hours.bounds[:, 0], hours.bounds[:, 1]
    rows = []
    for combination in COMBINATIONS:
        name = name_of(combination)
        populations = {"requested": requested}
        for (rules, combined), chosen in eligible.items():
            if combined == name:
                populations[f"eligible:{rules}"] = chosen
        for label, chosen in populations.items():
            inside = length_within(chosen.time, low, high) > 0
            if not inside.any():
                continue
            own = [_restricted(each[s], hours, chosen.blocked[s]) for s in combination]
            timed = all(e.support is not None for e in own)
            table = hours.labels.assign(all="all", clock=hours.clock)
            for i, e in enumerate(own):
                table[f"occupied_{i}"] = e.occupied
                table[f"may_{i}"] = e.occupied | e.unknown
            table["requested_ms"] = high - low
            table["supported_ms"] = table["unknown_ms"] = 0
            if timed:
                has = intersect_all([e.support.has for e in own])
                reach = intersect_all(
                    [unite([e.support.has, e.support.unknown]) for e in own]
                )
                table["supported_ms"] = length_within(has, low, high)
                table["unknown_ms"] = (
                    length_within(reach, low, high) - table["supported_ms"]
                )
            table = table[inside]
            for dimension in ("all", "study_day", "local_hour", "weekday"):
                sums = _levels(table, dimension, len(own))
                for level, found in zip(
                    sums.index, sums.to_dict("records"), strict=True
                ):
                    if not timed:
                        found |= {"supported_ms": None, "unknown_ms": None}
                    rows.append(
                        {
                            "population": label,
                            "dimension": dimension,
                            "level": level,
                            "combination": name,
                            "n_sensors": len(combination),
                            **found,
                        }
                    )
    return rows


@dataclass
class UnitRows:
    """Rows of every joint table of one enrollment, by table."""

    tables: dict[str, list[dict]] = field(default_factory=dict)

    def add(self, table: str, owner: dict, rows: list[dict]) -> None:
        self.tables.setdefault(table, []).extend({**owner, **r} for r in rows)


def gps_first(streams: Sequence[str]) -> list[str]:
    """The order in which sources are read: those with a duration before light."""
    return sorted(streams, key=lambda s: (s == LIGHT, STREAMS.index(s)))


__all__ = [
    "ABSENT",
    "COMBINATIONS",
    "FAILED",
    "GPS",
    "INSUFFICIENT",
    "JOINT_VERSION",
    "OBSERVED",
    "SUPPORTED_ONLY",
    "UNAVAILABLE",
    "Hours",
    "SensorWindow",
    "UnitRows",
    "asked_of",
    "bin_rules",
    "both_support",
    "clock_hours",
    "co_observation_rows",
    "eligibility_rows",
    "gps_first",
    "light_counts",
    "light_row",
    "name_of",
    "occupancy_rows",
    "population",
    "profile_rows",
    "sensor_window",
    "support_rows",
    "times_for_light",
]
