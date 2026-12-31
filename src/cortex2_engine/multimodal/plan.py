"""The one analysis plan: who, whose source, and which exact time is asked for.

Everything here comes from study tables, before any sensor file is listed. No window
is made, moved or left out because of what a sensor recorded, and every sensor gets
the same windows.

Six things are kept apart: the study, the person, the enrollment, the source, the
period a source is read for (*episode*) and the window. A window belongs to an
enrollment. A source belongs to an enrollment through a verified link with the time
it holds for. Persons, dates and file names join nothing.

A window has *nominal* bounds and *members*: the half-open intervals it really asks
for. They differ when dates are left out or the enrollment begins later. Two windows
with the same outer bounds and other members are different windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cortex2_engine.canonical.episodes import make_episode_id
from cortex2_engine.io.products import digest
from cortex2_engine.io.source_intervals import load_source_intervals
from cortex2_engine.io.study_tables import (
    STUDY_INPUT_VERSION,
    StudyInputError,
    identity,
    label,
    read_input_table,
    require_columns,
    rows_text,
)
from cortex2_engine.multimodal.config import STREAMS, MultimodalStudy
from cortex2_engine.quality.gps_requests import verified_aliases
from cortex2_engine.windows.bounds import check_half_open, check_order, endpoint
from cortex2_engine.windows.identity import check_enrollment_owners
from cortex2_engine.windows.interval_sets import (
    INTERVAL_SET_VERSION,
    intersect,
    interval_set,
    length,
)
from cortex2_engine.windows.local_time import DAY_MS, LocalClock
from cortex2_engine.windows.study_dates import study_bounds

PLAN_VERSION = "1.0"
PLATFORM = "mindlamp"
#: Days of a weekly window, counted from the day of the assessment.
WEEK_OFFSETS = (-6, 0)
OUTSIDE, PARTIAL = "outside_enrollment", "partial_window_excluded"
UNIT = ["study_id", "participant_id", "enrollment_id"]


@dataclass
class AnalysisPlan:
    """The requested population. No table here depends on a recording.

    Attributes:
        enrollments: One row for each enrollment.
        links: One row for each verified source link, with the ``episode_id`` of the
            time the source is read for.
        windows: One row for each requested window, those left out included.
        parts: The members of the windows, one row for each interval.
        intervals: Declared source times, with the episode they are for, or None.
        report: Counts and settings. No identifier and no path.
    """

    enrollments: pd.DataFrame
    links: pd.DataFrame
    windows: pd.DataFrame
    parts: pd.DataFrame
    intervals: pd.DataFrame | None
    report: dict
    _members: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        for key, own in self.parts.groupby("window_key", sort=False):
            self._members[str(key)] = own[["start_ms", "end_ms"]].to_numpy(np.int64)

    def members(self, window_key: str) -> np.ndarray:
        """The exact time a window asks for, as an interval set."""
        return self._members[window_key]

    def of_enrollment(self, enrollment_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Windows and links of one enrollment."""
        return tuple(
            t[t["enrollment_id"] == enrollment_id].reset_index(drop=True)
            for t in (self.windows, self.links)
        )

    def fingerprint(self) -> str:
        """Content of the effective plan, whatever the order of the tables."""
        parts = []
        for table in (self.enrollments, self.links, self.windows, self.parts):
            cells = table.astype(object).where(table.notna(), None)
            rows = [list(map(str, r)) for r in cells.to_numpy(object).tolist()]
            parts.append([list(table.columns), sorted(rows)])
        return digest([PLAN_VERSION, *parts])


def source_key(link) -> tuple[str, str]:
    """Names one source of one sensor in a plan: the sensor and the episode.

    An ``episode_id`` tells persons, sources and times apart, and not sensors. One
    phone can supply several sensors under one source id over the same dates, and
    these then have one ``episode_id``. Whatever is kept for each source of an
    enrollment is kept under this key.
    """
    return str(link.stream), str(link.episode_id)


class _Owners:
    """Whose a row is: always an enrollment, never a person or a date alone."""

    def __init__(self, enrollments: pd.DataFrame, aliases: dict[str, str], name: str):
        self.name, self.aliases = name, aliases
        self.person = dict(
            zip(enrollments["enrollment_id"], enrollments["participant_id"])
        )
        self.of_person: dict[str, list[str]] = {}
        for enrollment, person in self.person.items():
            self.of_person.setdefault(person, []).append(enrollment)

    def names(self, raw: pd.DataFrame, what: str) -> list[str | None]:
        found = identity(raw, "participant_id", what)
        return [self.aliases.get(p, p) for p in found]

    def of(self, raw: pd.DataFrame, what: str) -> tuple[list[str], list[str]]:
        """Person and enrollment of every row.

        Raises:
            StudyInputError: A row names nobody of the plan, contradicts itself, or
                names a person with several enrollments and not which one.
        """
        study = identity(raw, "study_id", what)
        _refuse(
            [s not in (None, self.name) for s in study], "names another study", what
        )
        people = self.names(raw, what)
        given = identity(raw, "enrollment_id", what)
        unknown, wrong, several, out = [], [], [], []
        for person, enrollment in zip(people, given, strict=True):
            own = self.of_person.get(person, [])
            if enrollment is None:
                unknown.append(not own)
                several.append(len(own) > 1)
                wrong.append(False)
                out.append(own[0] if own else None)
                continue
            unknown.append(enrollment not in self.person)
            several.append(False)
            wrong.append(
                person is not None and self.person.get(enrollment, person) != person
            )
            out.append(enrollment)
        _refuse(unknown, "names nobody in the enrollment table", what)
        _refuse(wrong, "gives an enrollment to a person who does not have it", what)
        _refuse(
            several, "needs an enrollment_id, since the person enrolled again", what
        )
        return [self.person[e] for e in out], out


def _refuse(wrong, text: str, what: str) -> None:
    if np.any(wrong):
        raise StudyInputError(
            f"The {what} table {text}, in {rows_text(list(wrong))}. No sensor file "
            "was opened."
        )


def _bounds(raw: pd.DataFrame, start: str, end: str, what: str, *, optional=False):
    """Exact bounds of a table, in whole UTC milliseconds."""
    (lo, _), (hi, _) = endpoint(raw, start, what), endpoint(raw, end, what)
    if not optional:
        _refuse([a is None or b is None for a, b in zip(lo, hi)], "lacks a bound", what)
    check_order(lo, hi, what)
    check_half_open(raw, lo, hi, what)
    return lo, hi


def make_plan(study: MultimodalStudy) -> AnalysisPlan:
    """Reads every study table once and makes the plan.

    Raises:
        StudyInputError: A table cannot be used, or two of them contradict each
            other. No sensor file was listed or opened.
    """
    aliases = verified_aliases(study.aliases)
    enrollments = _enrollments(study, aliases)
    owners = _Owners(enrollments, aliases, study.name)
    links = _links(study, owners, enrollments)
    windows, parts = _windows(study, owners, enrollments)
    for stream, table in sorted(study.sensor_windows.items()):
        _same_windows(table, stream, owners, windows, parts)
    intervals = _intervals(study, owners, links)
    report = {
        "plan_version": PLAN_VERSION,
        "study_input_version": STUDY_INPUT_VERSION,
        "interval_set_version": INTERVAL_SET_VERSION,
        "windows": study.windows.model_dump(
            mode="json", exclude={"assessments", "table", "parts"}
        ),
        "clock": study.windows.clock.record(),
        "n_participants": int(enrollments["participant_id"].nunique()),
        "n_enrollments": len(enrollments),
        "n_windows": len(windows),
        "n_links": {s: int((links["stream"] == s).sum()) for s in STREAMS},
        "n_aliases": len(aliases),
        "n_declared_intervals": 0 if intervals is None else len(intervals),
    }
    return AnalysisPlan(enrollments, links, windows, parts, intervals, report)


# People and sources -------------------------------------------------------------------


def _enrollments(study: MultimodalStudy, aliases: dict[str, str]) -> pd.DataFrame:
    what = "enrollment"
    raw = read_input_table(study.enrollments, what)
    require_columns(raw, ["participant_id", "enrollment_id"], what)
    if raw.empty:
        raise StudyInputError(f"The {what} table has no row.")
    people = [
        aliases.get(p, p) for p in identity(raw, "participant_id", what, required=True)
    ]
    ids = identity(raw, "enrollment_id", what, required=True)
    given = identity(raw, "study_id", what)
    _refuse([s not in (None, study.name) for s in given], "names another study", what)
    check_enrollment_owners([study.name] * len(ids), ids, people, what)
    _refuse(pd.Series(ids).duplicated(keep=False), "has an enrollment twice", what)
    bounds = study_bounds(raw, "period_start", "period_end", study.windows.clock, what)
    table = pd.DataFrame(
        {
            "study_id": study.name,
            "participant_id": people,
            "enrollment_id": ids,
            "start_ms": bounds["start_ms"].astype("int64"),
            "end_ms": bounds["end_ms"].astype("int64"),
        }
    )
    table = table.sort_values(["participant_id", "start_ms"], ignore_index=True)
    same = table["participant_id"].eq(table["participant_id"].shift())
    # A person's own time would count twice, and a window would have two owners.
    if (same & (table["start_ms"] < table["end_ms"].shift())).any():
        raise StudyInputError(
            "Two enrollments of one person overlap. Correct the enrollment table; no "
            "sensor file was opened."
        )
    return table


def _links(study: MultimodalStudy, owners: _Owners, enrollments) -> pd.DataFrame:
    what = "source link"
    raw = read_input_table(study.source_links, what)
    require_columns(raw, ["stream", "source_participant_id", "evidence"], what)
    people, ids = owners.of(raw, what)
    streams = identity(raw, "stream", what, required=True)
    sources = identity(raw, "source_participant_id", what, required=True)
    platforms = [p or PLATFORM for p in identity(raw, "source_platform", what)]
    evidence = label(raw, "evidence")
    _refuse([s not in STREAMS for s in streams], "names an unknown stream", what)
    _refuse([p != PLATFORM for p in platforms], "names a platform without reader", what)
    _refuse([e is None for e in evidence], "has a link without evidence", what)
    lo, hi = _bounds(raw, "effective_start", "effective_end", what, optional=True)
    own = enrollments.set_index("enrollment_id").loc[ids]
    first, last = own["start_ms"].tolist(), own["end_ms"].tolist()
    start = [b if a is None else max(a, b) for a, b in zip(lo, first)]
    end = [b if a is None else min(a, b) for a, b in zip(hi, last)]
    _refuse(
        [b <= a for a, b in zip(start, end)],
        "has a link that holds at no time of its enrollment",
        what,
    )
    table = pd.DataFrame(
        {
            "study_id": study.name,
            "participant_id": people,
            "enrollment_id": ids,
            "stream": streams,
            "source_platform": platforms,
            "source_participant_id": sources,
            "start_ms": np.array(start, dtype=np.int64),
            "end_ms": np.array(end, dtype=np.int64),
            "covers_enrollment": [
                a == c and b == d for a, b, c, d in zip(start, end, first, last)
            ],
            "evidence": evidence,
            "phone_platform": label(raw, "phone_platform"),
            "cadence": label(raw, "cadence"),
        }
    )
    _check_owners(table)
    table["episode_id"] = [
        make_episode_id(study.name, p, s, a, b)
        for p, s, a, b in zip(people, sources, start, end)
    ]
    order = [STREAMS.index(s) for s in table["stream"]]
    return table.assign(_order=order).sort_values(
        ["participant_id", "enrollment_id", "_order", "start_ms", "episode_id"],
        ignore_index=True,
    )[[c for c in table if c != "_order"]]


def _check_owners(links: pd.DataFrame) -> None:
    """A source has one person at a time, and one link says so for each stream."""
    ordered = links.sort_values(
        ["source_platform", "source_participant_id", "start_ms"]
    )
    for _, own in ordered.groupby(["source_platform", "source_participant_id"]):
        reach: dict[str, int] = {}
        latest: tuple[int, str] | None = None
        for row in own.itertuples():
            shares_time = latest is not None and row.start_ms < latest[0]
            if shares_time and row.participant_id != latest[1]:
                raise StudyInputError(
                    "A source belongs to two persons at the same time in the source "
                    "link table. No sensor file was opened."
                )
            if row.start_ms < reach.get(row.stream, row.start_ms):
                raise StudyInputError(
                    "The source link table links one source twice for the same stream "
                    "and time. Keep one row; none is preferred."
                )
            reach[row.stream] = row.end_ms
            if latest is None or row.end_ms > latest[0]:
                latest = (row.end_ms, row.participant_id)


def _intervals(study: MultimodalStudy, owners, links) -> pd.DataFrame | None:
    """Declared source times, one row for each episode that they are about."""
    if study.source_intervals is None:
        return None
    what = "source interval"
    table, _ = load_source_intervals(study.source_intervals)
    _refuse(
        table["episode_id"].notna(),
        "names an episode, which another plan made. Name the enrollment",
        what,
    )
    people, ids = owners.of(table, what)
    table = table.assign(participant_id=people, enrollment_id=ids)
    rows, wrong, several = [], [], []
    for row in table.to_dict("records"):
        own = links[links["enrollment_id"] == row["enrollment_id"]]
        source, stream = row["source_participant_id"], row["stream"]
        if stream is not None:
            own = own[own["stream"] == stream]
        if source is not None:
            own = own[own["source_participant_id"] == source]
        wrong.append(own.empty)
        n_sources = own.groupby("stream")["source_participant_id"].nunique()
        several.append(bool((n_sources > 1).any()))
        for link in own.itertuples():
            rows.append(
                {
                    **row,
                    "study_id": study.name,
                    "source_platform": link.source_platform,
                    "source_participant_id": link.source_participant_id,
                    "episode_id": link.episode_id,
                    "stream": link.stream,
                    "general": stream is None,
                }
            )
    _refuse(wrong, "is about a source that no verified link has", what)
    _refuse(several, "fits several sources. Name the source_participant_id", what)
    if not rows:
        return table.iloc[:0]
    # A declaration for the stream itself comes before one for every stream.
    out = pd.DataFrame(rows).sort_values("general", kind="stable")
    out = out.drop_duplicates(["episode_id", "stream"], ignore_index=True)
    return out.drop(columns="general")


# Windows ------------------------------------------------------------------------------


def _windows(study: MultimodalStudy, owners: _Owners, enrollments):
    """Every requested window with its members."""
    asked = {"daily": _daily, "weekly": _weekly, "supplied": _supplied}
    rows = asked[study.windows.kind](study, owners, enrollments)
    members = None
    if study.windows.parts is not None:
        members = _member_rows(study.windows.parts, owners, "window part")
        known = {(r["enrollment_id"], r["window_id"]) for r in rows}
        if not set(members) <= known:
            raise StudyInputError(
                "The window part table has parts of windows that are not requested."
            )
    period = {e.enrollment_id: e for e in enrollments.itertuples()}
    windows, parts, seen = [], [], set()
    for row in rows:
        name = (row["enrollment_id"], row["window_id"])
        if name in seen:
            raise StudyInputError(
                "A window_id is requested twice for one enrollment. Give every window "
                "an id of its own."
            )
        seen.add(name)
        whole = interval_set([row["start_ms"]], [row["end_ms"]])
        wanted = whole if members is None else members.get(name, whole)
        if length(intersect(wanted, whole)) != length(wanted):
            raise StudyInputError(
                "A window part lies outside the bounds of its window."
            )
        own = period[row["enrollment_id"]]
        inside = intersect(wanted, interval_set([own.start_ms], [own.end_ms]))
        reason = None
        if not len(inside):
            reason, inside = OUTSIDE, wanted
        elif length(inside) != length(wanted) and study.windows.partial == "exclude":
            reason, inside = PARTIAL, wanted
        spans = inside.tolist()
        key = digest([study.name, own.participant_id, *name, *whole[0].tolist(), spans])
        key = f"mmw_{key[:20]}"
        windows.append(
            {
                "study_id": study.name,
                "participant_id": own.participant_id,
                "enrollment_id": row["enrollment_id"],
                "window_id": row["window_id"],
                "window_key": key,
                "window_kind": study.windows.kind,
                "timezone": study.windows.timezone,
                "day_start": study.windows.day_start,
                "local_date": row.get("local_date"),
                "start_ms": int(whole[0, 0]),
                "end_ms": int(whole[0, 1]),
                "nominal_ms": length(whole),
                "member_ms": length(inside),
                "n_parts": len(inside),
                "is_partial": length(inside) != length(whole),
                "is_included": reason is None,
                "exclusion_reason": reason,
            }
        )
        parts += [
            {"window_key": key, "part": i, "start_ms": a, "end_ms": b}
            for i, (a, b) in enumerate(spans)
        ]
    if not windows:
        raise StudyInputError("The plan asks for no window.")
    windows = pd.DataFrame(windows).sort_values(
        ["participant_id", "start_ms", "window_id"], ignore_index=True
    )
    parts = pd.DataFrame(parts)
    place = dict(zip(windows["window_key"], range(len(windows)), strict=True))
    order = parts["window_key"].map(place)
    parts = parts.assign(_o=order).sort_values(["_o", "part"], ignore_index=True)
    return windows, parts.drop(columns="_o")


def _daily(study, owners, enrollments) -> list[dict]:
    zone, start = study.windows.timezone, study.windows.day_start
    rows = []
    for own in enrollments.itertuples():
        days = LocalClock(own.start_ms, own.end_ms, zone).days(start)
        for day in days.itertuples():
            date = day.day.strftime("%Y-%m-%d")
            rows.append(
                {
                    "enrollment_id": own.enrollment_id,
                    "window_id": date,
                    "local_date": date,
                    "start_ms": int(day.start_ms),
                    "end_ms": int(day.end_ms),
                }
            )
    return rows


def _weekly(study, owners, enrollments) -> list[dict]:
    what = "assessment"
    raw = read_input_table(study.windows.assessments, what)
    require_columns(raw, ["window_id", "assessment_date"], what)
    names = identity(raw, "window_id", what, required=True)
    _, ids = owners.of(raw, what)
    text = [str(v) for v in raw["assessment_date"]]
    dates = pd.to_datetime(pd.Series(text), format="%Y-%m-%d", errors="coerce")
    _refuse(dates.isna(), "needs an assessment_date written YYYY-MM-DD", what)
    rows = []
    for name, enrollment, date in zip(names, ids, dates, strict=True):
        first = date + pd.Timedelta(days=WEEK_OFFSETS[0])
        after = date + pd.Timedelta(days=WEEK_OFFSETS[1] + 1)
        ms = int(first.value // 1_000_000)
        clock = LocalClock(ms, ms + 7 * DAY_MS, study.windows.timezone)
        dates_ms = np.array([first, after], dtype="datetime64[ms]")
        lo, hi = clock.day_bounds(dates_ms, study.windows.day_start)
        rows.append(
            {
                "enrollment_id": enrollment,
                "window_id": name,
                "local_date": date.strftime("%Y-%m-%d"),
                "start_ms": int(lo),
                "end_ms": int(hi),
            }
        )
    return rows


def _supplied(study, owners, enrollments) -> list[dict]:
    what = "analysis window"
    raw = read_input_table(study.windows.table, what)
    names = identity(raw, "window_id", what, required=True)
    _, ids = owners.of(raw, what)
    lo, hi = _bounds(raw, "start", "end", what)
    return [
        {"enrollment_id": e, "window_id": n, "start_ms": a, "end_ms": b}
        for e, n, a, b in zip(ids, names, lo, hi, strict=True)
    ]


def _member_rows(table, owners: _Owners, what: str) -> dict[tuple, np.ndarray]:
    """``(enrollment, window_id)`` -> the time that its rows cover."""
    raw = read_input_table(table, what)
    names = identity(raw, "window_id", what, required=True)
    _, ids = owners.of(raw, what)
    lo, hi = _bounds(raw, "start", "end", what)
    found: dict[tuple, list] = {}
    for enrollment, name, a, b in zip(ids, names, lo, hi, strict=True):
        found.setdefault((enrollment, name), []).append((a, b))
    out = {}
    for key, rows in found.items():
        rows = np.array(rows, dtype=np.int64)
        out[key] = interval_set(rows)
        if length(out[key]) != int((rows[:, 1] - rows[:, 0]).sum()):
            raise StudyInputError(
                f"Two rows of one window overlap in the {what} table."
            )
    return out


def _same_windows(table, stream: str, owners, windows, parts) -> None:
    """Refuses windows of one sensor that are not the windows of the plan.

    Exact intervals are compared, never labels: a date in one zone and the same
    date in another are different time, and so are windows with the same outer
    bounds and other days inside.
    """
    theirs = _member_rows(table, owners, f"{stream} window")
    ours = {
        (w.enrollment_id, w.window_id): parts.loc[
            parts["window_key"] == w.window_key, ["start_ms", "end_ms"]
        ].to_numpy(np.int64)
        for w in windows.itertuples()
    }
    if set(theirs) - set(ours):
        raise StudyInputError(
            f"{len(set(theirs) - set(ours))} windows of the {stream} window table are "
            "not in the plan. No sensor file was opened."
        )
    other = [k for k, rows in theirs.items() if not np.array_equal(rows, ours[k])]
    if other:
        outer = sum(
            theirs[k][0, 0] == ours[k][0, 0] and theirs[k][-1, 1] == ours[k][-1, 1]
            for k in other
        )
        raise StudyInputError(
            f"{len(other)} windows of the {stream} window table have the id of a "
            f"planned window and other time in them ({outer} with the same outer "
            "bounds and other intervals inside). Equal ids or dates are not taken for "
            "equal time. No sensor file was opened."
        )
