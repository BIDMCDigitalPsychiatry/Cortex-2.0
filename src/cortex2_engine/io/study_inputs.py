"""Study inputs of one sensor workflow, checked before any sensor file is opened.

Study periods, enrollments, episode links, declared source intervals and
supplied analysis windows are read, checked and linked here, once, for whichever
sensor asks. :class:`InputUse` says what a workflow is: its stream, its platform
and which optional fields it does not apply. A sensor's own module wraps these
functions and adds nothing to the rules.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.canonical.episodes import build_episodes_from_windows
from cortex2_engine.io import source_intervals as intervals_module
from cortex2_engine.io.products import digest
from cortex2_engine.io.study_links import (
    LINKS,
    PLAN_COLUMN,
    EpisodeIndex,
    plan_fingerprint,
)
from cortex2_engine.io.study_tables import (
    STUDY_INPUT_VERSION,
    StudyInputError,
    StudyInputWarning,
    flag,
    identity,
    label,
    read_input_table,
    require_columns,
    rows_text,
)
from cortex2_engine.windows import analysis_windows as windows_module
from cortex2_engine.windows.identity import (
    DERIVED,
    EXPLICIT,
    INSUFFICIENT,
    enrollment_keys,
)
from cortex2_engine.windows.study_dates import READ_AS_UTC, ClockPolicy, study_bounds

#: Version of the two link tables below. They are no study table: no stage
#: depends on them, and no feature column is in them.
LINK_TABLE_VERSION = "1.1"
#: What :func:`plan_episodes` knows about an episode beside the canonical
#: columns. The episodes carry it, so both runners record the same.
FACTS = (
    "enrollment_evidence",
    "study_start_given",
    "study_end_given",
    "start_kind",
    "end_kind",
    "date_mode",
    "timezone",
    "day_start",
    "end_date_inclusive",
)
_WHAT = "study window"
_NOT_SUPPLIED = {"state": "not_supplied", "rows": 0}


@dataclass(frozen=True)
class InputUse:
    """What a sensor workflow says about its use of the study inputs.

    Attributes:
        stream: Stream whose declared source intervals count.
        platform: Platform its episodes are on.
        workflow: What to call the workflow in a warning.
        unused_fields: Known window fields that it keeps and does not apply.
        windows_not_used: Why it does not use supplied windows, or None.
    """

    stream: str
    platform: str
    workflow: str
    unused_fields: tuple[str, ...] = ()
    windows_not_used: str | None = None


@dataclass(frozen=True)
class PeriodSource:
    """The configured study periods and how their dates are read.

    Attributes:
        study_id: The study.
        windows: ``config.WindowsConfig`` of the study: file and column names.
        clock: How a date or time becomes an instant.
        platform: Platform of the episodes.
        read: Reads a table; the shared reader unless a caller counts reads.
    """

    study_id: str
    windows: Any
    clock: ClockPolicy
    platform: str
    read: Callable[..., pd.DataFrame] = read_input_table


def clock_policy(time: Any) -> ClockPolicy:
    """The clock of a profile's time settings.

    ``time`` has ``study_dates``, ``timezone``, ``day_start``,
    ``end_date_inclusive`` and ``naive_timestamps``.
    """
    return ClockPolicy(
        date_mode=time.study_dates,
        timezone=time.timezone or "UTC",
        day_start=time.day_start,
        end_date_inclusive=time.end_date_inclusive,
        naive=time.naive_timestamps,
    )


def plan_episodes(windows, study: PeriodSource) -> pd.DataFrame:
    """Episodes of study periods, with what the whole study says about them.

    Only the configured study period file (``windows.path``) shows which
    periods the study has. It is read as it is, or beside any other table or
    file, whose rows may be a part of it. Rows never vouch for themselves:

    * every episode carries the fingerprint of the configured plan
      (``io.study_links.PLAN_COLUMN``), so a part is recognized as one;
    * an enrollment is derived from the configured periods only.

    Without that file the plan and derived enrollments stay empty. The
    episodes can be used, but nothing shows that they are complete.

    Args:
        windows: A table, or the path of a CSV or Parquet file.
        study: The configured study periods.

    Returns:
        The canonical episodes, as ``build_episodes_from_windows`` makes them,
        followed by ``enrollment_id``, :data:`FACTS` and the plan.

    Raises:
        StudyInputError: A table cannot be used, or its enrollments contradict
            the configured ones.
    """
    configured = Path(study.windows.path)
    if (
        isinstance(windows, (str, Path))
        and Path(windows).resolve() == configured.resolve()
    ):
        episodes = _whole_plan(configured, study)
        _tell_periods(episodes)
        return episodes
    episodes = _episodes_of(windows, study)
    derived = episodes["enrollment_evidence"] == DERIVED
    episodes.loc[derived, "enrollment_id"] = None
    episodes.loc[derived, "enrollment_evidence"] = INSUFFICIENT
    episodes[PLAN_COLUMN] = pd.Series([None] * len(episodes), dtype=object)
    if configured.exists():
        try:
            plan = _whole_plan(configured, study)
        except StudyInputError as error:
            raise StudyInputError(
                f"The configured study periods cannot confirm these episodes: {error}"
            ) from error
        _confirm(episodes, plan)
    _tell_periods(episodes)
    return episodes


def _whole_plan(path: Path, study: PeriodSource) -> pd.DataFrame:
    """The episodes of the configured study periods, marked as the plan."""
    episodes = _episodes_of(path, study)
    episodes[PLAN_COLUMN] = plan_fingerprint(EpisodeIndex(episodes).table)
    return episodes


def _confirm(episodes: pd.DataFrame, plan: pd.DataFrame) -> None:
    """Writes to ``episodes`` what the plan says about them.

    An enrollment that only the episodes name is kept. They then differ from
    the plan and are not complete.
    """
    known = plan.set_index("episode_id")[["enrollment_id", "enrollment_evidence"]]
    owner = {
        e: p
        for e, p in zip(plan["enrollment_id"], plan["participant_id"], strict=True)
        if e is not None
    }
    wrong = []
    for i, episode, person, given in zip(
        episodes.index,
        episodes["episode_id"],
        episodes["participant_id"],
        episodes["enrollment_id"],
        strict=True,
    ):
        theirs, evidence = (
            known.loc[episode] if episode in known.index else (None, INSUFFICIENT)
        )
        if given is None:
            episodes.loc[i, "enrollment_id"] = theirs
            episodes.loc[i, "enrollment_evidence"] = evidence
        wrong.append(
            given is not None
            and (
                (evidence == EXPLICIT and given != theirs)
                or owner.get(given, person) != person
            )
        )
    if any(wrong):
        raise StudyInputError(
            f"An enrollment_id contradicts the configured study periods in "
            f"{rows_text(wrong)}. Correct the table or the configured file."
        )
    episodes[PLAN_COLUMN] = plan[PLAN_COLUMN].iloc[0]


def _tell_periods(episodes: pd.DataFrame) -> None:
    n = _read_as_utc(episodes)
    if n:
        _say(
            f"{n} times of the {_WHAT} table have no offset and were read as "
            "UTC instants, not as dates (naive_timestamps: utc)."
        )


def _episodes_of(windows, study: PeriodSource) -> pd.DataFrame:
    """The episodes of one table, with the facts that the table itself gives."""
    config, name = study.windows, study.study_id
    raw = study.read(windows, _WHAT)
    person, source = config.participant_id_column, config.sensor_id_column
    require_columns(
        raw, [person, source, config.start_column, config.end_column], _WHAT
    )
    people = identity(raw, person, _WHAT, required=True)
    sources = identity(raw, source, _WHAT, required=True)
    for column, value in (("study_id", name), ("source_platform", study.platform)):
        given = identity(raw, column, _WHAT)
        other = [g is not None and g != value for g in given]
        if any(other):
            raise StudyInputError(
                f"{column} in the {_WHAT} table is not the one of this run in "
                f"{rows_text(other)}. Keep only the periods of this study and source."
            )
    policy = study.clock
    bounds = study_bounds(raw, config.start_column, config.end_column, policy, _WHAT)
    if raw.empty:
        raise StudyInputError(f"The {_WHAT} table has no row.")
    owners = enrollment_keys(
        study_id=name,
        source_platform=study.platform,
        participants=people,
        sources=sources,
        starts=bounds["start_given"].tolist(),
        explicit=identity(raw, "enrollment_id", _WHAT),
        what=_WHAT,
    )
    table = pd.DataFrame(
        {
            "participant_id": people,
            "source_participant_id": sources,
            **{
                side: pd.to_datetime(bounds[f"{side}_ms"], unit="ms", utc=True)
                for side in ("start", "end")
            },
        }
    )
    # Checked here as well, since the shared check names the people in its text.
    index = table.assign(
        episode_id=[str(i) for i in range(len(table))],
        start_ms=bounds["start_ms"],
        end_ms=bounds["end_ms"],
    )
    EpisodeIndex(index.drop(columns=["start", "end"]), study_id=name)
    episodes = build_episodes_from_windows(
        table,
        study_id=name,
        participant_id_column="participant_id",
        source_participant_id_column="source_participant_id",
        start_column="start",
        end_column="end",
        # An inclusive end date has already become the start of the next day.
        inclusive_end_date=False,
        source_platform=study.platform,
    )
    record = policy.record()
    facts = owners.assign(
        study_start_given=bounds["start_given"],
        study_end_given=bounds["end_given"],
        start_kind=bounds["start_kind"],
        end_kind=bounds["end_kind"],
        date_mode=record["date_mode"],
        timezone=record["timezone"],
        day_start=record["day_start"],
        end_date_inclusive=record["end_date_inclusive"],
    )
    return pd.concat([episodes, facts], axis=1)


def _read_as_utc(facts: pd.DataFrame) -> int:
    return int((facts[["start_kind", "end_kind"]] == READ_AS_UTC).to_numpy().sum())


def _facts_of(episodes: pd.DataFrame) -> pd.DataFrame:
    """:data:`FACTS` of episodes, None where they do not say."""
    raw = read_input_table(episodes, "episode")
    out = {name: label(raw, name) for name in FACTS}
    out["end_date_inclusive"] = flag(raw, "end_date_inclusive", "episode")
    return pd.DataFrame(out, index=raw.index, columns=list(FACTS), dtype=object)


@dataclass
class StudyInputs:
    """Checked and linked inputs of a set of episodes.

    Attributes:
        index: The episodes that rows were linked to.
        facts: :data:`FACTS` of each episode, in the same order.
        intervals: Declared intervals of this stream with the ``episode_id`` of
            the episode they belong to; None when no table was supplied.
        windows: Supplied windows, likewise.
        report: Counts and settings for run records. No identifier, no path.
    """

    index: EpisodeIndex
    facts: pd.DataFrame
    intervals: pd.DataFrame | None = None
    windows: pd.DataFrame | None = None
    report: dict = field(default_factory=dict)

    def normalized(self, episodes: pd.DataFrame) -> pd.DataFrame:
        """A copy of a reader's episodes with the bounds that were validated.

        The rows, their order and every other column stay. Both runners read
        and select by these bounds, so they are the ones that are recorded.
        """
        rows = [
            self.index.rows[self.index.by_id[str(e)]] for e in episodes["episode_id"]
        ]
        return episodes.assign(
            **{
                name: np.array([row[name] for row in rows], dtype=np.int64)
                for name in ("start_ms", "end_ms")
            }
        )

    def intervals_of(self, episode_id: str) -> pd.DataFrame | None:
        """What the shared resolver may use for one episode."""
        if self.intervals is None:
            return None
        return self.intervals[self.intervals["episode_id"] == str(episode_id)]

    def evidence_of(self, episode_id: str) -> str | None:
        """Digest of where the boundary of an episode comes from."""
        rows = self.intervals_of(episode_id)
        if rows is None or rows.empty:
            return None
        return digest(rows.astype(object).where(rows.notna(), None).to_dict("records"))

    def episode_table(self, ids=None) -> pd.DataFrame:
        """One row per episode: owner, enrollment, bounds, clock and source."""
        table = self.index.table
        first = [
            "study_id",
            "participant_id",
            "source_platform",
            "source_participant_id",
            "enrollment_id",
            "episode_id",
            "start_ms",
            "end_ms",
        ]
        out = pd.concat([table[first], self.facts], axis=1)
        for name in _BOUNDARY:
            out[name] = pd.Series([None] * len(out), dtype=object)
        if self.intervals is not None:
            # The stream's own record is used, else the one for every stream.
            shared = self.intervals["stream"].isna().sort_values(kind="stable")
            chosen = self.intervals.loc[shared.index].drop_duplicates("episode_id")
            chosen = chosen.set_index("episode_id")
            for name, column in _BOUNDARY.items():
                out[name] = out["episode_id"].map(chosen[column]).astype(object)
        rows = set() if self.intervals is None else set(self.intervals["episode_id"])
        out["boundary_evidence"] = [
            "no_table"
            if self.intervals is None
            else "no_row"
            if episode not in rows
            else _EVIDENCE[not pd.isna(start), not pd.isna(end)]
            for episode, start, end in zip(
                out["episode_id"],
                out["boundary_start_ms"],
                out["boundary_end_ms"],
                strict=True,
            )
        ]
        out["boundary_known"] = out["boundary_evidence"].isin(_KNOWN)
        for name in ("boundary_start_ms", "boundary_end_ms"):
            out[name] = pd.array(
                [pd.NA if pd.isna(v) else int(v) for v in out[name]], dtype="Int64"
            )
        return _only(out, ids)

    def window_table(self, ids=None) -> pd.DataFrame:
        """One row per linked window: requested and effective bounds."""
        table = self.index.table.set_index("episode_id")
        own = (
            pd.DataFrame(columns=[*_WINDOW_FIELDS, "episode_id"])
            if self.windows is None
            else self.windows
        )
        owner = table.reindex(own["episode_id"])
        out = pd.DataFrame(
            {
                name: owner[name].to_numpy(object)
                for name in (
                    "study_id",
                    "participant_id",
                    "source_platform",
                    "source_participant_id",
                    "enrollment_id",
                )
            }
        )
        out["episode_id"] = own["episode_id"].to_numpy(object)
        out["window_id"] = own["window_id"].to_numpy(object)
        start, end = (own[n].to_numpy(np.int64) for n in ("start_ms", "end_ms"))
        lo, hi = (owner[n].to_numpy(np.int64) for n in ("start_ms", "end_ms"))
        out["requested_start_ms"], out["requested_end_ms"] = start, end
        # The bounds of the window tables: a window outside has length zero.
        a, b = np.clip(start, lo, hi), np.clip(end, lo, hi)
        out["effective_start_ms"], out["effective_end_ms"] = a, b
        out["is_partial"] = (a != start) | (b != end)
        out["is_outside_episode"] = b <= a
        for name in ("linked_by", "given_episode_id", "min_eligible_days", "metadata"):
            out[name] = own[name].to_numpy()
        return _only(
            out.astype({"min_eligible_days": "float64", "metadata": object}), ids
        )


#: What the chosen row says, by whether its start and its end are known.
_EVIDENCE = {
    (True, True): "complete",
    (True, False): "start_only",
    (False, True): "end_only",
    (False, False): "row_without_bounds",
}
_KNOWN = ("complete", "start_only", "end_only")
_BOUNDARY = {
    "boundary_stream": "stream",
    "boundary_start_ms": "source_start_ms",
    "boundary_end_ms": "source_end_ms",
    "boundary_source": "boundary_source",
    "boundary_provenance": "provenance_file",
    "boundary_linked_by": "linked_by",
    "boundary_given_episode_id": "given_episode_id",
}
_WINDOW_FIELDS = (
    "window_id",
    "start_ms",
    "end_ms",
    "linked_by",
    "given_episode_id",
    "min_eligible_days",
    "metadata",
)


def _only(table: pd.DataFrame, ids) -> pd.DataFrame:
    if ids is not None:
        table = table[table["episode_id"].isin({str(i) for i in ids})]
    return table.assign(link_table_version=LINK_TABLE_VERSION).reset_index(drop=True)


@dataclass
class _Context:
    """The episodes to link to, with what every given table says about them."""

    index: EpisodeIndex
    facts: pd.DataFrame
    #: Bounds without an offset that were read as UTC, by table. A bound that
    #: two tables give is counted for the first.
    read_as_utc: dict[str, int]


def _context(episodes, all_episodes, study_id, platform, naive) -> _Context:
    known = {"study_id": study_id, "source_platform": platform, "naive": naive}
    index, facts = EpisodeIndex(episodes, **known), _facts_of(episodes)
    counts = {"episodes": len(index.read_as_utc), "all_episodes": 0}
    if all_episodes is None:
        return _Context(index, facts, counts)
    whole = EpisodeIndex(all_episodes, complete=True, **known)
    # A reader that comes from a plan needs that plan: no other table, however
    # consistent in itself, and no copy without its mark can stand for it.
    if index.plan is not None and index.plan != plan_fingerprint(whole.table):
        raise StudyInputError(
            "all_episodes is not the study plan that the reader's episodes come from. "
            "Give the whole result of study_episodes for the configured study periods, "
            "unchanged."
        )
    theirs = _facts_of(all_episodes)
    for i, row in enumerate(index.rows):
        place = whole.by_id.get(row["episode_id"])
        if place is None or any(
            v is not None and v != whole.rows[place][k] for k, v in row.items()
        ):
            raise StudyInputError(
                "An episode of the reader is missing from all_episodes or has another "
                "owner, enrollment or bounds there. Build the reader from the same "
                "episodes."
            )
        if theirs.iloc[place].isna().all():
            theirs.iloc[place] = facts.iloc[i]
    counts["all_episodes"] = len(whole.read_as_utc - index.read_as_utc)
    return _Context(whole, theirs, counts)


def link_inputs(
    episodes: pd.DataFrame,
    clock: ClockPolicy,
    use: InputUse,
    *,
    study_id: str | None = None,
    all_episodes: pd.DataFrame | None = None,
    source_intervals: str | Path | pd.DataFrame | None = None,
    supplied_windows: str | Path | pd.DataFrame | None = None,
    episode_links: str | Path | pd.DataFrame | None = None,
) -> StudyInputs:
    """Reads the optional tables and links them to the episodes.

    Args:
        episodes: The episodes to run, best as :func:`plan_episodes` returns
            them or a part of that.
        clock: How dates and times are read.
        use: The workflow the inputs are for.
        study_id: Study of episodes without the column.
        all_episodes: Every episode of the study, if ``episodes`` is a part or
            was made elsewhere. Giving it states that it is complete. Episodes
            of a study plan accept no other table than that plan.
        source_intervals, supplied_windows, episode_links: Tables or paths.

    Raises:
        StudyInputError: A table cannot be used. No sensor file was opened.
    """
    naive = clock.naive
    context = _context(episodes, all_episodes, study_id, use.platform, naive)
    index, facts = context.index, context.facts
    read_as_utc = {"study_periods": _read_as_utc(facts), **context.read_as_utc}
    report = {
        "version": STUDY_INPUT_VERSION,
        "link_table_version": LINK_TABLE_VERSION,
        "clock": clock.record(),
        "episodes": {
            "rows": len(index.rows),
            "whole_study": index.complete,
            "without_enrollment_id": sum(
                r["enrollment_id"] is None for r in index.rows
            ),
            "enrollment_evidence": {
                str(k): int(v)
                for k, v in facts["enrollment_evidence"].value_counts().items()
            },
            "times_without_offset_read_as_utc": sum(read_as_utc.values()),
            "read_as_utc_by_table": read_as_utc,
        },
        "episode_links": dict(_NOT_SUPPLIED),
        "source_intervals": dict(_NOT_SUPPLIED),
        "analysis_windows": dict(_NOT_SUPPLIED),
    }
    # The periods were reported when they were read.
    for name, what in (("episodes", "episode"), ("all_episodes", "all_episodes")):
        _tell_naive(what, read_as_utc[name])
    out = StudyInputs(index=index, facts=facts, report=report)
    if episode_links is not None:
        counts = index.add_links(episode_links, naive=naive)
        report["episode_links"] = {"state": "supplied", **counts}
        _tell_naive(LINKS, counts["times_without_offset_read_as_utc"])

    def attach(table: pd.DataFrame, found) -> pd.DataFrame:
        """The linked rows, under the id of this run's episode."""
        place = [i for i, e in enumerate(found.episode) if e is not None]
        own = table.iloc[place].reset_index(drop=True)
        own["given_episode_id"] = own["episode_id"]
        own["linked_by"] = pd.Series([found.how[i] for i in place], dtype=object)
        own["episode_id"] = pd.Series(
            [index.rows[found.episode[i]]["episode_id"] for i in place], dtype=object
        )
        return own

    def note(name: str, table, found, own, n_naive: int) -> dict:
        n = own["episode_id"].nunique()
        state = "linked" if len(own) else "no_row_for_these_episodes"
        if table.empty:
            state = "empty"
        elif found.counts["other_streams"] == len(table):
            state = "other_streams_only"
        elif found.counts["out_of_scope"] == len(table):
            state = "out_of_scope_only"
        report[name] = {
            "state": state,
            **found.counts,
            "episodes_with_rows": int(n),
            "episodes_without_rows": len(index.rows) - int(n),
            "times_without_offset_read_as_utc": n_naive,
        }
        return report[name]

    if source_intervals is not None:
        what = intervals_module.WHAT
        table, n = intervals_module.load_source_intervals(source_intervals, naive=naive)
        relevant = (table["stream"].isna() | table["stream"].eq(use.stream)).tolist()
        found = index.link(table, what, relevant)
        own = attach(table, found)
        intervals_module.check_unique(own, ["episode_id", "stream"])
        out.intervals = own
        notes = note("source_intervals", table, found, own, n)
        notes["without_boundary_source"] = int(own["boundary_source"].isna().sum())
        notes["without_bounds"] = int(
            own[["source_start_ms", "source_end_ms"]].isna().all(axis=1).sum()
        )
        _warn(what, notes)
    if supplied_windows is not None:
        what = windows_module.WHAT
        table, n = windows_module.load_analysis_windows(supplied_windows, naive=naive)
        found = index.link(table, what)
        # From here on the other columns are one text, beside the known ones.
        table = table[list(windows_module.COLUMNS)].assign(
            metadata=windows_module.window_metadata(table)
        )
        own = attach(table, found)
        windows_module.check_unique(own, ["episode_id", "window_id"])
        out.windows = own
        notes = note("analysis_windows", table, found, own, n)
        shown = out.window_table()
        notes["partial"] = int(
            (shown["is_partial"] & ~shown["is_outside_episode"]).sum()
        )
        notes["outside_episode"] = int(shown["is_outside_episode"].sum())
        notes["applied"] = use.windows_not_used is None
        notes["kept_but_not_applied"] = [
            name for name in use.unused_fields if own[name].notna().any()
        ]
        notes["rows_with_other_columns"] = int(own["metadata"].notna().sum())
        _warn(what, notes)
        if notes["kept_but_not_applied"]:
            _say(
                f"The {use.workflow} workflow keeps {notes['kept_but_not_applied']} of "
                f"the {what} table and does not apply it. Eligibility is unchanged."
            )
        if not notes["applied"]:
            _say(f"The {what} table is not used: {use.windows_not_used}")
    report["times_without_offset_read_as_utc"] = sum(
        report[name].get("times_without_offset_read_as_utc", 0)
        for name in (
            "episodes",
            "episode_links",
            "source_intervals",
            "analysis_windows",
        )
    )
    return out


def _say(text: str) -> None:
    warnings.warn(text, StudyInputWarning, stacklevel=3)


def _warn(what: str, facts: dict) -> None:
    if facts["unmatched_same_owner"]:
        _say(
            f"{facts['unmatched_same_owner']} rows of the {what} table name a "
            "participant, source or enrollment of this run with another episode. They "
            "are not used."
        )
    _tell_naive(what, facts["times_without_offset_read_as_utc"])


def _tell_naive(what: str, n: int) -> None:
    if n:
        _say(
            f"{n} times of the {what} table have no offset and were read as UTC "
            "(naive_timestamps: utc)."
        )
