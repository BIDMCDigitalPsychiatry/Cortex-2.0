"""Links the rows of a study table to the episodes they are for.

A row is linked only by evidence that it carries:

1. its ``episode_id``, equal to an episode of the study;
2. its ``episode_id``, through a verified episode link (below);
3. without an ``episode_id``: its ``enrollment_id``, participant and source,
   when they leave exactly one episode *of the whole study*.

For the third, every episode of the study must be known (:class:`EpisodeIndex`).
One candidate among some episodes proves nothing.

Everything else that the row says about its owner must agree, and an enrollment
that it names must be the known enrollment of the episode. A row is never
linked because its times overlap an episode, because its dates look alike, or
because the participant is the same while the ``episode_id`` is another.

An **episode link** says that an episode of another table, such as the UTC-day
inventory, belongs to the same person and enrollment as an episode of this
study. Its id is recomputed from this episode's owner and the stated bounds, so
a link to another person cannot pass. It links absolute times to an episode; it
does not make the two episodes' bounds equal.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from cortex2_engine.canonical.episodes import make_episode_id
from cortex2_engine.io.products import digest
from cortex2_engine.io.study_tables import (
    StudyInputError,
    identity,
    is_missing,
    label,
    read_input_table,
    rows_text,
)
from cortex2_engine.windows.bounds import (
    NaivePolicy,
    check_order,
    endpoint,
    endpoint_cells,
)
from cortex2_engine.windows.identity import OWNER_COLUMNS, check_enrollment_owners

LINKS = "episode link"
_SCOPE = ("study_id", "source_platform")
_OWNER = ("participant_id", "source_participant_id", "enrollment_id")
#: Column that carries :func:`plan_fingerprint` with the episodes of a study.
PLAN_COLUMN = "study_plan"
_IDENTITY = (*OWNER_COLUMNS, "episode_id", "start_ms", "end_ms")
_REMEDY = (
    "Generate the table for the episodes of this run, or supply episode_links with "
    "verified pairs of episode ids. See docs/accelerometer/study_inputs.md."
)


@dataclass
class LinkResult:
    """Where each row of a table belongs.

    Attributes:
        episode: Position of the episode, None for a row without one.
        how: ``episode_id``, ``episode_link``, ``enrollment_id``,
            ``unique_participant`` or ``unique_source``; None without a link.
        counts: Rows by outcome. No identifier.
    """

    episode: list[int | None]
    how: list[str | None]
    counts: dict[str, int] = field(default_factory=dict)


def plan_fingerprint(table: pd.DataFrame) -> str:
    """Names a set of episodes: owners, enrollments, ids and bounds.

    The order of the rows does not matter. It says which rows these are, not
    that they are all: whoever writes it to :data:`PLAN_COLUMN` must take it
    from the complete study periods. A part of a plan, or a changed copy,
    carries the fingerprint of the whole and is recognized by that.
    """
    rows = table[list(_IDENTITY)].astype(object)
    rows = rows.where(rows.notna(), None).to_numpy().tolist()
    return digest(sorted(rows, key=lambda row: str(row[_IDENTITY.index("episode_id")])))


class EpisodeIndex:
    """The episodes that rows may be linked to.

    Args:
        episodes: ``episode_id``, ``participant_id``, ``source_participant_id``,
            ``start_ms`` and ``end_ms``; optionally ``study_id``,
            ``source_platform``, ``enrollment_id``, ``start_utc``, ``end_utc``
            and :data:`PLAN_COLUMN`.
        study_id, source_platform: Those of episodes that do not say.
        complete: The caller states that these are all episodes of the study.
            Otherwise they are complete only if their fingerprint says so; the
            number of rows never does.
        naive: What a UTC column without an offset means.

    Attributes:
        table: The episodes, with bounds in whole UTC milliseconds.
        complete: Whether every episode of the study is here.
        plan: Fingerprint of the plan that the episodes come from, if any.
        read_as_utc: ``(episode_id, side)`` of every bound whose UTC cell had no
            offset.

    Raises:
        StudyInputError: An id has no single text or is missing, bounds are no
            whole milliseconds, reversed or differ between ``_ms`` and
            ``_utc``, an ``episode_id`` is repeated, two participants share an
            enrollment, or a source at the same time, the episodes come from
            different plans, or episodes that are stated to be complete are
            not.
    """

    def __init__(
        self,
        episodes: pd.DataFrame,
        *,
        study_id: str | None = None,
        source_platform: str | None = None,
        complete: bool = False,
        naive: NaivePolicy = "reject",
    ):
        what = "episode"
        raw = read_input_table(episodes, what)
        table = pd.DataFrame(index=raw.index)
        for name in ("episode_id", "participant_id", "source_participant_id"):
            table[name] = pd.Series(
                identity(raw, name, what, required=True), dtype=object
            )
        for name in ("study_id", "source_platform", "enrollment_id"):
            table[name] = pd.Series(identity(raw, name, what), dtype=object)
        for name, value in (
            ("study_id", study_id),
            ("source_platform", source_platform),
        ):
            if value is not None:
                table[name] = table[name].where(table[name].notna(), str(value))
        self.read_as_utc: set[tuple[str, str]] = set()
        for name in ("start", "end"):
            values, loose = endpoint_cells(raw, name, what, naive=naive)
            absent = [v is None for v in values]
            if any(absent):
                raise StudyInputError(
                    f"An episode has neither {name}_ms nor {name}_utc in "
                    f"{rows_text(absent)}."
                )
            self.read_as_utc |= {
                (e, name) for e, n in zip(table["episode_id"], loose, strict=True) if n
            }
            table[f"{name}_ms"] = pd.Series(values, dtype="int64")
        check_order(table["start_ms"].tolist(), table["end_ms"].tolist(), what)
        if table["episode_id"].duplicated().any():
            raise StudyInputError(
                "Two episodes have the same episode_id. A study period is listed "
                "twice, or two periods have the same owner and bounds."
            )
        check_source_owners(table)
        check_enrollment_owners(
            table["study_id"].tolist(),
            [None if is_missing(e) else e for e in table["enrollment_id"]],
            table["participant_id"].tolist(),
            what,
        )
        self.table = table
        plans = set(label(raw, PLAN_COLUMN))
        if len(plans) > 1:
            raise StudyInputError(
                "The episodes come from different study plans. Take them from one "
                "result of study_episodes."
            )
        self.plan = next(iter(plans), None)
        planned = self.plan is not None and self.plan == plan_fingerprint(table)
        if complete and self.plan is not None and not planned:
            raise StudyInputError(
                "The episodes that were given as all episodes of the study are a part "
                "of them, or were changed. Give the whole result of study_episodes "
                "for the configured study periods."
            )
        self.complete = complete or planned
        self.rows = table.astype(object).where(table.notna(), None).to_dict("records")
        self.by_id = {r["episode_id"]: i for i, r in enumerate(self.rows)}
        self.values = {
            name: {r[name] for r in self.rows if r[name] is not None}
            for name in OWNER_COLUMNS
        }
        self.links: dict[str, int] = {}
        self._by_owner: dict[tuple[str, str], list[int]] = {}
        for i, row in enumerate(self.rows):
            for name in _OWNER:
                if row[name] is not None:
                    self._by_owner.setdefault((name, row[name]), []).append(i)

    # One row ------------------------------------------------------------------

    def _agrees(self, i: int, given: dict) -> bool:
        return all(self.rows[i][k] in (None, v) for k, v in given.items())

    def _verdict(self, i: int, given: dict) -> str:
        """Whether a row that names episode ``i`` may be used for it."""
        if not self._agrees(i, given):
            return "conflicting"
        if "enrollment_id" in given and self.rows[i]["enrollment_id"] is None:
            return "unverified"  # A claim that nothing here confirms.
        return "matched"

    def _another_enrollment(self, owner: dict) -> bool:
        """Whether a row names an enrollment that is known not to be here."""
        wanted = owner.get("enrollment_id")
        return (
            wanted is not None
            and wanted not in self.values["enrollment_id"]
            and all(
                r["enrollment_id"] is not None
                for r in self.rows
                if owner.get("participant_id") in (None, r["participant_id"])
            )
        )

    def _match(self, row: dict) -> tuple[str, int | None, str | None]:
        given = {k: row[k] for k in OWNER_COLUMNS if row.get(k) is not None}
        foreign = any(
            k in given and self.values[k] and given[k] not in self.values[k]
            for k in _SCOPE
        )
        owner = {k: v for k, v in given.items() if k in _OWNER}
        known = [k for k, v in owner.items() if (k, v) in self._by_owner]
        episode_id = row.get("episode_id")
        if episode_id is not None:
            i, how = self.by_id.get(episode_id), "episode_id"
            if i is None:
                i, how = self.links.get(episode_id), "episode_link"
            if i is not None:
                state = self._verdict(i, given)
                return (state, i, how) if state == "matched" else (state, None, None)
            if foreign:
                return "out_of_scope", None, None
            # Another enrollment may be one of the episodes that are not here.
            elsewhere = not self.complete and self._another_enrollment(owner)
            if known and not elsewhere:
                return "unmatched_same_owner", None, None
            return ("unmatched_other_owner" if owner else "unmatched"), None, None
        if foreign:
            return "out_of_scope", None, None
        if not known:
            return "unmatched_other_owner", None, None
        person = owner.get("participant_id")
        if person is not None and "participant_id" not in known:
            # A source can pass to somebody who is not in this study. An
            # enrollment cannot.
            if "enrollment_id" in known:
                return "conflicting", None, None
            return "unmatched_other_owner", None, None
        near = {k: v for k, v in given.items() if k != "enrollment_id"}
        first = known[0]
        candidates = [
            i for i in self._by_owner[first, owner[first]] if self._agrees(i, near)
        ]
        how = "unique_participant" if person is not None else "unique_source"
        if "enrollment_id" in owner and candidates:
            wanted, how = owner["enrollment_id"], "enrollment_id"
            if any(self.rows[i]["enrollment_id"] is None for i in candidates):
                return "unverified", None, None
            candidates = [
                i for i in candidates if self.rows[i]["enrollment_id"] == wanted
            ]
            if not candidates and "enrollment_id" not in known:
                state = "same" if self.complete else "other"
                return f"unmatched_{state}_owner", None, None
        if not candidates and (self.complete or "enrollment_id" in known):
            return "conflicting", None, None
        if not self.complete:
            return "unestablished", None, None
        if len(candidates) > 1:
            return "ambiguous", None, None
        return "matched", candidates[0], how

    # A table ------------------------------------------------------------------

    def link(
        self, table: pd.DataFrame, what: str, relevant: list[bool] | None = None
    ) -> LinkResult:
        """Links every row of a table, or says why it cannot be used.

        Args:
            table: Rows with ``episode_id`` and the owner columns.
            what: What messages call the table.
            relevant: Rows to link; the others are counted as
                ``other_streams``.

        Raises:
            StudyInputError: A row contradicts its episode, cannot be verified,
                fits several episodes, or the table has relevant rows of this
                study and platform and none fits an episode. A table that is
                wholly about other studies, platforms or streams is no error.
        """
        relevant = [True] * len(table) if relevant is None else list(relevant)
        rows = [
            {k: None if is_missing(v) else v for k, v in row.items()}
            for row in table.to_dict("records")
        ]
        found = [
            self._match(row) if use else ("other_streams", None, None)
            for row, use in zip(rows, relevant, strict=True)
        ]
        states = [f[0] for f in found]
        tally = Counter(states)
        elsewhere = tally["unmatched_same_owner"] + tally["unmatched_other_owner"]
        counts = {
            "rows": len(table),
            "matched": tally["matched"],
            "unmatched": tally["unmatched"] + elsewhere,
            "unmatched_same_owner": tally["unmatched_same_owner"],
            "ambiguous": tally["ambiguous"],
            "conflicting": tally["conflicting"],
            "unverified": tally["unverified"] + tally["unestablished"],
            "out_of_scope": tally["out_of_scope"] + tally["other_streams"],
            "other_streams": tally["other_streams"],
            "other_study_or_platform": tally["out_of_scope"],
        }
        summary = ", ".join(
            f"{counts[k]} {k}"
            for k in (
                "matched",
                "unmatched",
                "ambiguous",
                "conflicting",
                "unverified",
                "out_of_scope",
            )
        )
        problems = {
            "conflicting": (
                "names an owner that contradicts its episode",
                "Correct the ids of these rows. No id is preferred over another.",
            ),
            "unverified": (
                "names an enrollment that the episodes do not confirm",
                "Remove the enrollment_id and give an episode_id, or give episodes "
                + "with their enrollment_id, as study_episodes returns them.",
            ),
            "unestablished": (
                "names an owner whose other episodes are not known here",
                "One episode among some does not show that the owner has no other. "
                + "Give these rows an episode_id, or pass every episode of the study "
                + "as all_episodes.",
            ),
            "ambiguous": (
                "fits several episodes",
                "Give these rows an episode_id, or an enrollment_id that is also in "
                + "the study window table.",
            ),
        }
        for state, (why, fix) in problems.items():
            if tally[state]:
                where = rows_text(s == state for s in states)
                raise StudyInputError(
                    f"The {what} table {why} in {where} ({summary}). {fix}"
                )
        in_scope = sum(relevant) - tally["out_of_scope"]
        # A table for other people is no error when only some episodes are here.
        excused = not self.complete and tally["unmatched_other_owner"] == in_scope
        if in_scope and not tally["matched"] and not excused:
            raise StudyInputError(
                f"No row of the {what} table belongs to an episode of this run "
                f"({summary}). An episode_id includes its bounds, so an inventory of "
                f"UTC days has other ids than local study days. {_REMEDY}"
            )
        return LinkResult([f[1] for f in found], [f[2] for f in found], counts)

    def add_links(
        self, source: str | Path | pd.DataFrame, *, naive: NaivePolicy = "reject"
    ) -> dict[str, int]:
        """Reads verified pairs of episode ids and uses them from now on.

        Columns: ``episode_id`` (of this study), ``linked_episode_id``,
        ``linked_start`` and ``linked_end`` (``_ms`` or ``_utc``) of the linked
        episode, and ``evidence``: how the pair was verified.

        Returns:
            Counts of used pairs, of pairs for episodes that are not here, and
            of times without an offset that were read as UTC.

        Raises:
            StudyInputError: A field is missing, an id is used twice or is an
                episode of this study, the linked id is not the one that this
                owner and the stated bounds give, or the episodes share no time.
        """
        raw = read_input_table(source, LINKS)
        ours = identity(raw, "episode_id", LINKS, required=True)
        theirs = identity(raw, "linked_episode_id", LINKS, required=True)
        bounds, n_naive = [], 0
        for name in ("linked_start", "linked_end"):
            values, n = endpoint(raw, name, LINKS, naive=naive)
            n_naive += n
            if None in values or not {f"{name}_ms", f"{name}_utc"} & set(raw.columns):
                raise StudyInputError(f"The {LINKS} table lacks {name}_ms.")
            bounds.append(values)
        check_order(*bounds, LINKS)
        silent = [e is None for e in label(raw, "evidence")]
        if any(silent) or "evidence" not in raw:
            raise StudyInputError(
                f"The {LINKS} table needs evidence in every row: how the pair was "
                "verified."
            )
        if len(set(theirs)) != len(theirs) or set(theirs) & set(self.by_id):
            raise StudyInputError(
                f"A linked_episode_id in the {LINKS} table is repeated or is itself an "
                "episode of this study."
            )
        problems: dict[str, list[bool]] = {
            "a linked_episode_id that this owner and these bounds do not give": [],
            "two episodes that share no time": [],
        }
        verified, apart = problems.values()
        used = 0
        for our, their, start, end in zip(ours, theirs, *bounds, strict=True):
            i = self.by_id.get(our)
            if i is None:
                verified.append(False)
                apart.append(False)
                continue
            row = self.rows[i]
            owner = (row["participant_id"], row["source_participant_id"])
            expected = make_episode_id(str(row["study_id"]), *owner, start, end)
            verified.append(their != expected)
            apart.append(end <= row["start_ms"] or start >= row["end_ms"])
            self.links[their] = i
            used += 1
        for problem, wrong in problems.items():
            if any(wrong):
                self.links.clear()
                raise StudyInputError(
                    f"The {LINKS} table holds {problem}, in {rows_text(wrong)}."
                )
        return {
            "rows": len(raw),
            "used": used,
            "not_in_this_run": len(raw) - used,
            "times_without_offset_read_as_utc": n_naive,
        }


def check_source_owners(episodes: pd.DataFrame) -> None:
    """Refuses episodes of two participants that share a source and time.

    Raises:
        StudyInputError: The owner of a record would not be known.
    """
    table = episodes.sort_values("start_ms", kind="stable")
    last: dict[tuple, tuple[int, str]] = {}
    for study, platform, source, person, start, end in zip(
        table["study_id"].where(table["study_id"].notna(), None),
        table["source_platform"].where(table["source_platform"].notna(), None),
        table["source_participant_id"],
        table["participant_id"],
        table["start_ms"],
        table["end_ms"],
        strict=True,
    ):
        until, owner = last.get((study, platform, source), (start, person))
        if start < until and owner != person:
            raise StudyInputError(
                "Overlapping episodes: two participants have the same source identity "
                "at the same time. Correct the study periods."
            )
        if end >= until:
            last[study, platform, source] = (end, person)
