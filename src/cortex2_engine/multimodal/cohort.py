"""Descriptions of the whole cohort, and what became of everything asked for.

:func:`summary` rests on ``time_profile``, in which each clock hour and moment of a
person counts once, however many windows hold it and however many devices recorded.
A pooled fraction weighs a person by known time. The mean over persons gives everyone
the same weight. Both are shown, for all requested time and for the eligible part, and
nothing is dropped because a sensor is missing.

These figures describe what was recorded. They say nothing about causes, and they
validate neither a sensor nor a threshold.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from cortex2_engine.io.source_files import reconcile
from cortex2_engine.multimodal.config import STREAMS
from cortex2_engine.multimodal.tables import table_of

#: measure -> (unit, numerator, denominator, unknown) in ``time_profile``.
_MEASURES = {
    "occupied_hours": ("clock hours", "n_hours_occupied", "n_hours", "n_hours_unknown"),
    "supported_time": ("ms", "supported_ms", "requested_ms", "unknown_ms"),
}
#: Tables that :func:`accounting` needs.
COUNTED = (
    "enrollments",
    "source_links",
    "windows",
    "sensor_windows",
    "joint_occupancy",
    "joint_eligibility",
    "co_observation",
)


def strata(links: pd.DataFrame, enrollments: pd.DataFrame) -> dict[str, pd.Series]:
    """Enrollment -> phone platform and cadence, as the study wrote them.

    An enrollment with two answers is ``mixed``, one without any ``not_given``.
    """
    ids = enrollments["enrollment_id"].astype(str).tolist()
    names = ["enrollment_id", "stream", "phone_platform", "cadence"]
    own = links[names].astype(object)

    def words(rows: pd.DataFrame, column: str) -> pd.Series:
        given: dict[str, set[str]] = {i: set() for i in ids}
        for enrollment, word in zip(rows["enrollment_id"], rows[column], strict=True):
            if not pd.isna(word):
                given[enrollment].add(str(word))
        return pd.Series(
            {
                i: "mixed" if len(w) > 1 else next(iter(w), "not_given")
                for i, w in given.items()
            },
            dtype=object,
        )

    out = {"phone_platform": words(own, "phone_platform")}
    for stream in STREAMS:
        out[f"cadence:{stream}"] = words(own[own["stream"] == stream], "cadence")
    return out


def summary(
    profile: pd.DataFrame, links: pd.DataFrame, enrollments: pd.DataFrame
) -> pd.DataFrame:
    """The ``cohort_summary`` table."""
    words = profile.select_dtypes("category").columns
    profile = profile.astype(dict.fromkeys(words, object))
    whole = profile[profile["dimension"] == "all"]
    groups = [("all", whole.assign(group="all"))]
    groups.append(("participant", whole.assign(group=whole["participant_id"])))
    for name in ("study_day", "local_hour", "weekday"):
        own = profile[profile["dimension"] == name]
        groups.append((name, own.assign(group=own["level"])))
    for name, of in strata(links, enrollments).items():
        level = whole["enrollment_id"].map(of)
        grouping = name.split(":")[0]
        if grouping == "cadence":
            level = name.split(":")[1] + "=" + level
        groups.append((grouping, whole.assign(group=level)))
    rows: list[dict[str, Any]] = []
    for grouping, table in groups:
        keys = ["population", "group", "combination", "n_sensors"]
        for (population, level, combination, n), own in table.groupby(keys):
            for measure, (unit, top, below, open_) in _MEASURES.items():
                row = {
                    "population": population,
                    "grouping": grouping,
                    "level": level,
                    "combination": combination,
                    "n_sensors": n,
                    "measure": measure,
                    "unit": unit,
                    "n_participants": own["participant_id"].nunique(),
                    "n_enrollments": own["enrollment_id"].nunique(),
                    "denominator": int(own[below].sum()),
                }
                if own[top].isna().any():
                    none = ("numerator", "unknown", "pooled_fraction")
                    row |= dict.fromkeys((*none, "participant_mean"))
                    rows.append({**row, "n_in_participant_mean": 0})
                    continue
                sums = own.groupby("participant_id")[[top, below, open_]].sum()
                known = sums[below] - sums[open_]
                each = (sums[top] / known.where(known > 0)).dropna()
                all_known = int(known.sum())
                rows.append(
                    {
                        **row,
                        "numerator": int(sums[top].sum()),
                        "unknown": int(sums[open_].sum()),
                        "pooled_fraction": int(sums[top].sum()) / all_known
                        if all_known
                        else None,
                        "participant_mean": float(each.mean()) if len(each) else None,
                        "n_in_participant_mean": len(each),
                    }
                )
    return table_of(rows, "cohort_summary")


def accounting(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The ``cohort_accounting`` table: every unit has one answer in every scope.

    Args:
        tables: Those named in :data:`COUNTED`.

    Raises:
        RuntimeError: The answers of a scope do not add up to what was asked.
    """
    plain = {
        k: t.astype(dict.fromkeys(t.select_dtypes("category").columns, object))
        for k, t in tables.items()
    }
    windows, people = plain["windows"], plain["enrollments"]
    n_people, n_enrollments = people["participant_id"].nunique(), len(people)
    n_windows = len(windows)
    included = windows[windows["is_included"]]
    left_out = windows.loc[~windows["is_included"], "exclusion_reason"].value_counts()
    rows: list[dict] = []

    def add(unit: str, scope: str, total: int, answers: list[tuple]) -> None:
        reconcile(total, [a[2] for a in answers], f"The {unit} do not add up.")
        for category, reason, n in answers:
            if n or len(answers) == 1:
                row = {"unit": unit, "scope": scope, "category": category}
                rows.append({**row, "reason": reason, "n": int(n), "n_total": total})

    def persons(scope: str, own: pd.DataFrame, yes: str, no: str) -> None:
        for unit, column, total in (
            ("participants", "participant_id", n_people),
            ("enrollments", "enrollment_id", n_enrollments),
        ):
            n = own[column].nunique()
            add(unit, scope, total, [(yes, None, n), (no, None, total - n)])

    excluded = [("excluded", str(r), n) for r, n in left_out.items()]
    add(
        "windows",
        "requested",
        n_windows,
        [("included", None, len(included)), *excluded],
    )
    persons("requested", included, "with_included_window", "without_included_window")
    for stream in STREAMS:
        own = plain["source_links"]
        own = own[own["stream"] == stream]
        persons(f"source:{stream}", own, "with_verified_link", "without_verified_link")
    aside = [("not_included", str(r), n) for r, n in left_out.items()]
    seen = plain["sensor_windows"]
    seen = seen[seen["scope"] == "combined"]
    for stream, own in seen.groupby("stream"):
        found = own.groupby(["evidence_state", own["reason"].fillna("")]).size()
        answers = [(state, reason or None, n) for (state, reason), n in found.items()]
        add("windows", f"evidence:{stream}", n_windows, [*answers, *aside])
    for combination, own in plain["co_observation"].groupby("combination"):
        answers = [(s, None, n) for s, n in own["state"].value_counts().items()]
        scope = f"co_observation:{combination}"
        add("windows", scope, n_windows, [*answers, *aside])
    decided = plain["joint_eligibility"]
    for (name, combination), own in decided.groupby(["eligibility_set", "combination"]):
        scope = f"eligibility:{name}:{combination}"
        found = own.groupby(["decision", "reasons"]).size()
        answers = [
            (d, None if d == "eligible" else r, n) for (d, r), n in found.items()
        ]
        add("windows", scope, n_windows, [*answers, *aside])
        good = own[own["decision"] == "eligible"]
        persons(scope, good, "with_eligible_window", "without_eligible_window")
    bins = plain["joint_occupancy"]
    for (combination, width), own in bins.groupby(["combination", "bin_ms"]):
        add(
            "bins",
            f"occupancy:{combination}:{width}",
            int(own["n_bins"].sum()),
            [
                (word, None, int(own[f"n_{word}"].sum()))
                for word in ("occupied", "not_occupied", "unknown")
            ],
        )
    return table_of(rows, "cohort_accounting")
