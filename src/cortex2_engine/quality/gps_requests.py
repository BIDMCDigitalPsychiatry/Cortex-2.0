"""What a GPS run is asked for, and whose it is, before any GPS file is opened.

* :func:`weekly_requests` reads the requested days and the assessments of the
  weekly workflow; :func:`ema_requests` reads the daily survey.
* :func:`clinical_windows` makes the first two from the questionnaire export.
* :func:`resolve_aliases` settles which name a source goes by. Two names of one
  source are refused unless a table says that they are one person.
* :func:`link_requests` gives every requested window to one study period through
  the shared rules (``io/study_inputs.py``). None is dropped and none is linked by
  its date.

A person, an enrollment, a source, an episode and a clinical window are five
different things here. Where the study has periods of enrollment, their table says
which source a person had when. Without that table a person needs one source and a
source one person, and the period is that of the requested days.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.adapters.mindlamp_gps import (
    PLATFORM,
    STREAM,
    GPSFile,
    cached_points,
)
from cortex2_engine.adapters.mindlamp_manifest import source_id_from_filename
from cortex2_engine.config import WindowsConfig
from cortex2_engine.io import study_inputs as shared_inputs
from cortex2_engine.io.study_inputs import StudyInputs
from cortex2_engine.io.study_tables import (
    StudyInputError,
    identity,
    read_input_table,
    require_columns,
    rows_text,
)
from cortex2_engine.quality.gps_config import WEEKLY, GPSConfig

DAY_MS = 86_400_000
WINDOW_OFFSETS = range(-6, 1)
SCORES = ("depression_score", "anxiety_score")
SURVEY_VALUES = ("anxiety", "mood", "daily_function")
#: Questionnaire -> score, number of items. Each item is 0 to 3.
QUESTIONNAIRES = {
    "Weekly Depression Survey": ("depression_score", 9),
    "Weekly Anxiety Survey": ("anxiety_score", 7),
}
COHORT = "full_gps_clinical"
#: A number as text. Read exactly: a double would lose digits, or make some up.
_NUMBER = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")
_WHOLE = np.iinfo(np.int64)
#: Optional columns by which a request may name its period.
_CLAIMS = ("enrollment_id", "episode_id")


@dataclass(frozen=True)
class GPSStudy:
    """Where the inputs of a run are. A table is a path or a DataFrame.

    Attributes:
        requests: Requested days (weekly) or the daily survey.
        references: Folder of the persons' place references.
        output_dir: Results go to ``<output_dir>/gps_observed/<profile>/``.
        assessments: Scores by window; weekly only.
        inventory: List of export files with ``source_file`` and
            ``source_participant_id``. Its order is the order of the files.
        source_folder: Folder of export files, instead of an inventory.
        raw_points: A table of cached points, instead of both.
        participants: Names and sources of persons; daily, without ``periods``.
        aliases: Which names are the same person (:func:`verified_aliases`). In
            the weekly workflow they hold for the names in the assessments.
        periods: Periods of enrollment: ``participant_id``, ``mindlamp_uid``,
            ``period_start``, ``period_end`` and optionally ``enrollment_id``.
        source_intervals, episode_links: Shared optional study tables.
    """

    name: str
    requests: Any
    references: str | Path
    output_dir: str | Path
    assessments: Any = None
    inventory: Any = None
    source_folder: str | Path | None = None
    raw_points: str | Path | None = None
    participants: Any = None
    aliases: Any = None
    periods: str | Path | None = None
    source_intervals: Any = None
    episode_links: Any = None

    def __post_init__(self):
        given = [self.inventory, self.source_folder, self.raw_points]
        if sum(g is not None for g in given) != 1:
            raise ValueError("Give one of inventory, source_folder and raw_points.")


@dataclass
class Requests:
    """Requested windows and their days.

    Attributes:
        days: ``window_id``, ``participant_id``, ``source_participant_id``,
            ``date``, ``window_day``, ``start_ms``, ``end_ms``.
        windows: One row for each window: the owner, any claim to a period, and
            what the request says about it (:attr:`facts`).
        facts: Columns of ``windows`` that are carried to the results.
        dtypes: Their dtypes as they were read.
        n_repeated: Rows that asked for the same day again and were left out.
        claims: What the assessments say of the period of a window, by
            ``window_id``. :func:`link_requests` holds it against the period.
    """

    days: pd.DataFrame
    windows: pd.DataFrame
    facts: tuple[str, ...]
    dtypes: dict[str, str]
    n_repeated: int = 0
    claims: pd.DataFrame | None = None


def _dates(
    table: pd.DataFrame, name: str, what: str, *, optional: bool = False
) -> pd.Series:
    """Dates without a clock. A time with an offset has no date of its own."""
    values = pd.to_datetime(table[name], errors="coerce")
    if values.dtype == object or values.dt.tz is not None:
        raise StudyInputError(f"{name} in the {what} table is a time with an offset.")
    wrong = values.isna() & (table[name].notna() if optional else True)
    if wrong.any():
        raise StudyInputError(
            f"{name} in the {what} table is no date in {rows_text(wrong)}."
        )
    return values.dt.normalize()


def _whole_number(value) -> int | None:
    """An exact whole number of 64 bits, None for everything else."""
    if isinstance(value, str):
        text = value.strip()
        if _NUMBER.fullmatch(text) is None:
            return None
        try:
            value = Decimal(text)
        except InvalidOperation:  # An exponent beyond every number.
            return None
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        whole = int(value)
    elif isinstance(value, (float, np.floating)):
        if not np.isfinite(value) or value != np.trunc(value):
            return None
        whole = int(value)
    elif isinstance(value, Decimal):
        # The size first: a huge exponent is never written out.
        if not value.is_finite() or not _WHOLE.min <= value <= _WHOLE.max:
            return None
        whole = int(value)
        if whole != value:
            return None
    else:
        return None
    return whole if _WHOLE.min <= whole <= _WHOLE.max else None


def _whole_numbers(table: pd.DataFrame, name: str, what: str) -> np.ndarray:
    """A column of exact whole numbers. Nothing is rounded or cut off.

    Raises:
        StudyInputError: A cell is missing, a truth value, not finite, no number,
            too large, or has a fraction, however small.
    """
    values = [_whole_number(v) for v in table[name]]
    wrong = [v is None for v in values]
    if any(wrong):
        raise StudyInputError(
            f"{name} in the {what} table is no exact whole number in "
            f"{rows_text(wrong)}. Nothing is rounded, and no GPS file was opened."
        )
    return np.array(values, dtype=np.int64)


def _day_ms(dates: pd.Series) -> np.ndarray:
    """UTC midnight. The unit of the dates is stated, never assumed."""
    return dates.to_numpy().astype("datetime64[ms]").astype(np.int64)


def _claims(table: pd.DataFrame, what: str) -> dict[str, list]:
    return {c: identity(table, c, what) for c in _CLAIMS if c in table}


def _refuse(wrong, text: str) -> None:
    if np.any(wrong):
        raise StudyInputError(f"{text} in {rows_text(list(wrong))}.")


# Names of a source --------------------------------------------------------------------


def verified_aliases(aliases) -> dict[str, str]:
    """Alias -> the name to use, from a table that says how each was verified.

    Args:
        aliases: ``participant_id``, ``alias_of`` and ``evidence``; None for none.

    Raises:
        StudyInputError: A row has no evidence, a person is named twice, or an
            alias is that of an alias.
    """
    if aliases is None:
        return {}
    what = "alias"
    raw = read_input_table(aliases, what)
    names = identity(raw, "participant_id", what, required=True)
    others = identity(raw, "alias_of", what, required=True)
    identity(raw, "evidence", what, required=True)
    table = dict(zip(names, others, strict=True))
    if len(table) != len(names) or set(table) & set(table.values()):
        raise StudyInputError(
            "The alias table names a person twice, or an alias of an alias."
        )
    return table


def resolve_aliases(participants: pd.DataFrame, aliases=None) -> dict[str, str]:
    """Which name each person goes by, where a source has several.

    Args:
        participants: ``participant_id`` and ``source_participant_id``.
        aliases: See :func:`verified_aliases`.

    Returns:
        Alias -> the name to use.

    Raises:
        StudyInputError: A source has two names and the table does not settle it.
            No name is ever chosen here.
    """
    table = verified_aliases(aliases)
    owners = participants.groupby("source_participant_id")["participant_id"]
    open_ = 0
    for _, names in owners:
        names = set(names)
        if len(names) > 1 and len({table.get(n, n) for n in names}) > 1:
            open_ += 1
    if open_:
        raise StudyInputError(
            f"{open_} sources belong to two names in the participant map. Give an "
            "alias table (participant_id, alias_of, evidence) that says which are the "
            "same person. No name is chosen for you, and no GPS file was opened."
        )
    return table


def participant_map(source) -> pd.DataFrame:
    """Names and sources of the participant map, each pair once."""
    what = "participant map"
    raw = read_input_table(source, what)
    require_columns(raw, ["participant_id", "source_participant_id"], what)
    names = ("participant_id", "source_participant_id")
    out = pd.DataFrame({n: identity(raw, n, what) for n in names}, dtype=object)
    return out.dropna().drop_duplicates(ignore_index=True)


# Requests -----------------------------------------------------------------------------


def clinical_windows(survey, participants, sources: set[str], aliases=None):
    """Assessments and requested days from the questionnaire export.

    A window is the UTC date of an assessment and the six dates before it. A
    score needs all items of its questionnaire; of several complete ones on one
    date, the first counts.

    Args:
        survey: ``participant_id`` (the source), ``activity_name``, ``timestamp``,
            ``datetime``, ``value``; one row for each item.
        participants: The participant map.
        sources: Sources with GPS. Other persons have no window.
        aliases: See :func:`resolve_aliases`.

    Returns:
        The assessments, and one row for each window and date.
    """
    people = participant_map(participants)
    people = people[people["source_participant_id"].isin({str(s) for s in sources})]
    alias = resolve_aliases(people, aliases)
    people = people.assign(
        participant_id=[alias.get(p, p) for p in people["participant_id"]],
        cohort=COHORT,
    ).drop_duplicates()
    rows = survey
    if not isinstance(survey, pd.DataFrame):
        rows = pd.read_csv(survey, low_memory=False)
    rows = rows[rows["activity_name"].isin(list(QUESTIONNAIRES))]
    rows = rows.assign(
        datetime=pd.to_datetime(rows["datetime"], utc=True, errors="coerce"),
        item=pd.to_numeric(rows["value"], errors="coerce"),
        source_participant_id=rows["participant_id"].astype(str),
    ).drop(columns="participant_id")
    rows = rows.merge(people, on="source_participant_id", how="inner")
    rows["assessment_date"] = rows["datetime"].dt.floor("D").dt.tz_localize(None)
    owner = ["participant_id", "source_participant_id", "cohort"]
    keys = [*owner, "assessment_date"]
    scores = []
    for activity, (score, n_items) in QUESTIONNAIRES.items():
        own = rows[rows["activity_name"].eq(activity) & rows["item"].between(0, 3)]
        own = own.groupby([*owner, "timestamp", "assessment_date"], as_index=False)
        own = own.agg(**{score: ("item", "sum"), "items": ("item", "count")})
        own[score] = own[score].astype(float).where(own["items"] == n_items)
        scores.append(
            own.groupby(keys, as_index=False).agg(**{score: (score, "first")})
        )
    out = scores[0].merge(scores[1], on=keys, how="outer")
    out = out.rename(columns={"source_participant_id": "mindlamp_uid"})
    out = out.sort_values(["participant_id", "assessment_date"], ignore_index=True)
    out["clinical_window_id"] = [
        f"{p}__{d:%Y%m%d}"
        for p, d in zip(out["participant_id"], out["assessment_date"], strict=True)
    ]
    if out[["participant_id", "assessment_date"]].duplicated().any():
        raise StudyInputError(
            "A person has two sources with an assessment on one date."
        )
    asked = out.drop(columns=list(SCORES)).loc[out.index.repeat(len(WINDOW_OFFSETS))]
    asked = asked.reset_index(drop=True)
    asked["window_day"] = np.tile(list(WINDOW_OFFSETS), len(out)).astype(np.int64)
    asked["date"] = asked["assessment_date"] + pd.to_timedelta(asked["window_day"], "D")
    asked["start_ms"] = _day_ms(asked["date"])
    asked["end_ms"] = asked["start_ms"] + DAY_MS
    first = ["clinical_window_id", "participant_id", "mindlamp_uid", "cohort"]
    first += ["assessment_date", "date", "window_day", "start_ms", "end_ms"]
    return out, asked[first]


def _check_assessments(
    scores: pd.DataFrame, windows: pd.DataFrame, alias: Mapping[str, str]
) -> pd.DataFrame | None:
    """Holds every row of the assessments against the window that it names.

    A row may have its window and the scores alone. Whatever else it says of the
    person, source, cohort or date must be what the request says; an empty cell
    says nothing. A person may go by a verified alias, a source never does.

    Returns:
        What the rows say of enrollments and periods, by ``window_id``.
    """
    what = "assessment"
    asked = windows.set_index("clinical_window_id")
    rows = scores["clinical_window_id"]
    known = rows.isin(asked.index)

    def compare(name: str, given: list, wanted: str) -> None:
        own = rows.map(asked[wanted])
        _refuse(
            [
                k and not pd.isna(g) and g != w
                for k, g, w in zip(known, given, own, strict=True)
            ],
            f"{name} in the {what} table is another than that of the requested window",
        )

    if "participant_id" in scores:
        names = identity(scores, "participant_id", what)
        asked["person"] = [alias.get(p, p) for p in asked["participant_id"]]
        compare("participant_id", [alias.get(p, p) for p in names], "person")
    for name in ("mindlamp_uid", "source_participant_id"):
        if name in scores:
            compare(name, identity(scores, name, what), "mindlamp_uid")
    if "cohort" in scores:
        compare("cohort", identity(scores, "cohort", what), "cohort")
    if "assessment_date" in scores:
        dates = _dates(scores, "assessment_date", what, optional=True)
        compare("assessment_date", list(dates), "assessment_date")
    claims = _claims(scores, what)
    if not claims:
        return None
    return pd.DataFrame({"window_id": rows, **claims}, dtype=object)[known]


def weekly_requests(requested, assessments, aliases=None) -> Requests:
    """The requested days of the clinical windows, with their scores.

    A window may have fewer than seven dates; it is then partial and keeps the
    dates it has.

    Args:
        requested: One row for each window and date, as from
            :func:`clinical_windows`.
        assessments: ``clinical_window_id`` and the scores. Anything it says
            beside them of whose the window is must agree with the request.
        aliases: See :func:`verified_aliases`.

    Raises:
        StudyInputError: A row contradicts its window, a bound is no exact whole
            number or not the UTC midnight of its date, a date is repeated, or a
            window has no row or several among the assessments, or one that is
            about another person, source, cohort or date.
    """
    what = "requested day"
    raw = read_input_table(requested, what)
    names = ["clinical_window_id", "participant_id", "mindlamp_uid", "cohort"]
    require_columns(
        raw,
        [*names, "assessment_date", "date", "window_day", "start_ms", "end_ms"],
        what,
    )
    days = pd.DataFrame(
        {n: identity(raw, n, what, required=True) for n in names}, dtype=object
    )
    dates = _dates(raw, "date", what)
    days["assessment_date"] = _dates(raw, "assessment_date", what)
    days["date"] = dates.dt.strftime("%Y-%m-%d")
    for name in ("window_day", "start_ms", "end_ms"):
        days[name] = _whole_numbers(raw, name, what)
    start = _day_ms(dates)
    _refuse(
        (days["start_ms"] != start) | (days["end_ms"] != start + DAY_MS),
        "The bounds are not the UTC midnights of the date",
    )
    offset = (start - _day_ms(days["assessment_date"])) // DAY_MS
    _refuse(
        (days["window_day"] != offset) | ~np.isin(offset, list(WINDOW_OFFSETS)),
        "The date is not window_day days from the assessment date, -6 to 0,",
    )
    again = days.duplicated(["clinical_window_id", "date"], keep=False)
    _refuse(again, "A window has a date twice")
    claims = _claims(raw, what)
    facts = ("cohort", "assessment_date", *SCORES)
    windows = days.assign(**claims)[[*names, "assessment_date", *claims]]
    windows = windows.drop_duplicates(ignore_index=True)
    twice = windows["clinical_window_id"].duplicated(keep=False)
    _refuse(twice, "A clinical_window_id names two owners, cohorts or dates")

    scores = read_input_table(assessments, "assessment")
    require_columns(scores, ["clinical_window_id", *SCORES], "assessment")
    scores["clinical_window_id"] = identity(
        scores, "clinical_window_id", "assessment", required=True
    )
    scored = scores[["clinical_window_id", *SCORES]].copy()
    _refuse(scored["clinical_window_id"].duplicated(keep=False), "A window is repeated")
    for name in SCORES:
        scored[name] = pd.to_numeric(scored[name]).astype(np.float64)
    known = windows["clinical_window_id"].isin(scored["clinical_window_id"])
    _refuse(~known, "A window has no assessment")
    said = _check_assessments(scores, windows, verified_aliases(aliases))
    windows = windows.merge(scored, on="clinical_window_id", how="left")
    names_now = {
        "clinical_window_id": "window_id",
        "mindlamp_uid": "source_participant_id",
    }
    days = days.drop(columns=["cohort", "assessment_date"]).rename(columns=names_now)
    return Requests(days, windows.rename(columns=names_now), facts, {}, claims=said)


def ema_requests(survey, participants=None, aliases=None) -> Requests:
    """The dates of the daily survey, each once for a person.

    Args:
        survey: ``cortex_participant_id`` or ``participant_id``, ``date``,
            ``anxiety``, ``mood``, ``daily_function``. Of several rows for one
            date the first counts.
        participants: The participant map; None when periods name the sources.
        aliases: See :func:`resolve_aliases`. A person keeps the name of the
            survey.
    """
    what = "daily survey"
    raw = read_input_table(survey, what)
    who = (
        "cortex_participant_id" if "cortex_participant_id" in raw else "participant_id"
    )
    require_columns(raw, [who, "date", *SURVEY_VALUES], what)
    # A file is read again as numbers: the shared reader gives text.
    values = raw
    if not isinstance(survey, pd.DataFrame) and str(survey).endswith(".csv"):
        values = pd.read_csv(survey, low_memory=False)
    dates = _dates(raw, "date", what)
    start = _day_ms(dates)
    windows = pd.DataFrame(
        {
            "window_id": dates.dt.strftime("%Y-%m-%d").to_numpy(),
            "participant_id": identity(raw, who, what, required=True),
            **_claims(raw, what),
            **{n: values[n].to_numpy() for n in SURVEY_VALUES},
            "start_ms": start,
            "end_ms": start + DAY_MS,
        }
    )
    n_rows = len(windows)
    windows = windows.drop_duplicates(["participant_id", "window_id"])
    windows = windows.sort_values(["participant_id", "window_id"], ignore_index=True)
    if participants is not None:
        people = participant_map(participants)
        people = people[
            people["source_participant_id"].isin(
                people.loc[
                    people["participant_id"].isin(windows["participant_id"]),
                    "source_participant_id",
                ]
            )
        ]
        resolve_aliases(people, aliases)
        sources = people.groupby("participant_id")["source_participant_id"].agg(list)
        found = windows["participant_id"].map(sources)
        _refuse(found.isna(), "The participant map has no source for a person")
        _refuse(
            found.map(len) != 1,
            "The participant map has two sources for a person and no periods say when",
        )
        windows["source_participant_id"] = found.str[0]
    dtypes = {n: str(windows[n].dtype) for n in SURVEY_VALUES}
    for name in SURVEY_VALUES:
        windows[name] = pd.to_numeric(windows[name]).astype(np.float64)
    days = windows.assign(date=windows["window_id"], window_day=0)
    owner = [c for c in ("participant_id", "source_participant_id") if c in days]
    days = days[["window_id", *owner, "date", "window_day", "start_ms", "end_ms"]]
    return Requests(
        days,
        windows.drop(columns=["start_ms", "end_ms"]),
        SURVEY_VALUES,
        dtypes,
        n_rows - len(windows),
    )


def load_requests(study: GPSStudy, settings: GPSConfig) -> Requests:
    """The requests of a run. No GPS file is opened."""
    if settings.workflow == WEEKLY:
        if study.assessments is None:
            raise ValueError("The weekly workflow needs the assessments.")
        return weekly_requests(study.requests, study.assessments, study.aliases)
    if (study.participants is None) == (study.periods is None):
        raise ValueError("Give either the participant map or the enrollment periods.")
    return ema_requests(study.requests, study.participants, study.aliases)


# Periods and links --------------------------------------------------------------------

_PERIOD = {
    "participant_id_column": "participant_id",
    "sensor_id_column": "mindlamp_uid",
    "start_column": "period_start",
    "end_column": "period_end",
}


def plan_periods(
    study: GPSStudy, settings: GPSConfig, requests: Requests
) -> pd.DataFrame:
    """The study periods: as given, or one from the requested days of a person."""
    path = study.periods or Path(os.devnull) / "no periods"
    source = shared_inputs.PeriodSource(
        study_id=study.name,
        windows=WindowsConfig(path=Path(path), **_PERIOD),
        clock=shared_inputs.clock_policy(settings.time),
        platform=PLATFORM,
    )
    if study.periods is not None:
        return shared_inputs.plan_episodes(study.periods, source)
    days = requests.days
    for one, many, text in (
        ("participant_id", "source_participant_id", "person has two sources"),
        ("source_participant_id", "participant_id", "source belongs to two persons"),
    ):
        if (days.groupby(one)[many].nunique() > 1).any():
            raise StudyInputError(
                f"A {text} in the requests. Give the enrollment periods, which say "
                "whose the source was and when. No GPS file was opened."
            )
    periods = days.groupby(["participant_id", "source_participant_id"], as_index=False)
    periods = periods.agg(period_start=("date", "min"), period_end=("date", "max"))
    return shared_inputs.plan_episodes(
        periods.rename(columns={"source_participant_id": "mindlamp_uid"}), source
    )


def _check_periods(claims: pd.DataFrame, windows, inputs: StudyInputs) -> None:
    """Holds the periods that the assessments name against those of the windows."""
    index = inputs.index
    place = dict(zip(windows["window_id"], windows["episode_id"], strict=True))
    for name in (c for c in _CLAIMS if c in claims):
        wrong = []
        for window, given in zip(claims["window_id"], claims[name], strict=True):
            own = index.by_id[str(place[window])]
            if name == "episode_id":  # Another id counts through a verified link.
                agrees = index.by_id.get(given, index.links.get(given)) == own
            else:
                agrees = index.rows[own]["enrollment_id"] == given
            wrong.append(given is not None and not agrees)
        if any(wrong):
            raise StudyInputError(
                f"{name} in the assessment table is not that of the period of the "
                f"window, for {sum(wrong)} windows. Correct the table; no GPS file was "
                "opened."
            )


def link_requests(
    study: GPSStudy, settings: GPSConfig, requests: Requests
) -> tuple[pd.DataFrame, StudyInputs, Requests]:
    """Gives every requested window to one study period.

    Returns:
        The episodes in order of person and start, the linked inputs, and the
        requests with the ``episode_id`` of each window.

    Raises:
        StudyInputError: A window fits no period or several, or it or its
            assessment contradicts one.
    """
    episodes = plan_periods(study, settings, requests)
    span = requests.days.groupby(["participant_id", "window_id"], as_index=False)
    span = span.agg(start_ms=("start_ms", "min"), end_ms=("end_ms", "max"))
    owners = ("participant_id", "source_participant_id", *_CLAIMS)
    owner = ["window_id", *(c for c in owners if c in requests.windows)]
    asked = requests.windows[owner].merge(span, on=["participant_id", "window_id"])
    inputs = shared_inputs.link_inputs(
        episodes,
        shared_inputs.clock_policy(settings.time),
        shared_inputs.InputUse(stream=STREAM, platform=PLATFORM, workflow="GPS"),
        # Without a table of periods they are all there is, being made from every
        # request.
        all_episodes=episodes if study.periods is None else None,
        source_intervals=study.source_intervals,
        supplied_windows=asked,
        episode_links=study.episode_links,
    )
    linked = inputs.window_table()[["window_id", "participant_id", "episode_id"]]
    windows = requests.windows.drop(columns="episode_id", errors="ignore")
    windows = windows.merge(linked, on=["window_id", "participant_id"], how="left")
    _refuse(windows["episode_id"].isna(), "A requested window belongs to no period")
    if requests.claims is not None:
        _check_periods(requests.claims, windows, inputs)
    days = requests.days.merge(linked, on=["window_id", "participant_id"], how="left")
    used = episodes["episode_id"].isin(windows["episode_id"])
    episodes = episodes[used].sort_values(
        ["participant_id", "start_ms", "source_participant_id"], ignore_index=True
    )
    new = Requests(days, windows, requests.facts, requests.dtypes, requests.n_repeated)
    return episodes, inputs, new


# Source files -------------------------------------------------------------------------


def listed_files(study: GPSStudy, wanted: set[str]) -> tuple[list[GPSFile], dict]:
    """The files of the wanted sources, and how many listed ones are gone.

    The order of an inventory is kept, since it decides between two fixes of one
    time in two files. A folder is read in the order of the export numbers.

    Raises:
        StudyInputError: The inventory gives a file to another source than its
            name does, or lists it twice.
    """
    if study.raw_points is not None:
        return cached_points(study.raw_points, wanted), {}
    if study.source_folder is not None:
        paths = sorted(Path(study.source_folder).glob(f"{STREAM}_*.csv"))
        return [GPSFile(p) for p in paths if _owner(p) in wanted], {}
    what = "GPS inventory"
    raw = read_input_table(study.inventory, what)
    require_columns(raw, ["source_file", "source_participant_id"], what)
    files, gone, place = [], {}, {}
    sources = identity(raw, "source_participant_id", what, required=True)
    wrong, seen = [], set()
    for name, source in zip(raw["source_file"], sources, strict=True):
        path = Path(str(name))
        wrong.append(source in wanted and (_owner(path) != source or path in seen))
        seen.add(path)
        if source not in wanted:
            continue
        place[source] = place.get(source, -1) + 1
        if path.exists():
            files.append(GPSFile(path, priority=place[source]))
        else:
            gone[source] = gone.get(source, 0) + 1
    _refuse(wrong, "The GPS inventory lists a file twice or under another source")
    return files, gone


def _owner(path: Path) -> str | None:
    try:
        return source_id_from_filename(path, STREAM)
    except ValueError:
        return None
