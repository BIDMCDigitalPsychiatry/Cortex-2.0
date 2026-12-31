"""The published multimodal studies that an analysis compares with.

They are opened for reading only. A study is used when ``check_multimodal_study`` finds
it whole, of the current version and made with the settings and plan of its file.
Otherwise it is unavailable, with the reason.

One limit on memory holds from the first table that is read: the lowest of the
validation study, of the references and of every sensor in them. It is known from the
study files alone.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cortex2_engine.accelerometer.study.memory import MemoryGuard
from cortex2_engine.execution.memory import (
    MAX_MEMORY_FRACTION,
    MemoryBudgetError,
    MemoryMeasurementError,
    memory_limit_bytes,
)
from cortex2_engine.io.products import digest
from cortex2_engine.io.publication import check_files
from cortex2_engine.io.recordings import RECORDING_VERSION
from cortex2_engine.io.study_tables import StudyInputError
from cortex2_engine.multimodal import check_multimodal_study, load_multimodal_study
from cortex2_engine.multimodal.config import (
    ACC,
    MultimodalStudy,
    SensorSettings,
)
from cortex2_engine.multimodal.joint import OBSERVED
from cortex2_engine.multimodal.plan import AnalysisPlan, make_plan
from cortex2_engine.multimodal.provenance import files_of_link
from cortex2_engine.multimodal.sensors import SEVERAL, SEVERAL_SOURCES
from cortex2_engine.multimodal.study import RECORDINGS, MultimodalRun
from cortex2_engine.multimodal.tables import (
    BYTES_PER_TABLE_ROW,
    METADATA_KEY,
    TABLES,
    version_of,
)
from cortex2_engine.validation.config import ValidationStudy
from cortex2_engine.validation.masks import HOUR_MS, Activity
from cortex2_engine.validation.ownership import Ownership, verify_ownership
from cortex2_engine.windows.interval_sets import interval_set, length_within
from cortex2_engine.windows.local_time import LocalClock


@dataclass
class Reference:
    """One published study.

    Attributes:
        label: What the validation study calls it.
        study, settings, plan: As its study file gives them.
        summary: Its ``run.json``.
        id: Names the exact content of its tables, and says when it is not known which
            recordings they were made from.
        recordings_problem: Why the study does not say what it read, or None. Its results
            can be described and not be compared with those of another study.
    """

    label: str
    study: MultimodalStudy
    settings: SensorSettings
    plan: AnalysisPlan
    summary: dict
    id: str
    folder: Path
    recordings_problem: str | None = None
    _runs: dict = field(default_factory=dict, repr=False)

    def read(
        self,
        name: str,
        columns: Iterable[str] | None = None,
        *,
        enrollment_id: str | None = None,
        stream: str | None = None,
        memory: MemoryGuard | None = None,
    ) -> pd.DataFrame:
        """A published table, or some of its columns, one enrollment or sensor of it."""
        path = self.folder / "tables" / f"{name}.parquet"
        n_rows = pq.ParquetFile(path).metadata.num_rows
        columns = list(columns or TABLES[name])
        if memory is not None:
            share = len(columns) / len(TABLES[name])
            memory.require(
                int(n_rows * BYTES_PER_TABLE_ROW * share), "reading a reference table"
            )
        asked = {"enrollment_id": enrollment_id, "stream": stream}
        chosen = [(k, "=", v) for k, v in asked.items() if v is not None]
        table = pq.read_table(path, columns=columns, filters=chosen or None)
        footer = (table.schema.metadata or {}).get(METADATA_KEY)
        if footer is None or f'"{version_of(name)}"' not in footer.decode():
            raise RuntimeError(f"The reference table {name} is of another version.")
        out = table.to_pandas()
        words = [c for c in columns if TABLES[name][c][0] == "category"]
        return out.astype(dict.fromkeys(words, object))

    @property
    def workflow(self) -> str | None:
        gps = self.settings.gps
        return None if gps is None else gps.workflow

    @cached_property
    def hours(self) -> Hours:
        """The windows that are whole clock hours."""
        return hours_of(self.plan, self.study.windows.timezone)

    @cached_property
    def enrollments(self) -> list[str]:
        return self.plan.enrollments["enrollment_id"].astype(str).tolist()

    def saved_run(self, memory: MemoryGuard) -> MultimodalRun:
        """The study's own run with its saved inventories. It opens no sensor file.

        Raises:
            InventoryError: The study's inventories are gone.
        """
        if "saved" not in self._runs:
            self._runs["saved"] = MultimodalRun(
                self.study, self.settings, self.plan, memory=memory, reuse_only=True
            )
        return self._runs["saved"]

    def files_of(self, enrollment_id: str, run: MultimodalRun) -> list:
        """The source files of an enrollment, by content facts and without a path.

        They have their time of change. After a replacement that kept size and time of
        modification no saved outcome is taken, and the control is made again.
        """
        _, links = self.plan.of_enrollment(enrollment_id)
        out = []
        for link in links.itertuples():
            own = run.sensors.runs.get(link.stream)
            if own is None:
                continue
            found = files_of_link(link.stream, own, link)
            out.append([link.stream, str(link.episode_id), found])
        return out


@dataclass
class Opened:
    """The study files of the references, before any published table is read.

    Attributes:
        studies: Label -> study and the checked settings of its sensors.
        refused: Label -> why its file cannot be used.
        memory_fraction: The share of physical memory that holds for everything.
    """

    studies: dict[str, tuple[MultimodalStudy, SensorSettings]]
    refused: dict[str, str]
    memory_fraction: float

    def guard(self) -> MemoryGuard:
        return MemoryGuard(memory_limit_bytes(self.memory_fraction))


def load_studies(study: ValidationStudy) -> Opened:
    """Reads the study files and finds the one limit that all of them allow.

    Every path to a result, planning and checking included, takes its limit from here:
    one half of the physical memory, or the lowest share that the validation study, a
    reference or a sensor of a reference asks for.
    """
    found, refused = {}, {}
    shares = [MAX_MEMORY_FRACTION, study.computation.memory_fraction]
    for label, path in study.studies.items():
        try:
            own = load_multimodal_study(path)
            settings = SensorSettings(own)
        except (RuntimeError, StudyInputError, OSError, ValueError) as error:
            refused[label] = _why(error)
            continue
        found[label] = own, settings
        shares.append(settings.memory_fraction(own))
    return Opened(found, refused, min(shares))


def open_reference(
    label: str, own: MultimodalStudy, settings: SensorSettings, memory: MemoryGuard
) -> Reference:
    """One published study, checked under the limit of ``memory``.

    Raises:
        RuntimeError, StudyInputError, OSError, ValueError: It cannot be used.
        MemoryBudgetError, MemoryMeasurementError: The check does not fit, the
            processes passed the limit, or they could not be measured.
    """
    summary = check_multimodal_study(own, memory=memory, needs_recordings=False)
    problem = _recordings_problem(own, summary, memory)
    memory.check("making the plan of a reference")
    tables = {k: v["sha256"] for k, v in summary["tables"].items()}
    named = [summary["settings_hash"], summary["plan_fingerprint"], tables]
    return Reference(
        label,
        own,
        settings,
        make_plan(own),
        summary,
        digest(named if problem is None else [*named, problem]),
        own.root.resolve(),
        problem,
    )


#: The study was published before studies said what they read.
NO_TABLE = "published_without_fingerprints_of_its_recordings"
OTHER_FINGERPRINTS = "its_fingerprints_were_made_by_another_version"
DAMAGED = "its_table_of_recordings_is_missing_or_changed"


def _recordings_problem(own: MultimodalStudy, summary: dict, memory) -> str | None:
    """Why the published study does not say which recordings it was made from."""
    if RECORDINGS not in summary["tables"]:
        return NO_TABLE
    if summary["code"].get(RECORDINGS) != RECORDING_VERSION:
        return OTHER_FINGERPRINTS
    try:
        check_files(
            own.root / "tables",
            {RECORDINGS: summary["tables"][RECORDINGS]},
            "table",
            before_each=lambda: memory.check("checking the recordings"),
        )
    except (OSError, ValueError, RuntimeError) as error:
        if isinstance(error, (MemoryBudgetError, MemoryMeasurementError)):
            raise
        return DAMAGED
    return None


def open_references(
    study: ValidationStudy, opened: Opened, memory: MemoryGuard
) -> tuple[dict[str, Reference], dict[str, str], Ownership]:
    """The studies that can be used, why the others cannot, and whose is what.

    Raises:
        OwnershipError: Two of them contradict each other.
        MemoryBudgetError, MemoryMeasurementError: See :func:`open_reference`. A limit
            is no reason to leave out a reference: the run stops.
    """
    found, refused = {}, dict(opened.refused)
    for label, (own, settings) in opened.studies.items():
        try:
            found[label] = open_reference(label, own, settings, memory)
        except (MemoryBudgetError, MemoryMeasurementError):
            raise
        except (RuntimeError, StudyInputError, OSError, ValueError) as error:
            refused[label] = _why(error)
    return found, refused, verify_ownership(found, study.correspondence)


_WORDS = {
    "There is no published": "not_published",
    "unpublished run": "not_published",
    "another version": "made_by_another_version",
    "other settings": "made_with_other_settings",
    "another plan": "made_for_another_plan",
    "does not read back": "tables_changed",
}


def _why(error: Exception) -> str:
    """A reason that shows neither a path nor an identifier."""
    text = str(error)
    for part, word in _WORDS.items():
        if part in text:
            return word
    return f"cannot_be_opened:{type(error).__name__}"


# What the hourly study tells -------------------------------------------------------


@dataclass(frozen=True)
class Hours:
    """Which windows of a study are clock hours.

    Attributes:
        table: ``window_key``, ``enrollment_id``, ``start_ms`` and ``end_ms`` of one
            window for each whole local clock hour. The hour that the clock repeats in
            autumn is two hours.
        problem: Why the study cannot be used by the hour; None when it can.
        n_parts: Windows inside a clock hour that are not all of it. They stand for no
            hour.
        n_again: Further windows of an hour that is in the table already.
    """

    table: pd.DataFrame
    problem: str | None
    n_parts: int = 0
    n_again: int = 0


def hours_of(plan: AnalysisPlan, timezone: str) -> Hours:
    """Compares every window with the clock hours of the study's time zone."""
    windows = plan.windows
    own = windows[windows["is_included"]]
    own = own[["window_key", "enrollment_id", "start_ms", "end_ms", "n_parts"]]
    if not len(own):
        return Hours(own, "no_window_in_the_analysis")
    start, end = (own[k].to_numpy(np.int64) for k in ("start_ms", "end_ms"))
    clock = LocalClock(int(start.min()) - HOUR_MS, int(end.max()) + HOUR_MS, timezone)
    edges = clock.hours()["start_ms"].to_numpy(np.int64)[1:]
    # The hour that holds the start, and where it ends.
    place = np.searchsorted(edges, start, "right") - 1
    begins, ends = edges[place], edges[np.minimum(place + 1, len(edges) - 1)]
    problem = None
    if (end - start > HOUR_MS).any():
        problem = "a_window_is_longer_than_an_hour"
    elif (own["n_parts"] != 1).any():
        problem = "a_window_has_several_parts"
    elif (end > ends).any():
        problem = "a_window_reaches_into_another_clock_hour"
    whole = (start == begins) & (end == ends) & (end - start == HOUR_MS)
    if problem is None and not whole.any():
        problem = "no_window_is_a_whole_clock_hour"
    table = own[whole].sort_values(["enrollment_id", "start_ms", "window_key"])
    again = table.duplicated(["enrollment_id", "start_ms"])
    return Hours(
        table[~again].drop(columns="n_parts").reset_index(drop=True),
        problem,
        int((~whole).sum()),
        int(again.sum()),
    )


def is_hourly(reference: Reference) -> bool:
    """Whether the study can be used by the hour."""
    return reference.hours.problem is None


def combined_states(
    reference: Reference, enrollment_id: str | None = None, memory=None
) -> pd.DataFrame:
    """What the study says of each sensor as a whole, for every window."""
    names = ["window_key", "stream", "scope", "evidence_state", "reason"]
    rows = reference.read(
        "sensor_windows", names, enrollment_id=enrollment_id, memory=memory
    )
    return rows[rows["scope"].eq("combined")].drop(columns="scope")


def is_blocked(states: pd.DataFrame, column: str = "reason") -> pd.Series:
    """Windows whose study joins no devices and found several.

    The rows of each device stay what they are. The sensor as such has no value there,
    so that no device may stand for it.
    """
    return states[column].isin([SEVERAL, SEVERAL_SOURCES])


def without_blocked(rows: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    """``rows`` less those of a sensor in a window where it is blocked."""
    blocked = states.loc[is_blocked(states), ["window_key", "stream"]]
    if not len(blocked):
        return rows
    here = pd.MultiIndex.from_frame(rows[["window_key", "stream"]].astype(str))
    return rows[~here.isin(pd.MultiIndex.from_frame(blocked.astype(str)))]


def mark_blocked(rows: pd.DataFrame, states: pd.DataFrame, column: str) -> pd.DataFrame:
    """``rows`` with the answer ``unavailable`` where their sensor is blocked."""
    blocked = states[is_blocked(states)]
    why = blocked.set_index(["window_key", "stream"])["reason"]
    found = why.reindex(pd.MultiIndex.from_frame(rows[["window_key", "stream"]]))
    hit = found.notna().to_numpy()
    out = rows.assign(**{k: rows[k].astype(object) for k in (column, "reason")})
    out.loc[hit, column] = "unavailable"
    out.loc[hit, "reason"] = found.to_numpy(object)[hit]
    return out


def activity_of(
    reference: Reference | None,
    measure: str,
    enrollment_id: str,
    memory=None,
    within: tuple[int, int] | None = None,
    linked: dict[str, np.ndarray] | None = None,
) -> Activity | None:
    """The accelerometer value of every whole clock hour of an enrollment.

    An hour counts only when its study says that the accelerometer as a whole observed
    it. Of several devices whose study joins them, the one with most epochs is taken.
    Values of two devices are never joined.

    Args:
        enrollment_id: As this study names it.
        within: Time that another study has for the enrollment too. Hours outside of it
            are not taken.
        linked: Source -> time for which the other study links it to the enrollment.
            Hours of another source or time are not taken; None when that study has no
            accelerometer.
    """
    if reference is None or ACC not in reference.study.sensors:
        return None
    if not is_hourly(reference):
        return None
    names = ["window_key", "stream", "source_participant_id", "device_id"]
    rows = reference.read(
        "sensor_features",
        [*names, "measure_id", "value", "n_base"],
        enrollment_id=enrollment_id,
        memory=memory,
    )
    rows = rows[
        rows["stream"].eq(ACC)
        & rows["measure_id"].eq(measure)
        & rows["value"].notna().to_numpy(bool)
    ]
    states = combined_states(reference, enrollment_id, memory)
    seen = states[states["stream"].eq(ACC) & states["evidence_state"].eq(OBSERVED)]
    hours = reference.hours.table
    hours = hours[hours["window_key"].isin(seen["window_key"])]
    if within is not None:
        hours = hours[hours["start_ms"].ge(within[0]) & hours["end_ms"].le(within[1])]
    rows = rows.merge(hours[["window_key", "start_ms", "end_ms"]], on="window_key")
    if linked is not None:
        nothing = interval_set([], [])
        held = [
            length_within(
                linked.get(str(r.source_participant_id), nothing),
                np.array([r.start_ms]), np.array([r.end_ms]),
            )[0] == r.end_ms - r.start_ms
            for r in rows.itertuples()
        ]  # fmt: skip
        rows = rows[np.array(held, dtype=bool)]
    rows = widest_device(rows, ["window_key"])
    return Activity(
        dict(zip(rows["start_ms"].tolist(), rows["value"].astype(float), strict=True))
    )


def widest_device(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """One row for each key: that of the device with most to rest on."""
    base = rows["n_base"].astype("Float64").fillna(0).astype(float)
    order = rows.assign(_base=-base, _name=rows["device_id"].astype(str))
    order = order.sort_values([*keys, "_base", "_name"], kind="stable")
    return order.drop_duplicates(keys).drop(columns=["_base", "_name"])
