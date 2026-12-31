"""Runs the GPS stages for one study period of one person.

Stages, each saved on its own and reused while nothing it rests on changed:

    evidence  source rows -> counts, support, mobility, the windows' own places
              and trips, by UTC day and window
    shared    evidence and the person's reference -> entropy over known places
    features  both and what the request says -> the feature tables and the
              fields that all sensors share

Source files are read once for a person, however many windows hold a day. A new
reference, score or survey value needs none of them. Edges and stays hold
coordinates and stay in memory; they are dropped after the last window that needs
them.
"""

from __future__ import annotations

import copy
import json
import platform
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cortex2_engine.adapters.mindlamp_gps import (
    BYTES_PER_CHUNK_ROW,
    CACHED,
    MIN_CHUNK_ROWS,
    STREAM,
)
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.execution.memory import (
    MemoryGuard,
    PeakSampler,
    memory_limit_bytes,
)
from cortex2_engine.features import gps_windows as features
from cortex2_engine.features.gps_shared_place_reference import (
    REFERENCE_ROOT,
    load_checked_reference,
    reference_files,
)
from cortex2_engine.features.gps_windows import FIX_COLUMNS, DayWork
from cortex2_engine.io.checkpoints import StageKeys, stage_code_digest
from cortex2_engine.io.products import digest
from cortex2_engine.io.source_files import (
    RawReadNotAllowed,
    SourceReadError,
    can_hold_rows,
    input_files,
    owned_chunks,
    reconcile,
)
from cortex2_engine.io.study_inputs import StudyInputs
from cortex2_engine.io.study_tables import STUDY_INPUT_VERSION
from cortex2_engine.quality import gps_quality as quality
from cortex2_engine.quality.gps_config import WEEKLY, GPSConfig
from cortex2_engine.quality.gps_requests import DAY_MS, Requests
from cortex2_engine.quality.gps_tables import (
    CODE_VERSION,
    GPSProductStore,
    conform,
    table_of,
)
from cortex2_engine.quality.source_availability import resolve_source_boundary
from cortex2_engine.windows.intervals import IntervalTally

STAGES = ("evidence", "shared", "features")
# Bytes for each fix, all measured: see ``docs/gps/methods.md``, Memory.
#: While the fixes of the requested days wait, and one copy of them.
BYTES_PER_WAITING_FIX = 80
#: While all fixes of a period are put in the order of the daily builder before.
BYTES_PER_ORDERED_FIX = 300
#: While one day is described. Pairs are made as Python values.
BYTES_PER_DAY_FIX = 1_600
#: A pair or stay of a day that a later window needs.
BYTES_PER_KEPT_FIX = 240
#: While the trips of one window are found and smoothed.
BYTES_PER_TRIP_FIX = 800
#: A stay of the person's reference while windows are described.
BYTES_PER_REFERENCE_ROW = 650


@cache
def stage_code() -> dict[str, str]:
    """Content hashes of the code behind each stage."""
    here = Path(__file__).resolve().parent
    engine = here.parent

    def gps(*names: str) -> list[Path]:
        return [engine / "features" / f"gps_{name}.py" for name in names]

    own = [here / "gps_pipeline.py", here / "gps_quality.py"]
    places = gps("location_features", "significant_places", "trip_features", "windows")
    return {
        "schema": stage_code_digest(
            [here / "gps_tables.py", engine / "io" / "checkpoints.py"]
        ),
        "evidence": stage_code_digest(
            [
                *own,
                *places,
                *gps("anchor_episodes", "intervals", "mobility_features"),
                *gps("observability", "pipeline_qc", "place_candidates"),
                *gps("spatial_semantics", "trajectory_plausibility"),
                *gps("trip_daily_allocation"),
                engine / "adapters" / "mindlamp_gps.py",
                engine / "adapters" / "mindlamp_manifest.py",
                engine / "canonical" / "reader.py",
                engine / "io" / "read_audit.py",
                engine / "io" / "source_files.py",
                engine / "windows" / "intervals.py",
            ]
        ),
        "shared": stage_code_digest([*own, *places, *gps("shared_place_reference")]),
        "features": stage_code_digest(
            [
                *own,
                *places,
                here / "common_fields.py",
                here / "gps_requests.py",
                engine / "io" / "source_intervals.py",
                engine / "io" / "study_inputs.py",
                engine / "io" / "study_links.py",
                engine / "io" / "study_tables.py",
                engine / "windows" / "analysis_windows.py",
                engine / "windows" / "bounds.py",
                engine / "windows" / "intervals.py",
                engine / "windows" / "pooling.py",
                engine / "windows" / "study_dates.py",
            ]
        ),
    }


def guard_for(config: GPSConfig) -> MemoryGuard:
    """The guard of a run on its own, from its computation settings."""
    return MemoryGuard(memory_limit_bytes(config.computation.memory_fraction))


@dataclass
class EpisodeResult:
    """Tables and status of one study period."""

    keys: dict[str, str]
    status: dict[str, Any]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    run_id: str | None = None


class EpisodeRunner:
    """Runs the GPS stages of one study period at a time.

    Args:
        reader: ``EpisodeReader`` over a ``GPSExportAdapter``.
        config: GPS settings.
        store: Where stages are saved, or the folder for it.
        requests: Requests that :func:`gps_requests.link_requests` returned.
        inputs: The linked study inputs of the same call.
        references: Folder of the persons' place references.
        missing: Source -> files that its inventory names and that are gone.
        memory: Guard of the run; one for this process by default.
    """

    def __init__(
        self,
        reader: EpisodeReader,
        config: GPSConfig,
        store: GPSProductStore | str | Path,
        *,
        requests: Requests,
        inputs: StudyInputs,
        references: str | Path = REFERENCE_ROOT,
        missing: dict[str, int] | None = None,
        memory: MemoryGuard | None = None,
    ):
        self.adapter, self.config = reader.adapter, config
        if not isinstance(store, GPSProductStore):
            store = GPSProductStore(store)
        self.store, self.requests, self.inputs = store, requests, inputs
        self.reader = copy.copy(reader)
        self.reader.episodes = inputs.normalized(reader.episodes)
        self.references = Path(references)
        self.missing = dict(missing or {})
        self.memory = memory or guard_for(config)

    # What a period is asked for ------------------------------------------------

    def keys(self, episode_id: str) -> dict[str, str]:
        episode = self.reader.episode(episode_id)
        return {
            "study_id": str(episode.get("study_id", self.adapter.study_id)),
            "participant_id": str(episode["participant_id"]),
            "episode_id": str(episode["episode_id"]),
        }

    def asked(self, episode_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Windows and days of a period, windows in order of their first day."""
        days, windows = self.requests.days, self.requests.windows
        days = days[days["episode_id"].astype(str) == episode_id]
        first = days.groupby("window_id")["start_ms"].max()
        windows = windows[windows["episode_id"].astype(str) == episode_id]
        order = windows["window_id"].map(first)
        windows = windows.assign(_order=order).sort_values(
            ["_order", "window_id"], ignore_index=True
        )
        days = days.sort_values(["window_id", "start_ms"], ignore_index=True)
        return windows.drop(columns="_order"), days

    def _boundary(self, episode_id: str) -> tuple[int | None, int | None]:
        intervals = self.inputs.intervals_of(episode_id)
        if intervals is None:
            return None, None
        found = resolve_source_boundary(intervals, episode_id=episode_id, stream=STREAM)
        return found["source_start_ms"], found["source_end_ms"]

    def estimate(self, episode_id: str) -> int:
        """Most memory that one period should need, from the inventory.

        Every row of a file that overlaps the period may be on a requested day.
        A day holds at most the busiest day of every such file.
        """
        episode = self.reader.episode(episode_id)
        lo, hi = int(episode["start_ms"]), int(episode["end_ms"])
        records = self.adapter.source_records(str(episode["source_participant_id"]))
        used = [r for r in records.to_dict("records") if can_hold_rows(r, lo, hi)]
        n_rows = sum(int(r["n_rows"]) for r in used)
        busiest = min(n_rows, sum(int(r["max_rows_per_day"]) for r in used))
        window = min(n_rows, 7 * busiest) if self.config.trips else busiest
        chunk = min(n_rows, self.config.computation.chunk_rows) * BYTES_PER_CHUNK_ROW
        work = busiest * BYTES_PER_DAY_FIX
        if self.config.trips:
            work = max(work, window * BYTES_PER_TRIP_FIX)
        weekly = self.config.workflow == WEEKLY
        ordered = 0 if weekly else n_rows * BYTES_PER_ORDERED_FIX
        return int(
            n_rows * BYTES_PER_WAITING_FIX
            + max(chunk, ordered, work + window * BYTES_PER_KEPT_FIX)
            + self._reference_bytes(str(episode["participant_id"]))
        )

    def _reference_bytes(self, participant: str) -> int:
        rows = 0
        for name in ("assignments", "places"):
            path = self.references / participant / f"{name}.parquet"
            if path.is_file():
                try:
                    rows += pq.ParquetFile(path).metadata.num_rows
                except (OSError, ValueError):  # The check will say what is wrong.
                    continue
        return rows * BYTES_PER_REFERENCE_ROW

    # Keys ----------------------------------------------------------------------

    def _dependencies(
        self, identity, files, known: str, asked, reference, bounds, older: bool
    ):
        c, code, (windows, days) = self.config, stage_code(), asked
        keys = StageKeys(
            {
                "gps_code": CODE_VERSION,
                "schema": code["schema"],
                "sensor": STREAM,
                "workflow": c.workflow,
                "identity": digest(identity),
            },
            code,
        )
        membership = days[["window_id", "date", "window_day", "start_ms", "end_ms"]]
        evidence = keys.record(
            "evidence",
            "evidence",
            input=files,
            rows=known,
            ingestion=c.ingestion.model_dump(),
            time=c.time.model_dump(),
            fixes=c.fixes.model_dump(),
            support=c.support.model_dump(),
            places=c.places.model_dump(),
            order=self._order_rule(older),
            # The calendar of the allocation is a dependency beside the bounds.
            trips=None if c.trips is None else c.trips.model_dump(),
            windows=digest(membership.to_numpy(object).tolist()),
        )
        shared = keys.record(
            "shared",
            "shared",
            evidence=digest(evidence),
            reference_files=reference,
            reference=c.reference.model_dump(),
        )
        facts = windows[["window_id", *self.requests.facts]].astype(str)
        return {
            "evidence": evidence,
            "shared": shared,
            "features": keys.record(
                "features",
                "features",
                shared=digest(shared),
                inputs=STUDY_INPUT_VERSION,
                request=digest(facts.to_numpy(object).tolist()),
                source_bounds=list(bounds),
            ),
        }

    # Reading -------------------------------------------------------------------

    def _in_older_order(self, locations) -> bool:
        """Whether the rows get the order of the daily cache before.

        The weekly cache kept the order of the files. A table of cached points
        has been ordered by whoever made it, and that order is kept as well.
        """
        cached = any(CACHED in Path(str(name)).name for name in locations)
        return self.config.workflow != WEEKLY and not cached

    @staticmethod
    def _order_rule(older: bool) -> Any:
        """What decides which of several fixes of one time comes first."""
        if not older:
            return "source"
        # The sort of the daily cache before is not a stable one: the place of
        # equal times is up to numpy and the processor. Saved evidence of
        # another environment is therefore not used.
        return ["requested range, then time", np.__version__, platform.machine()]

    def _order(self, parts: list[np.ndarray], wanted: set[int]) -> dict[int, list]:
        """The requested days, their fixes in the order of the daily cache before.

        That cache joined every file, dropped exact repeats and sorted the whole
        requested range by time, days between the requested ones included. Only
        then was it divided into days. Which of two fixes of one time came first
        therefore depends on all of the rows, and on the very sort that is
        repeated here: neither a day nor a chunk can be sorted on its own.

        The exact repeats of a day follow after its other rows, to be counted.
        """
        n = sum(p.shape[1] for p in parts)
        self.memory.require(n * BYTES_PER_ORDERED_FIX, "ordering fixes")
        table = self._fixes(parts)
        parts.clear()
        repeated = table.duplicated(FIX_COLUMNS)
        first = table[~repeated].sort_values("timestamp")
        out: dict[int, list] = {}
        for rows in (first, table[repeated]):
            start = rows["timestamp"].to_numpy() // DAY_MS * DAY_MS
            values = rows.to_numpy(np.float64).T
            for day in np.unique(start).tolist():
                if day in wanted:
                    out.setdefault(day, []).append(values[:, start == day])
        return out

    def _read(self, episode_id: str, days: pd.DataFrame, older: bool):
        """The fixes of the requested days, and the row counts.

        One pass over the files, whatever the number of windows. The fixes are
        in source order, or in that of :meth:`_order` with ``older``.
        """
        memory, wanted = self.memory, set(days["start_ms"].tolist())
        waiting: dict[int, list[np.ndarray]] = {}
        whole: list[np.ndarray] = []
        lo, hi = min(wanted), max(wanted) + DAY_MS
        n_kept = n_other = 0
        rows = memory.rows_that_fit(
            self.config.computation.chunk_rows,
            bytes_per_row=BYTES_PER_CHUNK_ROW,
            at_least=min(MIN_CHUNK_ROWS, self.config.computation.chunk_rows),
            stage="reading source rows",
        )
        for chunk in owned_chunks(
            self.reader,
            STREAM,
            episode_id,
            chunk_rows=rows,
            memory=memory,
            bytes_per_row=BYTES_PER_CHUNK_ROW,
        ):
            memory.require(len(chunk) * BYTES_PER_WAITING_FIX, "keeping fixes")
            values = np.empty((4, len(chunk)), dtype=np.float64)
            for i, name in enumerate(
                ("timestamp_ms", "latitude", "longitude", "accuracy_m")
            ):
                values[i] = chunk[name].to_numpy(np.float64)
            start = values[0].astype(np.int64) // DAY_MS * DAY_MS
            if older:
                own = (start >= lo) & (start < hi)
                whole.append(values[:, own])
            for day in np.unique(start).tolist():
                own = start == day
                n = int(own.sum())
                if day in wanted:
                    if not older:
                        waiting.setdefault(day, []).append(values[:, own])
                    n_kept += n
                else:
                    n_other += n
        if whole:
            waiting = self._order(whole, wanted)
        audit = self.adapter.last_audit
        reading = {
            "n_files_failed_on_read": sum(
                f["read_state"] == "unreadable" and f["file_state"] == "readable"
                for f in audit.files
            ),
            "rows_read": audit.rows.rows_read,
            "rows_without_time": audit.rows.rows_without_time,
            "rows_outside_episode": audit.rows.rows_outside_interval,
            "rows_outside_requested_days": n_other,
            "rows_on_requested_days": n_kept,
        }
        return waiting, reading

    @staticmethod
    def _fixes(parts: list[np.ndarray] | None) -> pd.DataFrame:
        if not parts:
            return pd.DataFrame(columns=FIX_COLUMNS)
        joined = np.concatenate(parts, axis=1)
        table = pd.DataFrame(dict(zip(FIX_COLUMNS, joined, strict=True)))
        return table.astype({"timestamp": np.int64})

    # Evidence ------------------------------------------------------------------

    def _evidence(self, keys, windows, days, waiting, reading, source: str) -> dict:
        config, memory = self.config, self.memory
        unique = days.drop_duplicates("start_ms").sort_values("start_ms")
        last_need = {}
        holding = days.groupby("start_ms")["window_id"].nunique()
        order = windows["window_id"].tolist()
        by_window = {w: d for w, d in days.groupby("window_id", sort=False)}
        for place, window in enumerate(order):
            for start in by_window[window]["start_ms"].tolist():
                last_need[start] = place
        policy = quality.interval_policy(config.support.max_gap_ms)
        rows: dict[str, list[dict]] = {
            name: []
            for name in ("source_days", "day_timing", "day_intervals", "day_places")
        }
        rows |= {"day_observability": [], "day_trips": [], "trip_allocation": []}
        ready: dict[int, DayWork] = {}
        dates = dict(zip(unique["start_ms"], unique["date"], strict=True))
        counted = {}

        def describe(start: int) -> DayWork:
            parts = waiting.pop(start, None)
            n = 0 if parts is None else sum(p.shape[1] for p in parts)
            memory.require(n * BYTES_PER_DAY_FIX, "describing a day")
            work = features.describe_day(
                self._fixes(parts), dates[start], start, start + DAY_MS, config
            )
            del parts
            where = {**keys, "date": dates[start]}
            reconcile(n, work.outcomes, "Some fixes of a day are not accounted for.")
            tally = IntervalTally(start, start + DAY_MS)
            tally.add(work.times, np.zeros(len(work.times), dtype=np.int8), policy)
            timing = tally.summary()
            # Two ways to the same time: the shared intervals and the pairs that
            # the features rest on.
            if timing["supported_ms"] != work.row["supported_duration_ms"]:
                raise RuntimeError("Supported time differs between two counts.")
            if source not in quality.WITHOUT_SOURCE:
                rows["day_timing"].append({**where, **timing})
                rows["day_intervals"] += [{**where, **c} for c in tally.classes()]
            seen = work.row.pop("observability", None)
            if seen is not None:
                rows["day_observability"].append(
                    {**where, **{f"gps_observability_{k}": v for k, v in seen.items()}}
                )
            spatial = work.row.pop("spatial", None)
            missing = source in quality.WITHOUT_SOURCE
            rows["source_days"].append(
                {
                    **where,
                    "start_ms": start,
                    "end_ms": start + DAY_MS,
                    "n_windows": int(holding[start]),
                    "day_state": quality.day_state(work, source),
                    "n_rows": n,
                    **{f"n_{word}": k for word, k in work.outcomes.items()},
                    "n_observed_times": None if missing else work.n_times,
                    "n_valid_times": None if missing else len(work.times),
                    "spatial_counts": None if spatial is None else json.dumps(spatial),
                    "n_stays": None,
                    **work.row,
                }
            )
            counted[start] = work.row["supported_duration_ms"]
            work.row = {}
            if config.trips is None:  # No later step looks at the pairs.
                work.edges = pd.DataFrame()
            return work

        # Requested days that no window of the plan holds do not exist: each day
        # came from a window. So every day is described here, once.
        for place, window in enumerate(order):
            memory.check("describing a window")
            own = by_window[window]
            starts = own["start_ms"].tolist()
            for start in starts:
                if start not in ready:
                    ready[start] = describe(start)
            works = [ready[s] for s in starts]
            assignments, places = features.window_places(
                [w.stays for w in works], config
            )
            where = {**keys, "window_id": window}
            for start in starts:
                date = dates[start]
                found = features.compute_daily_location_features(
                    features.on_date(assignments, date),
                    supported_duration_ms=counted[start],
                )
                found["supported_duration_ms"] = counted[start]
                rows["day_places"].append(
                    {**where, "date": date, **found, "n_places": len(places)}
                )
            if config.trips is not None:
                n_pairs = sum(len(w.edges) for w in works)
                memory.require(n_pairs * BYTES_PER_TRIP_FIX, "finding trips")
                trips = features.window_trips(
                    [w.edges for w in works], assignments, places, config
                )
                has_places = not assignments.empty and not places.empty
                for start in starts:
                    values = features.trip_day(
                        trips, dates[start], counted[start], has_places
                    )
                    rows["day_trips"].append({**where, "date": dates[start], **values})
                support = {dates[s]: counted[s] for s in starts}
                rows["trip_allocation"].append(
                    {
                        **where,
                        "allocation_timezone": config.trips.allocation_timezone,
                        **quality.allocation_row(trips, support),
                    }
                )
            for start in [s for s in ready if last_need[s] <= place]:
                del ready[start]
        tables = {name: table_of(found, name) for name, found in rows.items()}
        for name in ("source_days", "day_timing", "day_intervals", "day_observability"):
            tables[name] = tables[name].sort_values(
                "date", kind="stable", key=lambda c: c.astype(str), ignore_index=True
            )
        tables["reading"] = table_of([{**keys, **reading}], "reading")
        return tables

    # The reference -------------------------------------------------------------

    def _shared(self, keys, windows, days, evidence, files) -> tuple[dict, str]:
        rules, participant = self.config.reference, keys["participant_id"]
        self.memory.require(
            self._reference_bytes(participant), "reading the place reference"
        )
        source_days = evidence["source_days"]
        assignments, places, home, state = load_checked_reference(
            participant,
            required_dates=source_days["date"].astype(str).tolist(),
            scope=rules.scope,
            compatibility_multiplier=rules.compatibility_multiplier,
            root=self.references,
            files=files,
        )
        support = dict(
            zip(
                source_days["date"].astype(str),
                source_days["supported_duration_ms"].tolist(),
                strict=True,
            )
        )
        by_date = assignments["date"].astype(str)
        rows, eligible = [], set()
        for date, supported in support.items():
            found = features.shared_day(
                assignments.loc[by_date.eq(date)],
                supported,
                home,
                rules.min_daily_supported_ms,
            )
            if found["shared_entropy_day_eligible"]:
                eligible.add(date)
            rows.append({**keys, "date": date, **found, **features.home_facts(home)})
        out = {"day_shared": table_of(rows, "day_shared")}
        if self.config.workflow == WEEKLY:
            pooled = []
            for window in windows["window_id"]:
                own = days.loc[days["window_id"] == window, "date"].tolist()
                figures = features.pooled_window(
                    assignments.loc[by_date.isin(own)],
                    places,
                    home,
                    {d: support[d] for d in own},
                    [d for d in own if d in eligible],
                    self.config.trips.min_endpoint_dwell_ms,
                )
                pooled.append({**keys, "clinical_window_id": window, **figures})
            out["window_shared"] = table_of(pooled, "window_shared")
        return out, state

    # One period ----------------------------------------------------------------

    def run(self, episode_id: str) -> EpisodeResult:
        """Runs or reuses every stage of one period.

        Raises:
            InventoryError: The inventory cannot be used for the source.
            PlaceReferenceError: The person's reference is missing or unfit.
            RawReadNotAllowed: A stage needs rows and the run may not read.
            OSError, SourceReadError: A file cannot be read, and the settings do
                not let the run go on without it.
            MemoryBudgetError: A step does not fit. It was not begun.
        """
        if self.adapter.unreadable_files != self.config.ingestion.unreadable_files:
            raise ValueError("The reader and the settings treat bad files differently.")
        with PeakSampler(self.memory):
            result = self._run(str(episode_id))
        self.memory.check("finishing the period")
        return result

    def _run(self, episode_id: str) -> EpisodeResult:
        store, memory = self.store, self.memory
        episode, keys = self.reader.episode(episode_id), self.keys(episode_id)
        if keys["study_id"] != str(self.adapter.study_id):
            raise ValueError("The period and the source adapter name two studies.")
        lo, hi = int(episode["start_ms"]), int(episode["end_ms"])
        source_id = str(episode["source_participant_id"])
        identity = {**keys, "source_participant_id": source_id}
        identity |= {"start_ms": lo, "end_ms": hi}
        unit = digest({**keys, "source_participant_id": source_id, "stream": STREAM})
        windows, days = self.asked(episode_id)
        records = self.adapter.source_records(source_id)
        n_missing = self.missing.get(source_id, 0)
        if n_missing and self.adapter.unreadable_files == "fail":
            raise SourceReadError(
                f"{n_missing} files that the inventory names are gone. Set "
                "ingestion.unreadable_files to skip_and_report to go on without them."
            )
        self.adapter.check_listed(records)
        files = input_files(records, lo, hi, name_of=digest)
        used = [r for r in records.to_dict("records") if can_hold_rows(r, lo, hi)]
        for entry, record in zip(files, used, strict=True):
            entry["changed_ns"] = int(record["changed_ns"])
            entry["file_number"] = int(record["file_number"])
        source = quality.source_state(records, n_missing)
        reference = reference_files(keys["participant_id"], root=self.references)
        bounds = self._boundary(episode_id)
        older = self._in_older_order([r["source_file"] for r in used])
        deps = self._dependencies(
            identity, files, source, (windows, days), reference, bounds, older
        )
        opened = self.adapter.n_files_opened
        stage = dict.fromkeys(STAGES, "reused")

        def load(name: str) -> dict | None:
            return store.load(name, unit, deps[name], identity=keys, memory=memory)

        def save(name: str, tables: dict) -> None:
            store.save(
                name,
                unit,
                deps[name],
                tables,
                run_id=digest(deps[name]),
                identity=keys,
                memory=memory,
            )

        evidence, why = load("evidence"), None
        if evidence is None:
            stage["evidence"] = "computed"
            first = store.record("evidence", unit) is None
            why = "first_run" if first else "input_or_settings_changed"
            waiting = {}
            reading = {c: 0 for c in quality.READING}
            if files:
                if not self.adapter.allow_reads:
                    raise RawReadNotAllowed(
                        f"A stage needs source rows ({why}), and this run may not read."
                    )
                waiting, reading = self._read(episode_id, days, older)
            else:
                why = None
            source = quality.source_state(
                records, n_missing, reading["n_files_failed_on_read"]
            )
            evidence = self._evidence(keys, windows, days, waiting, reading, source)
            # A file that failed may be readable later, and its key is then the same.
            if not reading["n_files_failed_on_read"]:
                save("evidence", evidence)
        shared = load("shared")
        if shared is None:
            stage["shared"] = "computed"
            shared, state = self._shared(keys, windows, days, evidence, reference)
            # Saved with the result, so that a reused one still says it.
            shared["integrity"] = self._integrity(
                keys, lo, hi, records, n_missing, windows, evidence, source, bounds,
                digest(reference), state,
            )  # fmt: skip
            if not int(evidence["reading"]["n_files_failed_on_read"].iloc[0]):
                save("shared", shared)
        state = str(shared.pop("integrity")["reference_integrity"].iloc[0])
        tables = load("features")
        if tables is None:
            stage["features"] = "computed"
            memory.require(
                (len(days) + len(windows)) * 4 * store.bytes_per_row,
                "making the feature tables",
            )
            tables = quality.feature_tables(
                self.config,
                keys,
                source_id,
                windows,
                days,
                {**evidence, **shared},
                bounds,
            )
            if not int(evidence["reading"]["n_files_failed_on_read"].iloc[0]):
                save("features", tables)
        integrity = self._integrity(
            keys, lo, hi, records, n_missing, windows, evidence, source, bounds,
            digest(reference), state,
        )  # fmt: skip
        for name in ("source_days", "day_timing", "day_intervals"):
            tables[name] = evidence[name]
        if self.config.trips is not None:
            tables["trip_allocation"] = evidence["trip_allocation"]
        tables["integrity"] = integrity
        run_id = digest({name: digest(d) for name, d in deps.items()})
        n_opened = self.adapter.n_files_opened - opened
        status = {
            **keys,
            "processing_state": "complete",
            "source_state": str(integrity["source_state"].iloc[0]),
            "raw_read": n_opened > 0,
            "raw_read_reason": why,
            "n_files_opened": n_opened,
            **{f"stage_{name}": word for name, word in stage.items()},
            "run_id": run_id,
            "stop_reason": None,
            "error_type": None,
            "error": None,
        }
        tables["status"] = table_of([status], "status")
        return EpisodeResult(keys, status, tables, run_id)

    def _integrity(
        self, keys, lo, hi, records, n_missing, windows, evidence, source, bounds,
        reference, state,
    ) -> pd.DataFrame:  # fmt: skip
        """File, row, boundary and reference facts, with the files as listed now."""
        reading = evidence["reading"].iloc[0].to_dict()
        seen = source
        if reading["rows_on_requested_days"]:
            seen = "observed"
        elif source == "readable":
            seen = "no_fix_on_requested_days"
        row = {
            **reading,
            **keys,
            "source_state": seen,
            "episode_start_ms": lo,
            "episode_end_ms": hi,
            "n_files_source": len(records) + n_missing,
            **{
                f"n_files_{name}": int((records["file_state"] == name).sum())
                for name in ("readable", "empty", "unreadable")
            },
            "n_files_missing": n_missing,
            "n_requested_days": len(evidence["source_days"]),
            "n_windows": len(windows),
            "boundary_status": quality.boundary_status(lo, hi, bounds),
            "reference_digest": reference,
            "reference_integrity": state,
        }
        return conform(pd.DataFrame([row]), "integrity")
