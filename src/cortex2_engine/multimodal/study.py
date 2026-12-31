"""The multimodal study runner.

Layout under ``<output_dir>/multimodal/<profile>/``::

    sensors/                       the sensors' own inventories and saved stages
    evidence/<sensor>.<stage>/     saved evidence for joint figures
    attempts/<id>.json             what an attempt did and why it stopped
    attempts/<id>/                 output of an attempt that is not published
    generations/<id>/              a complete study: tables/ and run.json
    published -> generations/<id>  the last complete study
    tables, run.json               -> published/...

The plan is made first, from study tables only. Then every enrollment is processed on
its own: the sensors' workflows, the joint evidence, the joint figures. A sensor that
fails is recorded, and its windows stay in every table with that state.

An attempt becomes the published study only when all enrollments are complete, no
sensor failed and every table reads back. Studies of one sensor, wherever they are
published, are neither read nor changed.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# One guard serves every sensor; this one also answers what the accelerometer asks.
from cortex2_engine.accelerometer.study.memory import MemoryGuard
from cortex2_engine.execution.memory import (
    MemoryBudgetError,
    MemoryMeasurementError,
    PeakSampler,
    memory_limit_bytes,
    peak_rss_bytes,
    physical_memory_bytes,
    tree_rss_bytes,
)
from cortex2_engine.execution.workers import run_in_workers
from cortex2_engine.io.products import digest
from cortex2_engine.io.publication import Attempt, check_files, file_facts
from cortex2_engine.io.recordings import RECORDING_VERSION
from cortex2_engine.io.source_files import (
    InventoryError,
    RawReadNotAllowed,
    SourceReadError,
)
from cortex2_engine.io.study_tables import StudyInputError
from cortex2_engine.multimodal import cohort, joint, sensors
from cortex2_engine.multimodal.config import (
    LIGHT,
    STREAMS,
    WITH_DURATION,
    MultimodalStudy,
    SensorSettings,
)
from cortex2_engine.multimodal.evidence import (
    EVIDENCE_VERSION,
    Evidence,
    evidence_code,
    failed_evidence,
    read_evidence,
)
from cortex2_engine.multimodal.joint import FAILED, JOINT_VERSION
from cortex2_engine.multimodal.plan import (
    UNIT,
    AnalysisPlan,
    make_plan,
    source_key,
)
from cortex2_engine.multimodal.provenance import (
    Recording,
    bytes_needed,
    inconsistent,
    unit_of,
    versions_of,
)
from cortex2_engine.multimodal.sensors import Measured, SensorRuns
from cortex2_engine.multimodal.tables import (
    BYTES_PER_TABLE_ROW,
    CODE_VERSION,
    METADATA_KEY,
    OF_UNIT,
    PUBLISHED,
    SCHEMA_VERSION,
    MultimodalStore,
    read_table,
    table_of,
    version_of,
    write_parts,
)

#: The table of what was read. Studies published before it are without.
RECORDINGS = "recordings"
#: Complete studies kept: the published one and the one before it.
KEEP_GENERATIONS = 2
#: A worker process before it holds any data.
WORKER_BASE_BYTES = 256 * 1024**2
#: What a process keeps of a sensor after it is done with it: code and freed memory that
#: does not go back to the system. Measured: 20 to 30 MiB for three sensors.
KEPT_PER_SENSOR_BYTES = 32 * 1024**2
#: Rows of all tables for one window with three sensors, for what a worker needs. Only
#: studies of very many windows, such as single minutes, feel it.
ROWS_PER_WINDOW = 80
#: Errors whose text is written to ``status``: they hold no path or identifier.
_PLAIN_ERRORS = (
    RawReadNotAllowed,
    SourceReadError,
    InventoryError,
    MemoryBudgetError,
    MemoryMeasurementError,
)
#: Errors that end the work on an enrollment and not on one sensor of it.
_STOPPING = (MemoryBudgetError, MemoryMeasurementError)


def _text_of(error: BaseException | None) -> str | None:
    return str(error) if isinstance(error, _PLAIN_ERRORS) else None


# One enrollment -----------------------------------------------------------------------


class MultimodalRun:
    """Everything one process needs to run the enrollments of a study.

    Args:
        study, settings, plan: What to run.
        memory: Guard of this process.
        reuse_only: Open no source file, scans included.
        made: Inventories made by the parent process.
    """

    def __init__(
        self,
        study: MultimodalStudy,
        settings: SensorSettings,
        plan: AnalysisPlan,
        *,
        memory: MemoryGuard,
        reuse_only: bool = False,
        made: dict[str, dict] | None = None,
    ):
        self.study, self.settings, self.plan = study, settings, plan
        self.memory, self.reuse_only = memory, reuse_only
        self.sensors = SensorRuns(
            study, settings, plan, memory=memory, reuse_only=reuse_only, made=made
        )
        self.store = MultimodalStore(study.root / "evidence")

    def estimate(self, enrollment_id: str) -> int:
        """Most memory a worker should need.

        Its sources are read one by one. The largest counts, with what the process keeps
        of every other sensor.
        """
        windows, links = self.plan.of_enrollment(enrollment_id)
        rows = len(windows) * ROWS_PER_WINDOW * BYTES_PER_TABLE_ROW
        needs = [WORKER_BASE_BYTES]
        for link in links.itertuples():
            if link.stream in self.sensors.runs:
                own = self.sensors.estimate(link.stream, link.episode_id)
                needs.append(own + bytes_needed(link))
        others = max(links["stream"].isin(self.sensors.runs).sum() - 1, 0)
        return int(max(needs) + others * KEPT_PER_SENSOR_BYTES + rows)

    def run_one(self, enrollment_id: str, folder: Path) -> dict:
        """Runs one enrollment and writes its tables under ``folder``.

        A step that does not fit in memory fails all of it. The tables then have
        every window with that state.
        """
        before = sum(self.sensors.n_files_opened.values())
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        try:
            found = self._collect(enrollment_id, folder / "sensor")
            tables, status = self._tables(enrollment_id, *found)
            self._write(tables, folder)
        except Exception as error:  # noqa: BLE001 - recorded, and never published
            status = self.write_failure(enrollment_id, folder, error)
        status["n_files_opened"] = sum(self.sensors.n_files_opened.values()) - before
        return {"status": status, "peak_rss": peak_rss_bytes()}

    def write_failure(self, enrollment_id: str, folder: Path, error) -> dict:
        """The tables and the status of an enrollment that could not be processed."""
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        tables, status = self.failure(enrollment_id, error)
        self._write(tables, folder)
        return status

    def failure(self, enrollment_id: str, error) -> tuple[dict, dict]:
        """The same without writing anything."""
        _, links = self.plan.of_enrollment(enrollment_id)
        evidence = {s: [] for s in STREAMS}
        measured = {}
        for link in links.itertuples():
            if link.stream in self.study.sensors:
                evidence[link.stream].append(failed_evidence(link, error))
                measured[source_key(link)] = Measured(None, {}, type(error).__name__)
        tables, status = self._tables(enrollment_id, evidence, measured, {})
        reason = self.memory.stop_reason if isinstance(error, _STOPPING) else None
        return tables, {
            **status,
            "processing_state": "failed",
            "stop_reason": reason,
            "error_type": type(error).__name__,
            "error": _text_of(error),
        }

    def _write(self, tables: dict[str, list[dict]], folder: Path) -> None:
        for name in OF_UNIT:
            rows = tables.get(name, [])
            self.memory.require(len(rows) * BYTES_PER_TABLE_ROW, "writing the tables")
            write_parts([table_of(rows, name)], folder / f"{name}.parquet", name, {})

    def _included(self, enrollment_id: str):
        windows, links = self.plan.of_enrollment(enrollment_id)
        return list(windows[windows["is_included"]].itertuples()), links

    def _hours(self, enrollment_id: str, windows) -> joint.Hours:
        own = self.plan.enrollments
        own = next(own[own["enrollment_id"] == enrollment_id].itertuples())
        members = [self.plan.members(w.window_key) for w in windows]
        return joint.clock_hours(self.study, own, members)

    def _collect(self, enrollment_id: str, folder: Path):
        """Measures and evidence of every source, one source after the other."""
        windows, links = self._included(enrollment_id)
        hours = self._hours(enrollment_id, windows)
        evidence: dict[str, list[Evidence]] = {s: [] for s in STREAMS}
        measured: dict[tuple[str, str], Measured] = {}
        errors: dict[tuple[str, str], BaseException] = {}
        for stream in STREAMS:  # Light comes last: it may need the other two.
            others = None
            if stream == LIGHT and self.study.light_in_support:
                others = self._others(windows, evidence)
            for link in links[links["stream"] == stream].itertuples():
                if stream not in self.sensors.runs:
                    continue
                name = source_key(link)
                run = self.sensors.runs[stream]
                measured[name] = Measured(None, {})
                try:
                    recording = Recording(stream, run, link, self.store)
                    measured[name] = sensors.measure_source(
                        self.sensors, *name, folder, recording
                    )
                    reached = measured[name].status or {}
                    if reached.get("error_type") in ("MemoryBudgetError",):
                        raise MemoryBudgetError(reached["error"])
                    recording.take()
                    asked = self._asked(link, windows, hours, others)
                    found = read_evidence(
                        stream, run, link, asked, self.store, recording
                    )
                    sensors.check_against(stream, found, measured[name])
                    if measured[name].error is None:
                        recording.finish()
                except _STOPPING:
                    raise
                except Exception as error:  # noqa: BLE001 - a sensor fails alone
                    errors[name] = error
                    found = failed_evidence(link, error)
                evidence[stream].append(found)
                self.memory.check("the next source")
        return evidence, measured, errors

    def _asked(self, link, windows, hours, others):
        """What the pass over one source counts."""
        return joint.asked_of(link, windows, self.plan, self.study, hours, others)

    def _others(self, windows, evidence) -> dict[str, dict] | None:
        """The times of GPS and the accelerometer that light is held against."""
        if not any(evidence[s] for s in WITH_DURATION):
            return None
        out = {}
        for window in windows:
            members = self.plan.members(window.window_key)
            own = {
                s: joint.sensor_window(self.study, s, window, members, evidence[s])
                for s in WITH_DURATION
            }
            out[window.window_key] = joint.times_for_light(own)
        return out

    def _tables(self, enrollment_id: str, evidence, measured, errors):
        """Every row of the enrollment, from evidence alone."""
        study, plan = self.study, self.plan
        windows, links = self._included(enrollment_id)
        everything, _ = plan.of_enrollment(enrollment_id)
        own = plan.enrollments[plan.enrollments["enrollment_id"] == enrollment_id]
        unit = {k: str(own.iloc[0][k]) for k in UNIT}
        rows = joint.UnitRows()
        rows.add("enrollments", {}, own.to_dict("records"))
        rows.add("windows", {}, everything.to_dict("records"))
        keys = plan.parts["window_key"].isin(everything["window_key"])
        rows.add("window_parts", {}, plan.parts[keys].to_dict("records"))
        rows.add("source_links", {}, _link_rows(links, evidence, study))
        for e in (e for own in evidence.values() for e in own):
            read_in = unit_of(measured.get(source_key(e.link)))
            told = [{**r, "unit": read_in} for r in e.recording[:1]]
            rows.add("recordings", unit, [*told, *e.recording[1:]])
        # Members and blocked streams of all windows, and of those that are eligible.
        requested: list[tuple[np.ndarray, set[str]]] = []
        eligible: dict[tuple[str, str], list[tuple[np.ndarray, set[str]]]] = {}
        for window in windows:
            members = plan.members(window.window_key)
            owner = {
                **unit,
                "window_id": window.window_id,
                "window_key": window.window_key,
            }
            found, rules = {}, {}
            for stream in STREAMS:
                sensor = joint.sensor_window(
                    study, stream, window, members, evidence[stream]
                )
                found[stream] = sensor
                rows.add("sensor_windows", owner, sensor.rows)
                sources = [
                    (e, measured.get(source_key(e.link), Measured(None, {})))
                    for e in evidence[stream]
                    if len(joint.intersect(members, e.linked))
                ]
                made, rules[stream] = sensors.rows_of_window(
                    study, self.settings, window, members, stream, sources
                )
                rows.add("sensor_features", owner, made)
                rows.add("sensor_eligibility", owner, rules[stream])
            chosen = (members, {s for s in STREAMS if found[s].blocked})
            requested.append(chosen)
            occupied, patterns = joint.occupancy_rows(study, window, members, found)
            supported = joint.support_rows(members, found)
            decided = joint.eligibility_rows(study, found, rules)
            rows.add("joint_occupancy", owner, occupied)
            rows.add("bin_patterns", owner, patterns)
            rows.add("joint_support", owner, supported)
            rows.add("joint_eligibility", owner, decided)
            counted = joint.light_counts(study, window, evidence[LIGHT])
            rows.add("light_in_support", owner, [joint.light_row(found, counted)])
            rows.add(
                "co_observation",
                owner,
                joint.co_observation_rows(found, occupied, supported, decided, counted),
            )
            for row in decided:
                if row["decision"] == "eligible":
                    name = (row["eligibility_set"], row["combination"])
                    eligible.setdefault(name, []).append(chosen)
        hours = self._hours(enrollment_id, windows)
        rows.add(
            "time_profile",
            unit,
            joint.profile_rows(
                evidence,
                hours,
                joint.population(requested),
                {k: joint.population(v) for k, v in eligible.items()},
            ),
        )
        failed = [
            s
            for s in STREAMS
            if any(
                e.state == FAILED
                or measured.get(source_key(e.link), Measured(None, {})).error
                for e in evidence[s]
            )
        ]
        first = next(iter(errors.values()), None)
        told = [m.status for m in measured.values() if m.error and m.status]
        stages = [
            f"{s}.{name}:{word}"
            for s in STREAMS
            for e in evidence[s]
            for name, word in _stage_words(e, measured)
        ]
        status = {
            **unit,
            "processing_state": "failed" if failed else "complete",
            "failed_sensors": "+".join(failed) or None,
            "n_windows": len(everything),
            "n_files_opened": 0,
            "stages": "|".join(stages),
            "stop_reason": None,
            "error_type": type(first).__name__
            if first is not None
            else (told[0]["error_type"] if told else None),
            "error": _text_of(first)
            if first is not None
            else (told[0]["error"] if told else None),
        }
        return rows.tables, status


def _stage_words(evidence: Evidence, measured) -> Iterator[tuple[str, str]]:
    """Stages of the sensor's own run and of the joint evidence of one source."""
    yield from evidence.stages.items()
    own = measured.get(source_key(evidence.link))
    for name, word in ((own and own.status) or {}).items():
        if name.startswith("stage_") and word in ("computed", "reused"):
            yield f"own_{name[6:]}", word


def _link_rows(links: pd.DataFrame, evidence, study) -> list[dict]:
    """The verified links with what their sources turned out to hold."""
    found = {source_key(e.link): e for own in evidence.values() for e in own}
    out = []
    for row in links.to_dict("records"):
        e = found.get((row["stream"], row["episode_id"]))
        read = e is not None and e.was_read
        timed = read and row["stream"] in WITH_DURATION
        n = sum(t["n_observations"] for t in e.totals.values()) if read else None
        ms = sum(t["supported_ms"] for t in e.totals.values()) if timed else None
        state = "not_configured" if row["stream"] not in study.sensors else FAILED
        out.append(
            {
                **row,
                "source_state": state if e is None else e.state,
                "error_type": None
                if e is None or e.error is None
                else type(e.error).__name__,
                "declared_start_ms": None if e is None else e.declared[0],
                "declared_end_ms": None if e is None else e.declared[1],
                "n_devices": len(e.totals) if read else None,
                "n_observations": n,
                "supported_ms": ms,
            }
        )
    return out


# Workers ------------------------------------------------------------------------------


def _worker(connection, job: dict) -> None:
    """Runs one enrollment in a process of its own and sends a small summary."""
    guard = MemoryGuard(job["grant"])
    run = MultimodalRun(
        job["study"],
        job["settings"],
        job["plan"],
        memory=guard,
        reuse_only=job["reuse_only"],
        made=job["made"],
    )
    try:
        with PeakSampler(guard):
            out = run.run_one(job["enrollment_id"], job["folder"])
    except _STOPPING as error:
        # Above its grant, or not measurable, nothing more is written, not even what
        # failed. The parent decides: it runs the enrollment once more alone, or ends
        # the run.
        _, status = run.failure(job["enrollment_id"], error)
        status["n_files_opened"] = sum(run.sensors.n_files_opened.values())
        out = {"status": status, "peak_rss": peak_rss_bytes(), "unwritten": error}
    connection.send(
        {
            **out,
            "peak_tree": guard.peak_bytes,
            "breach": guard.breach,
            "failure": guard.failure,
        }
    )
    connection.close()


def _run_workers(run: MultimodalRun, ids, folders, workers: int, done) -> dict:
    """Runs enrollments in worker processes inside one shared memory budget."""
    made = run.sensors.inventories()

    def job(enrollment_id: str) -> dict:
        return {
            "study": run.study,
            "settings": run.settings,
            "plan": run.plan,
            "reuse_only": run.reuse_only,
            "made": made,
            "enrollment_id": enrollment_id,
            "folder": folders[enrollment_id],
        }

    def no_answer(enrollment_id: str, error, reason) -> dict:
        status = run.write_failure(enrollment_id, folders[enrollment_id], error)
        return {"status": {**status, "stop_reason": reason}, "peak_rss": 0}

    def join_tries(answer: dict, before: dict) -> None:
        n = before["status"]["n_files_opened"]
        answer["status"]["n_files_opened"] += n

    facts = run_in_workers(
        ids,
        target=_worker,
        job=job,
        need=run.estimate,
        guard=run.memory,
        workers=workers,
        smallest_grant=WORKER_BASE_BYTES,
        done=done,
        failed=no_answer,
        was_refused=lambda a: a["status"]["error_type"] == "MemoryBudgetError",
        join_tries=join_tries,
        tree_bytes=tree_rss_bytes,
    )
    for enrollment_id, answer in zip(ids, done, strict=True):
        error = answer.pop("unwritten", None)
        if error is not None:  # Its worker had no room for the tables of a failure.
            run.write_failure(enrollment_id, folders[enrollment_id], error)
    return facts


# The study ----------------------------------------------------------------------------


def settings_hash(study: MultimodalStudy, settings: SensorSettings) -> str:
    """Of every choice that can change a result. Workers and paths cannot."""
    own = {}
    for stream in study.sensors:
        kept = getattr(settings, stream).model_dump(mode="json")
        kept.pop("computation")
        own[stream] = [
            kept,
            list(settings.measures[stream]),
            study.sensors[stream].references is not None,
        ]
    return digest(
        {
            "sensors": own,
            "windows": study.windows.model_dump(
                mode="json", exclude={"assessments", "table", "parts"}
            ),
            "bins": study.bins.model_dump(),
            "devices": study.devices,
            "eligibility": {
                k: {s: r.model_dump() for s, r in v.items()}
                for k, v in study.eligibility.items()
            },
            "light_in_support": study.light_in_support,
        }
    )


def _versions() -> dict[str, str]:
    """Versions of what decides the meaning of a result."""
    return {
        "multimodal": CODE_VERSION,
        "schema": SCHEMA_VERSION,
        "evidence": EVIDENCE_VERSION,
        "joint": JOINT_VERSION,
        "recordings": RECORDING_VERSION,
    }


def _guard(study: MultimodalStudy, settings: SensorSettings) -> MemoryGuard:
    return MemoryGuard(memory_limit_bytes(settings.memory_fraction(study)))


def _memory(guard: MemoryGuard, results, fraction: float, more=None) -> dict:
    reasons = [r["status"]["stop_reason"] for r in results]
    return {
        **(more or {}),
        "physical_bytes": physical_memory_bytes(),
        "memory_fraction": fraction,
        "budget_bytes": guard.limit_bytes,
        # Parent, workers and their children together, sampled during the run.
        "peak_aggregate_rss_bytes": guard.peak_bytes,
        "peak_rss_bytes_per_process": int(max([r["peak_rss"] for r in results] or [0])),
        "sampling_interval_s": PeakSampler.INTERVAL_S,
        "stop_reason": guard.stop_reason or next((r for r in reasons if r), None),
        "breach": None if guard.breach is None else asdict(guard.breach),
        "failure": None if guard.failure is None else asdict(guard.failure),
    }


def _raw_access(run: MultimodalRun | None, results) -> dict[str, Any]:
    """Files opened so far in every process, inventory scans apart."""
    if run is None:
        return {"inventory_scans": 0, "files_opened": 0, "total": 0}
    scans = sum(r.access.n_scans for r in run.sensors.runs.values())
    opened = sum(r["status"]["n_files_opened"] for r in results)
    # Work that was interrupted left no result; the counters still know.
    opened = max(int(opened), sum(run.sensors.n_files_opened.values()))
    return {
        "inventory_scans": scans,
        "files_opened": opened,
        "total": scans + opened,
    }


def run_multimodal_study(
    study: MultimodalStudy,
    *,
    reuse_only: bool = False,
    participants: list[str] | None = None,
) -> dict:
    """Aligns the sensors of a study and publishes the joint results.

    Args:
        study: The study, from :func:`load_multimodal_study` or made in Python.
        reuse_only: Open no source file at all, scans included. An enrollment fails
            when a saved stage that needs rows is missing or stale.
        participants: Persons to run; all by default. Such a run is never published.

    Returns:
        The run summary with ``root``: the study folder when this run was published,
        else the folder of the attempt. Both have ``tables/`` and ``run.json``.

    Raises:
        StudyInputError: A study table is invalid or contradicts another. No sensor
            file was listed or opened.
        MemoryBreachError, MemoryMeasurementError: The process tree passed the limit
            or could not be measured. Nothing is published.
    """
    settings = SensorSettings(study)
    guard = _guard(study, settings)
    fraction = settings.memory_fraction(study)
    attempt = Attempt(
        study.root,
        {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reuse_only": reuse_only,
            "published": False,
        },
        names=("tables", "run.json"),
        keep=KEEP_GENERATIONS,
    )
    started = time.monotonic()
    state: dict[str, Any] = {"run": None, "results": []}
    try:
        with PeakSampler(guard):
            summary = _run_attempt(
                attempt, state, study, settings, guard, reuse_only, participants
            )
    except BaseException as error:
        attempt.discard_parts()
        if attempt.published:  # Interrupted after the switch: the study is new.
            attempt.note(state="published", error_type=type(error).__name__)
            raise
        # A summary says that its run was published: not of this one.
        (attempt.folder / "run.json").unlink(missing_ok=True)
        attempt.note(
            state="failed" if isinstance(error, Exception) else "interrupted",
            error_type=type(error).__name__,
            error=_text_of(error),
            raw_access=_raw_access(state["run"], state["results"]),
            memory=_memory(guard, state["results"], fraction),
            seconds=round(time.monotonic() - started, 1),
        )
        raise
    memory = _memory(guard, state["results"], fraction, summary["memory"])
    problems = attempt.problems
    try:
        attempt.note(
            **{k: v for k, v in summary.items() if k not in ("tables", "memory")},
            memory=memory,
            state="published" if summary["published"] else "not_published",
            housekeeping_problems=problems,
            seconds=round(time.monotonic() - started, 1),
        )
    except OSError as error:
        if not attempt.published:
            raise
        problems.append(f"note: {type(error).__name__}")
    return {
        **summary,
        "memory": memory,
        "housekeeping_problems": problems,
        "root": str(study.root if summary["published"] else attempt.folder),
        "study_root": str(study.root),
    }


def _chosen(plan: AnalysisPlan, participants) -> list[str]:
    """Enrollments to run, in the order of the plan."""
    own = plan.enrollments
    if participants is not None:
        wanted = {str(p) for p in participants}
        if not wanted:
            raise StudyInputError("No person was chosen. Name one, or give None.")
        unknown = wanted - set(own["participant_id"])
        if unknown:
            raise StudyInputError(
                f"{len(unknown)} requested persons are not in the study."
            )
        own = own[own["participant_id"].isin(wanted)]
    return own["enrollment_id"].tolist()


def _run_attempt(
    attempt, state, study, settings, guard, reuse_only, participants
) -> dict:
    """Processes the enrollments, writes the attempt, publishes a whole study."""
    plan = make_plan(study)
    ids = _chosen(plan, participants)
    run = state["run"] = MultimodalRun(
        study, settings, plan, memory=guard, reuse_only=reuse_only
    )
    listed = versions_of(run.sensors.runs)
    folders = {i: attempt.parts / f"{n:05d}" for n, i in enumerate(ids)}
    workers = min(study.computation.workers, len(ids))
    facts: dict[str, Any] = {}
    results = state["results"]
    if workers > 1:
        facts = _run_workers(run, ids, folders, workers, results)
    else:
        for i in ids:
            results.append(run.run_one(i, folders[i]))
            guard.check("the next enrollment")
    statuses = [r["status"] for r in results]
    fingerprint, chosen = plan.fingerprint(), settings_hash(study, settings)
    footer = {
        "plan": fingerprint,
        "settings_hash": chosen,
        "code_version": CODE_VERSION,
        "profile": study.profile,
    }
    written = _write_tables(attempt, statuses, [folders[i] for i in ids], footer, guard)

    def count(values) -> dict:
        found = pd.Series(list(values), dtype=object).value_counts(dropna=False)
        return {str(k): int(v) for k, v in found.items()}

    failed = sum(s["processing_state"] != "complete" for s in statuses)
    not_published = []
    if failed:
        not_published.append("not every enrollment is complete")
    if participants is not None:
        not_published.append("the run is for chosen persons")
    windows = plan.windows[plan.windows["enrollment_id"].isin(ids)]
    stages: dict[str, dict[str, int]] = {}
    for status in statuses:
        for part in filter(None, status["stages"].split("|")):
            name, word = part.rsplit(":", 1)
            own = stages.setdefault(name, {})
            own[word] = own.get(word, 0) + 1
    summary = {
        "profile": study.profile,
        "sensors": [s for s in STREAMS if s in study.sensors],
        "sensor_profiles": {
            s: f"{getattr(settings, s).profile}:{getattr(settings, s).profile_version}"
            for s in study.sensors
        },
        "settings_hash": chosen,
        "plan_fingerprint": fingerprint,
        "plan": plan.report,
        "bins": study.bins.model_dump(),
        "devices": study.devices,
        "eligibility_sets": sorted(study.eligibility),
        "reuse_only": reuse_only,
        "attempt": attempt.id,
        "published": not not_published,
        "not_published_because": not_published,
        "created_utc": attempt.record["created_utc"],
        "n_participants": int(
            plan.enrollments.loc[
                plan.enrollments["enrollment_id"].isin(ids), "participant_id"
            ].nunique()
        ),
        "n_enrollments": len(ids),
        "n_windows": len(windows),
        "n_windows_included": int(windows["is_included"].sum()),
        "complete": len(ids) - failed,
        "failed": failed,
        "failed_sensors": count(s["failed_sensors"] for s in statuses),
        "errors": count(s["error_type"] for s in statuses),
        "stages": stages,
        "raw_access": _raw_access(run, results),
        "code": {**_versions(), "stage_code": evidence_code()},
        "memory": None,
        "tables": written,
    }
    _check_generation(attempt.folder, summary, set(ids), guard)
    guard.check("writing the run summary")
    summary["memory"] = _memory(
        guard,
        results,
        settings.memory_fraction(study),
        {"workers": workers, **facts},
    )
    (attempt.folder / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary["raw_access"]["total"] and versions_of(run.sensors.runs) != listed:
        raise SourceReadError(
            "A source file changed while the study ran. Nothing was published. Run the "
            "study again."
        )

    # The last check and the switch are one step for the sampler: a breach or a
    # failed measurement is known before it, or was not part of this attempt.
    def deciding():
        return guard.deciding("publishing the study")

    if summary["published"]:
        attempt.publish(deciding)
    else:
        with deciding():
            pass
    return summary


def _write_tables(attempt, statuses, folders, footer, guard) -> dict[str, dict]:
    """Joins the parts of the enrollments and describes the cohort."""
    tables = attempt.folder / "tables"
    tables.mkdir()
    written = {}

    def write(name: str, parts) -> None:
        guard.check("writing study tables")
        path = tables / f"{name}.parquet"
        written[name] = file_facts(path, write_parts(parts, path, name, footer))

    def saved(name: str) -> Iterator[pd.DataFrame]:
        for folder in folders:
            path = folder / f"{name}.parquet"
            n_rows = pq.ParquetFile(path).metadata.num_rows
            guard.require(n_rows * BYTES_PER_TABLE_ROW, "joining study tables")
            yield read_table(path)[0]

    def whole(*names: str) -> dict[str, pd.DataFrame]:
        n_rows = sum(written[n]["rows"] for n in names)
        guard.require(n_rows * BYTES_PER_TABLE_ROW, "describing the cohort")
        return {n: read_table(tables / f"{n}.parquet")[0] for n in names}

    write("status", [table_of(statuses, "status")])
    for name in OF_UNIT:
        write(name, saved(name))
    shutil.rmtree(attempt.parts)
    own = whole("time_profile", "source_links", "enrollments")
    write("cohort_summary", [cohort.summary(*own.values())])
    del own
    write("cohort_accounting", [cohort.accounting(whole(*cohort.COUNTED))])
    return written


def _names_itself(name: str, metadata) -> bool:
    footer = json.loads(metadata.get(METADATA_KEY, b"{}"))
    ours = (name, version_of(name))
    return (footer.get("table"), footer.get("schema_version")) == ours


def _check_generation(folder: Path, summary, ids: set[str], guard) -> None:
    """A result counts only when it is whole and reads back.

    ``summary`` may leave out the table ``recordings``. It is then not looked at.
    """
    tables = summary["tables"]
    if set(tables) | {RECORDINGS} != set(PUBLISHED):
        raise RuntimeError("The study does not have every table.")
    check_files(
        folder / "tables",
        tables,
        "study table",
        before_each=lambda: guard.check("checking the study"),
        describes=_names_itself,
    )
    for name in ("status", "enrollments"):
        held = read_table(folder / "tables" / f"{name}.parquet")[0]["enrollment_id"]
        if len(held) != len(ids) or set(held.astype(str)) != ids:
            raise RuntimeError("The study tables do not hold every enrollment once.")
    if RECORDINGS in tables:
        guard.require(
            tables[RECORDINGS]["rows"] * BYTES_PER_TABLE_ROW, "checking the recordings"
        )
        if inconsistent(read_table(folder / "tables" / f"{RECORDINGS}.parquet")[0]):
            raise RuntimeError("The fingerprints of a recording do not fit together.")
    n, n_all = summary["n_windows_included"], len(joint.COMBINATIONS)
    expected = {
        "windows": summary["n_windows"],
        "light_in_support": n,
        "joint_support": n * n_all,
        "co_observation": n * n_all,
        "joint_occupancy": n * n_all * len(summary["bins"]["widths_ms"]),
        "joint_eligibility": n * n_all * len(summary["eligibility_sets"]),
    }
    for name, rows in expected.items():
        if tables[name]["rows"] != rows:
            raise RuntimeError(f"The study table {name} lacks a requested window.")


def check_multimodal_study(
    study: MultimodalStudy,
    *,
    memory: MemoryGuard | None = None,
    needs_recordings: bool = True,
) -> dict:
    """Whether the published study is whole and answers these inputs.

    The study tables are read again and compared. No sensor file is listed or
    opened, so a changed recording is seen by the next run and not here.

    A study that was published before the table ``recordings`` existed does not say which
    recordings it was made from, and nothing can tell later. It is refused unless the
    caller asks for its results alone and compares them with no other study.

    Args:
        memory: Guard of the process that asks, when it has a limit of its own. Left
            out, the limit is that of the study and its sensors.
        needs_recordings: False looks neither for that table nor into it.

    Returns:
        ``run.json`` of the study.

    Raises:
        RuntimeError: There is none, a table is missing or changed, or it was made
            for another plan, with other settings or by another version.
    """
    path = study.root / "run.json"
    if not path.is_file():
        raise RuntimeError("There is no published multimodal study.")
    summary = json.loads(path.read_text())
    settings = SensorSettings(study)
    if not summary["published"]:
        raise RuntimeError("The study's manifest is that of an unpublished run.")
    versions = _versions()
    if not needs_recordings:
        del versions[RECORDINGS]
    if {k: summary["code"].get(k) for k in versions} != versions:
        raise RuntimeError(
            "The published study was made by another version. Run the study again."
        )
    if summary["settings_hash"] != settings_hash(study, settings):
        raise RuntimeError("The published study was made with other settings.")
    plan = make_plan(study)
    if summary["plan_fingerprint"] != plan.fingerprint():
        raise RuntimeError("The published study was made for another plan.")
    ids = set(plan.enrollments["enrollment_id"])
    looked_at = summary
    if not needs_recordings:
        kept = {k: v for k, v in summary["tables"].items() if k != RECORDINGS}
        looked_at = {**summary, "tables": kept}
    _check_generation(study.root, looked_at, ids, memory or _guard(study, settings))
    return summary


__all__ = [
    "MultimodalRun",
    "check_multimodal_study",
    "run_multimodal_study",
    "settings_hash",
]
