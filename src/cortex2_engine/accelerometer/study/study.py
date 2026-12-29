"""The accelerometer study runner.

Layout under ``<output_dir>/accelerometer/<profile>/``::

    inventory/source_files.parquet   file bounds, state and read order
    products/<stage>/<unit>/         saved stages, one folder per episode
    attempts/<id>.json               what an attempt did and why it stopped
    attempts/<id>/                   output of an attempt that is not published
    generations/<id>/                a complete study: tables/, epochs/, run.json
    published -> generations/<id>    the last complete study
    tables -> published/tables
    run.json -> published/run.json

An attempt is built under ``attempts/``. It becomes the published study only
when every episode of the study is complete, the profile's measures were all
asked for and every file passes a check; one rename of the ``published`` link
then switches tables, index, run summary and epoch files together. A failed,
interrupted or partial attempt never touches the published study.

``tables/`` holds the small tables: ``status``, ``integrity``, ``sampling``,
``blocks``, ``quality_<resolution>``, ``features_<resolution>``,
``eligibility_<resolution>``, ``context_day``, ``context_state`` and
``products``. Ten-second epoch tables are in ``epochs/``; ``products`` says
where, and :func:`read_epoch_table` reads them.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import secrets
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cortex2_engine.accelerometer.features import FEATURE_CODE_VERSION
from cortex2_engine.accelerometer.pipeline import CODE_VERSION
from cortex2_engine.accelerometer.quality import QUALITY_CODE_VERSION
from cortex2_engine.accelerometer.study import memory as budget
from cortex2_engine.accelerometer.study.episode import (
    AccEpisodeRunner,
    stage_code,
)
from cortex2_engine.accelerometer.study.ingest import (
    STREAM,
    AccelerometerExportAdapter,
    ExportFile,
    InventoryError,
    RawAccess,
    RawReadNotAllowed,
    SourceReadError,
    build_accelerometer_manifest,
    can_hold_rows,
    export_order_key,
    stale_sources,
)
from cortex2_engine.accelerometer.study.memory import (
    MIB,
    BlockTooLargeError,
    MemoryBudgetError,
    MemoryGuard,
    PeakSampler,
    episode_bytes,
    peak_rss_bytes,
)
from cortex2_engine.accelerometer.study.profile import (
    AccStudy,
    TimeSettings,
    load_accelerometer_study,
)
from cortex2_engine.accelerometer.study.replay import REPLAY_VERSION
from cortex2_engine.accelerometer.study.tables import (
    STUDY_CODE_VERSION,
    STUDY_SCHEMA_VERSION,
    AccProductStore,
    belongs_to,
    conform,
    empty_table,
    read_study_table,
    stack,
    study_schema,
    write_study_parts,
    write_study_table,
)
from cortex2_engine.accelerometer.study.windows import load_supplied_windows
from cortex2_engine.accelerometer.tables import (
    METADATA_KEY,
    RUN_ID_ATTR,
    config_hash,
)
from cortex2_engine.adapters.mindlamp import MindLAMPAdapter
from cortex2_engine.adapters.mindlamp_manifest import STREAMS, source_id_from_filename
from cortex2_engine.canonical.episodes import DAY_MS, build_episodes_from_windows
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.canonical.storage import sha256_file
from cortex2_engine.io.products import digest, write_atomic
from cortex2_engine.windows.local_time import LocalClock

_EPOCH_TABLES = ("quality_epoch", "features_epoch", "eligibility_epoch")
_STAGES = ("ingest", "quality", "features", "context", "windows", "eligibility")
#: Errors whose text is written to ``status``: they hold no path or identifier.
_PLAIN_ERRORS = (
    RawReadNotAllowed,
    SourceReadError,
    BlockTooLargeError,
    MemoryBudgetError,
)
#: Kept free for the parent while workers run.
PARENT_RESERVE_BYTES = 64 * MIB
#: Complete studies kept: the published one and the one before it, for readers
#: that opened it before the switch.
KEEP_GENERATIONS = 2


def study_episodes(windows: pd.DataFrame, study: AccStudy) -> pd.DataFrame:
    """Turns the study window table into episodes.

    With ``study_dates: local_days`` the start and end are local study days:
    the episode runs from ``day_start`` on the start date to ``day_start`` on
    the day after the end date (or on the end date when it is not inclusive).
    With ``utc`` they are UTC dates, as ``build_episodes_from_windows`` reads
    them.
    """
    config, time = study.study.windows, study.profile.time
    common = {
        "study_id": study.study.name,
        "participant_id_column": config.participant_id_column,
        "source_participant_id_column": config.sensor_id_column,
        "start_column": config.start_column,
        "end_column": config.end_column,
        "source_platform": "mindlamp",
    }
    if time.study_dates == "utc":
        return build_episodes_from_windows(
            windows, inclusive_end_date=time.end_date_inclusive, **common
        )
    local = windows.copy()
    for column, extra in (
        (config.start_column, 0),
        (config.end_column, int(time.end_date_inclusive)),
    ):
        dates = pd.to_datetime(local[column], errors="raise")
        if (
            getattr(dates.dt, "tz", None) is not None
            or (dates != dates.dt.normalize()).any()
        ):
            raise ValueError(
                f"{column} must hold plain dates when study_dates is local_days. "
                "Use study_dates: utc for instants."
            )
        dates = dates + pd.Timedelta(days=extra)
        local[column] = [_local_day_start(d, time) for d in dates]
    return build_episodes_from_windows(local, inclusive_end_date=False, **common)


def _local_day_start(date: pd.Timestamp, time: TimeSettings) -> pd.Timestamp:
    at = int(date.value // 1_000_000)
    clock = LocalClock(at, at + DAY_MS, time.timezone)
    start = int(clock.day_bounds([np.datetime64(at, "ms")], time.day_start)[0])
    return pd.Timestamp(start, unit="ms", tz="UTC")


class _CountingScreenAdapter(MindLAMPAdapter):
    """The shared adapter, counting each screen file as it is handed out."""

    n_files_opened = 0

    def _paths(self, *args, **kwargs):
        for path in super()._paths(*args, **kwargs):
            self.n_files_opened += 1
            yield path


class ScreenSource:
    """Screen events of an episode through the shared mindLAMP adapter.

    The canonical events are ``screen_on``, ``screen_off``, ``lock``,
    ``unlock`` and ``unknown``. Nothing is inferred here.
    """

    def __init__(
        self, study: AccStudy, episodes: pd.DataFrame, *, allow_reads: bool = True
    ):
        stream = study.study.streams["screen"]
        self.folder = Path(stream.path)
        self.pattern = stream.filename_pattern
        self.study_id = study.study.name
        self.episodes = episodes
        self.allow_reads = allow_reads
        self.n_files_opened = 0

    def _files(self, source_id: str) -> list[Path]:
        prefix = STREAMS["screen"]["prefix"]
        return [
            path
            for path in sorted(self.folder.glob(self.pattern))
            if source_id_from_filename(path, prefix) == str(source_id)
        ]

    def fingerprint(self, source_id: str) -> str:
        """Names, sizes and versions of the files. Opens none."""
        return digest(
            [
                [digest(str(path)), path.stat().st_size, path.stat().st_mtime_ns]
                for path in self._files(source_id)
            ]
        )

    def events(self, episode_id: str) -> pd.DataFrame:
        if not self.allow_reads:
            raise RawReadNotAllowed("This run may not read the screen stream.")
        if self.folder.name != STREAMS["screen"]["folder"]:
            raise ValueError("The screen folder must be named 'screen'.")
        adapter = _CountingScreenAdapter(
            study_id=self.study_id, passive_root=self.folder.parent
        )
        reader = EpisodeReader(adapter, self.episodes)
        try:
            chunks = [
                chunk[["timestamp_ms", "event"]]
                for chunk in reader.iter_stream("screen", episode_id=episode_id)
            ]
        finally:
            self.n_files_opened += adapter.n_files_opened
        if not chunks:
            return pd.DataFrame(
                {
                    "timestamp_ms": pd.Series(dtype="int64"),
                    "event": pd.Series(dtype=object),
                }
            )
        events = pd.concat(chunks, ignore_index=True)
        events["timestamp_ms"] = events["timestamp_ms"].astype("int64")
        return events


def _export_files(study: AccStudy, source_ids) -> list[ExportFile]:
    """Export files of the wanted sources with the priority of their folder."""
    wanted, prefix = {str(s) for s in source_ids}, STREAMS[STREAM]["prefix"]
    return [
        ExportFile(
            path,
            priority=priority,
            may_lack_axes=export_order_key(path) in root.exports_without_axes,
        )
        for priority, root in enumerate(study.sources)
        for path in sorted(root.path.glob(root.filename_pattern))
        if source_id_from_filename(path, prefix) in wanted
    ]


class AccStudyRun:
    """Everything one process needs to run episodes of a study.

    Args:
        study: The study.
        eligibility_only: Open no source file: the saved inventory is used as
            it is, and a source that no longer matches it is refused.
        manifest: An inventory made by the parent process; none is built then.
        memory: Guard of this process.
    """

    def __init__(
        self,
        study: AccStudy,
        *,
        eligibility_only: bool = False,
        manifest: pd.DataFrame | None = None,
        memory: MemoryGuard | None = None,
    ):
        self.study = study
        profile = study.profile
        self.memory = memory or budget.guard_for(profile.computation)
        self.root = Path(study.study.output_dir) / "accelerometer" / profile.profile
        windows = pd.read_csv(study.study.windows.path, dtype=str)
        self.episodes = study_episodes(windows, study)
        if not study.sources:
            raise ValueError("The study file names no accelerometer stream.")
        self.access = RawAccess(allow_reads=not eligibility_only)
        #: Source identity -> why its saved inventory cannot be used.
        self.refused: dict[str, str] = {}
        if manifest is None:
            manifest = self._inventory(eligibility_only)
        self.manifest = manifest
        self.adapter = AccelerometerExportAdapter(
            study_id=study.study.name,
            records=self.manifest,
            settings=profile.ingestion,
            access=self.access,
        )
        self.reader = EpisodeReader(self.adapter, self.episodes)
        self.screen = None
        if profile.context is not None and "screen" in study.study.streams:
            self.screen = ScreenSource(
                study, self.episodes, allow_reads=not eligibility_only
            )
        supplied = (
            load_supplied_windows(study.analysis_windows)
            if study.analysis_windows is not None
            else None
        )
        intervals = (
            pd.read_csv(study.source_intervals)
            if study.source_intervals is not None
            else None
        )
        self.runner = AccEpisodeRunner(
            self.reader,
            profile,
            AccProductStore(self.root / "products"),
            screen=self.screen,
            supplied_windows=supplied,
            source_intervals=intervals,
            memory=self.memory,
        )

    def _inventory(self, eligibility_only: bool) -> pd.DataFrame:
        """The inventory: refreshed, or the saved one checked by metadata."""
        path = self.root / "inventory" / "source_files.parquet"
        wanted = set(self.episodes["source_participant_id"].astype(str))
        saved = pd.read_parquet(path) if path.exists() else None
        files = _export_files(self.study, wanted)
        if not eligibility_only:
            manifest = build_accelerometer_manifest(
                files, wanted, saved, access=self.access, memory=self.memory
            )
            write_atomic(path, lambda to: manifest.to_parquet(to, index=False))
            return manifest
        if saved is None:
            self.refused = dict.fromkeys(
                wanted,
                "No saved inventory: run the study once without eligibility_only.",
            )
            return build_accelerometer_manifest([])
        self.refused = {
            source: f"The saved inventory is stale: {why}. Run the study without "
            "eligibility_only."
            for source, why in stale_sources(files, wanted, saved).items()
        }
        return saved

    def keys(self, episode_id: str) -> dict[str, str]:
        episode = self.reader.episode(episode_id)
        return {
            "study_id": self.study.study.name,
            "participant_id": str(episode["participant_id"]),
            "episode_id": str(episode["episode_id"]),
        }

    def estimate(self, episode_id: str, n_measures: int) -> int:
        """Most memory a worker should need for one episode.

        Rows are bounded by the listed files that overlap the episode.
        """
        episode = self.reader.episode(episode_id)
        lo, hi = int(episode["start_ms"]), int(episode["end_ms"])
        records = self.adapter.source_records(str(episode["source_participant_id"]))
        n_rows = sum(
            int(r["n_rows"])
            for r in records.to_dict("records")
            if can_hold_rows(r, lo, hi)
        )
        return episode_bytes(n_rows, hi - lo, n_measures)

    def run_one(
        self, episode_id: str, measures, folder: Path, fail_fast: bool = False
    ) -> dict:
        """Runs one episode and writes its derived tables under ``folder``.

        Returns a small summary only, so no table waits in memory for the
        study's end. Opened files are counted on every way out.
        """
        episode = self.reader.episode(episode_id)
        opened = self.access.n_reads
        screens = self.screen.n_files_opened if self.screen is not None else 0
        out = {"skipped": [], "products": []}
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        try:
            refused = self.refused.get(str(episode["source_participant_id"]))
            if refused is not None:
                raise InventoryError(refused)
            result = self.runner.run(episode_id, measures)
            status = dict(result.status)
            out["skipped"] = status.pop("eligibility_skipped")
            for name, table in result.tables.items():
                if name not in _EPOCH_TABLES:
                    write_study_table(
                        table,
                        folder / f"{name}.parquet",
                        name,
                        {"run_id": table.attrs.get(RUN_ID_ATTR), "stage": "episode"},
                    )
            out["products"] = self._link_epochs(episode, result, folder)
        except Exception as error:
            if fail_fast:
                raise
            status = failed_status(
                self.keys(episode_id),
                self.study.profile.requested_measures(measures),
                error,
                self.memory.stop_reason
                if isinstance(error, (MemoryBudgetError, BlockTooLargeError))
                else None,
            )
        status["n_files_opened"] = self.access.n_reads - opened
        status["raw_read"] = status["n_files_opened"] > 0
        if self.screen is not None:
            status["n_screen_files_opened"] = self.screen.n_files_opened - screens
        out["status"] = status
        out["peak_rss"] = peak_rss_bytes()
        return out

    def _link_epochs(self, episode, result, folder: Path) -> list[dict]:
        """Puts the epoch files of one episode beside its tables.

        A hard link keeps the bytes a study was published with, whatever a
        later run does to the product store. A copy is made where the file
        system has no links.
        """
        rows = []
        for table, member, source in result.products:
            source = source / f"{table}.parquet"
            name = f"{table}.{digest(member)[:16]}.parquet"
            try:
                os.link(source, folder / name)
            except OSError:
                shutil.copyfile(source, folder / name)
            rows.append(
                {
                    **result.keys,
                    "episode_start_ms": int(episode["start_ms"]),
                    "episode_end_ms": int(episode["end_ms"]),
                    "identity": result.unit,
                    "table": table,
                    "member": member,
                    "path": name,
                    "rows": pq.ParquetFile(folder / name).metadata.num_rows,
                    "sha256": sha256_file(folder / name),
                }
            )
        return rows


def failed_status(keys: dict, measures, error: BaseException, stop_reason) -> dict:
    """The status row of an episode that was not completed."""
    return {
        **keys,
        "processing_state": "failed",
        "source_state": None,
        "n_devices": None,
        "measures": "+".join(measures),
        "raw_read": False,
        "raw_read_reason": None,
        "n_files_opened": 0,
        "n_screen_files_opened": 0,
        **{f"stage_{s}": None for s in _STAGES},
        "run_id": None,
        "stop_reason": stop_reason,
        "error_type": type(error).__name__,
        "error": str(error) if isinstance(error, _PLAIN_ERRORS) else None,
    }


# Workers --------------------------------------------------------------------------


class WorkerStoppedError(RuntimeError):
    """A worker process ended without an answer."""


def _worker(connection, job: dict) -> None:
    """Runs one episode in a process of its own and sends a small summary.

    One process per episode returns all of its memory when it ends. A breach
    of the grant goes to the parent with the answer.
    """
    guard = MemoryGuard(job["grant"])
    run = AccStudyRun(
        load_accelerometer_study(job["config"]),
        eligibility_only=job["eligibility_only"],
        manifest=job["manifest"],
        memory=guard,
    )
    run.refused = job["refused"]
    with PeakSampler(guard):
        out = run.run_one(job["episode_id"], job["measures"], job["folder"])
    connection.send({**out, "peak_tree": guard.peak_bytes, "breach": guard.breach})
    connection.close()


def _run_workers(
    run: AccStudyRun,
    config: Path,
    ids: list[str],
    measures,
    folders,
    workers: int,
    done: list[dict],
) -> dict:
    """Runs episodes in worker processes inside one shared memory budget.

    The answers are added to ``done`` on every way out, in the order of
    ``ids``. Returns facts about the scheduling.

    Each worker gets a grant: the most memory it and its children may use. An
    episode starts only when its grant fits beside the parent and the grants
    already out; otherwise it waits. An episode whose estimate is larger than
    the budget runs alone with all that is left, and stops itself before a
    block that does not fit.

    A grant is an estimate. A worker that is refused a step, or is measured
    above its grant while the whole still fits the budget, runs once more
    alone. A worker measured above what the budget leaves it ends the run, as
    does the process tree above the budget.
    """
    guard, n_measures = run.memory, len(run.study.profile.requested_measures(measures))
    context = multiprocessing.get_context("spawn")
    need = {i: run.estimate(i, n_measures) for i in ids}
    waiting, alone = list(ids), []
    running: dict[Any, dict] = {}
    results: dict[str, dict] = {}
    facts = {"max_workers_at_once": 0, "n_waits_for_memory": 0, "n_rerun_alone": 0}

    def parent_bytes() -> int:
        """The parent on its own."""
        return guard.sample() - sum(
            budget.tree_rss_bytes(j["process"].pid)
            for j in running.values()
            if j["process"].is_alive()
        )

    def available() -> int:
        """Room for grants: the limit less the parent on its own."""
        return (
            guard.limit_bytes
            - parent_bytes()
            - PARENT_RESERVE_BYTES
            - sum(j["grant"] for j in running.values())
        )

    def start(episode_id: str, grant: int, whole: bool) -> None:
        guard.check("starting a worker")
        receiver, sender = context.Pipe(duplex=False)
        job = {
            "config": str(config),
            "eligibility_only": not run.access.allow_reads,
            "manifest": run.manifest,
            "refused": run.refused,
            "episode_id": episode_id,
            "measures": measures,
            "folder": folders[episode_id],
            "grant": int(grant),
        }
        process = context.Process(target=_worker, args=(sender, job), daemon=True)
        process.start()
        sender.close()
        running[receiver] = {
            "id": episode_id,
            "process": process,
            "grant": int(grant),
            "whole": whole,
        }
        facts["max_workers_at_once"] = max(facts["max_workers_at_once"], len(running))

    def fail(episode_id: str, error: Exception, reason: str | None) -> None:
        names = run.study.profile.requested_measures(measures)
        results[episode_id] = {
            "status": failed_status(run.keys(episode_id), names, error, reason),
            "skipped": [],
            "products": [],
            "peak_rss": 0,
        }

    try:
        while waiting or alone or running:
            while waiting and len(running) < workers:
                room = available()
                episode_id = waiting[0]
                if need[episode_id] <= room:
                    start(waiting.pop(0), need[episode_id], False)
                elif running:
                    facts["n_waits_for_memory"] += 1
                    break
                else:
                    alone.append(waiting.pop(0))
                    break
            if alone and not running:
                room, episode_id = available(), alone.pop(0)
                if room < budget.WORKER_BASE_BYTES:
                    guard.stop_reason = "starting a worker"
                    fail(
                        episode_id,
                        MemoryBudgetError(
                            "No worker can start inside the memory limit of "
                            f"{guard.limit_bytes / MIB:.0f} MiB."
                        ),
                        guard.stop_reason,
                    )
                    continue
                start(episode_id, room, True)
            for receiver in wait(list(running), timeout=PeakSampler.INTERVAL_S):
                job = running.pop(receiver)
                try:
                    answer = receiver.recv()
                except EOFError:
                    answer = None
                receiver.close()
                job["process"].join()
                if answer is None:
                    fail(job["id"], WorkerStoppedError("worker"), None)
                    continue
                before = results.get(job["id"])
                if before is not None:  # What the first try opened counts too.
                    for name in ("n_files_opened", "n_screen_files_opened"):
                        answer["status"][name] += before["status"][name]
                    answer["status"]["raw_read"] = (
                        answer["status"]["n_files_opened"] > 0
                    )
                results[job["id"]] = answer
                peak, breach = answer["peak_tree"], answer["breach"]
                ends_run = breach is not None and (
                    job["whole"] or peak + parent_bytes() > guard.limit_bytes
                )
                if ends_run:
                    guard.record(
                        breach.measured_bytes,
                        limit_bytes=breach.limit_bytes,
                        stage=breach.stage,
                    )
                guard.record(peak)
                if ends_run:
                    break
                refused = answer["status"]["error_type"] == "MemoryBudgetError"
                if (breach is not None or refused) and not job["whole"]:
                    # The estimate was too low: once more, with all the room.
                    facts["n_rerun_alone"] += 1
                    alone.append(job["id"])
            guard.check("running workers")
    finally:
        done.extend(results[i] for i in ids if i in results)
        for job in running.values():
            job["process"].terminate()
        for job in running.values():
            job["process"].join()
    return facts


# Attempts and publication ---------------------------------------------------------


class _Attempt:
    """One run's own folder and its diagnostics."""

    def __init__(self, root: Path, facts: dict):
        self.root = root
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.id = f"{stamp}-{os.getpid()}-{secrets.token_hex(3)}"
        self.folder = root / "attempts" / self.id
        self.parts = self.folder / ".parts"
        self.record = {"attempt": self.id, "state": "running", **facts}
        self.parts.mkdir(parents=True)
        self.note()

    def note(self, **facts) -> None:
        """Saves what is known now. It holds no identifier and no path."""
        self.record.update(facts)
        write_atomic(
            self.root / "attempts" / f"{self.id}.json",
            lambda path: path.write_text(json.dumps(self.record, indent=2) + "\n"),
        )

    def publish(self) -> None:
        """Makes this attempt the published study, in one rename."""
        target = self.root / "generations" / self.id
        target.parent.mkdir(exist_ok=True)
        os.replace(self.folder, target)
        self.folder = target
        _point(self.root / "published", f"generations/{self.id}")
        for name in ("tables", "run.json"):
            link = self.root / name
            if link.exists() and not link.is_symlink():
                # Tables of a version without generations: set aside, kept.
                legacy = self.root / "legacy"
                legacy.mkdir(exist_ok=True)
                os.replace(link, legacy / f"{self.id}.{name}")
            if not link.is_symlink():
                _point(link, f"published/{name}")
        old = sorted(
            (g for g in target.parent.iterdir() if g.name != self.id),
            key=lambda g: g.stat().st_mtime_ns,
        )
        for generation in old[: max(len(old) - (KEEP_GENERATIONS - 1), 0)]:
            shutil.rmtree(generation, ignore_errors=True)


def _point(link: Path, target: str) -> None:
    """Points a relative link somewhere else in one step."""
    building = link.with_name(f".{link.name}.{os.getpid()}.link")
    building.unlink(missing_ok=True)
    os.symlink(target, building)
    os.replace(building, link)


def _saved_parts(
    folders: list[Path], name: str, study_run_id: str | None, guard: MemoryGuard
) -> Iterator[pd.DataFrame]:
    """One episode's part of a study table after the other."""
    for folder in folders:
        path = folder / f"{name}.parquet"
        if not path.exists():
            continue
        n_rows = pq.ParquetFile(path).metadata.num_rows
        guard.require(n_rows * budget.BYTES_PER_TABLE_ROW, "joining study tables")
        yield read_study_table(path)[0]


def _write_tables(attempt, results, folders, footer, guard) -> dict[str, dict]:
    """Joins the episode parts into study tables and moves the epoch files."""
    tables = attempt.folder / "tables"
    tables.mkdir()
    done = [
        folder
        for result, folder in zip(results, folders, strict=True)
        if result["status"]["processing_state"] == "complete"
    ]
    run_id = footer["run_id"]
    index = []
    for i, result in enumerate(results):
        for row in result["products"]:
            place = Path("epochs") / f"{i:05d}" / row["path"]
            (attempt.folder / place).parent.mkdir(parents=True, exist_ok=True)
            os.replace(folders[i] / row["path"], attempt.folder / place)
            index.append({**row, "path": str(place)})
    names = sorted({p.stem for folder in done for p in folder.glob("*.parquet")})
    statuses = pd.DataFrame([r["status"] for r in results])
    whole = {
        "status": conform(statuses, "status") if results else empty_table("status"),
        "products": conform(
            pd.DataFrame(index, columns=list(study_schema("products")["required"])),
            "products",
        ),
    }
    written = {}
    for name in ("status", *names, "products"):
        guard.check("writing study tables")
        parts = (
            iter([whole[name]])
            if name in whole
            else _saved_parts(done, name, run_id, guard)
        )
        path = tables / f"{name}.parquet"
        n_rows = write_study_parts(parts, path, name, footer)
        written[name] = {"rows": n_rows, "sha256": sha256_file(path)}
    shutil.rmtree(attempt.parts)
    return written


def _check_generation(
    folder: Path, written: dict, ids: list[str], measures, guard: MemoryGuard
) -> None:
    """A study is published only when it is whole and reads back."""
    for name, facts in written.items():
        guard.check("checking the study")
        path = folder / "tables" / f"{name}.parquet"
        meta = pq.ParquetFile(path).metadata
        footer = json.loads(meta.metadata[METADATA_KEY])
        if (
            sha256_file(path) != facts["sha256"]
            or meta.num_rows != facts["rows"]
            or footer["table"] != study_schema(name)["name"]
        ):
            raise RuntimeError(f"The study table {name} does not read back.")
    status, _ = read_study_table(folder / "tables" / "status.parquet")
    products, _ = read_study_table(folder / "tables" / "products.parquet")
    if list(status["episode_id"].astype(str)) != ids:
        raise RuntimeError("The study tables do not hold every episode once.")
    want = {("quality_epoch", "quality"), *(("features_epoch", m) for m in measures)}
    have: dict[str, set] = {}
    for row in products.astype(object).to_dict("records"):
        guard.check("checking the study")
        path = folder / row["path"]
        if not path.exists() or sha256_file(path) != row["sha256"]:
            raise RuntimeError("A referenced epoch table is missing or changed.")
        have.setdefault(str(row["episode_id"]), set()).add(
            (row["table"], row["member"])
        )
    if any(not want <= have.get(i, set()) for i in ids):
        raise RuntimeError("An episode lacks a referenced epoch table.")


def read_epoch_table(
    root: str | Path, table: str, *, member: str | None = None
) -> pd.DataFrame:
    """Reads the epoch tables of a published study or of one attempt.

    Args:
        root: ``<output_dir>/accelerometer/<profile>``, or the ``root`` a run
            returned.
        table: ``quality_epoch``, ``features_epoch`` or ``eligibility_epoch``.
        member: A measure id, or ``<rule set>:<target>``, to read only that.

    Raises:
        ValueError: Nothing matches, or a file is not the one that was
            indexed for its study, participant and episode.
    """
    # The link is followed once, so one generation is read throughout.
    folder = (Path(root) / "tables").resolve().parent
    products, _ = read_study_table(folder / "tables" / "products.parquet")
    wanted = products[products["table"] == table]
    if member is not None:
        wanted = wanted[wanted["member"] == member]
    frames = []
    for row in wanted.astype(object).to_dict("records"):
        path = folder / row["path"]
        if sha256_file(path) != row["sha256"]:
            raise ValueError("An epoch table is not the one that was indexed.")
        frame = read_study_table(path)[0]
        keys = {k: row[k] for k in ("study_id", "participant_id", "episode_id")}
        if len(frame) != row["rows"] or not belongs_to(frame, keys):
            raise ValueError("An epoch table holds rows of another identity.")
        frames.append(frame)
    if not frames:
        raise ValueError(f"No saved {table} table matches.")
    return stack(frames, table)


def run_accelerometer_study(
    config: str | Path,
    *,
    measures=None,
    eligibility_only: bool = False,
    episodes: list[str] | None = None,
    fail_fast: bool = False,
) -> dict:
    """Runs the accelerometer workflow for a study.

    Args:
        config: Study file with an ``accelerometer`` section or profile path.
        measures: One measure id, a list, or None for the profile's measures
            (the four reporting measures by default).
        eligibility_only: Open no source file at all, scans and screen data
            included. Stored stages are reused and eligibility is recomputed
            from saved summaries. An episode fails with ``InventoryError``
            when the saved inventory is missing or stale, and with
            ``RawReadNotAllowed`` when a stage would need rows.
        episodes: Episode ids to run; all by default.
        fail_fast: Raise the first episode error instead of recording it.

    Returns:
        The run summary, plus ``root``: the study folder when this run was
        published, else the folder of this attempt. Both have ``tables/`` and
        ``run.json``. A run is published when it covers the whole study with
        the profile's measures and every episode is complete. ``study_root``
        always is the study folder, with the last published study.

    Raises:
        MemoryBreachError: The process tree was measured above the memory
            limit, however briefly. The attempt has failed and nothing is
            published. A step refused in advance fails its episode only.
    """
    config = Path(config).resolve()
    study = load_accelerometer_study(config)
    profile = study.profile
    requested = profile.requested_measures(measures)
    guard = budget.guard_for(profile.computation)
    root = Path(study.study.output_dir) / "accelerometer" / profile.profile
    attempt = _Attempt(
        root,
        {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "eligibility_only": eligibility_only,
            "measures": list(requested),
            "published": False,
        },
    )
    started = time.monotonic()
    state: dict[str, Any] = {"run": None, "results": []}
    try:
        with PeakSampler(guard):
            summary = _run_attempt(
                attempt,
                state,
                study,
                config,
                guard,
                measures,
                requested,
                eligibility_only,
                episodes,
                fail_fast,
            )
    except BaseException as error:
        shutil.rmtree(attempt.parts, ignore_errors=True)
        attempt.note(
            state="failed" if isinstance(error, Exception) else "interrupted",
            error_type=type(error).__name__,
            error=str(error) if isinstance(error, _PLAIN_ERRORS) else None,
            raw_access=_raw_access(state["run"], state["results"]),
            memory=_memory(guard, state["results"], profile),
            seconds=round(time.monotonic() - started, 1),
        )
        raise
    memory = _memory(guard, state["results"], profile, summary["memory"])
    attempt.note(
        **{k: v for k, v in summary.items() if k not in ("tables", "memory")},
        memory=memory,
        state="published" if summary["published"] else "not_published",
        seconds=round(time.monotonic() - started, 1),
    )
    where = root if summary["published"] else attempt.folder
    return {
        **summary,
        "memory": memory,
        "root": str(where),
        "study_root": str(root),
    }


def _raw_access(run: AccStudyRun | None, results: list[dict]) -> dict[str, int]:
    """Source files opened so far, by purpose, in every process."""

    def total(name: str) -> int:
        return int(sum(r["status"][name] for r in results))

    scans = 0 if run is None else run.access.n_scans
    out = {
        "inventory_scans": scans,
        "accelerometer_files_opened": total("n_files_opened"),
        "screen_files_opened": total("n_screen_files_opened"),
    }
    # An error raised at once leaves no result; the counter still knows.
    if run is not None:
        out["accelerometer_files_opened"] = max(
            out["accelerometer_files_opened"], run.access.n_reads
        )
        if run.screen is not None:
            out["screen_files_opened"] = max(
                out["screen_files_opened"], run.screen.n_files_opened
            )
    out["total"] = sum(out.values())
    return out


def _memory(guard: MemoryGuard, results, profile, more: dict | None = None) -> dict:
    reasons = [r["status"]["stop_reason"] for r in results]
    return {
        **(more or {}),
        "physical_bytes": budget.physical_memory_bytes(),
        "memory_fraction": profile.computation.memory_fraction,
        "budget_bytes": guard.limit_bytes,
        # Parent, workers and their children together, sampled during the run.
        "peak_aggregate_rss_bytes": guard.peak_bytes,
        "peak_rss_bytes_per_process": int(max([r["peak_rss"] for r in results] or [0])),
        "sampling_interval_s": PeakSampler.INTERVAL_S,
        "stop_reason": guard.stop_reason or next((r for r in reasons if r), None),
        # The first reading above the limit; such an attempt is never published.
        "breach": None if guard.breach is None else asdict(guard.breach),
    }


def _run_attempt(
    attempt,
    state,
    study,
    config,
    guard,
    measures,
    requested,
    eligibility_only,
    episodes,
    fail_fast,
) -> dict:
    """Processes the episodes, writes the attempt and publishes a whole study."""
    profile = study.profile
    run = state["run"] = AccStudyRun(
        study, eligibility_only=eligibility_only, memory=guard
    )
    every = list(run.episodes["episode_id"].astype(str))
    ids = every
    if episodes is not None:
        unknown = sorted(set(episodes) - set(every))
        if unknown:
            raise KeyError(f"{len(unknown)} requested episodes are not in the study.")
        ids = [i for i in every if i in set(episodes)]
    folders = {i: attempt.parts / f"{n:05d}" for n, i in enumerate(ids)}
    workers = min(profile.computation.workers, max(len(ids), 1))
    facts: dict[str, Any] = {}
    results = state["results"]
    if workers > 1 and not fail_fast:
        facts = _run_workers(run, config, ids, measures, folders, workers, results)
    else:
        for i in ids:
            results.append(run.run_one(i, measures, folders[i], fail_fast))
            guard.check("the next episode")

    statuses = [r["status"] for r in results]
    run_ids = sorted(s["run_id"] for s in statuses if s["run_id"])
    study_run_id = config_hash({"episodes": run_ids}) if run_ids else None
    footer = {
        "run_id": study_run_id,
        "stage": "study",
        "study_code_version": STUDY_CODE_VERSION,
        "profile": profile.profile,
        "profile_version": profile.profile_version,
    }
    written = _write_tables(attempt, results, [folders[i] for i in ids], footer, guard)

    def count(name: str) -> dict:
        values = pd.Series([s[name] for s in statuses], dtype=object)
        return {str(k): int(v) for k, v in values.value_counts(dropna=False).items()}

    not_published = []
    if any(s["processing_state"] != "complete" for s in statuses):
        not_published.append("not every episode is complete")
    if ids != every:
        not_published.append("the run covers a part of the episodes")
    if not set(profile.requested_measures()) <= set(requested):
        not_published.append("the run covers a part of the profile's measures")
    access = _raw_access(run, results)
    summary = {
        "sensor": STREAM,
        "profile": profile.profile,
        "profile_version": profile.profile_version,
        "settings_hash": digest(profile.model_dump()),
        "measures": list(requested),
        "eligibility_only": eligibility_only,
        "attempt": attempt.id,
        "published": not not_published,
        "not_published_because": not_published,
        "study_run_id": study_run_id,
        "created_utc": attempt.record["created_utc"],
        "n_episodes": len(statuses),
        "processing_state": count("processing_state"),
        "source_state": count("source_state"),
        "n_raw_reads": int(sum(bool(s["raw_read"]) for s in statuses)),
        "raw_read_reason": count("raw_read_reason"),
        "n_files_opened": access["accelerometer_files_opened"],
        "raw_access": access,
        "stages": {s: count(f"stage_{s}") for s in _STAGES},
        "eligibility_rule_sets_skipped": sorted(
            {n for r in results for n in r["skipped"]}
        ),
        "errors": count("error_type"),
        "code": {
            "preprocess": CODE_VERSION,
            "quality": QUALITY_CODE_VERSION,
            "features": FEATURE_CODE_VERSION,
            "replay": REPLAY_VERSION,
            "study": STUDY_CODE_VERSION,
            "study_schema": STUDY_SCHEMA_VERSION,
            "stage_code": stage_code(),
        },
        "memory": None,
        "tables": written,
    }
    if summary["published"]:
        _check_generation(attempt.folder, written, ids, requested, guard)
    # The last check and the switch are one step for the sampler: a breach is
    # known before it, or was not measured during this attempt.
    with guard.deciding("publishing the study"):
        more = {"workers": workers, **facts}
        summary["memory"] = _memory(guard, results, profile, more)
        (attempt.folder / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
        if summary["published"]:
            attempt.publish()
    return summary
