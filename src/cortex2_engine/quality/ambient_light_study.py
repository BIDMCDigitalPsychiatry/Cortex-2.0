"""The ambient light study runner.

Layout under ``<output_dir>/ambient_light_observed/<profile>/``::

    inventory/source_files.parquet   file bounds, state and read order
    products/<stage>/<unit>/         saved stages, one folder per episode
    attempts/<id>.json               what an attempt did and why it stopped
    attempts/<id>/                   output of an attempt that is not published
    generations/<id>/                a complete study: tables/, links/, run.json
    published -> generations/<id>    the last complete study
    tables, links, run.json          -> published/...

An attempt becomes the published study only when every episode of the study is
complete and every file passes a check; one rename switches all of it together
(``io/publication.py``). A failed, interrupted or partial attempt never touches
the published study.

Results of the former workflow, which credited readings with time, are under
``<output_dir>/ambient_light/``. They are neither read nor changed.

Study tables are read, checked and linked before the inventory, so an invalid one
stops the run before any sensor file is opened. Workers get the result.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from cortex2_engine.adapters.mindlamp_ambient_light import (
    BYTES_PER_CHUNK_ROW,
    PLATFORM,
    PREFIX,
    STREAM,
    AmbientLightExportAdapter,
    build_light_manifest,
    stale_sources,
)
from cortex2_engine.adapters.mindlamp_manifest import source_id_from_filename
from cortex2_engine.adapters.mindlamp_screen import ScreenSource
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.config import (
    StudyConfig,
    load_ambient_light_profile,
    load_study_config,
)
from cortex2_engine.execution.memory import (
    MemoryBudgetError,
    MemoryGuard,
    MemoryMeasurementError,
    PeakSampler,
    peak_rss_bytes,
    physical_memory_bytes,
    tree_rss_bytes,
)
from cortex2_engine.execution.workers import PARENT_RESERVE_BYTES, run_in_workers
from cortex2_engine.io import study_inputs as shared_inputs
from cortex2_engine.io.products import digest, write_atomic
from cortex2_engine.io.publication import (
    Attempt,
    UnsafeMigrationError,
    check_files,
    file_facts,
)
from cortex2_engine.io.source_files import (
    InventoryError,
    RawAccess,
    RawReadNotAllowed,
    SourceReadError,
    can_hold_rows,
)
from cortex2_engine.io.study_inputs import StudyInputs
from cortex2_engine.io.study_tables import StudyInputError, read_input_table
from cortex2_engine.quality.ambient_light_config import (
    MIGRATION,
    AmbientLightConfig,
    RetiredSettingsError,
    refuse_retired,
)
from cortex2_engine.quality.ambient_light_ingest import device_bytes
from cortex2_engine.quality.ambient_light_pipeline import (
    STAGES,
    EpisodeRunner,
    guard_for,
    link_inputs,
    stage_code,
)
from cortex2_engine.quality.ambient_light_preprocessing import BYTES_PER_WAITING_ROW
from cortex2_engine.quality.ambient_light_tables import (
    BYTES_PER_TABLE_ROW,
    CODE_VERSION,
    METADATA_KEY,
    OUTPUT_FOLDER,
    SCHEMA_VERSION,
    LightProductStore,
    conform,
    light_schema,
    read_table,
    write_parts,
)

#: Complete studies kept: the published one and the one before it.
KEEP_GENERATIONS = 2
#: A worker process before it holds any data.
WORKER_BASE_BYTES = 256 * 1024**2
#: Bytes per source row for its possible bout and run of zeros: a row of about 28
#: bytes in two saved tables, and the copies that the windows make of them.
BYTES_PER_POSSIBLE_RUN = 224
#: Errors whose text is written to ``status``: they hold no path or identifier.
_PLAIN_ERRORS = (
    RawReadNotAllowed,
    SourceReadError,
    StudyInputError,
    RetiredSettingsError,
    MemoryBudgetError,
    MemoryMeasurementError,
    MemoryError,
    UnsafeMigrationError,
)
_MEMORY_ERRORS = (MemoryBudgetError, MemoryMeasurementError)


class UnknownEpisodeError(StudyInputError, KeyError):
    """A requested episode that the study does not have."""

    # KeyError would show the text in quotation marks.
    __str__ = Exception.__str__


def light_settings(config: StudyConfig) -> AmbientLightConfig:
    """The light settings of a study: its section, or the profile it names.

    Raises:
        ValueError: The study has no light section, or it is invalid.
        RetiredSettingsError: The study uses a setting that was replaced.
    """
    if config.source_ownership is not None:
        raise RetiredSettingsError(
            "source_ownership is retired. Name whose a period is with enrollment_id "
            "in the study window table, or with episode_links, and the time a source "
            f"covers with source_intervals. See {MIGRATION}."
        )
    section = config.ambient_light
    if section is None:
        raise ValueError("The study file has no 'ambient_light' section or profile.")
    if isinstance(section, (str, Path)):
        section = load_ambient_light_profile(section)
    if not isinstance(section, AmbientLightConfig):
        refuse_retired(section)
        section = AmbientLightConfig.model_validate(section)
    if section.time.timezone is None:
        time = section.time.model_copy(update={"timezone": config.timezone})
        section = section.model_copy(update={"time": time})
    return section


def light_root(config: StudyConfig, settings: AmbientLightConfig) -> Path:
    """The study folder of one light profile."""
    return Path(config.output_dir) / OUTPUT_FOLDER / settings.profile


def study_episodes(
    config: StudyConfig, settings: AmbientLightConfig, windows=None
) -> pd.DataFrame:
    """Episodes of the study periods: ``io.study_inputs.plan_episodes``."""
    return shared_inputs.plan_episodes(
        config.windows.path if windows is None else windows,
        shared_inputs.PeriodSource(
            study_id=config.name,
            windows=config.windows,
            clock=shared_inputs.clock_policy(settings.time),
            platform=PLATFORM,
            read=read_input_table,
        ),
    )


def load_inputs(
    config: StudyConfig, settings: AmbientLightConfig
) -> tuple[pd.DataFrame, StudyInputs]:
    """Reads every study table once, before any sensor file."""
    episodes = study_episodes(config, settings)
    return episodes, link_inputs(
        episodes,
        settings,
        source_intervals=config.source_intervals,
        supplied_windows=config.analysis_windows,
        episode_links=config.episode_links,
    )


class LightStudyRun:
    """Everything one process needs to run episodes of a study.

    Args:
        config, settings: The study and its light settings.
        eligibility_only: Open no source file: the saved inventory is used as
            it is, and a source that no longer matches it is refused.
        manifest: An inventory made by the parent process; none is built then.
        planned: Episodes and linked inputs from the parent process; the study
            tables are not read again then.
        memory: Guard of this process.
    """

    def __init__(
        self,
        config: StudyConfig,
        settings: AmbientLightConfig,
        *,
        eligibility_only: bool = False,
        manifest: pd.DataFrame | None = None,
        planned: tuple[pd.DataFrame, StudyInputs] | None = None,
        memory: MemoryGuard | None = None,
    ):
        self.config, self.settings = config, settings
        self.memory = memory or guard_for(settings)
        self.root = light_root(config, settings)
        # Before the inventory: an invalid table stops here.
        self.planned = planned or load_inputs(config, settings)
        self.episodes, self.inputs = self.planned
        if STREAM not in config.streams:
            raise ValueError("The study file names no ambient_light stream.")
        self.access = RawAccess(allow_reads=not eligibility_only)
        #: Source identity -> why its saved inventory cannot be used.
        self.refused: dict[str, str] = {}
        if manifest is None:
            manifest = self._inventory(eligibility_only)
        self.manifest = manifest
        self.adapter = AmbientLightExportAdapter(
            study_id=config.name,
            records=manifest,
            unreadable_files=settings.ingestion.unreadable_files,
            access=self.access,
        )
        self.reader = EpisodeReader(self.adapter, self.episodes)
        self.screen = None
        if settings.context is not None and "screen" in config.streams:
            self.screen = ScreenSource(
                config.streams["screen"],
                config.name,
                self.episodes,
                allow_reads=not eligibility_only,
            )
        self.runner = EpisodeRunner(
            self.reader,
            settings,
            LightProductStore(self.root / "products"),
            screen=self.screen,
            inputs=self.inputs,
            memory=self.memory,
        )

    def _inventory(self, eligibility_only: bool) -> pd.DataFrame:
        """The inventory: refreshed, or the saved one checked by metadata."""
        path = self.root / "inventory" / "source_files.parquet"
        wanted = set(self.episodes["source_participant_id"].astype(str))
        saved = pd.read_parquet(path) if path.exists() else None
        stream = self.config.streams[STREAM]
        files = [
            file
            for file in sorted(Path(stream.path).glob(stream.filename_pattern))
            if source_id_from_filename(file, PREFIX) in wanted
        ]
        if not eligibility_only:
            manifest = build_light_manifest(
                files, wanted, saved, access=self.access, memory=self.memory
            )
            write_atomic(path, lambda to: manifest.to_parquet(to, index=False))
            return manifest
        if saved is None:
            self.refused = dict.fromkeys(
                wanted,
                "No saved inventory: run the study once without eligibility_only.",
            )
            return build_light_manifest([])
        self.refused = {
            source: f"The saved inventory is stale: {why}. Run the study without "
            "eligibility_only."
            for source, why in stale_sources(files, wanted, saved).items()
        }
        return saved

    def keys(self, episode_id: str) -> dict[str, str]:
        episode = self.reader.episode(episode_id)
        return {
            "study_id": self.config.name,
            "participant_id": str(episode["participant_id"]),
            "episode_id": str(episode["episode_id"]),
        }

    def estimate(self, episode_id: str) -> int:
        """Most memory a worker should need for one episode with one device.

        Rows wait only where files overlap or are out of order; then all rows of
        the episode's files may. How many devices they hold, and how many runs
        and gaps, is not known before they are read. A worker asks again with the
        real numbers, and one that is refused runs again with all the room.

        Windows whose layout alone does not fit here are not laid out. Such an
        episode asks for more than the limit, so it runs alone and stops itself.
        """
        if self.runner.layout_need(episode_id) > self.memory.room():
            return self.memory.limit_bytes + 1
        episode = self.reader.episode(episode_id)
        lo, hi = int(episode["start_ms"]), int(episode["end_ms"])
        layout = self.runner.layout(episode_id)
        source_id = str(episode["source_participant_id"])
        try:
            records = self.adapter.source_records(source_id)
        except InventoryError:  # The episode itself will report it.
            return WORKER_BASE_BYTES
        used = [r for r in records.to_dict("records") if can_hold_rows(r, lo, hi)]
        n_rows = sum(int(r["n_rows"]) for r in used)
        waits = any(int(r["max_backstep_ms"]) for r in used) or any(
            int(b["min_timestamp_ms"]) <= int(a["max_timestamp_ms"])
            for a, b in pairwise(used)
        )
        reading = (
            4 * min(n_rows, self.settings.computation.chunk_rows) * BYTES_PER_CHUNK_ROW
            + (n_rows * BYTES_PER_WAITING_ROW if waits else 0)
            + 2 * device_bytes(len(self.runner.edges(layout)), self.settings)
        )
        # A run or gap has a reading of its own, so there are no more than rows.
        windows = self.runner.window_need(layout, 1) + n_rows * BYTES_PER_POSSIBLE_RUN
        steps = (reading, 2 * windows, self.runner.screen_need(source_id))
        return int(WORKER_BASE_BYTES + max(steps))

    def run_one(self, episode_id: str, folder: Path, fail_fast: bool = False) -> dict:
        """Runs one episode and writes its tables under ``folder``.

        Returns a small summary only, so no table waits in memory for the
        study's end. Opened files are counted on every way out.
        """
        episode = self.reader.episode(episode_id)
        opened = self.access.n_reads
        screens = self.screen.n_files_opened if self.screen is not None else 0
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        try:
            refused = self.refused.get(str(episode["source_participant_id"]))
            if refused is not None:
                raise InventoryError(refused)
            result = self.runner.run(episode_id)
            for name, table in result.tables.items():
                if name != "status":
                    write_parts(
                        [table],
                        folder / f"{name}.parquet",
                        name,
                        {"run_id": result.run_id, "stage": "episode"},
                    )
            status = dict(result.status)
        except Exception as error:
            if fail_fast:
                raise
            status = failed_status(
                self.keys(episode_id),
                error,
                self.memory.stop_reason if isinstance(error, _MEMORY_ERRORS) else None,
            )
        status["n_files_opened"] = self.access.n_reads - opened
        status["raw_read"] = status["n_files_opened"] > 0
        if self.screen is not None:
            status["n_screen_files_opened"] = self.screen.n_files_opened - screens
        return {"status": status, "peak_rss": peak_rss_bytes()}


def failed_status(keys: dict, error: BaseException, stop_reason) -> dict:
    """The status row of an episode that was not completed."""
    return {
        **keys,
        "processing_state": "failed",
        "source_state": None,
        "n_devices": None,
        "raw_read": False,
        "raw_read_reason": None,
        "n_files_opened": 0,
        "n_screen_files_opened": 0,
        **{f"stage_{s}": None for s in STAGES},
        "run_id": None,
        "stop_reason": stop_reason,
        "error_type": type(error).__name__,
        "error": str(error) if isinstance(error, _PLAIN_ERRORS) else None,
    }


# Workers --------------------------------------------------------------------------


def _worker(connection, job: dict) -> None:
    """Runs one episode in a process of its own and sends a small summary."""
    guard = MemoryGuard(job["grant"])
    run = LightStudyRun(
        job["config"],
        job["settings"],
        eligibility_only=job["eligibility_only"],
        manifest=job["manifest"],
        planned=job["planned"],
        memory=guard,
    )
    run.refused = job["refused"]
    try:
        with PeakSampler(guard):
            out = run.run_one(job["episode_id"], job["folder"])
    except MemoryMeasurementError as error:  # Before the episode was begun.
        out = _no_answer(run, job["episode_id"], error, guard.stop_reason)
    connection.send(
        {
            **out,
            "peak_tree": guard.peak_bytes,
            "breach": guard.breach,
            "failure": guard.failure,
        }
    )
    connection.close()


def _no_answer(
    run: LightStudyRun, episode_id: str, error: Exception, reason: str | None
) -> dict:
    status = failed_status(run.keys(episode_id), error, reason)
    return {"status": status, "peak_rss": 0}


def _run_workers(
    run: LightStudyRun, ids: list[str], folders, workers: int, done: list[dict]
) -> dict:
    """Runs episodes in worker processes inside one shared memory budget."""

    def job(episode_id: str) -> dict:
        return {
            "config": run.config,
            "settings": run.settings,
            "eligibility_only": not run.access.allow_reads,
            "manifest": run.manifest,
            "planned": run.planned,
            "refused": run.refused,
            "episode_id": episode_id,
            "folder": folders[episode_id],
        }

    def join_tries(answer: dict, before: dict) -> None:
        """What the first try opened counts too."""
        status = answer["status"]
        for name in ("n_files_opened", "n_screen_files_opened"):
            status[name] += before["status"][name]
        status["raw_read"] = status["n_files_opened"] > 0

    return run_in_workers(
        ids,
        target=_worker,
        job=job,
        need=run.estimate,
        guard=run.memory,
        workers=workers,
        smallest_grant=WORKER_BASE_BYTES,
        done=done,
        failed=lambda i, error, reason: _no_answer(run, i, error, reason),
        was_refused=lambda a: a["status"]["error_type"] == "MemoryBudgetError",
        join_tries=join_tries,
        tree_bytes=tree_rss_bytes,
        reserve_bytes=PARENT_RESERVE_BYTES,
    )


# Attempts and publication ---------------------------------------------------------


def _saved_parts(folders: list[Path], name: str, guard) -> Iterator[pd.DataFrame]:
    """One episode's part of a study table after the other."""
    for folder in folders:
        path = folder / f"{name}.parquet"
        if not path.exists():
            continue
        n_rows = pq.ParquetFile(path).metadata.num_rows
        guard.require(n_rows * BYTES_PER_TABLE_ROW, "joining study tables")
        yield read_table(path)[0]


def _write_tables(attempt, results, folders, footer, guard) -> dict[str, dict]:
    """Joins the episode parts into study tables."""
    tables = attempt.folder / "tables"
    tables.mkdir()
    done = [
        folder
        for result, folder in zip(results, folders, strict=True)
        if result["status"]["processing_state"] == "complete"
    ]
    status = conform(pd.DataFrame([r["status"] for r in results]), "status")
    names = sorted({p.stem for folder in done for p in folder.glob("*.parquet")})
    written = {}
    for name in ("status", *names):
        guard.check("writing study tables")
        parts = [status] if name == "status" else _saved_parts(done, name, guard)
        path = tables / f"{name}.parquet"
        written[name] = file_facts(path, write_parts(parts, path, name, footer))
    shutil.rmtree(attempt.parts)
    return written


def _write_links(folder: Path, inputs: StudyInputs, ids: list[str]) -> dict[str, dict]:
    """Writes whose the episodes and windows of a run are."""
    (folder / "links").mkdir()
    written = {}
    for name, table in (
        ("episodes", inputs.episode_table(ids)),
        ("windows", inputs.window_table(ids)),
    ):
        path = folder / "links" / f"{name}.parquet"
        table.to_parquet(path, index=False)
        written[name] = file_facts(path, len(table))
    return written


def _check_generation(folder: Path, written, links, ids, guard) -> None:
    """A study is published only when it is whole and reads back."""

    def names_itself(name: str, metadata) -> bool:
        footer = json.loads(metadata[METADATA_KEY])
        return (
            footer["table"] == name and footer["schema"] == light_schema(name)["name"]
        )

    def fits() -> None:
        guard.check("checking the study")

    check_files(folder / "links", links, "link table")
    check_files(
        folder / "tables",
        written,
        "study table",
        before_each=fits,
        describes=names_itself,
    )
    held = set()
    for name in ("status", "integrity"):
        table, _ = read_table(folder / "tables" / f"{name}.parquet")
        held.add(tuple(table["episode_id"].astype(str)))
    if held != {tuple(ids)}:
        raise RuntimeError("The study tables do not hold every episode once.")


def _raw_access(run: LightStudyRun | None, results: list[dict]) -> dict[str, int]:
    """Source files opened so far, by purpose, in every process."""

    def total(name: str) -> int:
        return int(sum(r["status"][name] for r in results))

    out = {
        "inventory_scans": 0 if run is None else run.access.n_scans,
        "light_files_opened": total("n_files_opened"),
        "screen_files_opened": total("n_screen_files_opened"),
    }
    # An error raised at once leaves no result; the counter still knows.
    if run is not None:
        out["light_files_opened"] = max(out["light_files_opened"], run.access.n_reads)
        if run.screen is not None:
            out["screen_files_opened"] = max(
                out["screen_files_opened"], run.screen.n_files_opened
            )
    out["total"] = sum(out.values())
    return out


def _memory(guard: MemoryGuard, results, settings, more: dict | None = None) -> dict:
    reasons = [r["status"]["stop_reason"] for r in results]
    return {
        **(more or {}),
        "physical_bytes": physical_memory_bytes(),
        "memory_fraction": settings.computation.memory_fraction,
        "budget_bytes": guard.limit_bytes,
        # Parent, workers and their children together, sampled during the run.
        "peak_aggregate_rss_bytes": guard.peak_bytes,
        "peak_rss_bytes_per_process": int(max([r["peak_rss"] for r in results] or [0])),
        "sampling_interval_s": PeakSampler.INTERVAL_S,
        "stop_reason": guard.stop_reason or next((r for r in reasons if r), None),
        "breach": None if guard.breach is None else asdict(guard.breach),
        "failure": None if guard.failure is None else asdict(guard.failure),
    }


def run_ambient_light_study(
    config: StudyConfig | str | Path,
    study_file: str | Path | None = None,
    *,
    eligibility_only: bool = False,
    episodes: list[str] | None = None,
    fail_fast: bool = False,
) -> dict:
    """Runs the ambient light workflow for a study.

    Args:
        config: The study, or the path of its file.
        study_file: The file that ``config`` was read from, for the record.
        eligibility_only: Open no source file at all, scans and screen events
            included. Saved stages are reused and eligibility is computed again.
            An episode fails with ``InventoryError`` when the saved inventory is
            missing or stale, and with ``RawReadNotAllowed`` when a stage would
            need rows, as for a window edge that was never saved.
        episodes: Episode ids to run; all by default. A part is not published.
        fail_fast: Raise the first episode error instead of recording it.

    Returns:
        The run summary, with ``complete`` and ``failed`` episodes, ``root`` (the
        study folder when this run was published, else the folder of the
        attempt) and ``study_root``. Both have ``tables/`` and ``run.json``.

    Raises:
        RetiredSettingsError: The settings rest on credited time.
        StudyInputError: A study table is invalid, or a requested episode is not
            in the study. No sensor file was opened.
        MemoryBreachError, MemoryMeasurementError: The process tree passed the
            limit or could not be measured. Nothing is published.
        UnsafeMigrationError: The study folder has results in a layout that this
            file system cannot replace without a gap. They are as they were.
    """
    if not isinstance(config, StudyConfig):
        study_file = study_file or config
        config = load_study_config(config)
    settings = light_settings(config)
    guard = guard_for(settings)
    root = light_root(config, settings)
    attempt = Attempt(
        root,
        {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "eligibility_only": eligibility_only,
            "published": False,
        },
        names=("tables", "links", "run.json"),
        keep=KEEP_GENERATIONS,
    )
    started = time.monotonic()
    state: dict[str, Any] = {"run": None, "results": []}
    try:
        with PeakSampler(guard):
            summary = _run_attempt(
                attempt,
                state,
                config,
                settings,
                guard,
                eligibility_only,
                episodes,
                fail_fast,
                None if study_file is None else Path(study_file).name,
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
            error=str(error) if isinstance(error, _PLAIN_ERRORS) else None,
            raw_access=_raw_access(state["run"], state["results"]),
            memory=_memory(guard, state["results"], settings),
            seconds=round(time.monotonic() - started, 1),
        )
        raise
    memory = _memory(guard, state["results"], settings, summary["memory"])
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
        "root": str(root if summary["published"] else attempt.folder),
        "study_root": str(root),
    }


def _run_attempt(
    attempt,
    state,
    config,
    settings,
    guard,
    eligibility_only,
    episodes,
    fail_fast,
    study_file,
) -> dict:
    """Processes the episodes, writes the attempt and publishes a whole study."""
    # The whole plan first: neither the inventory nor a file is looked at for a
    # request that cannot be met.
    planned = load_inputs(config, settings)
    ids = every = list(planned[0]["episode_id"].astype(str))
    if episodes is not None:
        unknown = sorted(set(episodes) - set(every))
        if unknown:
            raise UnknownEpisodeError(
                f"{len(unknown)} requested episodes are not in the study."
            )
        ids = [i for i in every if i in set(episodes)]
    run = state["run"] = LightStudyRun(
        config,
        settings,
        eligibility_only=eligibility_only,
        planned=planned,
        memory=guard,
    )
    folders = {i: attempt.parts / f"{n:05d}" for n, i in enumerate(ids)}
    workers = min(settings.computation.workers, max(len(ids), 1))
    facts: dict[str, Any] = {}
    results = state["results"]
    if workers > 1 and not fail_fast:
        facts = _run_workers(run, ids, folders, workers, results)
    else:
        for i in ids:
            results.append(run.run_one(i, folders[i], fail_fast))
            guard.check("the next episode")

    statuses = [r["status"] for r in results]
    run_ids = sorted(s["run_id"] for s in statuses if s["run_id"])
    study_run_id = digest(run_ids) if run_ids else None
    footer = {
        "run_id": study_run_id,
        "stage": "study",
        "study_code_version": CODE_VERSION,
        "profile": settings.profile,
        "profile_version": settings.profile_version,
    }
    written = _write_tables(attempt, results, [folders[i] for i in ids], footer, guard)
    links = _write_links(attempt.folder, run.inputs, ids)

    def count(name: str) -> dict:
        values = pd.Series([s[name] for s in statuses], dtype=object)
        return {str(k): int(v) for k, v in values.value_counts(dropna=False).items()}

    states = count("processing_state")
    not_published = []
    if states.get("complete", 0) != len(statuses):
        not_published.append("not every episode is complete")
    if ids != every:
        not_published.append("the run covers a part of the episodes")
    summary = {
        "sensor": STREAM,
        "study_file": study_file,
        "profile": settings.profile,
        "profile_version": settings.profile_version,
        "settings_version": settings.settings_version,
        "settings_hash": digest(settings.model_dump()),
        "eligibility_rule": {
            "version": settings.eligibility.rule_version,
            "status": settings.eligibility.rule_status,
            "hour_rule_decided": settings.eligibility.min_hour_readings is not None,
        },
        "eligibility_only": eligibility_only,
        "attempt": attempt.id,
        "published": not not_published,
        "not_published_because": not_published,
        "study_run_id": study_run_id,
        "created_utc": attempt.record["created_utc"],
        "n_episodes": len(statuses),
        "complete": states.get("complete", 0),
        "failed": states.get("failed", 0),
        "source_state": count("source_state"),
        "raw_read_reason": count("raw_read_reason"),
        "raw_access": _raw_access(run, results),
        "stages": {s: count(f"stage_{s}") for s in STAGES},
        "errors": count("error_type"),
        "code": {
            "light": CODE_VERSION,
            "schema": SCHEMA_VERSION,
            "stage_code": stage_code(),
        },
        "memory": None,
        "study_inputs": run.inputs.report,
        "links": links,
        "tables": written,
    }
    if summary["published"]:
        _check_generation(attempt.folder, written, links, ids, guard)
    guard.check("writing the run summary")
    summary["memory"] = _memory(guard, results, settings, {"workers": workers, **facts})
    (attempt.folder / "run.json").write_text(json.dumps(summary, indent=2) + "\n")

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
