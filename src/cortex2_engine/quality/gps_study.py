"""The GPS study runner of both workflows.

Layout under ``<output_dir>/gps_observed/<profile>/``::

    inventory/source_files.parquet   file bounds, state and version
    products/<stage>/<unit>/         saved stages, one folder per person's period
    attempts/<id>.json               what an attempt did and why it stopped
    attempts/<id>/                   output of an attempt that is not published
    generations/<id>/                a complete study: tables/, links/, older/, run.json
    published -> generations/<id>    the last complete study
    tables, links, older, run.json   -> published/...

``run.json`` is the one manifest of a result: rows and content hash of every file,
the requests it answers and the settings it was made with. :func:`check_study`
holds a published result against them. A file is never taken for a result because
it exists. ``older/`` has the tables under the names and in the layout of the
builders before (``quality/gps_tables.py``).

An attempt becomes the published study only when every period is complete and every
file reads back; one rename switches all of it together (``io/publication.py``).
Requests are read, checked and linked before the inventory, so an invalid one
stops the run before any GPS file is opened.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from cortex2_engine.adapters.mindlamp_gps import (
    STREAM,
    GPSExportAdapter,
    build_gps_manifest,
    stale_sources,
)
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.canonical.storage import sha256_file
from cortex2_engine.execution.memory import (
    MemoryBudgetError,
    MemoryGuard,
    MemoryMeasurementError,
    PeakSampler,
    peak_rss_bytes,
    physical_memory_bytes,
    tree_rss_bytes,
)
from cortex2_engine.execution.workers import run_in_workers
from cortex2_engine.features.gps_shared_place_reference import PlaceReferenceError
from cortex2_engine.io.products import digest, write_atomic
from cortex2_engine.io.publication import (
    Attempt,
    Outside,
    UnsafeMigrationError,
    check_files,
    file_facts,
    leads_to_result,
)
from cortex2_engine.io.source_files import (
    InventoryError,
    RawAccess,
    RawReadNotAllowed,
    SourceReadError,
)
from cortex2_engine.io.study_inputs import StudyInputs
from cortex2_engine.io.study_tables import StudyInputError
from cortex2_engine.quality.gps_config import WEEKLY, GPSConfig
from cortex2_engine.quality.gps_pipeline import (
    STAGES,
    EpisodeRunner,
    guard_for,
    stage_code,
)
from cortex2_engine.quality.gps_requests import (
    GPSStudy,
    Requests,
    link_requests,
    listed_files,
    load_requests,
)
from cortex2_engine.quality.gps_tables import (
    BYTES_PER_TABLE_ROW,
    CODE_VERSION,
    METADATA_KEY,
    OUTPUT_FOLDER,
    SCHEMA_VERSION,
    GPSProductStore,
    conform,
    gps_schema,
    older_layout,
    read_table,
    write_parts,
)

#: Complete studies kept: the published one and the one before it.
KEEP_GENERATIONS = 2
#: A worker process before it holds any data.
WORKER_BASE_BYTES = 256 * 1024**2
#: File names of the builders before: the days, the windows and their summary.
WEEKLY_FILES = (
    "gps_clinical_weekly_daily_features_with_trips.parquet",
    "gps_clinical_weekly_features_with_trips.parquet",
    "gps_clinical_weekly_feature_summary_with_trips.csv",
)
DAILY_FILES = ("daily_ema_gps_features.csv", "daily_ema_gps_features.parquet")
#: Folder, beside the older names, for what stood there before the links.
SET_ASIDE = "before_gps_observed"
#: Errors whose text is written to ``status``: they hold no path or identifier.
_PLAIN_ERRORS = (
    RawReadNotAllowed,
    SourceReadError,
    StudyInputError,
    PlaceReferenceError,
    MemoryBudgetError,
    MemoryMeasurementError,
    MemoryError,
    UnsafeMigrationError,
)
_MEMORY_ERRORS = (MemoryBudgetError, MemoryMeasurementError)

Planned = tuple[pd.DataFrame, StudyInputs, Requests]


def gps_root(study: GPSStudy, settings: GPSConfig) -> Path:
    """The study folder of one GPS profile."""
    return Path(study.output_dir) / OUTPUT_FOLDER / settings.profile


def plan(study: GPSStudy, settings: GPSConfig) -> Planned:
    """Reads and links every request once, before any GPS file."""
    return link_requests(study, settings, load_requests(study, settings))


def requests_digest(requests: Requests) -> str:
    """Content of the requests: windows, days, owners and what is said of them."""
    parts = []
    for table in (requests.windows, requests.days):
        table = table.sort_values(
            [c for c in ("participant_id", "window_id", "start_ms") if c in table]
        )
        parts.append([list(table.columns), table.astype(str).to_numpy(object).tolist()])
    return digest(parts)


def plan_digests(study: GPSStudy, planned: Planned) -> dict[str, str]:
    """Content of what a run makes of its inputs, before any GPS file.

    Values are compared after they were read and linked, in an order of their own:
    neither the order of the rows nor the file format of a table matters. An end
    of a source that nobody declared is null, and that is not the same as any
    declared one.
    """
    episodes, inputs, requests = planned
    ids = episodes["episode_id"].astype(str).tolist()
    table = inputs.episode_table(ids)
    owner = ["participant_id", "source_platform", "source_participant_id"]
    owner += ["enrollment_id", "start_ms", "end_ms"]
    declared = [c for c in table if c.startswith("boundary_")]
    day = ["window_id", "participant_id", "date", "window_day", "start_ms", "end_ms"]

    def content(rows: pd.DataFrame, names: list[str]) -> str:
        cells = rows[names].astype(object)
        cells = cells.where(cells.notna(), None).to_numpy(object).tolist()
        cells = [[None if v is None else str(v) for v in row] for row in cells]
        return digest([names, sorted(cells, key=repr)])

    return {
        "study": digest(study.name),
        "periods": content(table, ["study_id", "episode_id", *owner]),
        "links of windows": content(
            requests.windows, ["window_id", "participant_id", "episode_id"]
        ),
        "requested days": content(requests.days, [*day, "episode_id"]),
        "declared sources": content(table, ["episode_id", *declared]),
    }


def older_names(settings: GPSConfig) -> tuple[str, ...]:
    """Names of the older tables of a workflow."""
    return WEEKLY_FILES if settings.workflow == WEEKLY else DAILY_FILES


def _outside(study: GPSStudy, settings: GPSConfig, wanted: bool) -> Outside | None:
    """The older names beside the study folder, if they are to lead to it.

    That is asked for once. Later runs keep the names together with the study,
    however they are started: also after an attempt that was killed on its way.
    """
    folder, root = Path(study.output_dir), gps_root(study, settings)
    links = {folder / name: f"older/{name}" for name in older_names(settings)}

    def leads_here(link: Path) -> bool:
        if not link.is_symlink():
            return False
        there = os.path.normpath(folder / os.readlink(link))
        return Path(there).is_relative_to(os.path.normpath(root))

    if wanted or any(map(leads_here, links)):
        return Outside(links, folder / SET_ASIDE)
    return None


class GPSStudyRun:
    """Everything one process needs to run the periods of a study.

    Args:
        study, settings: The inputs and the GPS settings.
        ids: Periods this run is about; all by default. Only their sources are
            listed.
        reuse_only: Open no GPS file: the saved inventory is used as it is, and a
            source that no longer matches it is refused.
        manifest, missing: An inventory made by the parent process.
        planned: Requests linked by the parent process.
        memory: Guard of this process.
    """

    def __init__(
        self,
        study: GPSStudy,
        settings: GPSConfig,
        *,
        ids: list[str] | None = None,
        reuse_only: bool = False,
        manifest: pd.DataFrame | None = None,
        missing: Mapping[str, int] | None = None,
        planned: Planned | None = None,
        memory: MemoryGuard | None = None,
    ):
        self.study, self.settings = study, settings
        self.memory = memory or guard_for(settings)
        self.root = gps_root(study, settings)
        self.planned = planned or plan(study, settings)
        self.episodes, self.inputs, self.requests = self.planned
        self.access = RawAccess(allow_reads=not reuse_only)
        #: Source identity -> why its saved inventory cannot be used.
        self.refused: dict[str, str] = {}
        self.missing = dict(missing or {})
        if manifest is None:
            manifest = self._inventory(ids, reuse_only)
        self.manifest = manifest
        self.adapter = GPSExportAdapter(
            study_id=study.name,
            records=manifest,
            unreadable_files=settings.ingestion.unreadable_files,
            access=self.access,
        )
        self.reader = EpisodeReader(self.adapter, self.episodes)
        self.runner = EpisodeRunner(
            self.reader,
            settings,
            GPSProductStore(self.root / "products"),
            requests=self.requests,
            inputs=self.inputs,
            references=study.references,
            missing=self.missing,
            memory=self.memory,
        )

    def _inventory(self, ids: list[str] | None, reuse_only: bool) -> pd.DataFrame:
        """The inventory: refreshed, or the saved one checked by metadata.

        Rows of sources that this run is not about stay as they were saved.
        """
        path = self.root / "inventory" / "source_files.parquet"
        own = self.episodes
        if ids is not None:
            own = own[own["episode_id"].astype(str).isin(ids)]
        wanted = set(own["source_participant_id"].astype(str))
        saved = pd.read_parquet(path) if path.exists() else None
        files, self.missing = listed_files(self.study, wanted)
        if not reuse_only:
            manifest = build_gps_manifest(
                files, wanted, saved, access=self.access, memory=self.memory
            )
            keep = manifest
            if saved is not None:
                known = saved["source_participant_id"].astype(str).isin(wanted)
                others = saved[~known]
                if len(others):
                    keep = pd.concat([others, manifest], ignore_index=True)
            write_atomic(path, lambda to: keep.to_parquet(to, index=False))
            return manifest
        if saved is None:
            self.refused = dict.fromkeys(
                wanted, "No saved inventory: run the study once without reuse_only."
            )
            return build_gps_manifest([])
        self.refused = {
            source: f"The saved inventory is stale: {why}. Run the study without "
            "reuse_only."
            for source, why in stale_sources(files, wanted, saved).items()
        }
        return saved

    def estimate(self, episode_id: str) -> int:
        """Most memory a worker should need for one period."""
        try:
            return WORKER_BASE_BYTES + self.runner.estimate(episode_id)
        except InventoryError:  # The period itself will report it.
            return WORKER_BASE_BYTES

    def run_one(self, episode_id: str, folder: Path, fail_fast: bool = False) -> dict:
        """Runs one period and writes its tables under ``folder``.

        Returns a small summary only, so no table waits in memory for the
        study's end. Opened files are counted on every way out.
        """
        episode = self.reader.episode(episode_id)
        opened = self.access.n_reads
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
                self.runner.keys(episode_id),
                error,
                self.memory.stop_reason if isinstance(error, _MEMORY_ERRORS) else None,
            )
        status["n_files_opened"] = self.access.n_reads - opened
        status["raw_read"] = status["n_files_opened"] > 0
        return {"status": status, "peak_rss": peak_rss_bytes()}


def failed_status(keys: dict, error: BaseException, stop_reason) -> dict:
    """The status row of a period that was not completed."""
    return {
        **keys,
        "processing_state": "failed",
        "source_state": None,
        "raw_read": False,
        "raw_read_reason": None,
        "n_files_opened": 0,
        **{f"stage_{s}": None for s in STAGES},
        "run_id": None,
        "stop_reason": stop_reason,
        "error_type": type(error).__name__,
        "error": str(error) if isinstance(error, _PLAIN_ERRORS) else None,
    }


# Workers ------------------------------------------------------------------------------


def _worker(connection, job: dict) -> None:
    """Runs one period in a process of its own and sends a small summary."""
    guard = MemoryGuard(job["grant"])
    run = GPSStudyRun(
        job["study"],
        job["settings"],
        reuse_only=job["reuse_only"],
        manifest=job["manifest"],
        missing=job["missing"],
        planned=job["planned"],
        memory=guard,
    )
    run.refused = job["refused"]
    try:
        with PeakSampler(guard):
            out = run.run_one(job["episode_id"], job["folder"])
    except MemoryMeasurementError as error:  # Before the period was begun.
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


def _no_answer(run: GPSStudyRun, episode_id: str, error, reason: str | None) -> dict:
    status = failed_status(run.runner.keys(episode_id), error, reason)
    return {"status": status, "peak_rss": 0}


def _run_workers(
    run: GPSStudyRun, ids: list[str], folders, workers: int, done: list[dict]
) -> dict:
    """Runs periods in worker processes inside one shared memory budget."""

    def job(episode_id: str) -> dict:
        return {
            "study": run.study,
            "settings": run.settings,
            "reuse_only": not run.access.allow_reads,
            "manifest": run.manifest,
            "missing": run.missing,
            "planned": run.planned,
            "refused": run.refused,
            "episode_id": episode_id,
            "folder": folders[episode_id],
        }

    def join_tries(answer: dict, before: dict) -> None:
        """What the first try opened counts too."""
        status = answer["status"]
        status["n_files_opened"] += before["status"]["n_files_opened"]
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
    )


# Tables of the study ------------------------------------------------------------------


def _saved_parts(folders: list[Path], name: str, guard) -> Iterator[pd.DataFrame]:
    """One period's part of a study table after the other."""
    for folder in folders:
        path = folder / f"{name}.parquet"
        if not path.exists():
            continue
        n_rows = pq.ParquetFile(path).metadata.num_rows
        guard.require(n_rows * BYTES_PER_TABLE_ROW, "joining study tables")
        yield read_table(path)[0]


def _write_tables(attempt, results, folders, footer, guard) -> dict[str, dict]:
    """Joins the parts of the periods into study tables."""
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
    """Writes whose the periods and windows of a run are."""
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


def weekly_summary(weekly: pd.DataFrame) -> pd.DataFrame:
    """How many windows and persons have at least 1 to 7 usable days."""
    rows = []
    for n in range(1, 8):
        own = weekly[weekly["usable_feature_days"] >= n]
        rows.append(
            {
                "minimum_usable_days": n,
                "clinical_windows": len(own),
                "participants": own["participant_id"].nunique(),
                "depression_windows": own["depression_score"].notna().sum(),
                "anxiety_windows": own["anxiety_score"].notna().sum(),
            }
        )
    return pd.DataFrame(rows)


def _write_older(folder: Path, settings, requests: Requests, guard) -> dict[str, dict]:
    """Writes the study's tables in the layout of the builders before."""
    (folder / "older").mkdir()

    def table(name: str, order: list[str]) -> pd.DataFrame:
        path = folder / "tables" / f"{name}.parquet"
        if not path.exists():
            raise RuntimeError(f"No period gave the table {name}.")
        n_rows = pq.ParquetFile(path).metadata.num_rows
        guard.require(2 * n_rows * BYTES_PER_TABLE_ROW, "writing the older tables")
        found = read_table(path)[0]
        return found.sort_values(
            order,
            key=lambda c: c.astype(str) if c.dtype == "category" else c,
            kind="stable",
            ignore_index=True,
        )

    if settings.workflow == WEEKLY:
        window = ["participant_id", "assessment_date", "clinical_window_id"]
        days = older_layout(
            table("window_days", [*window, "window_day"]), "window_days"
        )
        # A sum has the dtype of what was summed: whole numbers, unless one is null.
        given = {"trip_count_obs_weekly": str(days["trip_count_obs"].dtype)}
        weekly = table("windows", ["clinical_window_id"])
        weekly = older_layout(weekly, "windows", given=given)
        tables = [days, weekly, weekly_summary(weekly)]
        made = dict(zip(WEEKLY_FILES, tables, strict=True))
    else:
        days = table("ema_days", ["participant_id", "date"])
        seen = table("source_days", ["participant_id", "date"])
        # A date of a person can be asked for once, so both have the same days.
        same = days[["episode_id", "date"]].astype(str)
        if not same.equals(seen[["episode_id", "date"]].astype(str)):
            raise RuntimeError("The survey dates and source days are not the same.")
        older = older_layout(
            days,
            "ema_days",
            spatial_counts=seen["spatial_counts"],
            given=requests.dtypes,
        )
        made = dict.fromkeys(DAILY_FILES, older)
    written = {}
    for name, content in made.items():
        path = folder / "older" / name
        if path.suffix == ".csv":
            content.to_csv(path, index=False)
        else:
            content.to_parquet(path, index=False)
        written[name] = file_facts(path, len(content))
    return written


def _check_older(folder: Path, written: Mapping[str, Mapping]) -> None:
    for name, facts in written.items():
        path = folder / name
        if not path.is_file() or sha256_file(path) != facts["sha256"]:
            raise RuntimeError(f"The older table {name} does not read back.")


def _names_itself(name: str, metadata: Mapping[bytes, bytes]) -> bool:
    if METADATA_KEY not in metadata:
        return False
    footer = json.loads(metadata[METADATA_KEY])
    return footer["table"] == name and footer["schema"] == gps_schema(name)["name"]


def _check_generation(folder: Path, summary: Mapping, ids: set[str], guard) -> None:
    """A study counts only when it is whole and reads back."""

    def fits() -> None:
        guard.check("checking the study")

    tables = summary["tables"]
    check_files(folder / "links", summary["links"], "link table")
    check_files(
        folder / "tables",
        tables,
        "study table",
        before_each=fits,
        describes=_names_itself,
    )
    _check_older(folder / "older", summary["older"])
    for name in ("status", "integrity"):
        held = read_table(folder / "tables" / f"{name}.parquet")[0]["episode_id"]
        if len(held) != len(ids) or set(held.astype(str)) != ids:
            raise RuntimeError("The study tables do not hold every period once.")
    weekly = "windows" in tables
    n_windows, n_days = summary["n_windows"], summary["n_window_days"]
    expected = (
        {"windows": n_windows, "window_days": n_days}
        if weekly
        else {"ema_days": n_days}
    )
    for name, n in expected.items():
        if tables[name]["rows"] != n:
            raise RuntimeError(f"The study table {name} lacks a requested window.")


def _check_names(study: GPSStudy, settings, summary: Mapping) -> None:
    """The older names, if the study has them, all show this very study."""
    root, folder = gps_root(study, settings), Path(study.output_dir)
    made = root / "generations" / summary["attempt"]
    if (root / "published").resolve() != made.resolve():
        raise RuntimeError(
            "The last publication was interrupted. Run the command again; until then "
            "every name shows what it did before."
        )
    for name in summary["older_names"]:
        link, inside = folder / name, f"older/{name}"
        if (
            not leads_to_result(link, root, inside)
            or not link.is_file()
            or link.resolve() != (made / inside).resolve()
            or sha256_file(link) != summary["older"][name]["sha256"]
        ):
            raise RuntimeError(
                f"{name} in the output folder does not lead to the published study."
            )


def _check_plan(summary: Mapping, now: Mapping[str, str]) -> None:
    before = summary["plan"]
    changed = [name for name in now if before.get(name) != now[name]]
    if changed:
        raise RuntimeError(
            f"The published study was made for other inputs: {', '.join(changed)}."
        )


def check_study(study: GPSStudy, settings: GPSConfig) -> dict:
    """Whether the published study is whole and answers these inputs.

    The inputs are read and linked again, and what comes of them is compared with
    what the study was made for. The older names are checked if the study was
    published with them. No GPS file is opened, and nothing is computed or changed:
    that a source file or a place reference changed since is seen by the next run.

    Returns:
        ``run.json`` of the study.

    Raises:
        RuntimeError: There is none, a file is missing or changed, or it was made
            for other inputs or with other settings, or an older name does not
            lead to it.
    """
    root = gps_root(study, settings)
    path = root / "run.json"
    if not path.is_file():
        raise RuntimeError("There is no published GPS study.")
    summary = json.loads(path.read_text())
    if not summary["published"]:
        raise RuntimeError("The study's manifest is that of an unpublished run.")
    if "plan" not in summary or "older_names" not in summary:
        raise RuntimeError(
            "The study's manifest is of a version that did not record all of its "
            "inputs, so they cannot be compared. Its tables can be read as before. "
            "Run the study again."
        )
    if summary["settings_hash"] != _settings_hash(settings):
        raise RuntimeError("The published study was made with other settings.")
    planned = plan(study, settings)
    episodes, _, requests = planned
    _check_plan(summary, plan_digests(study, planned))
    if summary["requests_digest"] != requests_digest(requests):
        raise RuntimeError("The published study answers other requests.")
    ids = set(episodes["episode_id"].astype(str))
    _check_generation(root, summary, ids, guard_for(settings))
    _check_names(study, settings, summary)
    return summary


def _settings_hash(settings: GPSConfig) -> str:
    """Of everything that can change a result; workers and chunks cannot."""
    return digest(settings.model_dump(exclude={"computation"}))


# A run --------------------------------------------------------------------------------


def _raw_access(run: GPSStudyRun | None, results: list[dict]) -> dict[str, int]:
    """GPS files opened so far, by purpose, in every process."""
    opened = int(sum(r["status"]["n_files_opened"] for r in results))
    if run is None:
        return {"inventory_scans": 0, "gps_files_opened": 0, "total": 0}
    # An error raised at once leaves no result; the counter still knows.
    opened = max(opened, run.access.n_reads)
    return {
        "inventory_scans": run.access.n_scans,
        "gps_files_opened": opened,
        "total": run.access.n_scans + opened,
    }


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


def run_gps_study(
    study: GPSStudy,
    settings: GPSConfig,
    *,
    reuse_only: bool = False,
    participants: list[str] | None = None,
    fail_fast: bool = False,
    older_links: bool = False,
) -> dict:
    """Runs one GPS workflow for a study.

    Args:
        study: Where the requests, sources and references are.
        settings: The profile; its ``workflow`` says which one runs.
        reuse_only: Open no GPS file at all, scans included. A period fails with
            ``InventoryError`` when the saved inventory is missing or stale and
            with ``RawReadNotAllowed`` when a stage would need rows.
        participants: Persons to run; all by default. Such a run is never
            published, also when it names everyone or the requests are about
            nobody else.
        fail_fast: Raise the first error of a period instead of recording it.
        older_links: Let the older file names in ``output_dir`` lead to the
            published study. They change in the same one switch. What stood there
            is kept under :data:`SET_ASIDE`. Once made, every later run keeps
            them.

    Returns:
        The run summary with ``root``: the study folder when this run was
        published, else the folder of the attempt. Both have ``tables/``,
        ``links/`` and ``run.json``, and ``older/`` when every period of the run
        is complete.

    Raises:
        StudyInputError: A request is invalid, its owner is not clear, or a
            person is not in the study. No GPS file was opened.
        UnsafeMigrationError: This file system cannot bring a name over without a
            gap. Nothing was changed.
        MemoryBreachError, MemoryMeasurementError: The process tree passed the
            limit or could not be measured. Nothing is published.
    """
    guard = guard_for(settings)
    root = gps_root(study, settings)
    outside = None
    if participants is None:
        outside = _outside(study, settings, older_links)
    attempt = Attempt(
        root,
        {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reuse_only": reuse_only,
            "published": False,
        },
        names=("tables", "links", "older", "run.json"),
        keep=KEEP_GENERATIONS,
        outside=outside,
    )
    started = time.monotonic()
    state: dict[str, Any] = {"run": None, "results": []}
    try:
        with PeakSampler(guard):
            summary = _run_attempt(
                attempt,
                state,
                study,
                settings,
                guard,
                reuse_only,
                participants,
                fail_fast,
                () if outside is None else older_names(settings),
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
        "set_aside": list(attempt.set_aside),
        "root": str(root if summary["published"] else attempt.folder),
        "study_root": str(root),
    }


def _source_kind(study: GPSStudy) -> str:
    if study.raw_points is not None:
        return "cached_points"
    return "inventory" if study.inventory is not None else "source_folder"


def _run_attempt(
    attempt, state, study, settings, guard, reuse_only, participants, fail_fast, names
) -> dict:
    """Processes the periods, writes the attempt and publishes a whole study."""
    # The whole plan first: neither the inventory nor a file is looked at for a
    # request that cannot be met.
    planned = plan(study, settings)
    episodes, _, requests = planned
    ids = episodes["episode_id"].astype(str).tolist()
    if participants is not None:
        wanted = {str(p) for p in participants}
        if not wanted:
            raise StudyInputError("No person was chosen. Name one, or give None.")
        owner = episodes["participant_id"].astype(str)
        unknown = wanted - set(owner)
        if unknown:
            raise StudyInputError(
                f"{len(unknown)} requested persons are not in the study."
            )
        ids = episodes.loc[owner.isin(wanted), "episode_id"].astype(str).tolist()
    run = state["run"] = GPSStudyRun(
        study, settings, ids=ids, reuse_only=reuse_only, planned=planned, memory=guard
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
            guard.check("the next period")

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
    whole = bool(statuses) and states.get("complete", 0) == len(statuses)
    not_published = []
    if not whole:
        not_published.append("not every period is complete")
    # What was asked for decides, not what it covers: the requests may themselves
    # be about these persons only.
    if participants is not None:
        not_published.append("the run is for chosen persons")
    older = {}
    if whole:
        older = _write_older(attempt.folder, settings, requests, guard)
    own_windows = requests.windows["episode_id"].astype(str).isin(ids)
    own_days = requests.days["episode_id"].astype(str).isin(ids)
    summary = {
        "sensor": STREAM,
        "workflow": settings.workflow,
        "profile": settings.profile,
        "profile_version": settings.profile_version,
        "settings_version": settings.settings_version,
        "settings_hash": _settings_hash(settings),
        "time": {
            "window_bounds": "UTC, half-open",
            "trip_allocation": None
            if settings.trips is None
            else settings.trips.allocation_timezone,
        },
        "source_kind": _source_kind(study),
        "reuse_only": reuse_only,
        "attempt": attempt.id,
        "published": not not_published,
        "not_published_because": not_published,
        "study_run_id": study_run_id,
        "requests_digest": requests_digest(requests),
        "plan": plan_digests(study, planned),
        "older_names": [] if not_published else list(names),
        "created_utc": attempt.record["created_utc"],
        "n_episodes": len(statuses),
        "n_windows": int(own_windows.sum()),
        "n_window_days": int(own_days.sum()),
        "n_repeated_requests": requests.n_repeated,
        "complete": states.get("complete", 0),
        "failed": states.get("failed", 0),
        "source_state": count("source_state"),
        "raw_read_reason": count("raw_read_reason"),
        "raw_access": _raw_access(run, results),
        "stages": {s: count(f"stage_{s}") for s in STAGES},
        "errors": count("error_type"),
        "code": {
            "gps": CODE_VERSION,
            "schema": SCHEMA_VERSION,
            "stage_code": stage_code(),
        },
        "memory": None,
        "study_inputs": run.inputs.report,
        "links": links,
        "tables": written,
        "older": older,
    }
    if whole:
        _check_generation(attempt.folder, summary, set(ids), guard)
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
