"""The accelerometer study runner.

Layout under ``<output_dir>/accelerometer_observed/<profile>/``::

    inventory/source_files.parquet   file bounds, state and read order
    products/<stage>/<unit>/         saved stages, one folder per episode
    attempts/<id>.json               what an attempt did and why it stopped
    attempts/<id>/                   output of an attempt that is not published
    generations/<id>/                a complete study: tables/, epochs/,
                                     links/, run.json
    published -> generations/<id>    the last complete study
    tables -> published/tables
    links -> published/links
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
where, and :func:`read_epoch_table` reads them. ``links/`` says whose each
episode and supplied window is (``docs/accelerometer/study_inputs.md``).

Study tables are read, checked and linked before the inventory, so an invalid
one stops the run before any sensor file is opened. Workers get the result.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Iterator
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from cortex2_engine.accelerometer.features import FEATURE_CODE_VERSION, refuse_retired
from cortex2_engine.accelerometer.pipeline import CODE_VERSION
from cortex2_engine.accelerometer.quality import QUALITY_CODE_VERSION
from cortex2_engine.accelerometer.study import memory as budget
from cortex2_engine.accelerometer.study.eligibility import measure_evidence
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
from cortex2_engine.accelerometer.study.inputs import (
    StudyInputs,
    load_inputs,
    plan_episodes,
)
from cortex2_engine.accelerometer.study.memory import (
    BlockTooLargeError,
    MemoryBudgetError,
    MemoryGuard,
    MemoryMeasurementError,
    PeakSampler,
    episode_bytes,
    peak_rss_bytes,
)
from cortex2_engine.accelerometer.study.profile import (
    EPOCH_MS,
    AccStudy,
    load_accelerometer_study,
)
from cortex2_engine.accelerometer.study.replay import REPLAY_VERSION
from cortex2_engine.accelerometer.study.tables import (
    OUTPUT_FOLDER,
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
from cortex2_engine.accelerometer.study.windows import supplied_for
from cortex2_engine.accelerometer.tables import (
    METADATA_KEY,
    RUN_ID_ATTR,
    config_hash,
)
from cortex2_engine.adapters import mindlamp_screen
from cortex2_engine.adapters.mindlamp_manifest import STREAMS, source_id_from_filename
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.canonical.storage import sha256_file
from cortex2_engine.execution.workers import (
    PARENT_RESERVE_BYTES,
    WorkerStoppedError,  # noqa: F401 - imported from here by callers
    run_in_workers,
)
from cortex2_engine.io.products import digest, write_atomic
from cortex2_engine.io.publication import (
    Attempt,
    UnsafeMigrationError,
    check_files,
    check_references,
    file_facts,
    link_or_copy,
)
from cortex2_engine.io.publication import point as _point
from cortex2_engine.io.study_tables import StudyInputError

_EPOCH_TABLES = ("quality_epoch", "features_epoch", "eligibility_epoch")
_STAGES = ("ingest", "quality", "features", "context", "windows", "eligibility")
#: Errors whose text is written to ``status``: they hold no path or identifier.
_PLAIN_ERRORS = (
    RawReadNotAllowed,
    SourceReadError,
    StudyInputError,
    BlockTooLargeError,
    MemoryBudgetError,
    MemoryMeasurementError,
    UnsafeMigrationError,
)
#: Errors of the memory rules. Each of them has a reason in the guard.
_MEMORY_ERRORS = (MemoryBudgetError, BlockTooLargeError, MemoryMeasurementError)
#: Complete studies kept: the published one and the one before it, for readers
#: that opened it before the switch.
KEEP_GENERATIONS = 2


def study_episodes(windows: pd.DataFrame | str | Path, study: AccStudy) -> pd.DataFrame:
    """Turns the study window table into episodes.

    With ``study_dates: local_days`` the start and end are local study days:
    the episode runs from ``day_start`` on the start date to ``day_start`` on
    the day after the end date (or on the end date when it is not inclusive).
    With ``utc`` they are UTC dates, or instants with an offset, which are used
    as they are. See ``windows.study_dates``.

    After the canonical columns come ``enrollment_id``, how it is known, the
    bounds as given, the clock policy and ``study_plan``: the fingerprint of
    the periods in the configured file (``windows.path``), whatever rows are
    given here. A reader with all of them is known to hold every episode of the
    study, and one with some of them is known not to. Without the configured
    file, ``study_plan`` and derived enrollments are empty
    (``docs/accelerometer/study_inputs.md``).

    Raises:
        StudyInputError: The table cannot be used or contradicts the
            configured file.
    """
    return plan_episodes(windows, study)


class UnknownEpisodeError(StudyInputError, KeyError):
    """A requested episode that the study does not have."""

    # KeyError would show the text in quotation marks.
    __str__ = Exception.__str__


class ScreenSource(mindlamp_screen.ScreenSource):
    """The shared screen source for a study file of this workflow."""

    def __init__(
        self, study: AccStudy, episodes: pd.DataFrame, *, allow_reads: bool = True
    ):
        super().__init__(
            study.study.streams["screen"],
            study.study.name,
            episodes,
            allow_reads=allow_reads,
        )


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
        planned: Episodes and linked inputs from the parent process; the study
            tables are not read again then.
        memory: Guard of this process.
    """

    def __init__(
        self,
        study: AccStudy,
        *,
        eligibility_only: bool = False,
        manifest: pd.DataFrame | None = None,
        planned: tuple[pd.DataFrame, StudyInputs] | None = None,
        memory: MemoryGuard | None = None,
    ):
        self.study = study
        profile = study.profile
        self.memory = memory or budget.guard_for(profile.computation)
        self.root = Path(study.study.output_dir) / OUTPUT_FOLDER / profile.profile
        # Before the inventory: an invalid table stops here.
        self.planned = planned or load_inputs(study)
        self.episodes, self.inputs = self.planned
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
        self.runner = AccEpisodeRunner(
            self.reader,
            profile,
            AccProductStore(self.root / "products"),
            screen=self.screen,
            inputs=self.inputs,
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

    def estimate(self, episode_id: str, measures: tuple[str, ...]) -> int:
        """Most memory a worker should need for one episode.

        Rows are bounded by the listed files that overlap the episode. How
        many devices they hold is not known before they are read.
        """
        episode = self.reader.episode(episode_id)
        lo, hi = int(episode["start_ms"]), int(episode["end_ms"])
        try:
            records = self.adapter.source_records(str(episode["source_participant_id"]))
        except InventoryError:  # The episode itself will report it.
            return budget.WORKER_BASE_BYTES
        n_rows = sum(
            int(r["n_rows"])
            for r in records.to_dict("records")
            if can_hold_rows(r, lo, hi)
        )
        epochs = (hi - lo) // EPOCH_MS + 2
        supplied = supplied_for(self.inputs.windows, episode_id=str(episode_id))
        windows = self.runner.window_need(lo, hi, supplied, measures, epochs, 1)
        return max(
            episode_bytes(n_rows, hi - lo, len(measures)),
            budget.WORKER_BASE_BYTES + epochs * budget.BYTES_PER_KEPT_EPOCH + windows,
        )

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
                self.memory.stop_reason if isinstance(error, _MEMORY_ERRORS) else None,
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

        A hard link where possible, so the study keeps the bytes it was
        published with, whatever a later run does to the product store.
        """
        rows = []
        for table, member, source in result.products:
            source = source / f"{table}.parquet"
            name = f"{table}.{digest(member)[:16]}.parquet"
            link_or_copy(source, folder / name)
            rows.append(
                {
                    **result.keys,
                    "episode_start_ms": int(episode["start_ms"]),
                    "episode_end_ms": int(episode["end_ms"]),
                    "identity": result.unit,
                    "table": table,
                    "member": member,
                    "path": name,
                    **file_facts(
                        folder / name, pq.ParquetFile(folder / name).metadata.num_rows
                    ),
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


def _worker(connection, job: dict) -> None:
    """Runs one episode in a process of its own and sends a small summary.

    One process per episode returns all of its memory when it ends. A breach
    of the grant or a failed measurement goes to the parent with the answer.
    """
    guard = MemoryGuard(job["grant"])
    run = AccStudyRun(
        load_accelerometer_study(job["config"]),
        eligibility_only=job["eligibility_only"],
        manifest=job["manifest"],
        planned=job["planned"],
        memory=guard,
    )
    run.refused = job["refused"]
    try:
        with PeakSampler(guard):
            out = run.run_one(job["episode_id"], job["measures"], job["folder"])
    except MemoryMeasurementError as error:  # Before the episode was begun.
        names = run.study.profile.requested_measures(job["measures"])
        out = _no_answer(run, job["episode_id"], names, error, guard.stop_reason)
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
    run: AccStudyRun, episode_id: str, measures, error: Exception, reason: str | None
) -> dict:
    """The answer of an episode that :meth:`AccStudyRun.run_one` did not give."""
    return {
        "status": failed_status(run.keys(episode_id), measures, error, reason),
        "skipped": [],
        "products": [],
        "peak_rss": 0,
    }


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
    ``ids``. Admission, supervision and the second try of a worker whose
    estimate was too low are in ``execution.workers``; here is what an episode
    needs, gets and reports. Returns facts about the scheduling.
    """
    names = run.study.profile.requested_measures(measures)

    def job(episode_id: str) -> dict:
        return {
            "config": str(config),
            "eligibility_only": not run.access.allow_reads,
            "manifest": run.manifest,
            "planned": run.planned,
            "refused": run.refused,
            "episode_id": episode_id,
            "measures": measures,
            "folder": folders[episode_id],
        }

    def failed(episode_id: str, error: Exception, reason: str | None) -> dict:
        return _no_answer(run, episode_id, names, error, reason)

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
        need=lambda episode_id: run.estimate(episode_id, names),
        guard=run.memory,
        workers=workers,
        smallest_grant=budget.WORKER_BASE_BYTES,
        done=done,
        failed=failed,
        was_refused=lambda a: a["status"]["error_type"] == "MemoryBudgetError",
        join_tries=join_tries,
        tree_bytes=budget.tree_rss_bytes,
        reserve_bytes=PARENT_RESERVE_BYTES,
    )


# Attempts and publication ---------------------------------------------------------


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
        written[name] = file_facts(path, n_rows)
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


def _check_generation(
    folder: Path,
    written: dict,
    links: dict,
    ids: list[str],
    measures,
    guard: MemoryGuard,
) -> None:
    """A study is published only when it is whole and reads back."""

    def names_itself(name: str, metadata) -> bool:
        return json.loads(metadata[METADATA_KEY])["table"] == study_schema(name)["name"]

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
    status, _ = read_study_table(folder / "tables" / "status.parquet")
    products, _ = read_study_table(folder / "tables" / "products.parquet")
    if list(status["episode_id"].astype(str)) != ids:
        raise RuntimeError("The study tables do not hold every episode once.")
    want = {("quality_epoch", "quality"), *(("features_epoch", m) for m in measures)}
    have = check_references(
        folder, products.astype(object).to_dict("records"), before_each=fits
    )
    if any(not want <= have.get(i, set()) for i in ids):
        raise RuntimeError("An episode lacks a referenced epoch table.")


def read_epoch_table(
    root: str | Path, table: str, *, member: str | None = None
) -> pd.DataFrame:
    """Reads the epoch tables of a published study or of one attempt.

    Args:
        root: ``<output_dir>/accelerometer_observed/<profile>``, or the ``root`` a run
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


def read_measure_evidence(root: str | Path, measure: str) -> pd.DataFrame:
    """One measure of a study: value, coverage and rule results by epoch.

    Args:
        root: As :func:`read_epoch_table` takes it.
        measure: A stored measure id.

    Returns:
        :func:`eligibility.measure_evidence` over the stored tables: one row
        per device, epoch and rule set that covers this measure on its own. A
        measure without one is ``unassessed``. Common masks are targets of
        their own: ``read_epoch_table(root, "eligibility_epoch",
        member="<rule set>:common")``.
    """
    refuse_retired([measure])
    folder = (Path(root) / "tables").resolve().parent
    products, _ = read_study_table(folder / "tables" / "products.parquet")
    found = products.loc[products["table"] == "eligibility_epoch", "member"]
    rules = [
        read_epoch_table(folder, "eligibility_epoch", member=member)
        for member in sorted(set(found.astype(str)))
        if member.rpartition(":")[2] == measure
    ]
    return measure_evidence(
        read_epoch_table(folder, "quality_epoch"),
        read_epoch_table(folder, "features_epoch", member=measure),
        stack(rules, "eligibility_epoch") if rules else None,
    )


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
        ``housekeeping_problems`` lists what failed after the switch, such as
        an old generation that could not be removed; the study is published
        all the same.

    Raises:
        StudyInputError: A study table is invalid, contradicts the episodes or
            belongs to none of them, or a requested episode is not in the
            study (``UnknownEpisodeError``, also a ``KeyError``). No sensor
            file was opened.
        MemoryBreachError: The process tree was measured above the memory
            limit, however briefly. The attempt has failed and nothing is
            published. A step refused in advance fails its episode only.
        MemoryMeasurementError: The memory of the process tree could not be
            measured, however briefly. The attempt has failed likewise.
        UnsafeMigrationError: The study folder has result folders of an earlier
            layout that this file system cannot replace without a gap. They
            are as they were and nothing is published.
    """
    config = Path(config).resolve()
    study = load_accelerometer_study(config)
    profile = study.profile
    requested = profile.requested_measures(measures)
    guard = budget.guard_for(profile.computation)
    root = Path(study.study.output_dir) / OUTPUT_FOLDER / profile.profile
    attempt = Attempt(
        root,
        {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "eligibility_only": eligibility_only,
            "measures": list(requested),
            "published": False,
        },
        names=("tables", "links", "run.json"),
        keep=KEEP_GENERATIONS,
        switch=_point,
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
            memory=_memory(guard, state["results"], profile),
            seconds=round(time.monotonic() - started, 1),
        )
        raise
    memory = _memory(guard, state["results"], profile, summary["memory"])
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
    where = root if summary["published"] else attempt.folder
    return {
        **summary,
        "memory": memory,
        "housekeeping_problems": problems,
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
        # The first failed measurement; such an attempt is not published either.
        "failure": None if guard.failure is None else asdict(guard.failure),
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
    # The whole plan first: neither the inventory nor a file is looked at for a
    # request that cannot be met.
    planned = load_inputs(study)
    every = list(planned[0]["episode_id"].astype(str))
    ids = every
    if episodes is not None:
        unknown = sorted(set(episodes) - set(every))
        if unknown:
            raise UnknownEpisodeError(
                f"{len(unknown)} requested episodes are not in the study."
            )
        ids = [i for i in every if i in set(episodes)]
    run = state["run"] = AccStudyRun(
        study, eligibility_only=eligibility_only, planned=planned, memory=guard
    )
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
    links = _write_links(attempt.folder, run.inputs, ids)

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
        "study_inputs": run.inputs.report,
        "links": links,
        "tables": written,
    }
    if summary["published"]:
        _check_generation(attempt.folder, written, links, ids, requested, guard)
    guard.check("writing the run summary")
    summary["memory"] = _memory(guard, results, profile, {"workers": workers, **facts})
    (attempt.folder / "run.json").write_text(json.dumps(summary, indent=2) + "\n")

    # The last check and the switch are one step for the sampler: a breach or a
    # failed measurement is known before it, or was not part of this attempt.
    # Links and folders are prepared before and tidied after, while it samples.
    def deciding():
        return guard.deciding("publishing the study")

    if summary["published"]:
        attempt.publish(deciding)
    else:
        with deciding():
            pass
    return summary
