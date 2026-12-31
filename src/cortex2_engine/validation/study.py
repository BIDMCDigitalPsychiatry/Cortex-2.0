"""The runner of a validation study.

Layout under ``<output_dir>/validation/<name>/``::

    outcomes/<stage>/<unit>/       saved outcomes of every experiment
    scales/<length>/               a multimodal study of the recordings of a reference
                                   with windows of this length, where it is asked for
    attempts/<id>.json             what an attempt did and why it stopped
    attempts/<id>/                 output of an attempt that is not published
    generations/<id>/              a complete run: tables/, figures/ and run.json
    published -> generations/<id>  the last complete run
    tables, figures, run.json      -> published/...

Published multimodal studies are the reference. They are opened for reading only. The
rows of their recordings are read again for experiments without a saved outcome, and
for nothing else: every table and figure is made from saved outcomes and published
tables. ``reuse_only`` therefore allows new statistics, criteria and figures, and
refuses a new experiment.

One limit on memory holds for all of it, from the first published table that is read to
the last check. It is the lowest that this study, a reference or a sensor asks for.
"""

from __future__ import annotations

import json
import platform
import shutil
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version as installed
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from cortex2_engine.accelerometer.study.memory import MemoryGuard
from cortex2_engine.execution.memory import (
    MemoryBudgetError,
    MemoryMeasurementError,
    PeakSampler,
    peak_rss_bytes,
    physical_memory_bytes,
    tree_rss_bytes,
)
from cortex2_engine.execution.workers import run_in_workers
from cortex2_engine.io.checkpoints import StageKeys, stage_code_digest
from cortex2_engine.io.products import digest
from cortex2_engine.io.publication import Attempt, check_files, file_facts
from cortex2_engine.io.source_files import (
    InventoryError,
    RawReadNotAllowed,
    SourceReadError,
)
from cortex2_engine.multimodal.cohort import strata
from cortex2_engine.multimodal.config import ACC, SensorSettings
from cortex2_engine.multimodal.study import (
    MultimodalRun,
    check_multimodal_study,
    run_multimodal_study,
)
from cortex2_engine.validation.analyses import Analysis, fingerprint
from cortex2_engine.validation.config import QUESTIONS, ValidationStudy
from cortex2_engine.validation.figures import draw_figures
from cortex2_engine.validation.masks import (
    Experiment,
    NotIdentifiable,
    days_of,
    experiments_of,
    masks_of,
    placements_of,
)
from cortex2_engine.validation.matching import MATCHING_VERSION
from cortex2_engine.validation.ownership import (
    OWNERSHIP_VERSION,
    Ownership,
    OwnershipError,
)
from cortex2_engine.validation.proofs import OTHER_VERSION, time_of_other_versions
from cortex2_engine.validation.references import (
    Opened,
    Reference,
    activity_of,
    is_hourly,
    load_studies,
    open_reference,
    open_references,
)
from cortex2_engine.validation.scales import (
    Scale,
    ScaleFailed,
    choose_scales,
    study_for,
    windows_for,
)
from cortex2_engine.validation.tables import (
    BYTES_PER_TABLE_ROW,
    CODE_VERSION,
    PUBLISHED,
    SCALE_VERSION,
    SCHEMA_VERSION,
    OutcomeStore,
    footer_of,
    read_table,
    table_of,
    version_of,
    write_parts,
)
from cortex2_engine.validation.thresholds import check_epoch_rule
from cortex2_engine.validation.variants import (
    OUTCOMES,
    VARIANT_VERSION,
    LossFailed,
    ReferenceChanged,
    compute_cadence,
    compute_outcome,
    variant_code,
    with_candidates,
)
from cortex2_engine.windows.interval_sets import EMPTY, subtract

KEEP_GENERATIONS = 2
#: A worker process before it holds any data.
WORKER_BASE_BYTES = 256 * 1024**2
#: Each source file is read once for the sensor and once for the joint evidence.
PASSES = 2
#: The times between readings are taken in a pass of their own.
PASSES_OF_CADENCE = PASSES + 1
#: Errors whose text is written down: they hold no path or identifier.
_PLAIN_ERRORS = (
    RawReadNotAllowed,
    SourceReadError,
    InventoryError,
    MemoryBudgetError,
    MemoryMeasurementError,
    LossFailed,
    ReferenceChanged,
    OwnershipError,
    ScaleFailed,
)
_MISSING = (
    "Saved outcomes are missing or out of date, and this run may read no source file."
)
_SOFTWARE = ("numpy", "pandas", "pyarrow", "scipy", "pydantic")


def _text_of(error: BaseException | None) -> str | None:
    return str(error) if isinstance(error, _PLAIN_ERRORS) else None


# What is asked for --------------------------------------------------------------------


@dataclass
class Asked:
    """A run before any work: usable references, experiments and who they are for."""

    study: ValidationStudy
    references: dict[str, Reference]
    refused: dict[str, str]
    experiments: list[Experiment]
    #: Task -> label and enrollment. A task name shows neither.
    tasks: dict[str, tuple[str, str]]
    #: Which persons and enrollments of the references are the same.
    ownership: Ownership
    #: The share of physical memory that holds for everything.
    memory_fraction: float
    #: Where windows of each of the six lengths come from.
    scales: dict[str, Scale]

    @property
    def hourly(self) -> str | None:
        own = self.references.get(self.study.hourly)
        return self.study.hourly if own is not None and is_hourly(own) else None

    @property
    def cadence_label(self) -> str | None:
        """The one study whose recordings are described: others read the same ones."""
        if not self.study.wants("sampling"):
            return None
        labels = self.study.studies_of(self.study.loss)
        return next((s for s in labels if s in self.references), None)

    def of(self, label: str) -> list[Experiment]:
        return [e for e in self.experiments if e.study_label == label]


def ask(study: ValidationStudy, opened: Opened | None = None, memory=None) -> Asked:
    """Opens the references and lists the work. No recording is listed or opened.

    Args:
        opened: The study files, when they are read already.
        memory: Guard with their limit.

    Raises:
        OwnershipError: The references contradict each other about whose something is.
        ValueError: A rule for epochs is not in a reference.
        MemoryBudgetError, MemoryMeasurementError: A check does not fit in the limit.
    """
    opened = opened or load_studies(study)
    memory = memory or opened.guard()
    references, refused, ownership = open_references(study, opened, memory)
    chosen = []
    for e in experiments_of(study):
        own = references.get(e.study_label)
        if own is None:
            continue
        if e.family == "bins":
            bins = own.study.bins
            if (e.anchor, e.partial) == (bins.anchor, bins.partial):
                continue  # Published already.
        if e.family == "thinning" and ACC not in own.study.sensors:
            left = tuple(k for k in e.keep_one_of if k[0] in own.study.sensors)
            if not left:
                continue
            e = replace(e, keep_one_of=left)
        chosen.append(e)
    labels = dict.fromkeys(e.study_label for e in chosen)
    tasks = {
        digest([label, i])[:20]: (label, i)
        for label in labels
        for i in references[label].enrollments
    }
    check_epoch_rule(study, references, sorted(labels))
    scales = choose_scales(study, references) if study.wants("resolution") else {}
    return Asked(
        study, references, refused, chosen, tasks, ownership, opened.memory_fraction,
        scales,
    )  # fmt: skip


def _hours_of_another(asked: Asked, label: str, enrollment_id: str, memory=None):
    """What the hourly study can say of an enrollment of another study.

    Returns:
        The enrollment there; source -> time for which its accelerometer values hold here,
        or None for all of it; time that a different version reaches; why there is none.
    """
    hourly, ownership = asked.hourly, asked.ownership
    found = ownership.counterpart(label, enrollment_id, hourly)
    if found.enrollment_id is None:
        return found, None, EMPTY, found.reason
    linked = ownership.linked(label, enrollment_id, ACC) or None
    if linked is None:
        return found, None, EMPTY, None
    # An hour of another version says nothing of the activity in this one.
    changed, reason = time_of_other_versions(
        asked.references[label], enrollment_id,
        asked.references[hourly], found.enrollment_id, ACC, memory,
    )  # fmt: skip
    linked = {k: subtract(v, changed) for k, v in linked.items()}
    if reason is None and len(changed) and not any(len(v) for v in linked.values()):
        reason = OTHER_VERSION
    return found, linked, changed, reason


def availability(asked: Asked) -> list[dict]:
    """Every analysis with what it needs and, if it cannot be made, why."""
    study, out = asked.study, []

    def add(question, analysis, needs, reason=None, label=None) -> None:
        if label is not None and label in asked.refused:
            reason = f"reference_{asked.refused[label]}"
        state = "available" if reason is None else "unavailable"
        if not study.wants(question):
            state, reason = "not_requested", "not_in_the_study_file"
        out.append(
            {
                "question": question,
                "analysis": analysis,
                "study_label": label,
                "needs": needs,
                "state": state,
                "reason": reason,
            }
        )

    lost = study.studies_of(study.loss)
    others = [s for s in study.studies if s != study.hourly]
    hourly = None
    if study.hourly is None:
        hourly = "no_hourly_study"
    elif study.hourly in asked.references and asked.hourly is None:
        hourly = asked.references[study.hourly].hours.problem
    own = asked.references.get(study.hourly)
    known = own is not None and ACC in own.study.sensors
    active = hourly or (None if known else "no_hourly_accelerometer_values")

    def active_for(label) -> str | None:
        """Why no enrollment of a study can take activity from the hourly one."""
        if active or label not in asked.references:
            return active
        reasons = [
            _hours_of_another(asked, label, i)[-1]
            for i in asked.references[label].enrollments
        ]
        if None in reasons:
            return None
        return min(reasons, default="no_enrollment")

    for label in study.reliability.studies or list(study.studies):
        add("reliability", "two periods of a person", "published", None, label)
    for label in lost:
        add("reliability", "same recording with less evidence", "observations",
            None, label)  # fmt: skip
        for pattern in study.loss.patterns:
            add("sampling", f"loss: {pattern}", "observations", None, label)
        for place in study.loss.placements:
            why = active_for(label) if place in ("active", "quiet") else None
            add("sampling", f"outage at: {place}", "observations", why, label)
        reference = asked.references.get(label)
        for stream in study.loss.thin:
            used = reference is None or stream in reference.study.sensors
            add("sampling", f"thinned: {stream}", "observations",
                None if used else "sensor_not_in_the_study", label)  # fmt: skip
        for kind in study.mechanisms.kinds:
            why = active_for(label) if kind == "activity" else None
            add("missingness", f"made loss: {kind}", "observations", why, label)
        add("resolution", "independent and synchronized loss", "observations",
            None, label)  # fmt: skip
    if asked.cadence_label or not study.wants("sampling"):
        add("sampling", "recorded times", "observations", None, asked.cadence_label)
    else:
        add("sampling", "recorded times", "observations", "no_usable_reference")
    has_acc = any(ACC in r.study.sensors for r in asked.references.values())
    why = None if study.timing.known_motion else "switched_off"
    add("sampling", "one known motion at several schedules", "made_up",
        why or (None if has_acc else "no_accelerometer_profile"))  # fmt: skip
    add("sampling", "drift of a clock", "observations", "no_outside_clock")
    for name in ("hours, outages and co-missingness", "later observability"):
        why = hourly if name.startswith("hours") else active
        add("missingness", name, "published", why,
            None if study.hourly is None else study.hourly)  # fmt: skip
    for label in others:
        add("missingness", "accounting and populations", "published", None, label)
        add("resolution", "published bins, support and eligibility", "published",
            None, label)  # fmt: skip
    for label in lost:
        add("thresholds", "rules in use", "observations", None, label)
        grid = study.thresholds
        add("thresholds", "candidate rules", "observations",
            None if grid.candidates else "no_candidates_in_the_study_file",
            label)  # fmt: skip
        add("thresholds", "recommendation", "observations",
            _no_recommendation(study, asked.references.get(label)), label)  # fmt: skip
    for label in study.studies_of(study.resolution):
        add("resolution", "bins with other anchors and cut bins", "observations",
            None, label)  # fmt: skip
    for name, scale in asked.scales.items():
        needs = "observations" if scale.is_computed else "published"
        add("resolution", f"windows of: {name}", needs, scale.reason)
        out[-1]["study_label"] = scale.label
    for width in ("1 minute", "5 minutes", "1 hour"):
        add("resolution", f"GPS measures over {width}", "published",
            "defined_for_utc_days_and_clinical_weeks_only")  # fmt: skip
    return out


def _no_recommendation(study: ValidationStudy, reference) -> str | None:
    grid = study.thresholds
    if not grid.max_error or not grid.candidates:
        return "no_candidate_or_largest_error_in_the_study_file"
    if study.is_synthetic:
        return "made_up_recordings"
    if reference is not None:
        n = reference.plan.enrollments["participant_id"].nunique()
        if n < 2 * grid.min_participants:
            return "too_few_participants"
    return None


#: Kept by a worker between the experiments of an enrollment.
KEPT_BYTES = 1024**3


# One enrollment -------------------------------------------------------------------------


def _timing_code() -> str:
    here = Path(__file__).resolve().parent
    return digest([variant_code(), stage_code_digest([here / "timing.py"])])


class ValidationRun:
    """Everything one process needs to carry out the experiments of an enrollment.

    Args:
        asked: The run.
        memory: Guard of this process.
        reuse_only: Open no source file.
    """

    def __init__(self, asked: Asked, *, memory: MemoryGuard, reuse_only: bool):
        self.asked, self.study = asked, asked.study
        self.memory, self.reuse_only = memory, reuse_only
        self.store = OutcomeStore(self.study.root / "outcomes")
        self.n_files_opened = 0
        self._settings: dict[str, Any] = {}

    def _base(self, label: str) -> MultimodalRun:
        return self.asked.references[label].saved_run(self.memory)

    def _with_candidates(self, label: str):
        if label not in self._settings:
            self._settings[label] = with_candidates(
                self.asked.references[label], self.study.thresholds.profiles
            )
        return self._settings[label]

    def estimate(self, task: str) -> int:
        """Most memory that a worker should need. It opens no source file.

        A process keeps some memory from one experiment to the next, so more is asked
        for than one run of the enrollment needs. Every step checks itself again.
        """
        label, enrollment_id = self.asked.tasks[task]
        try:
            return KEPT_BYTES + self._base(label).estimate(enrollment_id)
        except InventoryError:  # Told when the enrollment is run.
            return WORKER_BASE_BYTES

    def owner(self, label: str, enrollment_id: str) -> dict[str, str]:
        own = self.asked.references[label].plan.enrollments
        own = own[own["enrollment_id"] == enrollment_id].iloc[0]
        names = ("study_id", "participant_id", "enrollment_id")
        return {"study_label": label, **{k: str(own[k]) for k in names}}

    def _keys(self, label: str, enrollment_id: str) -> StageKeys:
        reference = self.asked.references[label]
        return StageKeys(
            {
                "versions": [CODE_VERSION, SCHEMA_VERSION, VARIANT_VERSION],
                "reference": reference.id,
                "enrollment": digest(enrollment_id),
                "files": reference.files_of(enrollment_id, self._base(label)),
            },
            {"outcome": variant_code(), "cadence": _timing_code()},
        )

    def _activity(self, label: str, enrollment_id: str):
        """Activity of the same person at the same time, from the hourly study.

        Returns:
            The activity or None, why there is none, and what it rests on.
        """
        hourly = self.asked.hourly
        if hourly is None:
            return None, None, None
        found, linked, changed, reason = _hours_of_another(
            self.asked, label, enrollment_id, self.memory
        )
        if reason is not None:
            return None, reason, None
        activity = activity_of(
            self.asked.references[hourly],
            self.study.activity_measure,
            found.enrollment_id,
            self.memory,
            (found.start_ms, found.end_ms),
            linked,
        )
        basis = [OWNERSHIP_VERSION, digest([asdict(found), changed.tolist()])]
        return activity, None, basis

    def stages(
        self, task: str, placed: list[dict] | None = None
    ) -> Iterator[tuple[str, dict | None, Any]]:
        """Name, dependencies and work of every saved stage of an enrollment.

        The work is an experiment with its masks, ``cadence``, or for an experiment
        that the recordings give no basis for, the reason; it then has no dependencies.

        Args:
            placed: Takes what was asked for and made of every placed outage.
        """
        label, enrollment_id = self.asked.tasks[task]
        study, reference = self.study, self.asked.references[label]
        keys = self._keys(label, enrollment_id)
        own = reference.plan.enrollments.set_index("enrollment_id").loc[enrollment_id]
        clock = reference.study.windows
        days = days_of(
            int(own["start_ms"]), int(own["end_ms"]), clock.timezone, clock.day_start
        )
        activity = why = basis = None
        experiments = self.asked.of(label)
        if any(_needs_activity(e) for e in experiments):
            activity, why, basis = self._activity(label, enrollment_id)
        candidates = {
            k: v.model_dump(mode="json") for k, v in study.thresholds.profiles.items()
        }
        for e in experiments:
            name, masks, reason = f"outcome-{e.id}", None, None
            try:
                if why is not None and _needs_activity(e):
                    raise NotIdentifiable(why)
                masks = masks_of(
                    e,
                    seed=study.seed,
                    enrollment_id=enrollment_id,
                    days=days,
                    timezone=clock.timezone,
                    activity=activity,
                )
            except NotIdentifiable as error:
                reason = str(error)
            if placed is not None and e.family == "placement":
                placed += [
                    {"experiment_id": e.id, **row, "reason": reason}
                    for row in placements_of(e, masks, days, clock.timezone)
                ]
            if masks is None:
                yield name, None, reason
                continue
            inputs = {
                "experiment": asdict(e),
                "candidates": candidates,
                "day_fraction": study.day_support_fraction,
            }
            if e.is_random:
                inputs["seed"] = study.seed
            if _needs_activity(e):
                inputs["activity"] = [activity.fingerprint(), *basis]
            yield name, keys.record(name, "outcome", **inputs), (e, masks)
        if label == self.asked.cadence_label:
            timing = study.timing.model_dump(
                mode="json", exclude={"known_motion", "known_motion_minutes"}
            )
            yield "cadence", keys.record("cadence", "cadence", timing=timing), "cadence"

    def unit(self, task: str) -> str:
        return digest(list(self.asked.tasks[task]))[:24]

    def is_saved(self, task: str, stage: str, dependencies: dict) -> bool:
        record = self.store.record(stage, self.unit(task))
        return record is not None and record.get("key") == digest(dependencies)

    def run_one(self, task: str, folder: Path) -> dict:
        """Loads or computes every outcome of an enrollment and joins them in a folder."""
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        before = self.n_files_opened
        status = {
            **self.owner(*self.asked.tasks[task]),
            "processing_state": "complete",
            "n_experiments": 0,
            "n_reused": 0,
            "n_computed": 0,
            "n_not_identifiable": 0,
            "reasons": None,
            "control": "not_run",
            "n_files_opened": 0,
            "stop_reason": None,
            "error_type": None,
            "error": None,
        }
        stages: Counter[str] = Counter()
        try:
            self._run_stages(task, folder, status, stages)
        except Exception as error:  # noqa: BLE001 - recorded, and never published
            shutil.rmtree(folder, ignore_errors=True)
            _set_failed(status, error, self.memory)
        status["n_files_opened"] = self.n_files_opened - before
        return {"status": status, "stages": dict(stages), "peak_rss": peak_rss_bytes()}

    def _run_stages(self, task, folder: Path, status: dict, stages: Counter) -> None:
        owner = {k: status[k] for k in list(status)[:4]}
        joined: dict[str, list[pd.DataFrame]] = {n: [] for n in _JOINED}
        reasons, n_rows, placed = set(), 0, []
        for name, inputs, work in self.stages(task, placed):
            is_experiment = name != "cadence"
            status["n_experiments"] += is_experiment
            if inputs is None:
                status["n_not_identifiable"] += 1
                reasons.add(work)
                continue
            tables = self.store.load(
                name, self.unit(task), inputs, identity=owner, memory=self.memory
            )
            word = "reused" if tables is not None else "computed"
            if tables is None:
                if self.reuse_only:
                    raise RawReadNotAllowed(_MISSING)
                tables = self._compute(task, work, owner, folder / "work")
                self.store.save(
                    name, self.unit(task), inputs, tables, identity=owner,
                    memory=self.memory,
                )  # fmt: skip
            family = work[0].family if is_experiment else "cadence"
            stages[f"{family}:{word}"] += 1
            status[f"n_{word}"] += is_experiment
            if family == "control":
                status["control"] = "same"
            for table, rows in tables.items():
                joined[table].append(rows)
                n_rows += len(rows)
            self.memory.check("the next experiment")
        status["reasons"] = "|".join(sorted(reasons)) or None
        placed = [{**owner, **row} for row in placed]
        joined[PLACED].append(table_of(placed, PLACED))
        self.memory.require(n_rows * BYTES_PER_TABLE_ROW, "joining saved outcomes")
        for name, parts in joined.items():
            write_parts(iter(parts), folder / f"{name}.parquet", name, {})

    def _compute(self, task, work, owner, folder) -> dict[str, pd.DataFrame]:
        label, enrollment_id = self.asked.tasks[task]
        reference = self.asked.references[label]
        base = self._base(label)
        common = {
            "settings": self._with_candidates(label),
            "made": base.sensors.inventories(),
            "folder": folder,
            "memory": self.memory,
        }
        if work == "cadence":
            plan = reference.plan
            words = strata(plan.links, plan.enrollments)["phone_platform"]
            rows, n = compute_cadence(
                reference, enrollment_id, timing=self.study.timing, owner=owner,
                platform=words[enrollment_id], **common,
            )  # fmt: skip
            self.n_files_opened += n
            return {"cadence": table_of(rows, "cadence")}
        experiment, masks = work
        rows, n = compute_outcome(
            reference, experiment, enrollment_id, masks,
            owner={**owner, "experiment_id": experiment.id},
            day_fraction=self.study.day_support_fraction, **common,
        )  # fmt: skip
        self.n_files_opened += n
        return {name: table_of(rows[name], name) for name in OUTCOMES}


#: Made anew from the masks in every run, since no recording is needed for it.
PLACED = "outage_placements"
_JOINED = (*OUTCOMES, "cadence", PLACED)


def _needs_activity(e: Experiment) -> bool:
    return e.placement in ("active", "quiet") or e.mechanism == "activity"


def _set_failed(status: dict, error: Exception, memory) -> None:
    stopped = isinstance(error, (MemoryBudgetError, MemoryMeasurementError))
    status.update(
        processing_state="failed",
        stop_reason=memory.stop_reason if stopped else None,
        error_type=type(error).__name__,
        error=_text_of(error),
    )


# Workers --------------------------------------------------------------------------------


def _worker(connection, job: dict) -> None:
    """Runs one enrollment in a process of its own and sends a small summary."""
    guard = MemoryGuard(job["grant"])
    run = ValidationRun(job["asked"], memory=guard, reuse_only=job["reuse_only"])
    try:
        with PeakSampler(guard):
            out = run.run_one(job["task"], job["folder"])
    except MemoryMeasurementError as error:  # Before the work was begun.
        out = _no_answer(run, job["task"], error)
    connection.send(
        {
            **out,
            "peak_tree": guard.peak_bytes,
            "breach": guard.breach,
            "failure": guard.failure,
        }
    )
    connection.close()


def _no_answer(run: ValidationRun, task: str, error, reason=None) -> dict:
    counts = dict.fromkeys(
        ("n_experiments", "n_reused", "n_computed", "n_not_identifiable",
         "n_files_opened"), 0,
    )  # fmt: skip
    status = {**run.owner(*run.asked.tasks[task]), **counts}
    status |= {"control": "not_run", "reasons": None}
    _set_failed(status, error, run.memory)
    status["stop_reason"] = reason or status["stop_reason"]
    return {"status": status, "stages": {}, "peak_rss": 0}


def _without_runs(asked: Asked) -> Asked:
    """For another process: its references open their inventories themselves."""
    own = {k: replace(r, _runs={}) for k, r in asked.references.items()}
    return replace(asked, references=own)


def _run_workers(run: ValidationRun, folders, workers: int, done) -> dict:
    asked = _without_runs(run.asked)

    def job(task: str) -> dict:
        return {
            "asked": asked,
            "reuse_only": run.reuse_only,
            "task": task,
            "folder": folders[task],
        }

    def join_tries(answer: dict, before: dict) -> None:
        answer["status"]["n_files_opened"] += before["status"]["n_files_opened"]

    return run_in_workers(
        list(folders),
        target=_worker,
        job=job,
        need=run.estimate,
        guard=run.memory,
        workers=workers,
        smallest_grant=WORKER_BASE_BYTES,
        done=done,
        failed=lambda task, error, reason: _no_answer(run, task, error, reason),
        was_refused=lambda a: a["status"]["error_type"] == "MemoryBudgetError",
        join_tries=join_tries,
        tree_bytes=tree_rss_bytes,
    )


# Windows of other lengths ----------------------------------------------------------------


def _scale_study(asked: Asked, scale: Scale):
    """The study of a computed scale, its table of windows, and what it is made from."""
    study, reference = asked.study, asked.references[scale.label]
    own = study_for(
        scale, reference, study.root / "scales" / scale.name, asked.memory_fraction,
        study.computation.workers,
    )  # fmt: skip
    table = windows_for(
        scale.name, reference.plan, reference.study.windows,
        study.resolution.scales.days,
    )  # fmt: skip
    text = table.to_csv(index=False, lineterminator="\n")
    return own, text, {"reference": reference.id, "windows": digest(text)}


def _is_known(own, made_from: dict) -> bool:
    """Whether the folder of a scale is of these windows and this reference."""
    try:
        note = json.loads((own.output_dir / "made_from.json").read_text())
    except (OSError, ValueError):
        return False
    return note == made_from


def _is_made(own, made_from: dict, guard) -> bool:
    """Whether a scale is published for these windows and this reference."""
    if not _is_known(own, made_from):
        return False
    try:
        check_multimodal_study(own, memory=guard)
    except (MemoryBudgetError, MemoryMeasurementError):
        raise
    except (OSError, ValueError, RuntimeError):
        return False
    return True


def make_scales(asked: Asked, guard: MemoryGuard, *, reuse_only: bool, opened: list):
    """The published windows of every scale, made now where that is asked for.

    Args:
        opened: Takes the raw access of every multimodal run that was needed.

    Returns:
        Scale -> :class:`~cortex2_engine.validation.references.Reference`. A recording
        that changed after the reference was published gives a length of the new version;
        :mod:`~cortex2_engine.validation.matching` then compares the two where they agree.

    Raises:
        ScaleFailed: A length that was asked for could not be made.
    """
    out = {}
    for name, scale in asked.scales.items():
        if scale.label is None:
            continue
        if not scale.is_computed:
            out[name] = asked.references[scale.label]
            continue
        own, text, made_from = _scale_study(asked, scale)
        folder = own.output_dir
        if not _is_made(own, made_from, guard):
            if not _is_known(own, made_from):
                if reuse_only:
                    raise ScaleFailed(f"Windows of {name} are not saved. {_MISSING}")
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "made_from.json").unlink(missing_ok=True)
                (folder / "windows.csv").write_text(text)
            # What is saved of these windows is used, such as after an update.
            summary = run_multimodal_study(own, reuse_only=reuse_only)
            opened.append(summary["raw_access"])
            if not summary["published"]:
                raise ScaleFailed(
                    f"Windows of {name} could not be made: {summary['failed']} "
                    f"enrollments failed with {sorted(summary['errors'])}."
                )
        guard.check("opening the windows of a scale")
        found = open_reference(scale.label, own, SensorSettings(own), guard)
        (folder / "made_from.json").write_text(json.dumps(made_from) + "\n")
        out[name] = found
    return out


# The run --------------------------------------------------------------------------------


def _versions() -> dict[str, str]:
    return {
        "validation": CODE_VERSION,
        "schema": SCHEMA_VERSION,
        "variants": VARIANT_VERSION,
        "lengths": f"{SCALE_VERSION}:{MATCHING_VERSION}",
    }


def _software() -> dict[str, str]:
    own = {name: installed(name) for name in _SOFTWARE}
    return {"python": platform.python_version(), **own}


def plan_validation(study: ValidationStudy) -> dict:
    """What a run would do. Nothing is computed, written, or opened of a recording.

    Returns:
        References, analyses with reasons, experiments, the work that is left, the
        source files it would open, and the limits on memory.

    Raises:
        OwnershipError, ValueError, MemoryBudgetError, MemoryMeasurementError: See
            :func:`ask`.
    """
    opened = load_studies(study)
    guard = opened.guard()
    with PeakSampler(guard):
        plan = _plan(ask(study, opened, guard), guard)
        guard.check("showing the plan")
    return plan


def _plan(asked: Asked, guard: MemoryGuard) -> dict:
    study = asked.study
    run = ValidationRun(asked, memory=guard, reuse_only=True)
    work = Counter(
        n_stages=0, n_saved=0, n_to_compute=0, n_not_identifiable=0,
        n_scales_to_compute=0,
    )  # fmt: skip
    raw = Counter(files_at_most=0, bytes_at_most=0)
    largest, problems = 0, Counter()
    for task, (label, enrollment_id) in asked.tasks.items():
        try:
            files = asked.references[label].files_of(enrollment_id, run._base(label))
            stages = list(run.stages(task))
        except InventoryError:
            problems["the inventories of a reference are gone"] += 1
            continue
        sizes = [f["size_bytes"] for _, _, own in files for f in own]
        largest = max(largest, run.estimate(task))
        for name, inputs, _ in stages:
            work["n_stages"] += 1
            if inputs is None:
                work["n_not_identifiable"] += 1
            elif run.is_saved(task, name, inputs):
                work["n_saved"] += 1
            else:
                work["n_to_compute"] += 1
                passes = PASSES_OF_CADENCE if name == "cadence" else PASSES
                raw["files_at_most"] += passes * len(sizes)
                raw["bytes_at_most"] += passes * sum(sizes)
    scales = {}
    for name, scale in asked.scales.items():
        scales[name] = {**asdict(scale), "required_input": scale.required_input}
        if not scale.is_computed:
            continue
        own, _, made_from = _scale_study(asked, scale)
        scales[name]["is_saved"] = _is_made(own, made_from, guard)
        if scales[name]["is_saved"]:
            continue
        reference = asked.references[scale.label]
        for enrollment in reference.enrollments:
            for _, _, files in reference.files_of(enrollment, run._base(scale.label)):
                raw["files_at_most"] += PASSES * len(files)
                raw["bytes_at_most"] += PASSES * sum(f["size_bytes"] for f in files)
        work["n_scales_to_compute"] += 1
    needs_none = not work["n_to_compute"] and not work["n_scales_to_compute"]
    kinds = Counter((e.study_label, e.family) for e in asked.experiments)
    return {
        "name": study.name,
        "is_synthetic": study.is_synthetic,
        "scales": scales,
        "references": [
            {
                **row,
                "published_utc": own.summary["created_utc"],
                "recordings_problem": own.recordings_problem,
            }
            for row, own in zip(
                _reference_rows(asked), asked.references.values(), strict=True
            )
        ],
        "refused_references": asked.refused,
        "analyses": availability(asked),
        "experiments": {f"{a}:{b}": n for (a, b), n in sorted(kinds.items())},
        "work": {
            **work,
            "n_enrollments": len(asked.tasks),
            "bootstrap_draws_per_estimate": study.statistics.n_bootstrap,
            "problems": dict(problems),
        },
        "raw_access": {**raw, "possible_with_reuse_only": needs_none},
        "memory": {
            "physical_bytes": physical_memory_bytes(),
            "memory_fraction": asked.memory_fraction,
            "budget_bytes": guard.limit_bytes,
            "largest_estimate_bytes": largest,
            "workers": min(study.computation.workers, max(len(asked.tasks), 1)),
        },
    }


def _reference_rows(asked: Asked) -> list[dict]:
    out = []
    for label, own in asked.references.items():
        people = own.plan.enrollments
        out.append(
            {
                "study_label": label,
                "reference_id": own.id,
                "gps_workflow": own.workflow,
                "window_kind": own.study.windows.kind,
                "is_hourly": is_hourly(own),
                "hourly_problem": own.hours.problem,
                "n_whole_hours": len(own.hours.table),
                "n_other_windows": own.hours.n_parts,
                "n_repeated_hours": own.hours.n_again,
                "settings_hash": own.summary["settings_hash"],
                "plan_fingerprint": own.summary["plan_fingerprint"],
                "n_participants": int(people["participant_id"].nunique()),
                "n_enrollments": len(people),
                "n_windows": len(own.plan.windows),
            }
        )
    return out


def _memory(guard, results, fraction, more=None) -> dict:
    reasons = [r["status"]["stop_reason"] for r in results]
    return {
        **(more or {}),
        "physical_bytes": physical_memory_bytes(),
        "memory_fraction": fraction,
        "budget_bytes": guard.limit_bytes,
        "peak_aggregate_rss_bytes": guard.peak_bytes,
        "peak_rss_bytes_per_process": int(max([r["peak_rss"] for r in results] or [0])),
        "sampling_interval_s": PeakSampler.INTERVAL_S,
        "stop_reason": guard.stop_reason or next((r for r in reasons if r), None),
        "breach": None if guard.breach is None else asdict(guard.breach),
        "failure": None if guard.failure is None else asdict(guard.failure),
    }


def _raw_access(run: ValidationRun | None, results, scales=()) -> dict[str, int]:
    opened = sum(r["status"]["n_files_opened"] for r in results)
    # Work that was interrupted left no result; the counter still knows.
    opened = max(int(opened), 0 if run is None else run.n_files_opened)
    opened += sum(s["files_opened"] for s in scales)
    scans = sum(s["inventory_scans"] for s in scales)
    return {"inventory_scans": scans, "files_opened": opened, "total": scans + opened}


def run_validation(study: ValidationStudy, *, reuse_only: bool = False) -> dict:
    """Carries out the experiments, analyses them and publishes the result.

    Args:
        study: From :func:`load_validation_study` or made in Python.
        reuse_only: Open no source file. Without the saved outcomes it needs, the run
            is not published and says so; an earlier result stays.

    Returns:
        The run summary with ``root``: the study folder when this run was published,
        else the folder of the attempt.

    Raises:
        MemoryBreachError, MemoryMeasurementError: The process tree passed the limit
            or could not be measured. Nothing is published.
        MemoryBudgetError: A table does not fit. Nothing is published.
        OwnershipError: The references contradict each other about whose something is.
            No recording was listed or opened, and nothing is published.
    """
    opened = load_studies(study)
    fraction, guard = opened.memory_fraction, opened.guard()
    attempt = Attempt(
        study.root,
        {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reuse_only": reuse_only,
            "published": False,
        },
        names=("tables", "figures", "run.json"),
        keep=KEEP_GENERATIONS,
    )
    started = time.monotonic()
    state: dict[str, Any] = {"run": None, "results": [], "scales": []}
    try:
        with PeakSampler(guard):
            asked = ask(study, opened, guard)
            summary = _run_attempt(attempt, state, asked, guard, fraction, reuse_only)
    except BaseException as error:
        attempt.discard_parts()
        if attempt.published:  # Interrupted after the switch: the result is new.
            attempt.note(state="published", error_type=type(error).__name__)
            raise
        (attempt.folder / "run.json").unlink(missing_ok=True)
        attempt.note(
            state="failed" if isinstance(error, Exception) else "interrupted",
            error_type=type(error).__name__,
            error=_text_of(error),
            raw_access=_raw_access(state["run"], state["results"], state["scales"]),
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


def _run_attempt(attempt, state, asked: Asked, guard, fraction, reuse_only) -> dict:
    study = asked.study
    run = state["run"] = ValidationRun(asked, memory=guard, reuse_only=reuse_only)
    folders = {t: attempt.parts / f"{n:05d}" for n, t in enumerate(asked.tasks)}
    results = state["results"]
    not_published, facts = [], {}
    workers = min(study.computation.workers, len(folders))
    if asked.refused:
        not_published.append("a reference study cannot be used")
        folders = {}
    elif workers > 1:
        facts = _run_workers(run, folders, workers, results)
    else:
        for task, folder in folders.items():
            results.append(run.run_one(task, folder))
            guard.check("the next enrollment")
    statuses = [r["status"] for r in results]
    failed = sum(s["processing_state"] != "complete" for s in statuses)
    if failed:
        not_published.append("not every enrollment is complete")
    scales: dict[str, Reference] = {}
    if not not_published:
        try:
            scales = make_scales(
                asked, guard, reuse_only=reuse_only, opened=state["scales"]
            )
        except ScaleFailed as error:
            not_published.append(str(error))
    chosen = fingerprint(study)
    footer = {"settings_hash": chosen, "code_version": CODE_VERSION, "name": study.name}
    tables = attempt.folder / "tables"
    tables.mkdir()
    written: dict[str, dict] = {}

    def write(name: str, parts: Iterable[pd.DataFrame]) -> None:
        guard.check("writing tables")
        path = tables / f"{name}.parquet"
        written[name] = file_facts(path, write_parts(parts, path, name, footer))

    write("status", [table_of(statuses, "status")])
    write("references", [table_of(_reference_rows(asked), "references")])
    write("availability", [table_of(availability(asked), "availability")])
    figures: dict[str, dict] = {}
    if not not_published:
        figures = _analyse(attempt, asked, list(folders.values()), guard, write, scales)
    shutil.rmtree(attempt.parts)
    _same_references(asked)
    stages: Counter[str] = Counter()
    for result in results:
        stages.update(result["stages"])
    kinds = Counter((e.study_label, e.family) for e in asked.experiments)
    summary = {
        "name": study.name,
        "version": study.version,
        "is_synthetic": study.is_synthetic,
        "questions": {str(n): q for n, q in QUESTIONS.items() if study.wants(q)},
        "settings_hash": chosen,
        "settings": study.model_dump(
            mode="json", exclude={"output_dir", "studies", "computation"}
        ),
        "seed": study.seed,
        "random_streams": "sha256 of the seed and of what is drawn; no order counts",
        "references": {k: r.id for k, r in asked.references.items()},
        "refused_references": asked.refused,
        "reuse_only": reuse_only,
        "attempt": attempt.id,
        "published": not not_published,
        "not_published_because": not_published,
        "created_utc": attempt.record["created_utc"],
        "experiments": {f"{a}:{b}": n for (a, b), n in sorted(kinds.items())},
        "n_enrollments": len(statuses),
        "complete": len(statuses) - failed,
        "failed": failed,
        "errors": dict(Counter(s["error_type"] for s in statuses if s["error_type"])),
        "error_texts": sorted({s["error"] for s in statuses if s["error"]}),
        "stages": dict(sorted(stages.items())),
        "scales": {
            k: {**asdict(s), "reference_id": scales[k].id if k in scales else None}
            for k, s in asked.scales.items()
        },
        "raw_access": _raw_access(run, results, state["scales"]),
        "code": {**_versions(), "stage_code": _timing_code()},
        "software": _software(),
        "memory": None,
        "tables": written,
        "figures": figures,
    }
    if summary["published"]:
        _check_generation(attempt.folder, summary, guard)
    guard.check("writing the run summary")
    summary["memory"] = _memory(guard, results, fraction, {"workers": workers, **facts})
    (attempt.folder / "run.json").write_text(json.dumps(summary, indent=2) + "\n")

    # The last check and the switch are one step for the sampler, as in every workflow.
    def deciding():
        return guard.deciding("publishing the run")

    if summary["published"]:
        attempt.publish(deciding)
    else:
        with deciding():
            pass
    return summary


def _analyse(attempt, asked: Asked, folders, guard, write, scales) -> dict[str, dict]:
    """Every other table, then the figures from these tables alone."""

    def saved(name: str) -> Iterator[pd.DataFrame]:
        for folder in folders:
            path = folder / f"{name}.parquet"
            n_rows = pq.ParquetFile(path).metadata.num_rows
            guard.require(n_rows * BYTES_PER_TABLE_ROW, "joining saved outcomes")
            yield read_table(path)[0]

    joined = attempt.parts / "joined"
    joined.mkdir(parents=True, exist_ok=True)
    for name in OUTCOMES:
        write_parts(saved(name), joined / f"{name}.parquet", name, {})
    write("cadence", saved("cadence"))
    write(PLACED, saved(PLACED))
    for folder in folders:
        shutil.rmtree(folder)
    tables = attempt.folder / "tables"
    analysis = Analysis(
        asked.study, asked.references, asked.experiments, joined, guard, write,
        tables, asked.ownership, asked.hourly, asked.cadence_label,
        scales=asked.scales, of_scales=scales,
    )  # fmt: skip
    analysis.run()
    return draw_figures(
        attempt.folder / "figures", analysis.made, asked.study, memory=guard
    )


def _same_references(asked: Asked) -> None:
    """The references are still those that the run began with."""
    for own in asked.references.values():
        now = json.loads((own.folder / "run.json").read_text())
        if now["tables"] != own.summary["tables"]:
            raise RuntimeError("A reference study was published anew during the run.")


def _names_itself(name: str, metadata) -> bool:
    footer = footer_of(metadata)
    ours = (name, version_of(name))
    return (footer.get("table"), footer.get("schema_version")) == ours


def _check_generation(folder: Path, summary: dict, guard) -> None:
    """A result counts only when it is whole and reads back."""
    if set(summary["tables"]) != set(PUBLISHED):
        raise RuntimeError("The run does not have every table.")
    check_files(
        folder / "tables",
        summary["tables"],
        "validation table",
        before_each=lambda: guard.check("checking the run"),
        describes=_names_itself,
    )
    for name, facts in summary["figures"].items():
        path = folder / "figures" / name
        if not path.is_file() or file_facts(path, 0)["sha256"] != facts["sha256"]:
            raise RuntimeError("A figure does not read back.")


def check_validation(study: ValidationStudy) -> dict:
    """Whether the published result is whole and answers this file and its references.

    Returns:
        ``run.json`` of the result.

    Raises:
        RuntimeError: There is none, a file is missing or changed, or it was made with
            other settings, from other references or by another version.
        MemoryBudgetError, MemoryMeasurementError: The check does not fit in the limit
            of the run, or its memory passed it or could not be measured.
    """
    path = study.root / "run.json"
    if not path.is_file():
        raise RuntimeError("There is no published validation run.")
    summary = json.loads(path.read_text())
    if not summary["published"]:
        raise RuntimeError("The manifest is that of an unpublished run.")
    if {k: summary["code"].get(k) for k in _versions()} != _versions():
        raise RuntimeError("The published run was made by another version.")
    if summary["settings_hash"] != fingerprint(study):
        raise RuntimeError("The published run was made with other settings.")
    opened = load_studies(study)
    guard = opened.guard()
    with PeakSampler(guard):
        references, refused, _ = open_references(study, opened, guard)
        if refused or {k: r.id for k, r in references.items()} != summary["references"]:
            raise RuntimeError(
                "The published run was made from other reference studies."
            )
        _check_generation(study.root, summary, guard)
        guard.check("returning the check")
    return summary


__all__ = [
    "check_validation",
    "plan_validation",
    "run_validation",
]
