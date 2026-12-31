"""Computes a published study again after rows were left out.

A mask stands between a source file and the sensor's own workflow. Everything after
it is that workflow: its checks, rules, epochs, days, places, eligibility and the joint
figures, over the requested windows and with the ownership of the published study. No
summary is scaled, and nothing is put in the place of a row.

The place references of GPS are files of their own, frozen before this run. They stay as
they are, although they can rest on fixes that an experiment removes. A comparison is
therefore conditional on the places being known.

Readings are assigned to the quarters of a window while their times are at hand. The four
quarters divide the time from its start to its end, both as requested, into equal and
half-open parts. A window that was cut or has gaps keeps these quarters: a quarter of
which nothing is requested holds no reading, and ``n_quarters_requested`` tells it from
one that was asked for. Other windows have no part in it.

The recording is read once more for every experiment, and only what a sensor needs is
held at a time. All output goes to a temporary folder that is removed.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.study import episode as acc_pipeline
from cortex2_engine.accelerometer.study.measures import MEASURES, ORIGINAL_JERK
from cortex2_engine.accelerometer.study.profile import EligibilityProfile
from cortex2_engine.io.checkpoints import stage_code_digest
from cortex2_engine.io.products import digest
from cortex2_engine.multimodal import evidence as joint_evidence
from cortex2_engine.multimodal.config import ACC, STREAMS, SensorSettings
from cortex2_engine.multimodal.sensors import SEVERAL, SEVERAL_SOURCES, part_name
from cortex2_engine.multimodal.study import RECORDINGS, MultimodalRun
from cortex2_engine.multimodal.tables import OF_UNIT
from cortex2_engine.multimodal.tables import table_of as joint_table
from cortex2_engine.quality import ambient_light_pipeline, gps_pipeline
from cortex2_engine.validation.masks import Experiment, Mask
from cortex2_engine.validation.references import Reference
from cortex2_engine.validation.timing import NOT_5HZ, add_repeats, cadence_rows
from cortex2_engine.windows.interval_sets import (
    EMPTY,
    intersect,
    length,
    length_within,
    subtract,
    unite,
)

VARIANT_VERSION = "2.0"
OUTCOMES = ("outcome_windows", "outcome_measures", "outcome_rules", "outcome_joint")
#: Families whose joint figures are kept.
WITH_JOINT = ("control", "synchrony", "bins")


class ReferenceChanged(RuntimeError):
    """Computing without any loss did not give the published tables."""


class LossFailed(RuntimeError):
    """A sensor failed on what an experiment left."""


@cache
def variant_code() -> str:
    """Content hash of all code between a row and an outcome."""
    here = Path(__file__).resolve().parent
    joined = here.parent / "multimodal"
    own = stage_code_digest(
        [
            here / "masks.py",
            here / "variants.py",
            *(joined / f"{n}.py" for n in ("joint", "sensors", "study", "plan")),
        ]
    )
    sensors = [
        m.stage_code() for m in (acc_pipeline, ambient_light_pipeline, gps_pipeline)
    ]
    return digest([own, joint_evidence.evidence_code(), sensors])


#: Always counted beside the rules: epochs that the sensor's workflow takes for 5 Hz.
RATE_RULE = "rate_admitted"


def _rate_rule(measures: tuple[str, ...]) -> EligibilityProfile:
    return EligibilityProfile(
        kind="per_feature", measures=list(measures), rule_status="candidate"
    )


def with_candidates(reference: Reference, profiles: dict) -> SensorSettings:
    """The study's settings and, beside its rules, the candidate rules for epochs.

    Raises:
        ValueError: A candidate has the name of a rule in use.
    """
    settings = SensorSettings(reference.study)
    own = settings.accelerometer
    if own is None:
        return settings
    # A study may name a measure that its sensor does not have. It then has no epochs.
    measures = tuple(m for m in settings.measures[ACC] if m in MEASURES)
    if measures:
        profiles = {**profiles, RATE_RULE: _rate_rule(measures)}
    taken = sorted(set(own.eligibility) & set(profiles))
    if taken:
        raise ValueError(f"Candidate rules use the names of shipped ones: {taken}.")
    settings.accelerometer = own.model_copy(
        update={"eligibility": {**own.eligibility, **profiles}}
    )
    return settings


def _between(chunks: Callable, mask: Mask, seen: list[int]) -> Callable:
    """The rows of a file that a mask leaves, with their times and values."""

    def left(record, n_rows):
        for chunk in chunks(record, n_rows):
            keep = mask.keep(pd.to_numeric(chunk["timestamp"], errors="coerce"))
            seen[0] += len(keep)
            seen[1] += int(keep.sum())
            yield chunk if keep.all() else chunk[keep].reset_index(drop=True)

    return left


@dataclass(frozen=True)
class Quarters:
    """Four equal parts of a window, counted beside its bins under the width 0."""

    origin: int
    span: int
    width = 0

    def number(self, times: np.ndarray) -> np.ndarray:
        """Exact for every length: no edge is rounded."""
        return (np.asarray(times, dtype=np.int64) - self.origin) * 4 // self.span

    @property
    def edges(self) -> np.ndarray:
        """The first whole millisecond of each quarter, and the end."""
        return self.origin - (-np.arange(5, dtype=np.int64) * self.span // 4)


def quarters_of(window) -> Quarters:
    return Quarters(int(window.start_ms), int(window.end_ms - window.start_ms))


class _Counting(MultimodalRun):
    """The study's own run, which also counts readings by quarter of each window."""

    def _asked(self, link, windows, hours, others):
        asked = super()._asked(link, windows, hours, others)
        of = {w.window_key: quarters_of(w) for w in windows}
        return replace(
            asked,
            windows=tuple(replace(w, bins=(*w.bins, of[w.key])) for w in asked.windows),
        )


class LossRun:
    """The run of a published study with a mask before every sensor.

    Args:
        reference: The published study.
        settings: From :func:`with_candidates`.
        made: Its inventories, so that no folder is listed. A file that has changed
            since then is refused by the sensor's reader.
        folder: Temporary results. The published study's folder is never used.
        memory: Guard of this process.
        masks: Stream -> what is taken away.
        bins: Changed bin settings, or None.
    """

    def __init__(
        self,
        reference: Reference,
        settings: SensorSettings,
        made: dict,
        folder: Path,
        memory,
        masks: dict[str, Mask],
        bins: dict | None = None,
    ):
        study = reference.study.model_copy(update={"output_dir": folder / "out"})
        if bins:
            study.bins = study.bins.model_copy(update=bins)
        if study.root.resolve().is_relative_to(reference.folder):
            raise RuntimeError("A temporary run may not write into a reference.")
        self.reference, self.masks, self.folder = reference, masks, folder
        self.run = _Counting(study, settings, reference.plan, memory=memory, made=made)
        # The candidates are counted by the sensor and decide nothing: the rows of
        # the study are made with its own rules alone.
        self.run.settings = reference.settings
        #: Stream -> rows read and rows left, over both passes.
        self.rows = {s: [0, 0] for s in self.run.sensors.runs}
        for stream, own in self.run.sensors.runs.items():
            if not masks[stream].is_empty:
                chunks = own.adapter._chunks
                own.adapter._chunks = _between(chunks, masks[stream], self.rows[stream])

    @property
    def n_files_opened(self) -> int:
        return sum(self.run.sensors.n_files_opened.values())

    def compute(self, enrollment_id: str):
        """Tables, evidence and accelerometer epochs by rule of one enrollment.

        Raises:
            LossFailed: A sensor failed. In the published study none did.
        """
        try:
            found = self.run._collect(enrollment_id, self.folder / "sensor")
            epochs = self._set_apart(found[1])
            tables, status = self.run._tables(enrollment_id, *found)
        finally:
            shutil.rmtree(self.folder, ignore_errors=True)
        if status["processing_state"] != "complete":
            raise LossFailed(
                f"{status['failed_sensors']} failed with {status['error_type']}."
            )
        return tables, found[0], epochs

    def _set_apart(self, measured: dict) -> dict[str, pd.DataFrame]:
        """Source -> epochs by every rule. The study's tables keep its own rules."""
        out = {}
        own = self.reference.settings.accelerometer
        for (stream, episode), found in measured.items():
            if stream != ACC:  # Another sensor may have the same episode.
                continue
            table = found.tables.get("eligibility_window")
            if own is not None and table is not None and "target" in table:
                out[episode] = table
                shipped = table["profile"].isin(list(own.eligibility))
                found.tables["eligibility_window"] = table[shipped]
        return out


# Against the published tables --------------------------------------------------------


def _cells(table: pd.DataFrame) -> list[list]:
    cells = table.astype(object).where(table.notna(), None)
    return [cells[c].tolist() for c in table.columns]


#: Published tables in which the bins of a study have a part.
OF_BINS = ("joint_occupancy", "bin_patterns", "co_observation")


def check_control(
    reference: Reference, enrollment_id: str, tables, but: tuple[str, ...] = ()
) -> None:
    """Computing without loss must give every published row again.

    Args:
        but: Tables that may differ, since something else was changed.

    Raises:
        ReferenceChanged: A value, count, mask result or decision differs.
    """
    plan = reference.plan
    keys = set(plan.of_enrollment(enrollment_id)[0]["window_key"])
    if reference.recordings_problem is not None:
        but = (*but, RECORDINGS)  # There is nothing to hold ours against.
    for name in (n for n in OF_UNIT if n not in but):
        ours = joint_table(tables.get(name, []), name)
        if name == "window_parts":
            theirs = reference.read(name)
            theirs = theirs[theirs["window_key"].isin(keys)]
        else:
            theirs = reference.read(name, enrollment_id=enrollment_id)
        if _cells(ours) != _cells(theirs):
            what = "Without any loss" if not but else "With other bins alone"
            raise ReferenceChanged(
                f"{what}, {name} differs from the published study. Run that study "
                "again before it is used as a reference."
            )


def check_untouched(reference: Reference, enrollment_id: str, rows) -> None:
    """Hours from which nothing was taken must hold the rows of the published study.

    An hour with fewer rows lost some to the mask, so it cannot show more. The control,
    which loses none, is held against all of them.

    Args:
        rows: What the run read, rows of the table ``recordings``.

    Raises:
        ReferenceChanged: An hour has other rows, or more than the study was given.
    """
    if reference.recordings_problem is not None:
        return
    names = ["stream", "source_participant_id", "scope", "start_ms"]
    theirs = reference.read(RECORDINGS, enrollment_id=enrollment_id)
    theirs = {
        key: (n, found)
        for *key, n, found in theirs[[*names, "n_rows", "fingerprint"]].itertuples(
            index=False, name=None
        )
        for key in [tuple(key)]
    }
    for row in rows:
        n, found = theirs.get(tuple(row[c] for c in names), (0, None))
        if row["n_rows"] > n or (row["n_rows"] == n and row["fingerprint"] != found):
            raise ReferenceChanged(
                "The recordings are not those that the published study read. Run that "
                "study again before it is used as a reference."
            )


# What is kept of an outcome -----------------------------------------------------------


class Outcome:
    """Rows of one experiment in one enrollment.

    Args:
        owner: Study label, study, person, enrollment and experiment.
        day_fraction: Supported share from which a day counts as supported.
    """

    def __init__(self, run: LossRun, enrollment_id: str, owner: dict, day_fraction):
        self.loss, self.owner, self.day_fraction = run, owner, day_fraction
        self.windows, _ = run.run._included(enrollment_id)
        self.hours = run.run._hours(enrollment_id, self.windows)
        self.tables, self.evidence, self.epochs = run.compute(enrollment_id)

    def rows(self, with_joint: bool, thinned: bool = False) -> dict[str, list[dict]]:
        out = {name: [] for name in OUTCOMES}
        out["outcome_windows"] = list(self._windows())
        out["outcome_measures"] = [
            self._keys(r)
            | {k: r[k] for k in ("unit", "value", "n_base", "reason")}
            | self._whose(r)
            for r in self.tables.get("sensor_features", [])
        ]
        out["outcome_rules"] = list(self._rules())
        if thinned:
            _only_at_5_hz(out)
        if with_joint:
            out["outcome_joint"] = list(self._joint())
        return out

    def _keys(self, row) -> dict:
        return {
            **self.owner,
            "window_id": row["window_id"],
            "window_key": row["window_key"],
        }

    @staticmethod
    def _whose(row) -> dict:
        names = ("stream", "source_participant_id", "device_id", "measure_id")
        return {k: row[k] for k in names}

    def _windows(self) -> Iterable[dict]:
        combined = {
            (r["window_key"], r["stream"]): r
            for r in self.tables.get("sensor_windows", [])
            if r["scope"] == "combined"
        }
        bounds = self.hours.bounds
        for stream in STREAMS:
            found = self.evidence[stream]
            runs = unite([t for e in found for t in e.runs.values()] or [EMPTY])
            known = unite([e.known for e in found] or [EMPTY])
            seen = np.zeros(len(bounds), dtype=bool)
            quarters: dict[str, set[int]] = {}
            for e in found:
                if e.counts is None or not len(e.counts):
                    continue
                kind = e.counts["kind"].astype(object)
                own = e.counts[kind == "hour"]
                seen |= np.isin(bounds[:, 0], own["number"].to_numpy(np.int64))
                own = e.counts[(kind == "bin") & (e.counts["bin_ms"] == Quarters.width)]
                for key, number in zip(own["window_key"], own["number"], strict=True):
                    quarters.setdefault(str(key), set()).add(int(number))
            for window in self.windows:
                row = combined[window.window_key, stream]
                yield self._keys(row) | self._evidence_row(
                    window, row, stream, runs, known, seen,
                    quarters.get(window.window_key, set()),
                )  # fmt: skip

    def _evidence_row(
        self, window, row, stream, runs, known, seen, quarters: set[int]
    ) -> dict:
        """What one sensor as a whole had in one window.

        Where nothing was read, or several devices are not joined, it is not known in
        which hours, quarters and days there were readings.
        """
        members = self.loss.run.plan.members(window.window_key)
        bounds = self.hours.bounds
        inside = length_within(members, bounds[:, 0], bounds[:, 1]) > 0
        observed = inside & seen
        places = np.flatnonzero(observed)
        days = self.hours.labels["study_day"].to_numpy(object)
        edges = quarters_of(window).edges
        requested = length_within(members, edges[:-1], edges[1:]) > 0
        blocked = row["reason"] in (SEVERAL, SEVERAL_SOURCES)
        unknown = blocked or pd.isna(row["n_observations"])
        out = {
            "stream": stream,
            "evidence_state": row["evidence_state"],
            "evidence_reason": row["reason"],
            "removed_ms": length(intersect(members, self.loss.masks[stream].removed)),
            "member_ms": row["member_ms"],
            "n_observations": row["n_observations"],
            "supported_ms": row["supported_ms"],
            "longest_gap_ms": None,
            "n_hours_observed": None
            if unknown
            else len(np.unique(self.hours.clock[places])),
            "n_quarters_observed": None if unknown else len(quarters),
            "n_quarters_requested": int(requested.sum()),
            "n_days_observed": None if unknown else len(set(days[places])),
            "n_days_supported": None,
        }
        if not blocked and not pd.isna(row["supported_ms"]):
            readable = intersect(members, known)
            gaps = subtract(readable, runs)
            if len(readable):
                lengths = gaps[:, 1] - gaps[:, 0]
                out["longest_gap_ms"] = int(lengths.max()) if len(gaps) else 0
            own = np.flatnonzero(inside)
            had = length_within(runs, bounds[own, 0], bounds[own, 1])
            asked = bounds[own, 1] - bounds[own, 0]
            by_day = pd.DataFrame({"had": had, "asked": asked}).groupby(days[own]).sum()
            enough = by_day["had"] >= self.day_fraction * by_day["asked"]
            out["n_days_supported"] = int(enough.sum())
        return out

    def _epochs(self) -> dict[tuple, dict]:
        """For each rule the epochs that pass, those expected, and the mean over them."""
        out = {}
        links = {str(e.link.episode_id): e.link for e in self.evidence[ACC]}
        names = ["window_id", "device_id", "profile", "target", "measure_id"]
        for episode, table in self.epochs.items():
            source = links[episode].source_participant_id
            rows = zip(_tuples(table, names), table.to_dict("records"), strict=True)
            index = dict(rows)
            rules = sorted({k[1:] for k in index})
            for window in self.windows:
                members = self.loss.run.plan.members(window.window_key).tolist()
                parts = [part_name(a, b) for a, b in members]
                for rule in rules:
                    found = _pooled([index.get((p, *rule)) for p in parts])
                    if found is not None:
                        device, profile, target, measure = rule
                        name = profile if target == measure else f"{profile}:{target}"
                        key = (window.window_key, source, device, measure, name)
                        out[key] = found
        return out

    def _rules(self) -> Iterable[dict]:
        epochs = self._epochs()
        shipped = self.loss.reference.settings.accelerometer
        shipped = set() if shipped is None else set(shipped.eligibility)
        for r in self.tables.get("sensor_eligibility", []):
            key = (r["window_key"], r["source_participant_id"], r["device_id"])
            of_epochs = epochs.get((*key, r["measure_id"], r["rule_set"]), NO_EPOCHS)
            yield {
                **self._keys(r),
                **self._whose(r),
                **{k: r[k] for k in ("rule_set", "decision", "reason")},
                **of_epochs,
            }
        names = {w.window_key: w.window_id for w in self.windows}
        for (key, source, device, measure, rule), found in epochs.items():
            if rule.split(":")[0] in shipped:
                continue
            yield {
                **self._keys({"window_key": key, "window_id": names[key]}),
                "stream": ACC,
                "source_participant_id": source,
                "device_id": device,
                "measure_id": measure,
                "rule_set": rule,
                "decision": "unassessed",
                "reason": "candidate",
                **found,
            }

    def _joint(self) -> Iterable[dict]:
        def by(name: str) -> dict[tuple, dict]:
            rows = self.tables.get(name, [])
            return {(r["window_key"], r["combination"]): r for r in rows}

        support, seen = by("joint_support"), by("co_observation")
        decided: dict[tuple, list[str]] = {}
        for r in self.tables.get("joint_eligibility", []):
            words = decided.setdefault((r["window_key"], r["combination"]), [])
            words.append(f"{r['eligibility_set']}:{r['decision']}")
        for r in self.tables.get("joint_occupancy", []):
            key = (r["window_key"], r["combination"])
            time, word = support[key], seen[key]
            yield self._keys(r) | {
                **{k: r[k] for k in ("bin_ms", "bin_anchor", "partial_bins")},
                "combination": r["combination"],
                **{k: r[k] for k in ("n_bins", "n_occupied", "n_unknown")},
                "member_ms": time["member_ms"],
                "supported_ms": time["supported_ms"],
                "support_unknown_ms": time["unknown_ms"],
                "n_light_in_support": word["n_light_in_support"],
                "state": word["state"],
                "basis": word["basis"],
                "decisions": "|".join(decided.get(key, [])) or None,
            }


#: What a rule that is not about epochs has to say of them.
NO_EPOCHS = dict.fromkeys(
    ("n_epochs_passed", "n_epochs_expected", "epoch_coverage", "value")
)


def _pooled(rows: list[dict | None]) -> dict | None:
    """Passing epochs over expected ones, and their mean, over a window's members."""
    if any(r is None or pd.isna(r["n_epochs_passed"]) for r in rows):
        return None
    n = np.array([float(r["n_epochs_passed"]) for r in rows])
    values = np.array([np.nan if pd.isna(r["value"]) else r["value"] for r in rows])
    expected = sum(float(r["expected_epochs"]) for r in rows)
    value = None
    if n.sum():
        joined = (np.nan_to_num(values) * n).sum() / n.sum()
        value = float(values[0] if len(rows) == 1 else joined)
    return {
        "n_epochs_passed": int(n.sum()),
        "n_epochs_expected": int(expected),
        "epoch_coverage": float(n.sum()) / expected if expected else None,
        "value": value,
    }


def _only_at_5_hz(rows: dict[str, list[dict]]) -> None:
    """Takes the value from a 5 Hz measure where the rate is not taken for 5 Hz.

    Thinned readings are not a recording at 5 Hz, though the arithmetic still gives a
    number. Original Jerk divides by the time that passed and keeps its value.
    """

    def name(row) -> tuple:
        names = ("window_key", "source_participant_id", "device_id", "measure_id")
        return tuple(row[k] for k in names)

    kept = {
        name(r): r["value"] for r in rows["outcome_rules"] if r["rule_set"] == RATE_RULE
    }
    for row in rows["outcome_measures"]:
        of_5_hz = row["stream"] == ACC and row["measure_id"] != ORIGINAL_JERK
        if of_5_hz and row["value"] is not None and kept.get(name(row)) is None:
            row["value"], row["reason"] = None, NOT_5HZ


def _tuples(table: pd.DataFrame, names: list[str]) -> Iterable[tuple]:
    return zip(*(table[n].astype(object) for n in names), strict=True)


def compute_outcome(
    reference: Reference,
    experiment: Experiment,
    enrollment_id: str,
    masks: dict[str, Mask],
    *,
    settings: SensorSettings,
    made: dict,
    folder: Path,
    memory,
    owner: dict[str, Any],
    day_fraction: float,
) -> tuple[dict[str, list[dict]], int]:
    """Runs one experiment in one enrollment.

    Returns:
        The rows of :data:`OUTCOMES` and how many source files were opened.
    """
    bins = None
    if experiment.family == "bins":
        bins = {"anchor": experiment.anchor, "partial": experiment.partial}
    shutil.rmtree(folder, ignore_errors=True)
    run = LossRun(reference, settings, made, folder, memory, masks, bins)
    outcome = Outcome(run, enrollment_id, owner, day_fraction)
    check_untouched(reference, enrollment_id, outcome.tables.get(RECORDINGS, []))
    if experiment.family == "control":
        check_control(reference, enrollment_id, outcome.tables)
    if experiment.family == "bins":
        # Values, supported time and decisions rest on no bin.
        check_control(reference, enrollment_id, outcome.tables, OF_BINS)
    family = experiment.family
    rows = outcome.rows(family in WITH_JOINT, family == "thinning")
    if experiment.family == "bins":  # Nothing else can have changed.
        rows = {k: v if k == "outcome_joint" else [] for k, v in rows.items()}
    return rows, run.n_files_opened


def compute_cadence(
    reference: Reference,
    enrollment_id: str,
    *,
    settings: SensorSettings,
    timing,
    made: dict,
    folder: Path,
    memory,
    owner: dict[str, Any],
    platform: str,
) -> tuple[list[dict], int]:
    """Rows of ``cadence`` for one enrollment, and how many files were opened."""
    shutil.rmtree(folder, ignore_errors=True)
    nothing = {s: Mask(EMPTY) for s in STREAMS}
    run = LossRun(reference, settings, made, folder, memory, nothing)
    try:
        rows = cadence_rows(run.run, reference, enrollment_id, timing, owner, platform)
        found = run.run._collect(enrollment_id, folder / "sensor")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    add_repeats(rows, found[1], found[0])
    return rows, run.n_files_opened
