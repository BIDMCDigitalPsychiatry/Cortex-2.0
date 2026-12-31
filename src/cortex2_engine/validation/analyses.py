"""Makes the published tables from saved outcomes and from the reference studies.

No function here opens a recording. Outcomes are read one measure at a time, so memory
does not grow with the number of measures.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyarrow import dataset

from cortex2_engine.accelerometer.study.measures import MEASURES
from cortex2_engine.io.products import digest
from cortex2_engine.multimodal.config import ACC, STREAMS
from cortex2_engine.validation import missingness as missing
from cortex2_engine.validation import reliability, resolution, thresholds, timing
from cortex2_engine.validation.config import OF_MEASURE, Criteria, ValidationStudy
from cortex2_engine.validation.masks import Experiment, seed_of
from cortex2_engine.validation.ownership import Ownership, correspondence_digest
from cortex2_engine.validation.proofs import time_of_other_versions
from cortex2_engine.validation.references import (
    Reference,
    combined_states,
    is_blocked,
    mark_blocked,
    without_blocked,
)
from cortex2_engine.validation.scales import SCALE_TABLES, Scale, scale_tables
from cortex2_engine.validation.statistics import Sampler
from cortex2_engine.validation.tables import BYTES_PER_TABLE_ROW, TABLES

#: Families whose error a rule for windows is judged on.
JUDGED = ("loss", "placement")
_VARIANTS = {"control": "control", "bins": "bins"}


@dataclass
class Analysis:
    """Everything the tables are made from.

    Attributes:
        experiments: Those that were carried out.
        outcomes: Folder with one file for each outcome table, all enrollments in it.
        write: ``write(name, parts)`` writes one published table.
        published: Folder of the tables that are written.
        ownership: Which persons and enrollments of the references are the same.
        hourly: Label of the study of clock hours, when it can be used.
        cadence_label: Label of the study whose recorded times are described.
        scales: Where windows of each length come from.
        of_scales: The published windows of each length that has any.
    """

    study: ValidationStudy
    references: dict[str, Reference]
    experiments: list[Experiment]
    outcomes: Path
    memory: object
    write: Callable[[str, Iterator[pd.DataFrame] | list], None]
    published: Path
    ownership: Ownership
    hourly: str | None = None
    cadence_label: str | None = None
    scales: dict[str, Scale] = field(default_factory=dict)
    of_scales: dict[str, Reference] = field(default_factory=dict)
    labels: dict[str, pd.DataFrame] = field(default_factory=dict)

    def __post_init__(self):
        self.sampler = Sampler(self.study.statistics, self.study.seed)
        self.labels = {k: missing.window_labels(r) for k, r in self.references.items()}
        self.controls = {
            e.study_label: e.id for e in self.experiments if e.family == "control"
        }

    # Reading ---------------------------------------------------------------------

    def _read(self, path: Path, name: str, columns=None, **where) -> pd.DataFrame:
        """Rows of one saved table with these values, words as plain objects."""
        columns = list(columns or TABLES[name])
        chosen = [
            (k, "in" if isinstance(v, list) else "=", v) for k, v in where.items()
        ]
        chosen = pq.filters_to_expression(chosen) if chosen else None
        source = dataset.dataset(path)
        n_rows = source.count_rows(filter=chosen)
        share = len(columns) / len(TABLES[name])
        self.memory.require(
            int(n_rows * BYTES_PER_TABLE_ROW * share), "reading saved outcomes"
        )
        out = source.to_table(columns=columns, filter=chosen).to_pandas()
        words = [c for c in columns if TABLES[name][c][0] == "category"]
        return out.astype(dict.fromkeys(words, object))

    def outcome(self, name: str, columns=None, **where) -> pd.DataFrame:
        return self._read(self.outcomes / f"{name}.parquet", name, columns, **where)

    def made(self, name: str, columns=None, **where) -> pd.DataFrame:
        """A table of this run that is already written."""
        return self._read(self.published / f"{name}.parquet", name, columns, **where)

    def items(self) -> list[tuple[str, str, str, str]]:
        """Label, sensor, measure and unit of all outcomes, in a fixed order."""
        names = ["study_label", "stream", "measure_id", "unit"]
        own = self.outcome("outcome_measures", names, experiment_id=self._controls())
        found = own.dropna().drop_duplicates()
        place = {s: i for i, s in enumerate(STREAMS)}
        rows = list(found.itertuples(index=False, name=None))
        return sorted(rows, key=lambda r: (r[0], place[r[1]], r[2]))

    def _controls(self) -> list[str]:
        return sorted(self.controls.values()) or [""]

    def experiment_table(self) -> pd.DataFrame:
        rows = [
            {
                "study_label": e.study_label,
                "experiment_id": e.id,
                "experiment_group": e.group,
                "family": e.family,
                "pattern": e.pattern,
                "retained_target": e.retained,
                "n_outages": e.n_outages,
                "placement": e.placement,
                "mechanism": e.mechanism or "all_days",
                "synchronized": e.synchronized,
                "low_share": e.low_share,
                "slot_ms": e.slot_ms,
                "replicate": e.replicate,
                "is_random": e.is_random,
                "bin_anchor": e.anchor or None,
                "partial_bins": e.partial or None,
            }
            for e in self.experiments
        ]
        return pd.DataFrame(rows, columns=list(TABLES["experiments"]))

    # Tables ----------------------------------------------------------------------

    def run(self) -> None:
        """Writes every table but status, references and availability."""
        self.write("experiments", [self.experiment_table()])
        self._reference_windows()
        self._pairs()
        wants = self.study.wants
        self.write("loss_summary", self._loss() if self._judges_loss() else [])
        self._stability() if wants("reliability") else self._empty(
            "stability_pairs", "stability_summary"
        )
        self.write("known_motion", self._motion() if wants("sampling") else [])
        self._missingness() if wants("missingness") else self._empty(
            "missingness_profile", "outages", "co_missingness", "accounting",
            "populations", "population_differences", "associations",
            "selection_effects", "selection_replicates",
        )  # fmt: skip
        self._thresholds() if wants("thresholds") else self._empty(
            "threshold_rules", "threshold_splits", "threshold_results",
            "threshold_exclusions", "threshold_choices",
        )  # fmt: skip
        self._resolution() if wants("resolution") else self._empty(
            "resolution", "joint_retention", "bin_changes", "measure_availability",
            *SCALE_TABLES,
        )  # fmt: skip

    def _judges_loss(self) -> bool:
        return self.study.wants("reliability") or self.study.wants("sampling")

    def _empty(self, *names: str) -> None:
        for name in names:
            self.write(name, [])

    def _reference_windows(self) -> None:
        """Which windows and values meet the criteria. Error plays no part in it."""
        criteria = self.study.reference_windows
        rule_set = thresholds.check_epoch_rule(
            self.study, self.references, sorted(self.controls)
        )
        of_window = set(Criteria.model_fields) - set(OF_MEASURE)
        of_measures: list[pd.DataFrame] = []

        def parts():
            for label, control in sorted(self.controls.items()):
                own = self.outcome("outcome_windows", experiment_id=control)
                own = reliability.with_fraction(own)
                # No device stands for a sensor whose study does not join several.
                blocked = own["evidence_reason"].where(
                    is_blocked(own, "evidence_reason")
                )
                own = pd.concat(
                    reliability.with_criteria(
                        rows, Criteria(**criteria[stream].only(of_window)), blocked
                    )
                    for stream, rows in own.groupby("stream", observed=True)
                ).sort_index()
                where = {"experiment_id": control}
                found = reliability.reference_measures(
                    own,
                    self.outcome("outcome_measures", **where),
                    self.outcome("outcome_rules", **where),
                    criteria,
                    rule_set,
                )
                of_measures.append(found[list(TABLES["reference_measures"])])
                labels = self.labels[label]
                own["cadence"] = missing.cadence_of(labels, own)
                facts = labels[["window_key", "weekday", "study_day", "phone_platform"]]
                own = own.merge(facts, on="window_key")
                yield own[list(TABLES["reference_windows"])]

        self.write("reference_windows", parts())
        self.write("reference_measures", of_measures)

    def _pairs(self) -> None:
        """Every outcome beside that of the control, one enrollment at a time."""
        names = ("outcome_windows", "outcome_measures", "outcome_rules")
        left = [e for e in self.experiments if e.family != "bins"]
        candidates = list(self.study.thresholds.epoch_rules)
        kept = self.made("reference_measures", [*reliability.ITEM, "is_reference"])
        is_reference = dict(
            zip(reliability.item_index(kept), kept["is_reference"], strict=True)
        )
        found: list[pd.DataFrame] = []

        def pairs():
            for label, control in sorted(self.controls.items()):
                for enrollment in self.references[label].enrollments:
                    where = {"study_label": label, "enrollment_id": enrollment}
                    own = {n: self.outcome(n, **where) for n in names}
                    by = {
                        n: dict(tuple(t.groupby("experiment_id")))
                        for n, t in own.items()
                    }
                    before = {n: by[n].get(control, own[n][:0]) for n in names}
                    for e in left:
                        if e.study_label != label or e.id not in by[names[0]]:
                            continue
                        after = {n: by[n].get(e.id, own[n][:0]) for n in names}
                        loss, table = reliability.pair_outcomes(
                            e.id, before, after, is_reference, candidates
                        )
                        found.append(loss[list(TABLES["realized_loss"])])
                        yield table
                    self.memory.check("the next enrollment")

        self.write("paired", pairs())
        self.write("realized_loss", iter(found))

    def _strata(self, label: str, stream: str) -> dict[str, pd.Series]:
        """Enrollment -> platform, and declared cadence of the sensor."""
        own = self.labels[label].drop_duplicates("enrollment_id")
        own = own.set_index("enrollment_id")
        names = {"phone_platform": "phone_platform", "cadence": f"cadence:{stream}"}
        return {k: own[v] for k, v in names.items()}

    def _jitter(self, label: str) -> dict[tuple[str, str], str | None]:
        """Enrollment and sensor -> stratum of the device with most readings.

        The times are described for one study. They hold for another one only where that
        reads the same sources of the same enrollment over the same time.
        """
        names = ["enrollment_id", "stream", "n_observations", "jitter_stratum"]
        own = self.made("cadence", [*names, "dimension"], dimension="all")
        own = own.sort_values("n_observations", ascending=False, kind="stable")
        own = own.drop_duplicates(["enrollment_id", "stream"])
        found = own.set_index(["enrollment_id", "stream"])["jitter_stratum"].to_dict()
        out = {}
        for enrollment in self.references[label].enrollments:
            other = same_recordings(
                self.ownership, self.references, label, enrollment,
                self.cadence_label, self.memory,
            )  # fmt: skip
            for stream, name in other.items():
                out[enrollment, stream] = found.get((name, stream))
        return out

    def _loss(self) -> Iterator[pd.DataFrame]:
        kinds = self.experiment_table().drop(columns=["study_label"])
        kinds = kinds[~kinds["family"].isin(["bins", "synchrony"])]
        shown = ["experiment_group", "family", "pattern", "retained_target"]
        shown += ["n_outages", "placement", "mechanism", "synchronized"]
        jitter = {k: self._jitter(k) for k in self.controls}
        columns = [
            "participant_id", "enrollment_id", "experiment_id", "window_key", "unit",
            "is_reference_window", "reference_value", "value", "error",
            "relative_error", "computability", "reference_decision", "decision",
        ]  # fmt: skip
        for label, stream, measure, _ in self.items():
            where = {"study_label": label, "stream": stream}
            own = self.made("paired", columns, measure_id=measure, **where)
            own = own[own["is_reference_window"]]
            own = own.merge(kinds[["experiment_id", *shown]], on="experiment_id")
            names = ["experiment_id", "window_key"]
            shares = ["observations_retained", "support_retained"]
            loss = self.made("realized_loss", [*names, *shares], **where)
            own = own.merge(loss, on=names)
            for name, words in self._strata(label, stream).items():
                own[name] = own["enrollment_id"].map(words)
            own["jitter_stratum"] = pd.Series(
                [jitter[label].get((e, stream)) for e in own["enrollment_id"]],
                index=own.index,
                dtype=object,
            )
            out = []
            for group, rows in own.groupby("experiment_group", sort=True):
                first = rows.iloc[0]
                keys = {
                    "study_label": label,
                    **{k: first[k] for k in shown},
                    "stream": stream,
                    "measure_id": measure,
                }
                for grouping in ("all", "phone_platform", "cadence", "jitter_stratum"):
                    levels = (
                        [("all", rows)]
                        if grouping == "all"
                        else rows.groupby(grouping, sort=True)
                    )
                    for level, these in levels:
                        name = (label, group, stream, measure, grouping, level)
                        found = reliability.summarize_errors(
                            these, name, self.sampler, grouping == "all"
                        )
                        more = {"grouping": grouping, "level": str(level)}
                        out += [{**keys, **more, **r} for r in found]
            self.memory.check("the next measure")
            if out:
                yield pd.DataFrame(out)

    def _published(self, label: str, name: str, columns=None) -> pd.DataFrame:
        return self.references[label].read(name, columns, memory=self.memory)

    def _hour_labels(self, label: str) -> pd.DataFrame:
        """The whole clock hours of a study, each once."""
        own = self.labels[label]
        hours = self.references[label].hours.table["window_key"]
        return own[own["window_key"].isin(hours)].reset_index(drop=True)

    def _stability(self) -> None:
        own = self.study.reliability
        chosen = own.studies
        if chosen is None:
            chosen = list(self.study.studies)
        rows = []
        for label in (s for s in chosen if s in self.references):
            names = ["window_key", "stream", "device_id", "measure_id"]
            features = self._published(
                label, "sensor_features", [*names, "value", "unit"]
            )
            rules = self._published(label, "sensor_eligibility", [*names, "decision"])
            rules = rules[rules["decision"] == "ineligible"]
            # Windows that overlap would count the same time twice.
            labels = (
                self._hour_labels(label)
                if label == self.hourly
                else reliability.separate(self.labels[label])
            )
            states = combined_states(self.references[label], memory=self.memory)
            features = without_blocked(features, states)
            values = reliability.labelled_values(features, labels, rules)
            measures = features[["stream", "measure_id", "unit"]].dropna()
            measures = sorted(set(measures.itertuples(index=False, name=None)))
            rows += reliability.stability_pairs(
                label, values, labels, measures, own, self.sampler
            )
            self.memory.check("the next study")
        self.write("stability_pairs", [pd.DataFrame(rows)] if rows else [])
        if not rows:
            return self._empty("stability_summary")
        found = reliability.stability_summary(pd.DataFrame(rows), self.sampler)
        self.write("stability_summary", [pd.DataFrame(found)])
        return None

    def _motion(self) -> list[pd.DataFrame]:
        own = self.study.timing
        profile = next(
            (
                r.settings.accelerometer
                for r in self.references.values()
                if r.settings.accelerometer is not None
            ),
            None,
        )
        if not own.known_motion or profile is None:
            return []
        rows = timing.known_motion(
            profile,
            own.known_motion_minutes,
            lambda name: seed_of(self.study.seed, "known motion", name),
            profile.requested_measures(),
        )
        for row in rows:
            row["unit"] = MEASURES[row["measure_id"]].unit
        return [pd.DataFrame(rows)]

    def _missingness(self) -> None:
        label = self.hourly
        profile, outages, both, related = [], [], [], []
        if label in self.references:
            labels = self._hour_labels(label)
            states = self._published(label, "sensor_windows")
            hours = missing.hour_states(states, labels)
            del states
            profile = missing.missingness_profile(label, hours)
            outages = missing.outage_rows(label, hours)
            both = missing.co_missingness(label, hours)
            if ACC in self.references[label].study.sensors:
                names = ["window_key", "stream", "device_id", "measure_id"]
                features = self._published(
                    label, "sensor_features", [*names, "value", "n_base"]
                )
                related = missing.associations(
                    label, hours, features, self.study.activity_measure, self.sampler
                )
        accounts, people, differences = [], [], []
        for name, reference in self.references.items():
            if name == self.study.hourly:
                continue
            tables = {
                "sensor_windows": self._published(name, "sensor_windows"),
                "sensor_features": self._published(name, "sensor_features"),
                "sensor_eligibility": self._published(name, "sensor_eligibility"),
                "joint_eligibility": self._published(name, "joint_eligibility"),
            }
            states = combined_states(reference, memory=self.memory)
            for table, column in (
                ("sensor_features", "feature_status"),
                ("sensor_eligibility", "decision"),
            ):
                tables[table] = mark_blocked(tables[table], states, column)
            labels = self.labels[name]
            found, members = missing.accounting(name, tables, labels)
            accounts += found
            people += missing.populations(name, members, labels)
            states = tables["sensor_windows"]
            states = states[states["scope"] == "combined"]
            differences += missing.population_differences(
                name, members, labels, states, self.sampler
            )
            del tables, reference
            self.memory.check("the next study")
        for table, rows in (
            ("missingness_profile", profile), ("outages", outages),
            ("co_missingness", both), ("associations", related),
            ("accounting", accounts), ("populations", people),
            ("population_differences", differences),
        ):  # fmt: skip
            self.write(table, [pd.DataFrame(rows)] if rows else [])
        repeats: list[dict] = []
        self.write("selection_effects", self._selection(repeats))
        self.write("selection_replicates", [pd.DataFrame(repeats)] if repeats else [])

    def _judged(self, label, stream, measure, families, reference_only: bool):
        """What every rule says of the outcomes of these experiments."""
        kinds = self.experiment_table()
        kinds = kinds[kinds["study_label"].eq(label) & kinds["family"].isin(families)]
        control = self.controls[label]
        wanted = [control, *kinds["experiment_id"]]
        where = {"study_label": label, "stream": stream, "experiment_id": wanted}
        measures = self.outcome("outcome_measures", measure_id=measure, **where)
        rules = self.outcome("outcome_rules", measure_id=measure, **where)
        windows = self.outcome("outcome_windows", **where)
        judged = thresholds.judge(
            stream, measure, measures, rules, windows, {control},
            self.study.thresholds, also_without_reference=not reference_only,
        )  # fmt: skip
        if reference_only:
            kept = self.made(
                "reference_measures", [*reliability.ITEM, "is_reference"],
                study_label=label, stream=stream, measure_id=measure,
            )  # fmt: skip
            keys = reliability.item_index(kept[kept["is_reference"]])
            own = reliability.item_index(
                judged.assign(stream=stream, measure_id=measure)
            )
            judged = judged[own.isin(keys)]
        else:
            # No device gives the reference of a sensor that is not known as a whole.
            blocked = windows[
                windows["experiment_id"].eq(control)
                & is_blocked(windows, "evidence_reason")
            ]
            hit = judged["window_key"].isin(blocked["window_key"])
            judged.loc[hit, "reference_value"] = np.nan
        names = ["experiment_id", "experiment_group", "pattern", "mechanism"]
        return judged.merge(kinds[[*names, "replicate"]], on="experiment_id")

    def _selection(self, repeats: list) -> Iterator[pd.DataFrame]:
        for label, stream, measure, unit in self.items():
            judged = self._judged(label, stream, measure, ["mechanism"], False)
            out = []
            for (group, kind), rows in judged.groupby(
                ["experiment_group", "mechanism"], sort=True
            ):
                keys = {
                    "study_label": label,
                    "experiment_group": group,
                    "mechanism": kind,
                    "stream": stream,
                    "measure_id": measure,
                }
                out += missing.selection_effects(keys, rows, self.sampler, unit)
                repeats += missing.selection_replicates(keys, rows, unit)
            if out:
                yield pd.DataFrame(out)

    def _thresholds(self) -> None:
        own, seed = self.study.thresholds, self.study.seed
        labels = {k: self.labels[k] for k in self.controls}
        # One person is on one side in every study, whatever each study calls them.
        people = {
            (k, str(p)): self.ownership.person(k, p)
            for k, t in labels.items()
            for p in t["participant_id"].unique()
        }
        sides = thresholds.split(people.values(), own.development_share, seed)
        parts = {k: sides[person] for k, person in people.items()}
        rules = thresholds.rule_table(
            self.study, {k: self.references[k] for k in self.controls}
        )
        self.write("threshold_rules", [pd.DataFrame(rules)] if rules else [])
        rows = [
            {"study_label": k, "participant_id": p, "person": people[k, p], "part": w}
            for (k, p), w in sorted(parts.items())
        ]
        self.write("threshold_splits", [pd.DataFrame(rows)] if rows else [])
        excluded, chosen = [], []

        def results():
            for label, stream, measure, unit in self.items():
                judged = self._judged(label, stream, measure, list(JUDGED), True)
                if judged.empty:
                    continue
                keys = {"study_label": label, "stream": stream, "measure_id": measure}
                here = {p: w for (k, p), w in parts.items() if k == label}
                found = thresholds.threshold_results(
                    keys, judged, here, unit, self.sampler
                )
                groups = labels[label][["window_key", "phone_platform", "is_weekend"]]
                groups = groups.rename(columns={"is_weekend": "weekend"})
                judged["part"] = judged["person"].map(here)
                excluded.extend(thresholds.exclusions(keys, judged, groups))
                chosen.append(thresholds.choose(keys, found, self.study))
                self.memory.check("the next measure")
                yield pd.DataFrame(found)

        self.write("threshold_results", results())
        for name, rows in (
            ("threshold_exclusions", excluded), ("threshold_choices", chosen)
        ):  # fmt: skip
            self.write(name, [pd.DataFrame(rows)] if rows else [])

    def _resolution(self) -> None:
        kinds = self.experiment_table()
        kinds = kinds[kinds["family"].isin(["control", "synchrony", "bins"])]
        both = kinds["synchronized"].map(
            {True: "synchronized_loss", False: "independent_loss"}
        )
        kinds["variant"] = kinds["family"].map(_VARIANTS).fillna(both)
        rows, kept, changes, defined = [], [], [], []
        for label in self.references:
            tables = {
                n: self._published(label, n)
                for n in (
                    "joint_occupancy", "joint_support", "co_observation",
                    "joint_eligibility",
                )
            }  # fmt: skip
            joint = resolution.published_joint(tables).assign(experiment_id="")
            del tables
            shown = pd.DataFrame(
                [
                    {
                        "experiment_id": "", "experiment_group": "",
                        "variant": "published", "pattern": "none",
                        "retained_target": 1.0,
                    }
                ]
            )  # fmt: skip
            joint["study_label"] = label
            joint = resolution.with_variant(joint, shown, self.labels[label])
            rows += resolution.resolution_rows(joint)
            kept += resolution.retention_rows(joint)
            features = mark_blocked(
                self._published(label, "sensor_features"),
                combined_states(self.references[label], memory=self.memory),
                "feature_status",
            )
            defined += resolution.availability_rows(label, features, self.labels[label])
            del joint, features
            if label in self.controls:
                own = self.outcome("outcome_joint", study_label=label)
                own = resolution.with_variant(own, kinds, self.labels[label])
                changes += resolution.bin_changes(label, own, self.sampler)
                rows += resolution.resolution_rows(own)
                kept += resolution.retention_rows(own[own["variant"] != "bins"])
            self.memory.check("the next study")
        for name, found in (
            ("resolution", rows), ("joint_retention", kept), ("bin_changes", changes),
            ("measure_availability", defined),
        ):  # fmt: skip
            self.write(name, [pd.DataFrame(found)] if found else [])
        found = scale_tables(
            self.scales, self.of_scales, self.ownership, reliability.separate,
            self.sampler, self.memory,
        )  # fmt: skip
        for name, rows in found.items():
            self.write(name, [pd.DataFrame(rows)] if rows else [])


def same_recordings(
    ownership: Ownership, references: dict[str, Reference], label: str,
    enrollment_id: str, other: str | None, memory=None,
) -> dict[str, str]:  # fmt: skip
    """Sensors of which another study read the same rows of the same sources and time.

    Returns:
        Sensor -> name of the enrollment there.
    """
    if other is None:
        return {}
    found = ownership.counterpart(label, enrollment_id, other).enrollment_id
    if found is None:
        return {}
    out = {}
    for stream in STREAMS:
        here = ownership.linked(label, enrollment_id, stream)
        there = ownership.linked(other, found, stream)
        same = here.keys() == there.keys() and here
        if not same or not all(np.array_equal(here[k], there[k]) for k in here):
            continue
        changed, unproven = time_of_other_versions(
            references[label], enrollment_id, references[other], found, stream, memory
        )
        if unproven is None and not len(changed):
            out[stream] = found
    return out


def fingerprint(study: ValidationStudy) -> str:
    """Of every choice that can change a result. Paths and workers cannot."""
    chosen = study.model_dump(mode="json", exclude={"output_dir", "computation"})
    chosen["studies"] = sorted(chosen["studies"])
    chosen["correspondence"] = correspondence_digest(study.correspondence)
    return digest(chosen)
