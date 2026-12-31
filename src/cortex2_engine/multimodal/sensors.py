"""The sensors' own workflows, run over the windows of the plan.

Each sensor's existing study run is used as it is: its inventory, stages, rules and
tables. It gets the plan's sources and windows and a folder of its own under the
multimodal results, so its published studies are never touched.

A measure is taken only where its definition fits the window exactly:

* accelerometer and light measures are made from whole epochs or readings inside any
  UTC bounds. A window of several members adds their counts, which gives the mean over
  all epochs or readings; no summary is averaged that cannot be;
* GPS measures are defined for one whole UTC day or for the UTC days of a clinical
  week. For any other window they are ``unavailable`` with the reason. A UTC day is
  never relabelled as a local one.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.study import tables as acc_tables
from cortex2_engine.accelerometer.study.eligibility import window_rule
from cortex2_engine.accelerometer.study.inputs import link_inputs as link_acc
from cortex2_engine.accelerometer.study.measures import MEASURES
from cortex2_engine.accelerometer.study.profile import AccStudy
from cortex2_engine.accelerometer.study.study import AccStudyRun
from cortex2_engine.accelerometer.study.tables import read_study_table
from cortex2_engine.adapters.mindlamp_manifest import source_id_from_filename
from cortex2_engine.config import StreamConfig, StudyConfig, WindowsConfig
from cortex2_engine.io import study_inputs as shared_inputs
from cortex2_engine.io.products import digest
from cortex2_engine.io.recordings import RecordedReader
from cortex2_engine.multimodal.config import (
    ACC,
    GPS,
    LIGHT,
    LIGHT_MEASURES,
    MultimodalStudy,
    SensorSettings,
    acc_root,
)
from cortex2_engine.multimodal.evidence import Evidence
from cortex2_engine.multimodal.plan import PLATFORM, AnalysisPlan
from cortex2_engine.multimodal.provenance import Recording, scanned_again
from cortex2_engine.quality import gps_tables
from cortex2_engine.quality.ambient_light_pipeline import link_inputs as link_light
from cortex2_engine.quality.ambient_light_study import LightStudyRun, light_root
from cortex2_engine.quality.ambient_light_tables import read_table as read_light_table
from cortex2_engine.quality.gps_config import WEEKLY
from cortex2_engine.quality.gps_requests import (
    SCORES,
    SURVEY_VALUES,
    GPSStudy,
    Requests,
)
from cortex2_engine.quality.gps_study import GPSStudyRun
from cortex2_engine.windows.interval_sets import length, length_within
from cortex2_engine.windows.local_time import DAY_MS

#: Reasons of this module; every other reason is the sensor's own word.
NO_LINK = "no_verified_link"
NOT_CONFIGURED = "sensor_not_configured"
LINK_PART = "link_covers_part_of_window"
SEVERAL = "several_devices"
SEVERAL_SOURCES = "several_sources"
NOT_IN_PROFILE = "measure_not_in_profile"
NOT_A_MEASURE = "no_such_measure"
NO_REFERENCE = "no_place_reference_configured"
NOT_UTC_DAY = "defined_for_one_whole_utc_day_only"
NOT_UTC_WEEK = "defined_for_the_utc_days_of_a_clinical_week_only"
CUT_RULE = "rule_not_defined_for_a_window_of_several_parts"
NO_RULE = "no_rule_for_this_measure"
NO_WINDOW_RULE = "rule_judges_days_not_windows"
NOT_CHOSEN = "several_rule_sets_and_none_chosen"
_PREFIXES = {ACC: "acc", LIGHT: "ambient_light"}
_GPS_NAMES = {"clinical_weekly": "windows", "daily_ema": "ema_days"}


# Runs over the plan -------------------------------------------------------------------


def _episodes(plan: AnalysisPlan, stream: str) -> pd.DataFrame:
    """The times the sources of a sensor are read for, as its workflow wants them."""
    own = plan.links[plan.links["stream"] == stream]
    columns = ["study_id", "episode_id", "participant_id", "source_platform"]
    columns += ["source_participant_id", "enrollment_id", "start_ms", "end_ms"]
    return own[columns].reset_index(drop=True)


def _whole(window, link) -> bool:
    return link.start_ms <= window.first_ms and link.end_ms >= window.last_ms


def _covered(plan: AnalysisPlan, stream: str) -> Iterable[tuple[Any, Any]]:
    """Pairs of an included window and a link that holds for all of it."""
    windows = plan.windows[plan.windows["is_included"]]
    ends = [plan.members(k)[[0, -1], [0, 1]] for k in windows["window_key"]]
    ends = np.array(ends, dtype=np.int64).reshape(-1, 2)
    windows = windows.assign(first_ms=ends[:, 0], last_ms=ends[:, 1])
    links = plan.links[plan.links["stream"] == stream]
    by_owner = {e: list(t.itertuples()) for e, t in links.groupby("enrollment_id")}
    for window in windows.itertuples():
        for link in by_owner.get(window.enrollment_id, []):
            if _whole(window, link):
                yield window, link


def part_name(start_ms: int, end_ms: int) -> str:
    return f"{int(start_ms)}-{int(end_ms)}"


def _supplied(plan: AnalysisPlan, stream: str) -> pd.DataFrame | None:
    """Every member of every window once, for a workflow that takes any bounds."""
    rows = {}
    for window, link in _covered(plan, stream):
        for a, b in plan.members(window.window_key).tolist():
            name = part_name(a, b)
            rows[link.episode_id, name] = (link.episode_id, name, a, b)
    if not rows:
        return None
    columns = ["episode_id", "window_id", "start_ms", "end_ms"]
    return pd.DataFrame(sorted(rows.values()), columns=columns)


def _declared(plan: AnalysisPlan, stream: str) -> pd.DataFrame | None:
    if plan.intervals is None:
        return None
    own = plan.intervals[plan.intervals["stream"] == stream]
    return None if own.empty else own.reset_index(drop=True)


def gps_request(window, members: np.ndarray, workflow: str) -> str | None:
    """Why the GPS measures of a workflow are not defined for a window, or None."""
    whole = not np.any(members % DAY_MS)
    if workflow == WEEKLY:
        span = window.end_ms - window.start_ms
        fits = whole and window.start_ms % DAY_MS == 0 and span == 7 * DAY_MS
        return None if fits else NOT_UTC_WEEK
    fits = whole and len(members) == 1 and length(members) == DAY_MS
    return None if fits and window.end_ms - window.start_ms == DAY_MS else NOT_UTC_DAY


def _date(ms: int) -> str:
    return pd.Timestamp(int(ms), unit="ms").strftime("%Y-%m-%d")


def gps_name(window, members: np.ndarray, workflow: str) -> str:
    """What a window is called in a GPS request: the same time, the same name."""
    if workflow != WEEKLY:
        return _date(window.start_ms)
    return f"week-{digest([int(window.end_ms), members.tolist()])[:16]}"


def _gps_requests(plan: AnalysisPlan, workflow: str) -> Requests:
    """The GPS measures that the plan's windows allow, as that workflow asks."""
    windows, days = {}, []
    for window, link in _covered(plan, GPS):
        members = plan.members(window.window_key)
        if gps_request(window, members, workflow) is not None:
            continue
        name = gps_name(window, members, workflow)
        if (link.episode_id, name) in windows:
            continue
        owner = {
            "window_id": name,
            "participant_id": link.participant_id,
            "source_participant_id": link.source_participant_id,
            "episode_id": link.episode_id,
        }
        last = int(window.end_ms) - DAY_MS
        windows[link.episode_id, name] = {
            **owner,
            "cohort": "multimodal",
            "assessment_date": pd.Timestamp(last, unit="ms"),
        }
        for a, b in members.tolist():
            for start in range(a, b, DAY_MS):
                days.append(
                    {
                        **owner,
                        "date": _date(start),
                        "window_day": (start - last) // DAY_MS,
                        "start_ms": start,
                        "end_ms": start + DAY_MS,
                    }
                )
    facts = ("cohort", "assessment_date", *SCORES)
    if workflow != WEEKLY:
        facts = SURVEY_VALUES
    names = ["window_id", "participant_id", "source_participant_id", "episode_id"]
    asked = pd.DataFrame(
        list(windows.values()), columns=[*names, "cohort", "assessment_date"]
    )
    for name in facts:  # No survey answer is part of a multimodal run.
        if name not in asked:
            asked[name] = np.nan
    if workflow != WEEKLY:
        asked = asked.drop(columns=["cohort", "assessment_date"])
    columns = [*names, "date", "window_day", "start_ms", "end_ms"]
    days = pd.DataFrame(days, columns=columns)
    whole = {"window_day": "int64", "start_ms": "int64", "end_ms": "int64"}
    dtypes = dict.fromkeys(facts, "float64") if workflow != WEEKLY else {}
    return Requests(days.astype(whole), asked, facts, dtypes)


class SensorRuns:
    """The study run of every configured sensor that has a link.

    Args:
        study, settings, plan: What to run.
        memory: Guard of this process.
        reuse_only: Open no source file.
        made: Inventories from the parent process (:meth:`inventories`).
    """

    def __init__(
        self,
        study: MultimodalStudy,
        settings: SensorSettings,
        plan: AnalysisPlan,
        *,
        memory,
        reuse_only: bool = False,
        made: dict[str, dict] | None = None,
    ):
        self.study, self.settings, self.plan = study, settings, plan
        self.runs: dict[str, Any] = {}
        make = {GPS: self._gps, ACC: self._acc, LIGHT: self._light}
        for stream in study.sensors:
            episodes = _episodes(plan, stream)
            if episodes.empty:
                continue
            known = dict((made or {}).get(stream, {}))
            refused = known.pop("refused", {})
            run = make[stream](episodes, reuse_only, memory, known)
            run.refused = {**run.refused, **refused}
            # The rows are fingerprinted on their way to the sensor's workflow.
            run.runner.reader = RecordedReader(run.runner.reader, memory)
            self.runs[stream] = run

    def inventories(self) -> dict[str, dict]:
        """What a worker needs so that it lists no file again."""
        return {
            stream: {
                "manifest": run.manifest,
                "refused": run.refused,
                **({"missing": run.missing} if stream == GPS else {}),
            }
            for stream, run in self.runs.items()
        }

    @property
    def n_files_opened(self) -> dict[str, int]:
        return {stream: run.access.n_reads for stream, run in self.runs.items()}

    def _config(self, stream: str) -> StudyConfig:
        source = self.study.sensors[stream]
        pattern = source.filename_pattern or f"{stream}_*.csv"
        return StudyConfig(
            name=self.study.name,
            timezone=self.study.windows.timezone,
            output_dir=self.study.root / "sensors",
            # The plan has the periods already, so this table is never read.
            windows=WindowsConfig(path=Path(os.devnull)),
            streams={stream: StreamConfig(path=source.path, filename_pattern=pattern)},
        )

    def _inventory(self, root: Path, stream: str, episodes, reuse_only, made):
        """Where a sensor's inventory is made, so that a replaced file is scanned."""
        if reuse_only or made:  # None is made here.
            return nullcontext()
        own, prefix = self.study.sensors[stream], _PREFIXES[stream]
        wanted = set(episodes["source_participant_id"].astype(str))
        listed = own.path.glob(own.filename_pattern or f"{prefix}_*.csv")
        return scanned_again(
            root, [f for f in listed if source_id_from_filename(f, prefix) in wanted]
        )

    def _tables(self, episodes: pd.DataFrame, stream: str) -> dict[str, Any]:
        return {
            "all_episodes": episodes,
            "source_intervals": _declared(self.plan, stream),
        }

    def _acc(self, episodes, reuse_only, memory, made) -> AccStudyRun:
        profile = self.settings.accelerometer
        inputs = link_acc(
            episodes,
            profile.time,
            supplied_windows=_supplied(self.plan, ACC),
            **self._tables(episodes, ACC),
        )
        study = AccStudy(
            study=self._config(ACC),
            profile=profile,
            sources=[acc_root(self.study.sensors[ACC])],
        )
        root = study.study.output_dir / acc_tables.OUTPUT_FOLDER / profile.profile
        with self._inventory(root, ACC, episodes, reuse_only, made):
            return AccStudyRun(
                study,
                eligibility_only=reuse_only,
                planned=(episodes, inputs),
                memory=memory,
                **made,
            )

    def _light(self, episodes, reuse_only, memory, made) -> LightStudyRun:
        settings = self.settings.ambient_light
        inputs = link_light(
            episodes,
            settings,
            supplied_windows=_supplied(self.plan, LIGHT),
            **self._tables(episodes, LIGHT),
        )
        config = self._config(LIGHT)
        root = light_root(config, settings)
        with self._inventory(root, LIGHT, episodes, reuse_only, made):
            return LightStudyRun(
                config,
                settings,
                eligibility_only=reuse_only,
                planned=(episodes, inputs),
                memory=memory,
                **made,
            )

    def _gps(self, episodes, reuse_only, memory, made) -> GPSStudyRun:
        settings, source = self.settings.gps, self.study.sensors[GPS]
        inputs = shared_inputs.link_inputs(
            episodes,
            shared_inputs.clock_policy(settings.time),
            shared_inputs.InputUse(stream=GPS, platform=PLATFORM, workflow="GPS"),
            **self._tables(episodes, GPS),
        )
        study = GPSStudy(
            name=self.study.name,
            requests=None,
            references=source.references or Path(os.devnull),
            output_dir=self.study.root / "sensors",
            source_folder=source.path,
        )
        return GPSStudyRun(
            study,
            settings,
            reuse_only=reuse_only,
            planned=(episodes, inputs, _gps_requests(self.plan, settings.workflow)),
            memory=memory,
            **made,
        )

    def has_features(self, stream: str, episode_id: str) -> bool:
        """Whether any window asks this source for a measure."""
        run = self.runs[stream]
        if stream == GPS:
            if self.study.sensors[GPS].references is None:
                return False
            return bool((run.requests.windows["episode_id"] == episode_id).any())
        windows = run.inputs.windows
        return windows is not None and bool((windows["episode_id"] == episode_id).any())

    def estimate(self, stream: str, episode_id: str) -> int:
        """Most memory that one source should need."""
        run = self.runs[stream]
        if stream == ACC:
            return run.estimate(episode_id, self.acc_measures())
        return run.estimate(episode_id)

    def acc_measures(self) -> tuple[str, ...]:
        """The wanted measures that the accelerometer has."""
        wanted = [m for m in self.settings.measures[ACC] if m in MEASURES]
        for rules in self.study.eligibility.values():
            rule = rules.get(ACC)
            if rule is not None and rule.measure in MEASURES:
                wanted.append(rule.measure)
        known = tuple(m for m in MEASURES if m in wanted)
        return known or self.settings.accelerometer.requested_measures()[:1]


# Measures of one source ---------------------------------------------------------------


@dataclass
class Measured:
    """The tables of a sensor's own run of one source, as far as they are needed.

    Attributes:
        status: Its status row.
        tables: Name -> table. Empty when nothing was asked for or the run failed.
        error: What failed, or None.
    """

    status: dict[str, Any] | None
    tables: dict[str, pd.DataFrame]
    error: str | None = None


_NEEDED = {
    ACC: (
        "features_window",
        "eligibility_window",
        "quality_window",
        "timing",
        "sampling",
    ),
    LIGHT: ("quality_window", "eligibility_window", "eligibility_day", "timing"),
    GPS: ("windows", "ema_days", "source_days"),
}
_READERS = {
    ACC: read_study_table,
    LIGHT: read_light_table,
    GPS: gps_tables.read_table,
}


def measure_source(
    runs: SensorRuns, stream: str, episode_id: str, folder: Path, recording: Recording
) -> Measured:
    """Runs or reuses a sensor's own workflow for one source.

    ``folder`` holds its tables for a moment and is removed. Saved stages are used only
    when ``recording`` says what they rest on.
    """
    if not runs.has_features(stream, episode_id):
        return Measured(None, {})
    run = runs.runs[stream]
    asked = (runs.acc_measures(),) if stream == ACC else ()
    store, run.runner.store = run.runner.store, recording.own_store()
    try:
        status = run.run_one(episode_id, *asked, folder)["status"]
        if status["processing_state"] != "complete":
            return Measured(status, {}, str(status["error_type"]))
        tables = {}
        for name in _NEEDED[stream]:
            path = folder / f"{name}.parquet"
            if path.exists():
                table = _READERS[stream](path)[0]
                words = table.select_dtypes("category").columns
                tables[name] = table.astype(dict.fromkeys(words, object))
        return Measured(status, tables)
    finally:
        run.runner.store = store
        shutil.rmtree(folder, ignore_errors=True)


def check_against(stream: str, evidence: Evidence, measured: Measured) -> None:
    """Holds the joint evidence against the totals of the sensor's own run.

    Raises:
        RuntimeError: They count other observations or support other time.
    """
    if not evidence.was_read or not measured.tables:
        return
    if stream == GPS:
        days = measured.tables["source_days"]
        runs = evidence.runs.get("source", np.empty((0, 2), dtype=np.int64))
        ours = length_within(runs, days["start_ms"], days["end_ms"])
        same = np.array_equal(ours, days["supported_duration_ms"].to_numpy(np.int64))
    else:
        theirs = {
            str(t.device_id): (
                int(t.n_observations),
                0 if pd.isna(t.supported_ms) else int(t.supported_ms),
            )
            for t in measured.tables["timing"].itertuples()
            if int(t.n_observations)
        }
        same = theirs == {
            device: (t["n_observations"], t["supported_ms"])
            for device, t in evidence.totals.items()
            if t["n_observations"]
        }
    if not same:
        raise RuntimeError(
            f"The joint evidence of {stream} differs from the sensor's own totals. "
            "Nothing was published."
        )


# Rows of measures and rules -----------------------------------------------------------


def _feature(
    stream, measure, unit, value, reason, *, link=None, device=None, base=None, parts=1
) -> dict[str, Any]:
    known = value is not None and not pd.isna(value)
    return {
        "stream": stream,
        "source_participant_id": None if link is None else link.source_participant_id,
        "device_id": device,
        "measure_id": measure,
        "unit": unit,
        "value": float(value) if known else None,
        "n_base": base,
        "feature_status": "available"
        if known
        else ("failed" if str(reason).startswith("failed:") else "unavailable"),
        "reason": None if known else (reason or "not_computable"),
        "n_parts_joined": parts,
    }


def _rule(stream, measure, decision, reason, *, link=None, device=None, rule=None):
    rule = rule or {}
    return {
        "stream": stream,
        "source_participant_id": None if link is None else link.source_participant_id,
        "device_id": device,
        "measure_id": measure,
        "rule_set": rule.get("rule_set"),
        "rule_version": rule.get("rule_version"),
        "rule_status": rule.get("rule_status"),
        "decision": decision,
        "reason": reason,
    }


def decision_of(result: str, status: str, reason: str) -> tuple[str, str]:
    """What the result of a sensor's rule says about eligibility.

    A rule that is a candidate decides nothing, whatever its result.
    """
    if result == "unavailable":
        return "unavailable", reason
    if result == "unassessed":
        return "unassessed", reason
    if status != "study_rule":
        return "unassessed", f"candidate_rule_{result}"
    return ("eligible" if result == "passed" else "ineligible"), reason


def _acc_rows(settings, measures, members, tables, link):
    profile = settings.accelerometer
    names = [part_name(a, b) for a, b in members.tolist()]
    features = tables["features_window"]
    features = features[features["window_id"].isin(names)]
    states = tables["quality_window"]
    states = states[states["window_id"].isin(names)]
    rules = tables["eligibility_window"]
    rules = rules[rules["window_id"].isin(names)]
    out, judged = [], []
    for (device, measure), own in features.groupby(["device_id", "measure_id"]):
        n = own["n_epochs_available"].astype("Float64").fillna(0).to_numpy(float)
        value, base = None, None
        if own["n_epochs_available"].notna().all():
            base = int(n.sum())
            if len(own) == 1:
                value = own["value"].iloc[0]
            elif base:
                # Every epoch counts once, as it does in one uncut window.
                value = float((np.nan_to_num(own["value"].to_numpy(float)) * n).sum())
                value /= base
        reasons = sorted({str(r) for r in own["reason"].dropna()})
        out.append(
            _feature(
                ACC,
                measure,
                own["unit"].iloc[0],
                value,
                "+".join(reasons) or None,
                link=link,
                device=device,
                base=base,
                parts=len(own),
            )
        )
    for (device, name, target, measure), own in rules.groupby(
        ["device_id", "profile", "target", "measure_id"]
    ):
        rule = {
            "rule_set": name if target == measure else f"{name}:{target}",
            "rule_version": own["rule_version"].iloc[0],
            "rule_status": own["rule_status"].iloc[0],
        }
        result, reason = own["rule_result"].iloc[0], own["reason"].iloc[0]
        if len(own) > 1:
            state = states.loc[states["device_id"] == device, "observation_state"]
            seen = "observed" if (state == "observed").any() else str(state.iloc[0])
            passed = own["n_epochs_passed"].astype("Float64").fillna(0).sum()
            coverage = float(passed) / float(own["expected_epochs"].sum())
            found = window_rule(
                np.array([coverage]), np.array([seen]), profile.eligibility[name]
            )
            result, reason = found[0][0], found[2][0]
        decision, why = decision_of(result, rule["rule_status"], str(reason))
        judged.append(
            _rule(ACC, measure, decision, why, link=link, device=device, rule=rule)
        )
    return [r for r in out if r["measure_id"] in measures], judged


#: Light measure -> unit, numerator and denominator among the counts of a window.
_LIGHT = {
    "n_valid": ("observations", "n_valid", None),
    "zero_fraction": ("ratio", "zero_n", "n_valid"),
    "color_valid_fraction": ("ratio", "color_valid_n", "n_valid"),
}


def _light_rows(settings, measures, members, tables, link):
    names = [part_name(a, b) for a, b in members.tolist()]
    quality = tables["quality_window"]
    quality = quality[quality["window_id"].isin(names)]
    rules = tables["eligibility_window"]
    rules = rules[rules["window_id"].isin(names)]
    out, judged = [], []
    by_day = tables["eligibility_day"]
    for device, own in quality.groupby("device_id"):
        named = None if device == "none" else device
        states = sorted(set(own["observation_state"]))
        for measure in measures:
            if measure not in _LIGHT:
                continue
            unit, top, below = _LIGHT[measure]
            value, base = None, None
            if own["n_valid"].notna().all():
                base = int(own["n_valid"].sum())
                value = float(own[top].sum())
                if below is not None:
                    n = float(own[below].sum())
                    value = value / n if n else None
            out.append(
                _feature(
                    LIGHT,
                    measure,
                    unit,
                    value,
                    "+".join(states),
                    link=link,
                    device=named,
                    base=base,
                    parts=len(own),
                )
            )
        found, name = rules[rules["device_id"] == device], "window"
        if len(members) == 1:
            # The window rule asks for several days. Exactly one study day of the
            # light profile is judged by the profile's rule for a day.
            same = by_day["start_ms"].eq(members[0, 0])
            same &= by_day["end_ms"].eq(members[0, 1])
            day = by_day[same & by_day["device_id"].eq(device)]
            if len(day):
                found, name = day, "day"
        first = found.iloc[0]
        rule = {
            "rule_set": name,
            "rule_version": first["rule_version"],
            "rule_status": first["rule_status"],
        }
        result, reason = first["rule_result"], first["reasons"]
        reason = "rule_passed" if pd.isna(reason) else reason
        if len(found) > 1:
            result, reason = "unassessed", CUT_RULE
        decision, why = decision_of(result, rule["rule_status"], str(reason))
        for measure in measures:
            if measure in _LIGHT:
                judged.append(
                    _rule(
                        LIGHT,
                        measure,
                        decision,
                        why,
                        link=link,
                        device=named,
                        rule=rule,
                    )
                )
    return out, judged


def gps_fields(workflow: str) -> dict[str, str]:
    """Numeric GPS measure -> unit, of one workflow."""
    table = gps_tables.TABLES[_GPS_NAMES[workflow]]
    kinds = ("int64", "Int64", "float64")
    other = (*SCORES, *SURVEY_VALUES, "shared_home_place_candidate_id")
    return {
        k: unit
        for k, (dtype, unit, _) in table.items()
        if dtype in kinds and k not in other and unit != "-"
    }


def _gps_rows(settings, measures, window, members, tables, link):
    config = settings.gps
    known = gps_fields(config.workflow)
    name = gps_name(window, members, config.workflow)
    weekly = config.workflow == WEEKLY
    table = tables[_GPS_NAMES[config.workflow]]
    row = table[table["clinical_window_id" if weekly else "date"] == name].iloc[0]
    out, judged = [], []
    minimum = config.reference.min_daily_supported_ms
    for measure in measures:
        if measure not in known:
            continue
        value = row[measure]
        out.append(
            _feature(
                GPS,
                measure,
                known[measure],
                value,
                "no_evidence_for_this_measure",
                link=link,
            )
        )
        if weekly or not measure.startswith("shared_"):
            covered = measure.startswith("pooled_eligible_")
            judged.append(
                _rule(
                    GPS,
                    measure,
                    "unassessed",
                    NO_WINDOW_RULE if covered else NO_RULE,
                    link=link,
                )
            )
            continue
        rule = {
            "rule_set": "min_daily_supported_ms",
            "rule_version": f"{config.profile}:{config.profile_version}:{minimum}",
            "rule_status": "study_rule",
        }
        judged.append(
            _rule(
                GPS,
                measure,
                "eligible" if row["shared_entropy_day_eligible"] else "ineligible",
                str(row["shared_entropy_coverage_status"]),
                link=link,
                rule=rule,
            )
        )
    return out, judged


def known_measures(settings: SensorSettings, stream: str) -> dict[str, str | None]:
    """Every measure a sensor can give under its profile, with its unit."""
    if stream == ACC:
        return {m: MEASURES[m].unit for m in MEASURES}
    if stream == LIGHT:
        return {m: _LIGHT[m][0] for m in LIGHT_MEASURES}
    return gps_fields(settings.gps.workflow)


def wanted_measures(study, settings, stream: str) -> tuple[str, ...]:
    """Measures asked for, those of the eligibility sets included."""
    asked = list(settings.measures.get(stream, ()))
    for rules in study.eligibility.values():
        if stream in rules:
            asked.append(rules[stream].measure)
    return tuple(dict.fromkeys(asked))


def rows_of_window(
    study: MultimodalStudy,
    settings: SensorSettings,
    window,
    members: np.ndarray,
    stream: str,
    sources: list[tuple[Evidence, Measured]],
) -> tuple[list[dict], list[dict]]:
    """Measures and rule results of one sensor in one window.

    Every wanted measure has a row for each device that the sensor tells apart, or
    one row that says why there is none.
    """
    if stream not in study.sensors:
        return [], []
    wanted = wanted_measures(study, settings, stream)
    known = known_measures(settings, stream)
    features: list[dict] = []
    rules: list[dict] = []

    def none(measures, reason, link=None) -> None:
        for measure in measures:
            unit = known.get(measure)
            why = reason if measure in known else NOT_A_MEASURE
            features.append(_feature(stream, measure, unit, None, why, link=link))
            decision = "failed" if why.startswith("failed:") else "unavailable"
            rules.append(_rule(stream, measure, decision, why, link=link))

    odd = [m for m in wanted if m not in known]
    none(odd, NOT_A_MEASURE)
    asked = [m for m in wanted if m in known]
    if not sources:
        none(asked, NO_LINK)
    definition = None
    for evidence, measured in sources:
        link = evidence.link
        if link.start_ms > members[0, 0] or link.end_ms < members[-1, 1]:
            none(asked, LINK_PART, link)
            continue
        if stream == GPS:
            definition = gps_request(window, members, settings.gps.workflow)
            if study.sensors[GPS].references is None:
                definition = definition or NO_REFERENCE
            if definition is not None:
                none(asked, definition, link)
                continue
        if measured.error is not None:
            none(asked, f"failed:{measured.error}", link)
            continue
        if stream == ACC:
            found = _acc_rows(settings, asked, members, measured.tables, link)
        elif stream == LIGHT:
            found = _light_rows(settings, asked, members, measured.tables, link)
        else:
            found = _gps_rows(settings, asked, window, members, measured.tables, link)
        features += found[0]
        rules += [r for r in found[1] if r["measure_id"] in asked]
        ruled = {r["measure_id"] for r in found[1]}
        for row in found[0]:
            if row["measure_id"] not in ruled:
                rules.append(
                    _rule(
                        stream,
                        row["measure_id"],
                        "unassessed",
                        NO_RULE,
                        link=link,
                        device=row["device_id"],
                    )
                )
    own = getattr(settings, stream)
    label = f"{own.profile}:{own.profile_version}"
    return [{**f, "definition": label} for f in features], rules
