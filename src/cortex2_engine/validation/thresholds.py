"""How rules for windows trade error against what they leave.

The rules in use are applied as they are, by the sensors' own code. The candidates of the
study file are judged beside them on what each window had: readings, epochs, supported
share, longest gap, and how its hours and days are spread. Nothing here changes a rule in
use, and no candidate is taken over.

A rule can look accurate because it leaves out what is hard. Each rule is therefore shown
on its own windows, on the windows that every rule keeps, and on those it leaves out.
A rule may be chosen only in one part of the persons and is then tried in the others,
with all enrollments, windows and repeats of a person on one side.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cortex2_engine.multimodal.config import ACC
from cortex2_engine.validation.config import (
    SHIPPED,
    ThresholdSettings,
    ValidationStudy,
    epoch_rule_set,
)
from cortex2_engine.validation.masks import seed_of
from cortex2_engine.validation.references import Reference
from cortex2_engine.validation.reliability import (
    _UNKNOWN_DEVICE,
    with_criteria,
    with_fraction,
)
from cortex2_engine.validation.statistics import Sampler
from cortex2_engine.validation.variants import RATE_RULE

DEVELOPMENT, EVALUATION = "development", "evaluation"
_DECISIONS = {"eligible": "kept", "ineligible": "failed", "unassessed": "unassessed"}
_OF = ["source_participant_id", "device_id"]
_ROW = ["experiment_id", "window_key", *_OF]


def split(participants, share: float, seed: int) -> dict[str, str]:
    """Person -> part. It rests on names and seed alone, not on any order."""
    people = sorted({str(p) for p in participants})
    order = sorted(people, key=lambda p: (seed_of(seed, "split", p), p))
    n = min(max(round(share * len(people)), 1), max(len(people) - 1, 1))
    first = set(order[:n])
    return {p: DEVELOPMENT if p in first else EVALUATION for p in people}


def rule_table(study: ValidationStudy, references: dict[str, Reference]) -> list[dict]:
    """Every shipped rule and candidate with its exact definition."""
    out: dict[tuple[str, str], dict] = {}

    def add(rule, version, grid, status, stream, measures, definition) -> None:
        text = json.dumps(definition, sort_keys=True)
        row = {
            "rule": rule,
            "version": version,
            "grid_version": grid,
            "status": status,
            "stream": stream,
            "measures": "|".join(measures),
            "definition": text,
        }
        before = out.setdefault((rule, text), row)
        joined = sorted({*before["measures"].split("|"), *measures})
        before["measures"] = "|".join(joined)

    for reference in references.values():
        settings = reference.settings
        if settings.gps is not None:
            own = settings.gps
            minimum = own.reference.min_daily_supported_ms
            shared = [m for m in settings.measures["gps"] if m.startswith("shared_")]
            if shared:
                version = f"{own.profile}:{own.profile_version}:{minimum}"
                definition = {"min_daily_supported_ms": minimum}
                name = "shipped:min_daily_supported_ms"
                add(
                    name, version, None, "shipped_study_rule", "gps", shared, definition
                )
        if settings.accelerometer is not None:
            for name, rules in settings.accelerometer.eligibility.items():
                definition = rules.model_dump(mode="json")
                status = f"shipped_{rules.rule_status}"
                add(f"shipped:{name}", rules.rule_version, None, status, ACC,
                    rules.measures, definition)  # fmt: skip
        if settings.ambient_light is not None:
            rules = settings.ambient_light.eligibility
            for name in ("day", "window"):
                add(f"shipped:{name}", rules.rule_version, None,
                    f"shipped_{rules.rule_status}", "ambient_light",
                    settings.measures["ambient_light"],
                    rules.model_dump(mode="json"))  # fmt: skip
    grid = study.thresholds
    for name, rule in grid.candidates.items():
        definition = {"require": rule.require.given}
        if rule.epoch_rules:
            epochs = grid.profiles[rule.epoch_rules].model_dump(mode="json")
            definition["epoch_rules"] = epochs
        add(name, rule.version, grid.version, "experimental_candidate", rule.stream,
            rule.measures, definition)  # fmt: skip
    return list(out.values())


def _named(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows with an empty text where no source or no device is named."""
    own = {k: rows[k] if k in rows else pd.Series("", index=rows.index) for k in _OF}
    return rows.assign(
        **{k: v.astype(object).where(v.notna(), "") for k, v in own.items()}
    )


def check_epoch_rule(
    study: ValidationStudy, references: dict[str, Reference], labels
) -> str | None:
    """The rule for epochs of the reference windows, as the outcomes name it.

    Raises:
        ValueError: A study whose recordings are used has no such rule, or it covers
            none of the measures asked for.
    """
    name = study.reference_windows[ACC].epoch_rules
    if name is None:
        return None
    if not name.startswith(SHIPPED):
        return epoch_rule_set(name, study.thresholds.profiles[name])
    name, found = name.removeprefix(SHIPPED), set()
    for label in labels:
        settings = references[label].settings
        if settings.accelerometer is None:
            continue
        profile = settings.accelerometer.eligibility.get(name)
        if profile is None:
            raise ValueError(
                f"reference_windows names a rule for epochs that {label!r} does not have"
            )
        if not set(profile.measures) & set(settings.measures[ACC]):
            raise ValueError(
                f"The rule for epochs of reference_windows covers no measure of {label!r}"
            )
        found.add(epoch_rule_set(name, profile))
    if len(found) > 1:
        raise ValueError("One name stands for different kinds of rules for epochs")
    return next(iter(found), None)


def judge(
    stream: str,
    measure: str,
    measures: pd.DataFrame,
    rules: pd.DataFrame,
    windows: pd.DataFrame,
    controls: set[str],
    grid: ThresholdSettings,
    *,
    also_without_reference: bool = False,
) -> pd.DataFrame:
    """What every rule says of each window and repeat, with the value it stands for.

    Args:
        measures, rules, windows: Outcome rows of one study, this measure or sensor.
        controls: Experiments without loss, whose values are the reference.
        also_without_reference: Keep the rows for which the rule gives no reference
            value, so that they can be counted.

    Returns:
        One row for each rule, experiment, window and device: ``state`` (kept, failed,
        unassessed or unavailable), ``value`` and ``reference_value`` under the rule's
        own definition of the value.
    """
    keep = ["participant_id", *_ROW, "value", "n_base"]
    own = _named(measures)[keep]
    is_control = own["experiment_id"].isin(controls)
    truth = own[is_control].set_index(["window_key", *_OF])
    truth = truth[~truth.index.duplicated()]
    facts = with_fraction(windows).drop(columns=["participant_id"])
    # Every window and device of the reference in every experiment, also lost ones.
    experiments = sorted(set(own.loc[~is_control, "experiment_id"]))
    grid_rows = truth.reset_index()[["participant_id", "window_key", *_OF]]
    frame = pd.concat(
        [grid_rows.assign(experiment_id=e) for e in experiments]
        or [grid_rows[:0].assign(experiment_id="")],
        ignore_index=True,
    )
    after = own[~is_control].drop(columns="participant_id")
    known = after.drop_duplicates(_ROW)
    frame = frame.merge(known, on=_ROW, how="left")
    nobody = after[after["device_id"].isin(["", *_UNKNOWN_DEVICE])]
    nobody = nobody.drop_duplicates(_ROW[:3]).set_index(_ROW[:3])["value"]
    lost = frame["value"].isna() & frame["n_base"].isna()
    at = pd.MultiIndex.from_frame(frame.loc[lost, _ROW[:3]])
    frame.loc[lost, "value"] = nobody.reindex(at).to_numpy(float)
    frame = frame.merge(
        facts.drop(columns=["study_label", "study_id", "enrollment_id", "window_id",
                            "stream", "evidence_state", "evidence_reason",
                            "removed_ms"], errors="ignore"),
        on=["experiment_id", "window_key"], how="left",
    )  # fmt: skip
    place = pd.MultiIndex.from_frame(frame[["window_key", *_OF]])
    reference = truth["value"].reindex(place).to_numpy(float)

    named = _named(rules[rules["rule_set"].notna()])
    by_rule = {
        str(k): t.drop_duplicates(_ROW).set_index(_ROW)
        for k, t in named.groupby("rule_set", observed=True)
    }
    at = pd.MultiIndex.from_frame(frame[_ROW])
    control = next(iter(sorted(controls)), "")
    first = pd.MultiIndex.from_arrays(
        [[control] * len(frame), *(frame[k] for k in _ROW[1:])], names=_ROW
    )

    def rows(rule, state, value, before) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "rule": rule,
                "person": frame["participant_id"].astype(str),
                "experiment_id": frame["experiment_id"],
                "window_key": frame["window_key"],
                **{k: frame[k] for k in _OF},
                "state": state,
                "value": value,
                "reference_value": before,
            }
        )

    plain = frame["value"].to_numpy(float)
    computed = np.isfinite(plain)
    out = [
        rows("computable", np.where(computed, "kept", "unavailable"), plain, reference)
    ]
    candidates = set(grid.epoch_rules)
    for name, table in by_rule.items():
        if name.split(":")[0] in {*candidates, RATE_RULE}:
            continue
        found = table.reindex(at)
        state = found["decision"].astype(object).map(_DECISIONS).fillna("unavailable")
        value, before = plain, reference
        if stream == ACC:
            value = found["value"].to_numpy(float)
            before = table["value"].reindex(first).to_numpy(float)
        state = np.where(np.isfinite(value), state, "unavailable")
        out.append(rows(f"shipped:{name}", state, value, before))
    for name, rule in grid.candidates.items():
        if rule.stream != stream or measure not in rule.measures:
            continue
        value, before, facts_of = plain, reference, frame
        if rule.epoch_rules:
            profile = grid.profiles[rule.epoch_rules]
            table = by_rule.get(epoch_rule_set(rule.epoch_rules, profile))
            if table is None:
                continue
            found = table.reindex(at)
            value = found["value"].to_numpy(float)
            before = table["value"].reindex(first).to_numpy(float)
            coverage = found["epoch_coverage"].to_numpy(float)
            facts_of = frame.assign(epoch_coverage=coverage)
        judged = with_criteria(facts_of, rule.require)
        # A criterion whose input is not known is no criterion that failed.
        state = np.where(judged["is_reference"], "kept", "unavailable")
        state = np.where(judged["failed_criteria"].notna(), "failed", state)
        state = np.where(np.isfinite(value), state, "unavailable")
        out.append(rows(name, state, value, before))
    joined = pd.concat(out, ignore_index=True)
    if also_without_reference:
        return joined
    # Without a reference value there is nothing to compare with.
    return joined[np.isfinite(joined["reference_value"])].reset_index(drop=True)


def threshold_results(
    keys: dict, judged: pd.DataFrame, parts: dict[str, str], unit: str, sampler: Sampler
) -> list[dict]:
    """Error and retention of every rule, by part of the persons and pattern.

    Args:
        keys: Label, sensor and measure.
        judged: From :func:`judge`, with ``pattern``.
    """
    row_key = [k for k in _ROW if k in judged]
    # A rule that never answers cannot say which windows all rules keep.
    answers = judged[judged["state"].isin(["kept", "failed"])]
    rules = sorted(set(answers["rule"].astype(str)))
    kept = judged[judged["state"].eq("kept") & judged["rule"].isin(rules)]
    n = kept.groupby(row_key, observed=True)["rule"].nunique()
    common = n[n == len(rules)].index
    judged = judged.assign(
        part=judged["person"].map(parts),
        is_common=pd.MultiIndex.from_frame(judged[row_key]).isin(common),
        error=judged["value"] - judged["reference_value"],
    )
    out = []
    for (rule, part), whole in judged.groupby(["rule", "part"], observed=True):
        for pattern in ("all", *sorted(set(whole["pattern"]))):
            own = whole if pattern == "all" else whole[whole["pattern"] == pattern]
            n = own["state"].value_counts()
            base = {
                **keys,
                "rule": rule,
                "part": part,
                "pattern": pattern,
                "n_kept": int(n.get("kept", 0)),
                "n_failed": int(n.get("failed", 0)),
                "n_unassessed": int(n.get("unassessed", 0)),
                "n_unavailable": int(n.get("unavailable", 0)),
                "n_reference": len(own),
            }
            name = (*map(str, keys.values()), rule, part, pattern)
            passes = own["state"].eq("kept")
            subsets = {
                "own": own[passes],
                "common": own[passes & own["is_common"]],
                "discarded": own[own["state"].eq("failed")],
            }
            for subset, these in subsets.items():
                error = these["error"].to_numpy(float)
                people = these["person"].to_numpy(object)
                for statistic, values in (
                    ("mean_absolute_error", np.abs(error)),
                    ("bias", error),
                ):
                    found = sampler.means(values, people, (*name, subset, statistic))
                    for weighting, estimate in found.items():
                        row = estimate.row(
                            statistic, weighting, unit, these["window_key"].nunique()
                        )
                        out.append({**base, "subset": subset, **row})
            people = own["person"].to_numpy(object)
            shares = passes.to_numpy(float)
            found = sampler.means(shares, people, (*name, "retained"))
            for weighting, estimate in found.items():
                row = estimate.row(
                    "windows_retained", weighting, "ratio", own["window_key"].nunique()
                )
                out.append({**base, "subset": "own", **row})
            any_kept = passes.groupby(own["person"]).max().astype(float)
            found = sampler.means(
                any_kept.to_numpy(), any_kept.index.to_numpy(object), (*name, "persons")
            )
            row = found["participant"].row(
                "participants_retained", "participant", "ratio",
                own["window_key"].nunique(),
            )  # fmt: skip
            out.append({**base, "subset": "own", **row})
    return out


def exclusions(keys: dict, judged: pd.DataFrame, groups: pd.DataFrame) -> list[dict]:
    """Whom and what each rule leaves out.

    Args:
        groups: ``window_key`` with ``phone_platform`` and ``weekend``.
    """
    own = judged.merge(groups, on="window_key", how="left")
    own["out"] = ~own["state"].eq("kept")
    out = []
    for name in ("phone_platform", "weekend", "pattern", "part"):
        for (rule, level), rows in own.groupby(["rule", name], observed=True):
            person = rows.groupby("person")["out"].min()
            out.append(
                {
                    **keys,
                    "rule": rule,
                    "grouping": name,
                    "level": str(level),
                    "n_reference": len(rows),
                    "n_excluded": int(rows["out"].sum()),
                    "excluded_fraction": float(rows["out"].mean()),
                    "n_participants": len(person),
                    "n_participants_lost": int(person.sum()),
                }
            )
    return out


PASSED, MADE_UP = "passed", "made_up_recordings"
FEW = "exploratory:too_few_participants"
FEW_HELD_OUT = "exploratory:too_few_participants_in_the_evaluation_part"


def choose(keys: dict, results: list[dict], study: ValidationStudy) -> dict:
    """The candidate that development would choose, and how it does on the others.

    The criterion is that of the study file. A candidate can be chosen when at least
    ``min_participants`` persons of the development part have an error under it, whatever
    the number of their windows, devices, enrollments and repeats, and when the mean of
    these errors is within the largest accepted one. Of these candidates the one that
    keeps most windows is chosen. Only then is the evaluation part looked at. When that
    has too few persons with an error, or too large an error, nothing is recommended and
    no other candidate is tried.

    ``numerical_result`` is what the figures say. A recommendation also needs recordings
    that were not made up. Shipped rules are not chosen from, and nothing is adopted.
    """
    grid = study.thresholds
    limit = grid.max_error.get(keys["measure_id"])
    rows = pd.DataFrame(results)
    rows = rows[rows["pattern"].eq("all") & rows["subset"].eq("own")]
    rows = rows[rows["weighting"].eq("participant")]

    def figures(statistic: str, part: str) -> pd.DataFrame:
        own = rows[rows["statistic"].eq(statistic) & rows["part"].eq(part)]
        return own.set_index("rule")

    candidates = [c for c in grid.candidates if c in set(rows["rule"])]

    def most(statistic: str, part: str, rules) -> int:
        n = figures(statistic, part)["n_participants"]
        n = n[n.index.isin(rules)]
        return int(n.max()) if len(n) else 0

    out = {
        **keys,
        "max_error": limit,
        "chosen_in_development": None,
        "development_error": None,
        "evaluation_error": None,
        "meets_max_error": None,
        "min_participants": grid.min_participants,
    }
    for part in (DEVELOPMENT, EVALUATION):
        # Everybody with a reference value: the denominator of retention.
        out[f"n_{part}"] = most("windows_retained", part, set(rows["rule"]))
        # Persons with an error: of the chosen candidate, else of the best supplied.
        out[f"n_{part}_with_error"] = most("mean_absolute_error", part, candidates)
    out |= {"numerical_result": None, "recommendation": "withheld", "reason": None}

    def withheld(reason: str) -> dict:
        shown = reason
        if study.is_synthetic and out["chosen_in_development"] is not None:
            shown = MADE_UP
        return {**out, "numerical_result": reason, "reason": shown}

    if limit is None:
        return withheld("no_largest_error_in_the_study_file")
    found = figures("mean_absolute_error", DEVELOPMENT)
    found = found[found.index.isin(candidates)]
    error = found["estimate"].astype(float)
    within = error[error <= limit]
    if within.empty:
        return withheld("no_candidate_within_the_largest_error")
    enough = found["n_participants"].reindex(within.index) >= grid.min_participants
    within = within[enough]
    if within.empty:
        return withheld(FEW)
    kept = figures("windows_retained", DEVELOPMENT)["estimate"].astype(float)
    chosen = min(within.index, key=lambda r: (-kept[r], within[r], r))
    out["chosen_in_development"] = chosen
    out["development_error"] = float(within[chosen])
    # From here on the choice is fixed.
    for part in (DEVELOPMENT, EVALUATION):
        out[f"n_{part}_with_error"] = most("mean_absolute_error", part, [chosen])
    value = figures("mean_absolute_error", EVALUATION)["estimate"].get(chosen)
    if value is not None and not pd.isna(value):
        out["evaluation_error"] = float(value)
        out["meets_max_error"] = bool(value <= limit)
    if out[f"n_{EVALUATION}_with_error"] < grid.min_participants:
        return withheld(FEW_HELD_OUT)
    if not out["meets_max_error"]:
        return withheld("not_confirmed_in_the_evaluation_part")
    if study.is_synthetic:
        return withheld(PASSED) | {"reason": MADE_UP}
    return {**out, "numerical_result": PASSED, "recommendation": "for_review"}
