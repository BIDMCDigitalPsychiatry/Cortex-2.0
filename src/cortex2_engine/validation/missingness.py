"""What is missing, when, together with what, and what that does to a mean.

An hour is ``observed``, ``empty`` or ``unknown``. It is empty only where the source was
read and not declared absent. Hours without motion readings are not called inactive, and
hours without light readings are not called dark.

Associations say how a later hour's observability goes with what an observed hour
showed before. They use nothing from hours that were not observed, and name no cause.
Which kind of missingness a recording has cannot be read off it. Selection is therefore
measured where it is known: rows are taken from a complete recording by a rule that was
written down, and the rest is held against the whole.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from cortex2_engine.multimodal.cohort import strata
from cortex2_engine.multimodal.config import ACC, STREAMS
from cortex2_engine.validation.references import Reference, is_blocked, widest_device
from cortex2_engine.validation.scales import kinds
from cortex2_engine.validation.statistics import Sampler, slope
from cortex2_engine.windows.local_time import LocalClock

HOUR_MS, DAY_MS = 3_600_000, 86_400_000
WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
TRIPLE = "+".join(STREAMS)


def window_labels(reference: Reference) -> pd.DataFrame:
    """Every requested window with its local day and hour and who it belongs to."""
    plan, clock = reference.plan, reference.study.windows
    windows = plan.windows.copy()
    of = strata(plan.links, plan.enrollments)
    for name, words in of.items():
        windows[name] = windows["enrollment_id"].map(words)
    starts = plan.enrollments.set_index("enrollment_id")
    local = pd.to_datetime(windows["start_ms"], unit="ms", utc=True)
    local = local.dt.tz_convert(clock.timezone)
    windows["local_hour"] = local.dt.hour.to_numpy(np.int64)
    windows["weekday"] = [WEEKDAYS[d] for d in local.dt.day_of_week]
    windows["is_weekend"] = local.dt.day_of_week.to_numpy() >= 5
    day = np.zeros(len(windows), dtype=np.int64)
    for enrollment, own in windows.groupby("enrollment_id", observed=True):
        low = int(starts.at[enrollment, "start_ms"])
        high = max(int(starts.at[enrollment, "end_ms"]), int(own["end_ms"].max()))
        first = min(low, int(own["start_ms"].min()))
        edges = LocalClock(first, high, clock.timezone).days(clock.day_start)
        edges = edges["start_ms"].to_numpy(np.int64)
        base = np.searchsorted(edges, low, "right")
        place = np.searchsorted(edges, own["start_ms"].to_numpy(np.int64), "right")
        day[windows.index.get_indexer(own.index)] = place - base + 1
    windows["study_day"] = day
    windows["kind"] = kinds(plan, clock)
    return windows


# Hours --------------------------------------------------------------------------------


def hour_states(sensor_windows: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Observed, empty or unknown for every sensor and requested hour.

    Args:
        sensor_windows: The ``combined`` rows of the hourly study.
        labels: Its whole clock hours, from :func:`window_labels`, each once.
    """
    own = sensor_windows[sensor_windows["scope"] == "combined"]
    n = own["n_observations"].astype("Float64").fillna(0).to_numpy(float)
    # Several devices that the study does not join: the sensor is not known there.
    blocked = (
        is_blocked(own).to_numpy() if "reason" in own else np.zeros(len(own), bool)
    )
    known = own["known_ms"].to_numpy() == own["member_ms"].to_numpy()
    known &= own["evidence_state"].isin(["absent", "supported_only"]).to_numpy()
    state = np.select(
        [blocked, n > 0, known], ["unknown", "observed", "empty"], "unknown"
    )
    out = own[["window_key", "stream", "supported_ms", "member_ms"]].assign(
        n_observations=n, state=state
    )
    names = ["window_key", "study_id", "participant_id", "enrollment_id", "start_ms"]
    names += ["end_ms", "local_hour", "weekday", "is_weekend", "study_day"]
    names += ["phone_platform"]
    out = out.merge(labels[names], on="window_key", validate="many_to_one")
    return out.assign(cadence=cadence_of(labels, out))


def cadence_of(labels: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """The declared cadence of each row's own sensor in its enrollment."""
    own = labels.drop_duplicates("enrollment_id").set_index("enrollment_id")
    out = np.full(len(rows), "not_given", dtype=object)
    for stream in STREAMS:
        these = rows["stream"].eq(stream).to_numpy()
        words = own[f"cadence:{stream}"].reindex(rows.loc[these, "enrollment_id"])
        out[these] = words.to_numpy(object)
    return out


def missingness_profile(label: str, hours: pd.DataFrame) -> list[dict]:
    """Requested, unknown, empty and observed hours by time and by group."""
    hours = hours.assign(all_hours=None)
    out = []
    for name, by in (
        ("hour_and_weekday", ["local_hour", "weekday"]),
        ("study_day", ["all_hours", "study_day"]),
        ("phone_platform", ["all_hours", "phone_platform"]),
        ("cadence", ["all_hours", "cadence"]),
    ):
        groups = hours.groupby(["stream", *by], dropna=False, observed=True)
        for (stream, hour, level), own in groups:
            n = own["state"].value_counts()
            n = {k: int(n.get(k, 0)) for k in ("observed", "empty", "unknown")}
            known = own[own["state"] != "unknown"]
            each = known["state"].eq("empty").groupby(known["participant_id"]).mean()
            n_known = n["observed"] + n["empty"]
            text = f"{level:04d}" if name == "study_day" else str(level)
            out.append(
                {
                    "study_label": label,
                    "stream": stream,
                    "dimension": name,
                    "local_hour": hour if name == "hour_and_weekday" else None,
                    "level": text,
                    "n_participants": own["participant_id"].nunique(),
                    "n_hours": len(own),
                    "n_unknown": n["unknown"],
                    "n_empty": n["empty"],
                    "n_observed": n["observed"],
                    "empty_fraction_of_known": n["empty"] / n_known
                    if n_known
                    else None,
                    "participant_mean": float(each.mean()) if len(each) else None,
                    "n_in_participant_mean": len(each),
                }
            )
    return out


def outage_rows(label: str, hours: pd.DataFrame) -> list[dict]:
    """Runs of empty hours and the changes between hours, for each enrollment."""
    out = []
    names = ["study_id", "participant_id", "enrollment_id"]
    for (*owner, stream), own in hours.groupby([*names, "stream"], observed=True):
        own = own.sort_values("start_ms")
        state = own["state"].to_numpy(object)
        start, end = own["start_ms"].to_numpy(), own["end_ms"].to_numpy()
        joined = start[1:] == end[:-1]
        empty, seen = state == "empty", state == "observed"
        known = empty | seen
        # A run starts where the hour before is not an adjacent empty one.
        begins = empty & ~np.r_[False, empty[:-1] & joined]
        run = np.cumsum(begins)[empty]
        lengths = np.bincount(run)[1:] if len(run) else np.empty(0, dtype=int)
        open_before = ~np.r_[False, known[:-1] & joined]
        open_after = ~np.r_[known[1:] & joined, False]
        cut = len(set(np.cumsum(begins)[empty & (open_before | open_after)].tolist()))
        both = known[:-1] & known[1:] & joined
        from_seen, from_empty = both & seen[:-1], both & empty[:-1]
        stop = float(empty[1:][from_seen].mean()) if from_seen.any() else None
        resume = float(seen[1:][from_empty].mean()) if from_empty.any() else None
        n_known, n_empty = int(known.sum()), int(empty.sum())
        clustering = None
        if resume is not None and n_empty:
            clustering = (1 - resume) / (n_empty / n_known)
        out.append(
            {
                "study_label": label,
                **dict(zip(names, owner, strict=True)),
                "stream": stream,
                "n_hours_known": n_known,
                "n_hours_unknown": len(own) - n_known,
                "n_hours_empty": n_empty,
                "n_outages": len(lengths),
                "n_outages_cut": cut,
                "outages_per_known_day": 24 * len(lengths) / n_known
                if n_known
                else None,
                "mean_length_h": float(lengths.mean()) if len(lengths) else None,
                "longest_h": int(lengths.max()) if len(lengths) else None,
                "p_stop": stop,
                "p_resume": resume,
                "clustering": clustering,
            }
        )
    return out


def co_missingness(label: str, hours: pd.DataFrame) -> list[dict]:
    """How often two sensors have no reading in the same hour."""
    wide = hours.pivot(index="window_key", columns="stream", values="state")
    person = hours.drop_duplicates("window_key").set_index("window_key")
    person = person["participant_id"].astype(str).reindex(wide.index)
    out = []
    for a, b in combinations([s for s in STREAMS if s in wide], 2):
        known = (wide[a] != "unknown") & (wide[b] != "unknown")
        x, y = wide.loc[known, a].eq("empty"), wide.loc[known, b].eq("empty")
        own = pd.DataFrame({"a": x, "b": y, "person": person[known]})
        each = own.groupby("person")[["a", "b"]].agg(["sum", "size"])
        expected = 0.0
        if len(own):
            total = each["a", "sum"] * each["b", "sum"] / each["a", "size"]
            expected = float(total.sum())
        both = int((x & y).sum())
        out.append(
            {
                "study_label": label,
                "stream_a": a,
                "stream_b": b,
                "n_participants": int(own["person"].nunique()),
                "n_hours": len(own),
                "n_only_a": int((x & ~y).sum()),
                "n_only_b": int((~x & y).sum()),
                "n_both": both,
                "expected_both": expected,
                "ratio": both / expected if expected else None,
            }
        )
    return out


# Who and what is left ------------------------------------------------------------------

_BEST = {"eligible": 0, "available": 0, "unassessed": 1, "ineligible": 2}


def _best(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row for each window and item: of several devices the best answer."""
    order = rows[column].map(_BEST).fillna(3)
    own = rows.assign(_order=order, _why=rows["reason"].fillna("").astype(str))
    own = own.sort_values(["_order", "_why"], kind="stable")
    return own.drop_duplicates(["window_key", "stream", "item"])


def accounting(label: str, tables: dict, labels: pd.DataFrame) -> tuple[list, dict]:
    """What became of every requested window, step by step.

    Returns:
        Rows of ``accounting``, and for :func:`populations` the windows in each
        population: ``(sensor, item) -> population -> set of window keys``.
    """
    person = labels.set_index("window_key")["participant_id"].astype(str)
    included = labels["is_included"].to_numpy(bool)
    n_all, out = len(labels), []
    members: dict[tuple[str, str], dict[str, set]] = {}

    def add(scope, stream, item, answers: pd.DataFrame) -> None:
        """``answers``: window_key, category and reason, for included windows."""
        left_out = labels.loc[~included, ["window_key"]].assign(
            category="not_in_analysis",
            reason=labels.loc[~included, "exclusion_reason"].to_numpy(object),
        )
        own = pd.concat([answers[["window_key", "category", "reason"]], left_out])
        if len(own) != n_all:
            raise RuntimeError(f"{scope} does not answer for every requested window.")
        for (category, reason), rows in own.groupby(
            ["category", "reason"], dropna=False, observed=True
        ):
            out.append(
                {
                    "study_label": label,
                    "scope": scope,
                    "stream": stream,
                    "item": item,
                    "category": category,
                    "reason": None if pd.isna(reason) else reason,
                    "n_windows": len(rows),
                    "n_requested": n_all,
                    "n_participants": person.reindex(rows["window_key"]).nunique(),
                }
            )

    here = labels.loc[included, ["window_key"]]
    add("requested", None, None, here.assign(category="in_analysis", reason=None))
    states = tables["sensor_windows"]
    states = states[states["scope"] == "combined"]
    observed = {}
    for stream, own in states.groupby("stream", observed=True):
        add(
            "evidence", stream, None, own.rename(columns={"evidence_state": "category"})
        )
        seen = own.loc[own["evidence_state"] == "observed", "window_key"]
        observed[stream] = set(seen)
    features = tables["sensor_features"]
    features = features.assign(item=features["measure_id"])
    for (stream, item), own in _best(features, "feature_status").groupby(
        ["stream", "item"], observed=True
    ):
        own = own.rename(columns={"feature_status": "category"})
        add("measure", stream, item, own)
        members[stream, item] = {
            "observed": observed.get(stream, set()),
            "computable": set(own.loc[own["category"] == "available", "window_key"]),
        }
    rules = tables["sensor_eligibility"]
    rules = rules[rules["rule_set"].notna()]
    rules = rules.assign(
        item=rules["measure_id"].astype(str) + ":" + rules["rule_set"].astype(str)
    )
    # A rule that a window of another device lacks does not judge that window.
    for (stream, item), own in _best(rules, "decision").groupby(
        ["stream", "item"], observed=True
    ):
        own = own.rename(columns={"decision": "category"})
        rest = here[~here["window_key"].isin(own["window_key"])]
        rest = rest.assign(category="unavailable", reason="nothing_to_judge")
        add("eligibility", stream, item, pd.concat([own, rest]))
        measure = item.split(":")[0]
        found = set(own.loc[own["category"] == "eligible", "window_key"])
        members[stream, measure].setdefault("eligible", set()).update(found)
    joint = tables["joint_eligibility"]
    joint = joint[joint["combination"] == TRIPLE]
    for name, own in joint.groupby("eligibility_set", observed=True):
        own = own.assign(category=own["decision"], reason=own["reasons"])
        own["reason"] = own["reason"].where(own["category"] != "eligible", None)
        add("joint", None, name, own)
        found = set(own.loc[own["category"] == "eligible", "window_key"])
        every = [observed.get(s, set()) for s in STREAMS]
        members["joint", str(name)] = {
            "observed": set.intersection(*every),
            "jointly_eligible": found,
        }
    return out, members


def populations(label: str, members: dict, labels: pd.DataFrame) -> list[dict]:
    """How many windows and persons are left at every step, and how many are not."""
    everyone = labels["participant_id"].nunique()
    out = []
    for (stream, item), parts in members.items():
        for name, keys in {"requested": set(labels["window_key"]), **parts}.items():
            own = labels[labels["window_key"].isin(keys)]
            n = own["participant_id"].nunique()
            out.append(
                {
                    "study_label": label,
                    "stream": stream,
                    "item": item,
                    "population": name,
                    "n_windows": len(own),
                    "n_participants": n,
                    "n_enrollments": own["enrollment_id"].nunique(),
                    "n_participants_without": everyone - n,
                    "window_fraction": len(own) / len(labels) if len(labels) else None,
                }
            )
    return out


def population_differences(
    label: str,
    members: dict,
    labels: pd.DataFrame,
    fractions: pd.DataFrame,
    sampler: Sampler,
) -> list[dict]:
    """How the windows that are left differ from all requested ones.

    Args:
        fractions: ``window_key``, ``stream`` and ``supported_fraction``.
    """
    known = ~labels["phone_platform"].isin(["mixed", "not_given"])
    ios = labels["phone_platform"].str.lower().eq("ios").astype(float).where(known)
    base = pd.DataFrame(
        {
            "window_key": labels["window_key"],
            "person": labels["participant_id"].astype(str),
            "weekend": labels["is_weekend"].astype(float),
            "study_day": labels["study_day"].astype(float),
            "ios": ios,
        }
    )
    units = {"weekend": "ratio", "study_day": "days", "ios": "ratio"}
    out = []
    for (stream, item), parts in members.items():
        own = fractions[fractions["stream"] == stream]
        table = base.merge(
            own[["window_key", "supported_fraction"]], on="window_key", how="left"
        )
        for population, keys in parts.items():
            inside = table["window_key"].isin(keys)
            for name in (*units, "supported_fraction"):
                values = table[name].astype("Float64").to_numpy(float, np.nan)
                known = np.isfinite(values)
                if not known.any():
                    continue
                these = pd.DataFrame(
                    {
                        "all": np.where(known, values, 0.0),
                        "n_all": known.astype(float),
                        "left": np.where(known & inside, values, 0.0),
                        "n_left": (known & inside).astype(float),
                    }
                )
                each = these.groupby(table["person"]).sum()
                each = each[each["n_all"] > 0].to_numpy(float)
                key = (label, stream, item, population, name)
                for weighting, function in (
                    ("participant", _difference_of_persons),
                    ("pooled", _difference_of_windows),
                ):
                    found = sampler.of_persons(each, function, (*key, weighting))
                    whole, left = _two_means(each, weighting)
                    out.append(
                        {
                            "study_label": label,
                            "stream": stream,
                            "item": item,
                            "population": population,
                            "characteristic": name,
                            "requested_mean": whole,
                            "population_mean": left,
                            **found.row(
                                "difference",
                                weighting,
                                units.get(name, "ratio"),
                                int((known & inside).sum()),
                            ),
                        }
                    )
    return out


def _two_means(rows: np.ndarray, weighting: str) -> tuple[float | None, float | None]:
    whole, n, left, n_left = rows.T
    if not n_left.any():
        return (float((whole / n).mean()) if weighting == "participant"
                else float(whole.sum() / n.sum())), None  # fmt: skip
    if weighting == "pooled":
        return float(whole.sum() / n.sum()), float(left.sum() / n_left.sum())
    has = n_left > 0
    return float((whole / n).mean()), float((left[has] / n_left[has]).mean())


def _difference_of_persons(rows: np.ndarray) -> float:
    whole, left = _two_means(rows, "participant")
    return np.nan if left is None else left - whole


def _difference_of_windows(rows: np.ndarray) -> float:
    whole, left = _two_means(rows, "pooled")
    return np.nan if left is None else left - whole


# What an observed hour says about the next ----------------------------------------------


def association_pairs(
    hours: pd.DataFrame, features: pd.DataFrame, measure: str
) -> pd.DataFrame:
    """Every hour with the accelerometer's value and readings of the hour before.

    Only an hour that ends where the other starts comes before it. The hour's own values
    are not used: where it is empty there are none. An hour whose sensor is not known as a
    whole, such as one with several devices that are not joined, has no value to give.

    Args:
        hours: From :func:`hour_states`, each hour once.
    """
    own = features[
        features["stream"].eq(ACC)
        & features["measure_id"].eq(measure)
        & features["value"].notna().to_numpy()
    ]
    own = widest_device(own, ["window_key"])[["window_key", "value"]]
    before = hours[hours["stream"].eq(ACC) & hours["state"].eq("observed")]
    before = before.merge(own, on="window_key")
    before = before[["enrollment_id", "end_ms", "value", "n_observations"]]
    before = before.rename(columns={"end_ms": "start_ms", "n_observations": "readings"})
    keys = ["enrollment_id", "start_ms"]
    return hours.merge(before, on=keys, how="left", validate="many_to_one")


def _centred(own: pd.DataFrame, names: list[str]) -> tuple[pd.DataFrame, int]:
    """Values less the mean of their person, clock hour and kind of day."""
    groups = own.groupby(["participant_id", "local_hour", "is_weekend"], observed=True)
    centred = own[names] - groups[names].transform("mean")
    spread = groups[names[0]].transform("max") - groups[names[0]].transform("min")
    return centred, int((spread == 0).sum())


def associations(
    label: str, hours: pd.DataFrame, features: pd.DataFrame, measure: str, sampler
) -> list[dict]:
    """How observability goes with earlier activity, within and between persons.

    The figure within persons compares hours of one person at the same clock hour on the
    same kind of day, so neither the time of day nor lasting traits of a person enter it.
    That between persons compares their means.
    """
    pairs = association_pairs(hours, features, measure)
    out = []
    for stream, own in pairs.groupby("stream", observed=True):
        unknown = own["state"].eq("unknown")
        lacking = ~unknown & own["value"].isna()
        used = own[~unknown & ~lacking]
        used = used.assign(seen=used["state"].eq("observed").astype(float))
        people = used["participant_id"].astype(str)
        facts = {
            "study_label": label,
            "stream": stream,
            "predictor": f"{measure} of the hour before",
            "outcome": "a reading in the hour",
            "n_pairs": len(used),
            "n_excluded_unknown": int(unknown.sum()),
            "n_excluded_no_value": int(lacking.sum()),
        }
        centred, n_flat = _centred(used, ["value", "seen", "readings"])
        spread = float(np.sqrt((centred["value"] ** 2).mean())) if len(used) else 0.0
        z = centred.assign(value=centred["value"] / spread if spread else 0.0)
        products = pd.DataFrame(
            {
                "xx": z["value"] ** 2,
                "xy": z["value"] * z["seen"],
                "xz": z["value"] * z["readings"],
                "zz": z["readings"] ** 2,
                "zy": z["readings"] * z["seen"],
            }
        )
        each = products.groupby(people).sum().to_numpy(float)
        unit = "probability per SD within persons"
        for adjusted, function in (
            (None, _slope_within),
            ("readings of the hour before", _slope_adjusted),
        ):
            found = sampler.of_persons(
                each, function, (label, stream, measure, "within", str(adjusted))
            )
            row = found.row("slope", "pooled", unit, len(used))
            row["n_values"] = len(used)
            out.append(
                {
                    **facts,
                    "level": "within",
                    "adjusted_for": adjusted,
                    "n_without_contrast": n_flat,
                    **row,
                }
            )
        means = used.groupby(people)[["value", "seen"]].mean().to_numpy(float)
        found = sampler.of_persons(
            means, _slope_between, (label, stream, measure, "between")
        )
        row = found.row(
            "slope", "participant", "probability per SD between persons", len(used)
        )
        row["n_values"] = len(used)
        out.append(
            {
                **facts,
                "level": "between",
                "adjusted_for": None,
                "n_without_contrast": 0,
                **row,
            }
        )
    return out


def _slope_within(rows: np.ndarray) -> float:
    xx, xy = rows[:, 0].sum(), rows[:, 1].sum()
    return xy / xx if xx > 1e-9 else np.nan


def _slope_adjusted(rows: np.ndarray) -> float:
    xx, xy, xz, zz, zy = rows.sum(axis=0)
    # Without a difference in readings there is nothing to adjust for.
    if zz <= 1e-9:
        return _slope_within(rows)
    below = xx * zz - xz**2
    return (xy * zz - zy * xz) / below if below > 1e-9 * xx * zz and xx else np.nan


def _slope_between(rows: np.ndarray) -> float:
    x, y = rows.T
    spread = x.std(ddof=1)
    if not spread:
        return np.nan
    return slope((x - x.mean()) / spread, y - y.mean())


# Selection, where its cause is known ----------------------------------------------------


#: Part -> the two means whose difference it is.
PARTS = {
    "participant_selection": ("retained_persons_mean", "complete_mean"),
    "window_selection": ("retained_windows_mean", "retained_persons_mean"),
    "selection": ("retained_windows_mean", "complete_mean"),
    "measurement": ("left_mean", "retained_windows_mean"),
    "total": ("left_mean", "complete_mean"),
}
MEANS = ("complete_mean", "retained_persons_mean", "retained_windows_mean", "left_mean")
NOBODY_LEFT = "no_window_left_in_any_repeat"


@dataclass(frozen=True)
class _Kept:
    """What one rule has of every person before a loss, and leaves in every repeat.

    Attributes:
        people: Persons with a reference value.
        base: Their mean over all windows with one.
        n_left: Repeat and person -> windows left.
        before, after: Their means of the same windows without and with the loss; 0
            where nothing is left.
    """

    people: np.ndarray
    base: np.ndarray
    replicates: list[int]
    n_left: np.ndarray
    before: np.ndarray
    after: np.ndarray

    def table(self) -> np.ndarray:
        """One row for each person with everything that belongs to them."""
        has = (self.n_left > 0).astype(float)
        return np.column_stack([self.base, *has, *self.before, *self.after])


def _kept(own: pd.DataFrame) -> _Kept:
    """Takes the rows of one rule, all repeats of a mechanism together."""
    replicates = sorted({int(r) for r in own["replicate"]})
    item = [k for k in ("window_key", "source_participant_id", "device_id") if k in own]
    known = own[np.isfinite(own["reference_value"])]
    whole = known.drop_duplicates(["person", *item])
    base = whole.groupby("person")["reference_value"].mean().sort_index()
    left = known[known["state"].eq("kept") & np.isfinite(known["value"])]
    shape = (len(replicates), len(base))
    n, before, after = np.zeros(shape, np.int64), np.zeros(shape), np.zeros(shape)
    for i, replicate in enumerate(replicates):
        each = left[left["replicate"] == replicate].groupby("person")
        n[i] = each.size().reindex(base.index, fill_value=0)
        before[i] = each["reference_value"].mean().reindex(base.index, fill_value=0)
        after[i] = each["value"].mean().reindex(base.index, fill_value=0)
    return _Kept(base.index.to_numpy(object), base.to_numpy(float), replicates, n,
                 before, after)  # fmt: skip


def four_means(rows: np.ndarray) -> np.ndarray:
    """The four means of every repeat, each person counted once.

    Args:
        rows: From :meth:`_Kept.table`, persons drawn twice twice.

    Returns:
        Repeat -> :data:`MEANS`. The last three are NaN where nobody is left.
    """
    n = (rows.shape[1] - 1) // 3
    base, has, before, after = np.split(rows, [1, 1 + n, 1 + 2 * n], axis=1)
    size = has.sum(axis=0)

    def mean(values) -> np.ndarray:
        total = (values * has).sum(axis=0)
        return np.divide(total, size, out=np.full(n, np.nan), where=size > 0)

    whole = np.full(n, base.mean() if len(base) else np.nan)
    return np.column_stack([whole, mean(base), mean(before), mean(after)])


def _contrast(part: str):
    """Statistic of :func:`four_means`: a difference, averaged over the repeats."""
    a, b = (MEANS.index(name) for name in PARTS[part])

    def difference(rows: np.ndarray) -> float:
        found = four_means(rows)
        each = found[:, a] - found[:, b]
        each = each[np.isfinite(each)]
        return float(each.mean()) if len(each) else np.nan

    return difference


def selection_effects(
    keys: dict, judged: pd.DataFrame, sampler: Sampler, unit: str
) -> list[dict]:
    """What a mean loses when only the windows left by a made loss are used.

    With A the complete mean of everybody who has one, B that of the persons who keep a
    window, C that of the windows they keep and D the value after the loss in these
    windows, a person counting once in each: B - A is due to persons who are left out, C
    - B to windows that are left out of the others, and D - C to errors in what is left.
    C - A and D - A are their sums. Every figure is the mean over the repeats of the loss
    in which anybody is left, and intervals draw persons with all of their repeats.

    Args:
        keys: Label, experiment group, mechanism, sensor and measure.
        judged: Rows of one mechanism from ``thresholds.judge``. A rule has one
            definition of the value, before and after the loss.
        unit: Unit of the measure.
    """
    out = []
    for rule, own in judged.groupby("rule", observed=True, sort=True):
        kept = _kept(own)
        table = kept.table()
        means = four_means(table)
        some = np.isfinite(means[:, 1])
        shown = means[some].mean(axis=0) if some.any() else np.full(4, np.nan)
        if len(kept.people):
            shown[0] = kept.base.mean()
        any_left = kept.n_left.sum(axis=0) > 0
        left = own[own["state"].eq("kept") & np.isfinite(own["reference_value"])]
        left = left[np.isfinite(left["value"])]
        facts = {
            **{n: _known(v) for n, v in zip(MEANS, shown, strict=True)},
            "n_participants_complete": len(kept.people),
            "n_participants_never_left": int((~any_left).sum()),
            "n_replicates": len(kept.replicates),
            "n_replicates_without_anybody": int((~some).sum()),
        }
        for part in PARTS:
            name = (*map(str, keys.values()), rule, part)
            why = NOBODY_LEFT if len(kept.people) else "no_value"
            found = sampler.of_everybody(table, _contrast(part), name, why)
            row = found.row(
                "difference", "participant", unit, left["window_key"].nunique()
            )
            row["n_values"] = len(left)
            out.append({**keys, "rule": rule, "part": part, **facts, **row})
    return out


def _known(value) -> float | None:
    return float(value) if np.isfinite(value) else None


def selection_replicates(keys: dict, judged: pd.DataFrame, unit: str) -> list[dict]:
    """The four means and their differences in every repeat, with who is in them."""
    out = []
    item = [k for k in ("window_key", "source_participant_id", "device_id")
            if k in judged]  # fmt: skip
    for rule, own in judged.groupby("rule", observed=True, sort=True):
        kept = _kept(own)
        means = four_means(kept.table())
        for i, replicate in enumerate(kept.replicates):
            rows = own[own["replicate"] == replicate].drop_duplicates(["person", *item])
            known = np.isfinite(rows["reference_value"].to_numpy(float))
            has = kept.n_left[i] > 0
            found = dict(zip(MEANS, means[i], strict=True))
            everybody = set(rows["person"].astype(str))
            out.append(
                {
                    **keys,
                    "rule": rule,
                    "replicate": replicate,
                    "unit": unit,
                    **{k: _known(v) for k, v in found.items()},
                    **{
                        part: _known(found[a] - found[b])
                        for part, (a, b) in PARTS.items()
                    },
                    "n_participants": len(everybody),
                    "n_participants_complete": len(kept.people),
                    "n_participants_without_reference": len(everybody)
                    - len(kept.people),
                    "n_participants_left": int(has.sum()),
                    "n_participants_dropped": int((~has).sum()),
                    "n_values": len(rows),
                    "n_values_without_reference": int((~known).sum()),
                    "n_values_left": int(kept.n_left[i].sum()),
                    "n_values_excluded": int(known.sum() - kept.n_left[i].sum()),
                    "reason": None
                    if has.any()
                    else ("no_window_left" if len(kept.people) else "no_value"),
                }
            )
    return out
