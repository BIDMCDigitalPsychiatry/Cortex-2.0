"""Two questions that are kept apart.

:func:`pair_outcomes` and :func:`loss_summary`: how far does a measure of one recording
move when rows of it are taken away? Each value is held against that of the untouched
recording on the same window, source and device. The untouched recording is the best one
there is. It has errors of its own, which this does not show.

:func:`stability_pairs` and :func:`stability_summary`: how alike are the figures of a
person in two periods that share no day? A difference can come from behaviour, from
measurement or from what was recorded when. Matching takes the last part away as far as
both periods were recorded at the same hours and weekdays, and no further.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from cortex2_engine.multimodal.config import ACC
from cortex2_engine.validation.config import (
    OF_MEASURE,
    Criteria,
    ReferenceCriteria,
    ReliabilitySettings,
)
from cortex2_engine.validation.statistics import (
    Estimate,
    Sampler,
    _mean,
    agreement,
    rank_correlation,
)
from cortex2_engine.validation.variants import RATE_RULE

DAY_MS = 86_400_000
_ITEM = ["window_key", "stream", "source_participant_id", "measure_id"]
#: Vector magnitude holds the 1 g of gravity, so a share of it says little about motion.
_NO_RELATIVE = ("vector_magnitude_native_5hz",)
_UNKNOWN_DEVICE = ("unknown", "none")
#: Column of an outcome -> what a criterion of the study file asks of it.
_AT_LEAST = {
    "min_observations": "n_observations",
    "min_supported_fraction": "supported_fraction",
    "min_hours_observed": "n_hours_observed",
    "min_quarters_observed": "n_quarters_observed",
    "min_days_observed": "n_days_observed",
    "min_days_supported": "n_days_supported",
    "min_n_base": "n_base",
    "min_epoch_coverage": "epoch_coverage",
}


def failed_criteria(rows: pd.DataFrame, criteria: Criteria) -> pd.Series:
    """The criteria each row does not meet, joined by |; empty where it meets all.

    What is not known does not meet a criterion. A row exactly at a limit does.
    """
    out = pd.Series([""] * len(rows), index=rows.index, dtype=object)
    for name, limit in criteria.given.items():
        if name == "max_gap_ms":
            values = rows["longest_gap_ms"].astype("Float64").to_numpy(float, np.nan)
            met = values <= limit
        else:
            column = _AT_LEAST[name]
            values = rows[column].astype("Float64").to_numpy(float, np.nan)
            # Shares are quotients; the tolerance is for their last digit alone.
            slack = 1e-12 if column in ("supported_fraction", "epoch_coverage") else 0
            met = values >= limit - slack
        out[~met] = [f"{t}|{name}" if t else name for t in out[~met]]
    return out


def unavailable_criteria(rows: pd.DataFrame, criteria: Criteria) -> pd.Series:
    """Of the criteria a row does not meet, those of which its value is not known."""
    out = pd.Series([""] * len(rows), index=rows.index, dtype=object)
    for name in criteria.given:
        column = "longest_gap_ms" if name == "max_gap_ms" else _AT_LEAST[name]
        lacking = rows[column].isna().to_numpy(bool)
        out[lacking] = [f"{t}|{name}" if t else name for t in out[lacking]]
    return out


def _less(whole: pd.Series, part: pd.Series) -> pd.Series:
    """Names joined by | that are in the first and not in the second."""
    out = [
        "|".join(w for w in a.split("|") if w not in b.split("|"))
        for a, b in zip(whole, part, strict=True)
    ]
    return pd.Series(out, index=whole.index, dtype=object)


def with_criteria(rows: pd.DataFrame, criteria: Criteria, also=None) -> pd.DataFrame:
    """Adds whether every criterion holds, which fail and which cannot be told.

    Args:
        also: For each row a further reason why nothing can be told, or None.
    """
    unmet, unknown = (
        failed_criteria(rows, criteria),
        unavailable_criteria(rows, criteria),
    )
    failed = _less(unmet, unknown)
    if also is not None:
        more = also.reindex(rows.index)
        unknown = pd.Series(
            [
                "|".join(filter(None, (u, None if pd.isna(m) else str(m))))
                for u, m in zip(unknown, more, strict=True)
            ],
            index=rows.index,
            dtype=object,
        )
    return rows.assign(
        is_reference=failed.eq("") & unknown.eq(""),
        failed_criteria=failed.where(failed.ne(""), None),
        unavailable_criteria=unknown.where(unknown.ne(""), None),
    )


#: What a value belongs to.
ITEM = ("window_key", "stream", "source_participant_id", "device_id", "measure_id")


def item_index(rows: pd.DataFrame) -> pd.MultiIndex:
    """One key for each value; an unknown source or device is an empty text."""
    return pd.MultiIndex.from_arrays(
        [rows[k].astype(object).where(rows[k].notna(), "").astype(str) for k in ITEM],
        names=ITEM,
    )


def reference_measures(
    windows: pd.DataFrame,
    measures: pd.DataFrame,
    rules: pd.DataFrame,
    criteria: Mapping[str, ReferenceCriteria],
    rule_set: str | None,
) -> pd.DataFrame:
    """Which value of which measure, source and device is a reference value.

    It needs a reference window and what the study file asks of the value itself. The
    share of epochs is that under the one named rule: its passing epochs over all epochs
    of the window. A measure that this rule does not cover has none, and is then no
    reference.

    Args:
        windows: Rows of ``reference_windows``.
        measures, rules: Outcome rows of the control.
        rule_set: Name under which the outcomes have the rule for epochs, or None.
    """
    own = measures.drop(columns=["reason", "value", "experiment_id"])
    names = ["n_epochs_passed", "n_epochs_expected", "epoch_coverage"]
    counted = rules[rules["rule_set"].eq(rule_set)] if rule_set else rules[:0]
    counted = counted.set_axis(item_index(counted))[names]
    counted = counted[~counted.index.duplicated()].reindex(item_index(own))
    own = own.assign(
        epoch_rule_set=np.where(own["stream"].eq(ACC), rule_set, None),
        **{k: counted[k].to_numpy() for k in names},
    )
    of_window = ["is_reference", "failed_criteria", "unavailable_criteria"]
    facts = windows[["window_key", "stream", *of_window]]
    facts = facts.rename(columns={k: f"window_{k}" for k in of_window})
    own = own.merge(facts, on=["window_key", "stream"], how="left", validate="m:1")
    parts = []
    for stream, rows in own.groupby("stream", observed=True, sort=False):
        asked = Criteria(**criteria[stream].only(OF_MEASURE))
        parts.append(with_criteria(rows, asked))
    out = (
        pd.concat(parts).sort_index()
        if parts
        else own.assign(**dict.fromkeys(of_window))
    )
    out["is_reference"] &= out["window_is_reference"].astype(bool)
    for name in of_window[1:]:
        out[name] = [
            "|".join(str(v) for v in pair if not pd.isna(v)) or None
            for pair in zip(out[f"window_{name}"], out[name], strict=True)
        ]
    return out.drop(columns=[f"window_{k}" for k in of_window])


def with_fraction(windows: pd.DataFrame) -> pd.DataFrame:
    supported = windows["supported_ms"].astype("Float64").to_numpy(float, np.nan)
    return windows.assign(supported_fraction=supported / windows["member_ms"])


# One recording with and without its rows ---------------------------------------------


def decisions_of(rules: pd.DataFrame, candidates: Iterable[str]) -> pd.Series:
    """What the shipped rules say of each measure and device, as one text."""
    names = rules["rule_set"].astype(object)
    names = names.where(names.notna(), "no_rule").astype(str)
    shipped = ~names.str.split(":").str[0].isin([*candidates, RATE_RULE])
    own = rules[shipped]
    text = names[shipped] + ":" + own["decision"].astype(str)
    keys = [own[k].astype(object).fillna("").astype(str) for k in (*_ITEM, "device_id")]
    return text.sort_values().groupby([k.loc[text.index] for k in keys]).agg("|".join)


def _match(reference: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Every reference row with that of the same device after the loss.

    A device that lost everything is no longer named. The sensor's row for no device
    then says why there is no value.
    """
    keys = [*_ITEM, "device_id"]
    text = {k: "" for k in ("source_participant_id", "device_id")}
    left = reference.assign(**{k: reference[k].fillna(v) for k, v in text.items()})
    right = after.assign(**{k: after[k].fillna(v) for k, v in text.items()})
    columns = [*keys, "value", "reason"]
    out = left.merge(
        right[columns], on=keys, how="left", suffixes=("_before", ""), indicator=True
    )
    lost = out["_merge"].eq("left_only").to_numpy()
    if lost.any():
        nobody = right[right["device_id"].isin(["", *_UNKNOWN_DEVICE])]
        nobody = nobody.drop_duplicates(_ITEM).set_index(_ITEM)
        found = pd.MultiIndex.from_frame(out.loc[lost, _ITEM])
        words = nobody["reason"].reindex(found).to_numpy(object)
        values = nobody["value"].reindex(found).to_numpy(float)
        words = [
            "device_not_observed" if pd.isna(w) and np.isnan(v) else w
            for w, v in zip(words, values, strict=True)
        ]
        out.loc[lost, "reason"] = words
        out.loc[lost, "value"] = values
    return out.drop(columns="_merge")


def pair_outcomes(
    experiment_id: str,
    before: Mapping[str, pd.DataFrame],
    after: Mapping[str, pd.DataFrame],
    is_reference: Mapping[tuple[str, ...], bool],
    candidates: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows of ``realized_loss`` and ``paired`` for one enrollment and experiment.

    Args:
        before: Outcome tables of the control.
        after: Those of the experiment.
        is_reference: Key of :data:`ITEM` -> whether that value of the control is a
            reference value.
        candidates: Names of the candidate rules for epochs.
    """
    owner = ["study_label", "study_id", "participant_id", "enrollment_id"]
    known = before["outcome_windows"][
        ["window_key", "stream", "n_observations", "supported_ms"]
    ]
    known = known.rename(
        columns={"n_observations": "n_reference", "supported_ms": "before_ms"}
    )
    loss = after["outcome_windows"].merge(known, on=["window_key", "stream"])
    if len(loss) != len(known):
        raise RuntimeError("An experiment lost a requested window.")

    def share(top: str, below: str) -> np.ndarray:
        a = loss[top].astype("Float64").to_numpy(float, np.nan)
        b = loss[below].astype("Float64").to_numpy(float, np.nan)
        return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)

    loss["observations_retained"] = share("n_observations", "n_reference")
    loss["support_retained"] = share("supported_ms", "before_ms")
    loss["retained_time_fraction"] = 1 - loss["removed_ms"] / loss["member_ms"]
    loss = loss.drop(columns="before_ms")

    own = before["outcome_measures"]
    out = _match(own, after["outcome_measures"])
    a = out["value_before"].to_numpy(float)
    b = out["value"].to_numpy(float)
    had, has = np.isfinite(a), np.isfinite(b)
    error = b - a
    plain = ~out["unit"].astype(object).eq("ratio").to_numpy()
    plain &= ~out["measure_id"].isin(_NO_RELATIVE).to_numpy()
    plain &= had & has & (a != 0)
    relative = np.divide(error, a, out=np.full(len(a), np.nan), where=plain)
    keys = [out[k].astype(str) for k in (*_ITEM, "device_id")]
    index = pd.MultiIndex.from_arrays(keys)
    first = decisions_of(before["outcome_rules"], candidates)
    then = decisions_of(after["outcome_rules"], candidates)
    # A device that is gone has no rule of its own any more.
    general = then.groupby(level=list(range(len(_ITEM)))).first()
    later = then.reindex(index).to_numpy(object)
    spare = general.reindex(pd.MultiIndex.from_arrays(keys[:-1])).to_numpy(object)
    later = np.where(pd.isna(later), spare, later)
    pairs = pd.DataFrame(
        {
            **{k: out[k] for k in owner},
            "experiment_id": experiment_id,
            **{k: out[k] for k in ("window_id", "window_key", "stream")},
            "source_participant_id": out["source_participant_id"].replace("", None),
            "device_id": out["device_id"].replace("", None),
            "measure_id": out["measure_id"],
            "unit": out["unit"].astype(object).fillna("none"),
            "is_reference_window": [
                bool(is_reference.get(k, False)) for k in item_index(out)
            ],
            "reference_value": a,
            "reference_reason": out["reason_before"].where(~had, None),
            "value": b,
            "reason": out["reason"].where(~has, None),
            "error": error,
            "relative_error": relative,
            "computability": np.select(
                [had & has, had, has], ["kept", "lost", "gained"], "never"
            ),
            "reference_decision": first.reindex(index).fillna("none").to_numpy(object),
            "decision": pd.Series(later, dtype=object).fillna("none").to_numpy(object),
        }
    )
    return loss, pairs


#: Statistic -> how a row of ``paired`` gives its value.
def _error_values(own: pd.DataFrame) -> dict[str, np.ndarray]:
    error = own["error"].to_numpy(float)
    lost = own["computability"].astype(object)
    had = lost.isin(["kept", "lost"]).to_numpy()
    changed = own["reference_decision"].astype(object) != own["decision"].astype(object)
    return {
        "bias": error,
        "mean_absolute_error": np.abs(error),
        "mean_relative_error": own["relative_error"].to_numpy(float),
        "computability_lost": np.where(had, lost.eq("lost"), np.nan),
        "decision_changed": np.where(had, changed, np.nan),
        "observations_retained": own["observations_retained"].to_numpy(float),
        "support_retained": own["support_retained"].to_numpy(float),
    }


_SHARES = ("mean_relative_error", "computability_lost", "decision_changed")
_SHARES += ("observations_retained", "support_retained")
QUANTILES = {"error_p05": 5, "error_p50": 50, "error_p95": 95}


def summarize_errors(
    own: pd.DataFrame, name: tuple, sampler: Sampler, with_agreement: bool = True
) -> list[dict]:
    """Estimate rows for the pairs of one measure and one group of experiments.

    A pair without both values has no error. It stays in the computability figures, so
    that what was lost is seen beside the error of what is left.
    """
    persons = own["participant_id"].astype(str).to_numpy(object)
    unit = str(own["unit"].iloc[0]) if len(own) else "-"
    out = []
    for statistic, values in _error_values(own).items():
        known = np.isfinite(values)
        n_windows = own["window_key"][known].nunique()
        found = sampler.means(values, persons, (*name, statistic))
        for weighting, estimate in found.items():
            own_unit = "ratio" if statistic in _SHARES else unit
            out.append(estimate.row(statistic, weighting, own_unit, n_windows))
    error = own["error"].to_numpy(float)
    known = np.isfinite(error)
    n_windows = own["window_key"][known].nunique()
    people = len(set(persons[known]))
    for statistic, share in QUANTILES.items():
        value = float(np.percentile(error[known], share)) if known.any() else None
        reason = "describes_the_values_seen" if known.any() else "no_value"
        row = Estimate(value, None, None, people, int(known.sum()), reason)
        out.append(row.row(statistic, "pooled", unit, n_windows))
    if not with_agreement:
        return out
    means = own[known].groupby(persons[known])[["reference_value", "value"]].mean()
    found = sampler.of_persons(means.to_numpy(float), agreement, (*name, "agreement"))
    out.append(
        found.row("agreement_of_person_means", "participant", "ratio", n_windows)
    )
    return out


# One person in two periods -------------------------------------------------------------


def labelled_values(
    features: pd.DataFrame, windows: pd.DataFrame, rules: pd.DataFrame
) -> pd.DataFrame:
    """Published values with the window's day and hour, without ineligible ones.

    Args:
        features: ``sensor_features`` rows of a study.
        windows: From ``study.window_labels``.
        rules: ``sensor_eligibility`` rows with the decision ``ineligible``.
    """
    keys = ["window_key", "stream", "device_id", "measure_id"]
    own = features[features["value"].notna().to_numpy()].copy()
    out_of = pd.MultiIndex.from_frame(rules[keys].fillna("").astype(str))
    here = pd.MultiIndex.from_frame(own[keys].fillna("").astype(str))
    own = own[~here.isin(out_of)]
    more = ["window_key", "enrollment_id", "study_day"]
    return own.merge(windows[more], on="window_key")


def separate(windows: pd.DataFrame) -> pd.DataFrame:
    """Windows of each enrollment that share no time, so that no hour counts twice.

    They are taken in order of their start, of equal starts the longest. A window that
    overlaps one that was taken is left out. Windows outside of the analysis stay, since
    they have no value and are counted as requested.
    """
    own = windows.assign(_length=windows["start_ms"] - windows["end_ms"])
    own = own.sort_values(["start_ms", "_length", "window_key"], kind="stable")
    ends: dict[str, int] = {}
    kept = []
    for row in own.itertuples():
        free = row.start_ms >= ends.get(row.enrollment_id, row.start_ms)
        if row.is_included and free:
            ends[row.enrollment_id] = row.end_ms
        kept.append(free or not row.is_included)
    return windows.loc[own.index[np.array(kept, dtype=bool)]].sort_index()


def _device_in_both(own: pd.DataFrame) -> str | None:
    """Of the devices with values in both periods, the one with most windows."""
    n = (
        own.groupby([own["device_id"].fillna(""), "period"])
        .size()
        .unstack(fill_value=0)
    )
    n = n[(n > 0).sum(axis=1) == 2]
    if not len(n):
        return None
    return n.sum(axis=1).sort_values(ascending=False, kind="stable").index[0]


def _by_day(own: pd.DataFrame, first_day: int, n_days: int, cells: list) -> np.ndarray:
    """For each day of a period, sum and number of the values in each cell."""
    out = np.zeros((n_days, 2 * len(cells)))
    place = {c: i for i, c in enumerate(cells)}
    for day, cell, value in zip(
        own["study_day"] - first_day, own["cell"], own["value"], strict=True
    ):
        if cell in place:
            out[int(day), 2 * place[cell]] += value
            out[int(day), 2 * place[cell] + 1] += 1
    return out


def cell_means(rows: np.ndarray) -> np.ndarray:
    """Mean of every cell over the days; NaN where it has no value."""
    total, n = rows[:, 0::2].sum(axis=0), rows[:, 1::2].sum(axis=0)
    return np.divide(total, n, out=np.full(len(n), np.nan), where=n > 0)


def matched_change(a: np.ndarray, b: np.ndarray) -> float:
    """Difference between periods, every cell that both have counted the same."""
    x, y = cell_means(a), cell_means(b)
    both = np.isfinite(x) & np.isfinite(y)
    return float((y[both] - x[both]).mean()) if both.any() else np.nan


def _pair(own, first: tuple[int, int], n_days: int, method, settings, sampler, name):
    """Values of one device in two periods of ``n_days`` each."""
    out = {"n_a": 0, "n_b": 0, "n_cells": None, "value_a": None, "value_b": None}
    out |= {"change": None, "ci_low": None, "ci_high": None, "reason": None}
    parts = [own[own["period"] == p] for p in (0, 1)]
    if method == "matched":
        shared = sorted(set(parts[0]["cell"]) & set(parts[1]["cell"]))
        parts = [p[p["cell"].isin(shared)] for p in parts]
        out["n_cells"] = len(shared)
        cells, statistic = shared, matched_change
    else:
        parts = [p.assign(cell=0) for p in parts]
        cells, statistic = [0], lambda x, y: _mean(y) - _mean(x)
    out["n_a"], out["n_b"] = len(parts[0]), len(parts[1])
    if min(len(p) for p in parts) < settings.min_windows:
        return {**out, "reason": "too_few_windows_in_a_period"}
    a, b = (_by_day(p, d, n_days, cells) for p, d in zip(parts, first, strict=True))
    if method == "matched":
        out["value_a"], out["value_b"] = (float(cell_means(r).mean()) for r in (a, b))
    else:
        out["value_a"], out["value_b"] = _mean(a), _mean(b)
    out["change"] = out["value_b"] - out["value_a"]
    low, high, reason = sampler.change(a, b, settings.block_days, name, statistic)
    return {**out, "ci_low": low, "ci_high": high, "reason": reason}


def _successive(windows: pd.DataFrame, n: int) -> pd.DataFrame:
    """The first windows of an enrollment that do not overlap, numbered as periods."""
    own = windows.sort_values(["start_ms", "end_ms"])
    chosen, end = [], -np.inf
    for row in own.itertuples():
        if row.start_ms >= end and len(chosen) < n:
            chosen.append(row.window_key)
            end = row.end_ms
    return own[own["window_key"].isin(chosen)].reset_index(drop=True)


def stability_pairs(
    label: str,
    values: pd.DataFrame,
    windows: pd.DataFrame,
    measures: Iterable[tuple[str, str, str]],
    settings: ReliabilitySettings,
    sampler: Sampler,
) -> list[dict]:
    """Every person's figures in every two periods, unadjusted and matched.

    Windows longer than a day are periods themselves: the first ones of an enrollment
    that share no day. Within one of them there is nothing to match.

    Args:
        values: From :func:`labelled_values`.
        windows: All requested windows with their labels.
        measures: Sensor, measure and unit.
    """
    longest = (windows["end_ms"] - windows["start_ms"]).max()
    long = longest > 1.5 * DAY_MS
    hourly = longest <= 3_600_000
    cell = windows["weekday"].astype(str)
    if hourly:
        cell = cell + "-" + windows["local_hour"].astype(str)
    windows = windows.assign(cell=cell)
    values = values.merge(windows[["window_key", "cell"]], on="window_key")
    step = settings.period_days + settings.gap_days
    out = []
    names = ["study_id", "participant_id", "enrollment_id"]
    by_owner = {k: v for k, v in values.groupby("enrollment_id", observed=True)}
    for owner, asked in windows.groupby(names, observed=True):
        keys = {"study_label": label, **dict(zip(names, owner, strict=True))}
        own_values = by_owner.get(owner[-1], values[:0])
        if long:
            chosen = _successive(asked, settings.n_periods)
            period_of = {k: i for i, k in enumerate(chosen["window_key"])}
            period = asked["window_key"].map(period_of)
            own_period = own_values["window_key"].map(period_of)
        else:
            day = asked["study_day"] - 1
            period = (day // step).where(day % step < settings.period_days)
            day = own_values["study_day"] - 1
            own_period = (day // step).where(day % step < settings.period_days)
        n_asked = period.value_counts()
        for stream, measure, unit in measures:
            these = own_values["stream"].eq(stream) & own_values["measure_id"].eq(
                measure
            )
            mine = own_values[these].assign(period_no=own_period[these])
            for a in range(settings.n_periods):
                for b in range(a + 1, settings.n_periods):
                    here = mine[mine["period_no"].isin([a, b])]
                    here = here.assign(period=(here["period_no"] == b).astype(int))
                    device = _device_in_both(here)
                    row = {
                        **keys,
                        "stream": stream,
                        "device_id": device or None,
                        "measure_id": measure,
                        "unit": unit,
                        "period_a": a + 1,
                        "period_b": b + 1,
                        "n_requested_a": int(n_asked.get(a, 0)),
                        "n_requested_b": int(n_asked.get(b, 0)),
                        "rank_a": None,
                        "rank_b": None,
                        "is_ranked": False,
                    }
                    here = here[here["device_id"].fillna("") == device]
                    for method in ("unadjusted", "matched"):
                        out.append(
                            row
                            | {"method": method}
                            | _of_method(
                                here, a, b, step, method, long, settings, sampler,
                                (label, owner[-1], stream, measure, a, b, method),
                                device is not None,
                            )
                        )  # fmt: skip
    return _ranked(out)


def _of_method(
    here, a, b, step, method, long, settings, sampler, name, has_device
) -> dict:
    nothing = dict.fromkeys(("value_a", "value_b", "change", "ci_low", "ci_high"))
    nothing |= {"n_a": 0, "n_b": 0, "n_cells": 0 if method == "matched" else None}
    if not has_device:
        return {**nothing, "reason": "no_device_with_values_in_both_periods"}
    if not long:
        first = (a * step + 1, b * step + 1)
        return _pair(here, first, settings.period_days, method, settings, sampler, name)
    if method == "matched":
        return {**nothing, "reason": "a_window_longer_than_a_day_cannot_be_matched"}
    x, y = (float(here.loc[here["period"] == p, "value"].iloc[0]) for p in (0, 1))
    found = {"n_a": 1, "n_b": 1, "value_a": x, "value_b": y, "change": y - x}
    return {**nothing, **found, "reason": "one_window_in_each_period"}


def _ranked(rows: list[dict]) -> list[dict]:
    """Ranks persons who have both values; of several enrollments the first counts."""
    groups: dict[tuple, dict[str, dict]] = {}
    names = ("stream", "measure_id", "method", "period_a", "period_b")
    for row in rows:
        if row["value_a"] is None or row["value_b"] is None:
            continue
        own = groups.setdefault(tuple(row[k] for k in names), {})
        own.setdefault(row["participant_id"], row)
    for own in groups.values():
        chosen = list(own.values())
        for side in "ab":
            ranks = pd.Series([r[f"value_{side}"] for r in chosen]).rank()
            for row, rank in zip(chosen, ranks, strict=True):
                row[f"rank_{side}"], row["is_ranked"] = float(rank), True
    return rows


def stability_summary(pairs: pd.DataFrame, sampler: Sampler) -> list[dict]:
    """How alike two periods are over all persons.

    ``agreement`` is ICC(A,1): a two-way model in which a shift of all persons between
    periods counts as disagreement. Its unit is one person with one figure in each
    period. It assumes that errors have the same spread in all persons and both periods.
    A rank correlation is beside it and is no agreement.
    """
    names = ["study_label", "stream", "measure_id", "method", "period_a", "period_b"]
    out = []
    for key, own in pairs.groupby(names, observed=True):
        keys = dict(zip(names, key, strict=True))
        out += [{**keys, **row} for row in _of_periods(own, key, sampler)]
    return out


def _of_periods(own: pd.DataFrame, key: tuple, sampler: Sampler) -> list[dict]:
    """Estimate rows for one measure, method and pair of periods."""
    unit, name = str(own["unit"].iloc[0]), tuple(map(str, key))
    ranked = own[own["is_ranked"]]
    rows = ranked[["value_a", "value_b"]].to_numpy(float)
    n_ranked = int(ranked[["n_a", "n_b"]].to_numpy().sum())
    out = []
    for statistic, function, its_unit in (
        ("agreement_icc_a1", agreement, "ratio"),
        ("rank_correlation", rank_correlation, "ratio"),
        ("sd_between_persons", _between, unit),
        ("sd_within_person", _within, unit),
        ("mean_rank_change", _rank_change, "ranks"),
    ):
        found = sampler.of_persons(rows, function, (*name, statistic))
        out.append(found.row(statistic, "participant", its_unit, n_ranked))
    change = own["change"].to_numpy(float)
    people = own["participant_id"].astype(str).to_numpy(object)
    n = int(own.loc[np.isfinite(change), ["n_a", "n_b"]].to_numpy().sum())
    for statistic, values in (
        ("mean_change", change),
        ("mean_absolute_change", np.abs(change)),
    ):
        found = sampler.means(values, people, (*name, statistic))
        out += [e.row(statistic, w, unit, n) for w, e in found.items()]
    asked = own[["n_requested_a", "n_requested_b"]].sum(axis=1).to_numpy(float)
    kept = own[["n_a", "n_b"]].sum(axis=1).to_numpy(float)
    share = np.divide(kept, asked, out=np.full(len(own), np.nan), where=asked > 0)
    found = sampler.means(share, people, (*name, "windows_retained"))["participant"]
    out.append(found.row("windows_retained", "participant", "ratio", int(kept.sum())))
    return out


def _between(rows: np.ndarray) -> float:
    return float(rows.mean(axis=1).std(ddof=1))


def _within(rows: np.ndarray) -> float:
    """Spread of one figure of a person, when nothing moves all persons alike."""
    return float((rows[:, 1] - rows[:, 0]).std(ddof=1) / np.sqrt(2))


def _rank_change(rows: np.ndarray) -> float:
    a, b = (pd.Series(c).rank().to_numpy() for c in rows.T)
    return float(np.abs(a - b).mean())
