"""Says which windows a study may use, and why not the others.

This stage reads saved window tables only. It never changes them, so new rules
need neither raw data nor new window tables.

Evidence is counted, never credited: an hour is judged by its number of valid
readings and by the share of these that have a color point. Only what lies inside
the window, and inside the declared source interval, counts.

The rules are decisions of a study, not general standards of quality. A rule that
is not decided gives no result, and a candidate rule never decides eligibility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cortex2_engine.quality.ambient_light_config import EligibilitySettings
from cortex2_engine.quality.ambient_light_quality import STATE_CATEGORIES
from cortex2_engine.quality.common_fields import account

NO_RULE = "no_rule"
NOT_DECIDED = "hour_rule_not_decided"

#: Common category of a rule result. ``unavailable`` keeps the one of its state.
RESULT_CATEGORIES = {
    "passed": "included",
    "failed": "ineligible",
    "unassessed": "unassessed",
}


def rule_accounts(judged: pd.DataFrame, resolution: str) -> list[dict]:
    """What the rules decided about one device's windows of one resolution."""
    counts: dict[tuple[str, str], int] = {}
    reasons = judged["reasons"].astype(object)
    for result, reason in zip(judged["rule_result"], reasons, strict=True):
        if result == "unavailable" or reason in STATE_CATEGORIES:
            category = STATE_CATEGORIES[reason]
        else:
            category = RESULT_CATEGORIES[result]
        key = category, str(result) if pd.isna(reason) else str(reason)
        counts[key] = counts.get(key, 0) + 1
    return account(
        "windows",
        "windows",
        len(judged),
        [(category, reason, n) for (category, reason), n in sorted(counts.items())],
        resolution=resolution,
        rule=f"{judged['rule_version'].iloc[0]}:{judged['rule_status'].iloc[0]}",
    )


def _hour_fails(pieces: pd.DataFrame, rules: EligibilitySettings) -> dict:
    """Reason -> which hours, or parts of hours, fail for it."""
    n, colored = pieces["n_valid"], pieces["color_valid_n"]
    return {
        "outside_declared_source": pieces["is_outside_source"],
        "insufficient_readings": n < (rules.min_hour_readings or 0),
        # Counts are whole; the tolerance is for the product alone.
        "insufficient_valid_color": colored < rules.min_hour_color_fraction * n - 1e-9,
    }


def hours_that_pass(pieces: pd.DataFrame, rules: EligibilitySettings) -> pd.Series:
    """Says which hours, or parts of hours, are usable."""
    usable = pd.Series(True, index=pieces.index)
    for failed in _hour_fails(pieces, rules).values():
        usable &= ~failed
    return usable


def eligibility_table(
    quality: pd.DataFrame,
    pieces: pd.DataFrame,
    resolution: str,
    rules: EligibilitySettings,
    min_eligible_days=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Applies the rules to every window of one device and resolution.

    Parameters
    ----------
    min_eligible_days
        Days asked for by each supplied window; null leaves it to the rules.

    Returns
    -------
    tuple
        The eligibility table and the usable hours by time of day, both without
        the keys of the device. The first has one row per quality row, in order.
    """
    n = len(quality)
    rows = range(n)
    decided = rules.min_hour_readings is not None
    pieces = pieces.assign(usable=hours_that_pass(pieces, rules))
    by_day = (
        pieces.groupby(["inside", "window", "day_index"])["usable"]
        .sum()
        .unstack("inside")
    )
    for name in ("any", *rules.min_usable_hours):
        if name not in by_day:
            by_day[name] = 0
    by_day = by_day.fillna(0)
    day_ok = by_day["any"] >= rules.min_day_usable_hours
    for name, needed in rules.min_usable_hours.items():
        day_ok &= by_day[name] >= needed
    hours = by_day.groupby("window").sum().reindex(rows, fill_value=0).astype("int64")
    days = day_ok.groupby("window").sum().reindex(rows, fill_value=0).astype("int64")

    # Each rule: reason -> True where the window fails it.
    fails: dict[str, np.ndarray] = {}
    applies = np.ones(n, dtype=bool)
    if resolution == "hour":
        whole = pieces[pieces["inside"] == "any"].set_index("window")
        fails = {
            reason: failed.reindex(rows, fill_value=True).to_numpy(dtype=bool)
            for reason, failed in _hour_fails(whole, rules).items()
        }
    elif resolution in ("day", "calendar_day"):
        if rules.min_day_usable_hours:
            fails["insufficient_usable_hours"] = (
                hours["any"] < rules.min_day_usable_hours
            ).to_numpy()
        for name, needed in rules.min_usable_hours.items():
            fails[f"insufficient_usable_hours_{name}"] = (
                hours[name] < needed
            ).to_numpy()
    elif resolution == "time_of_day":
        needed = quality["time_of_day"].astype(object).map(rules.min_usable_hours)
        needed = needed.astype("float64")
        applies = needed.notna().to_numpy()
        fails["insufficient_usable_hours"] = (
            hours["any"].to_numpy() < needed.fillna(0).to_numpy()
        )
    else:
        needed = {
            "week": rules.min_week_eligible_days,
            "rolling": rules.min_rolling_eligible_days,
            "window": rules.min_window_eligible_days,
        }.get(resolution)
        needed = pd.Series(needed, index=rows, dtype="float64")
        if min_eligible_days is not None:
            own = pd.Series(min_eligible_days, index=rows, dtype="Float64")
            needed = own.astype("float64").fillna(needed)
        applies = needed.notna().to_numpy()
        fails["insufficient_eligible_days"] = (
            days.to_numpy() < needed.fillna(0).to_numpy()
        )

    state = quality["observation_state"].astype(object).to_numpy()
    results, reasons, eligible = [], [], []
    for i in rows:
        found = [name for name, column in fails.items() if column[i]]
        if not applies[i]:
            result, reason = "unassessed", NO_RULE
        elif state[i] == "observed_outside_declared_source" and decided:
            result, reason = "failed", state[i]
        elif state[i] not in ("observed", "observed_outside_declared_source"):
            result, reason = "unavailable", state[i]
        elif not decided:
            result, reason = "unassessed", NOT_DECIDED
        else:
            result = "failed" if found else "passed"
            reason = ";".join(found) or None
        results.append(result)
        reasons.append(reason)
        counts = applies[i] and decided and rules.rule_status == "study_rule"
        eligible.append(result == "passed" if counts else None)

    def known(values, shown=True) -> pd.Series:
        out = pd.Series(np.asarray(values), dtype="Int64")
        return out if decided and shown else out.mask(np.ones(len(out), dtype=bool))

    out = quality[["resolution", "window_id", "start_ms", "end_ms"]].copy()
    out["rule_version"] = rules.rule_version
    out["rule_status"] = rules.rule_status
    out["is_computable"] = (quality["n_valid"].fillna(0) > 0).to_numpy()
    out["n_usable_hours"] = known(hours["any"])
    out["n_eligible_days"] = known(days, resolution not in ("hour", "time_of_day"))
    out["rule_result"] = results
    out["is_eligible"] = pd.array(eligible, dtype="boolean")
    out["reasons"] = pd.Series(reasons, dtype=object)

    keys = out[["resolution", "window_id", "start_ms", "end_ms"]]
    parts = [
        keys.assign(
            time_of_day=name,
            n_usable_hours=known(hours[name]),
            n_needed=pd.Series(
                rules.min_usable_hours.get(name), index=rows, dtype="Int64"
            ),
        )
        for name in sorted(hours.columns.drop("any"))
    ]
    return out, pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
