"""Study eligibility, applied to saved epoch summaries only.

This stage reads the saved ``quality_epoch`` and ``features_epoch`` tables.
It never reads raw rows and never changes a measured value, a count or a
coverage figure, so a new rule needs neither raw data nor new quality.

The rules are decisions of a study, not general standards of quality. An
epoch passes a rule set for a measure when every rule that applies to the
measure holds; the first rule that fails, in
:data:`tables.ELIGIBILITY_REASONS` order, is its reason.

Three things are kept apart in every row:

* ``is_computable``: the value exists. It says nothing about its quality.
* ``rule_result``: ``passed``, ``failed``, ``unavailable`` (there is no value
  to judge) or ``unassessed`` (no rule applies).
* ``is_eligible``: whether the study may use the value. It follows
  ``rule_result`` for a ``study_rule`` and stays missing for a ``candidate``
  rule, which only reports what it would decide.

An observed zero is a computable value like any other. Occupancy here is
occupied 200 ms bins over expected bins. Supported pair time, GPS support and
light credit are other quantities and are never used in its place.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.study.profile import EPOCH_MS, EligibilityProfile
from cortex2_engine.accelerometer.study.tables import (
    DEVICE_KEYS,
    ELIGIBILITY_REASONS,
    RULE_RESULTS,
)
from cortex2_engine.windows.pooling import range_sums  # noqa: F401

NO_RULE = "no_rule"
COMMON = "common"
_CODE = {word: i for i, word in enumerate(ELIGIBILITY_REASONS)}


def measure_arrays(
    quality: pd.DataFrame, features: pd.DataFrame, measures
) -> dict[str, dict[str, np.ndarray]]:
    """Per-measure epoch arrays aligned to the quality epochs of one device.

    Raises:
        ValueError: A measure's epochs are not exactly the quality epochs,
            once each. A join that drops or repeats an epoch is refused.
    """
    slots = quality["epoch_start_ms"].to_numpy()
    if np.any(slots[1:] <= slots[:-1]):
        raise ValueError("Quality epochs must be ordered and unique per device.")
    out = {}
    names = features["measure_id"].astype(object).to_numpy()
    for measure in measures:
        part = features[names == measure]
        if part.empty:
            continue
        part = part.sort_values("epoch_start_ms")
        if not np.array_equal(part["epoch_start_ms"].to_numpy(), slots):
            raise ValueError(
                f"{measure}: feature epochs and quality epochs differ, so they "
                "cannot be joined one to one."
            )
        out[measure] = {
            "value": part["value"].to_numpy(dtype=np.float64),
            "n_used": part["n_used"].to_numpy(dtype=np.int64),
            "pair_ms": part["pair_ms"].to_numpy(dtype=np.float64, na_value=np.nan),
        }
    return out


def _measure_code(
    measure: str,
    arrays: dict[str, np.ndarray],
    quality: pd.DataFrame,
    rules: EligibilityProfile,
    epoch_ms: int,
) -> np.ndarray:
    """Reason code of one measure in every epoch; 0 passes every rule."""
    n = len(quality)
    fails = []
    if rules.require_full_epoch:
        fails.append(("partial_epoch", quality["window_ms"].to_numpy() != epoch_ms))
    if rules.require_binned_rate:
        fails.append(
            ("rate_not_binned", quality["ms_run_binned"].to_numpy() != epoch_ms)
        )
    if rules.exclude_other_rate:
        fails.append(("other_rate", quality["other_rate"].to_numpy()))
    fails.append(("value_unavailable", np.isnan(arrays["value"])))
    if measure in rules.min_occupied_slots:
        occupied = quality["n_slots_occupied"].to_numpy()
        fails.append(("low_occupancy", occupied < rules.min_occupied_slots[measure]))
    if measure in rules.min_n_used:
        fails.append(("low_input_count", arrays["n_used"] < rules.min_n_used[measure]))
    if measure in rules.min_pair_ms:
        with np.errstate(invalid="ignore"):
            fails.append(
                ("low_pair_time", ~(arrays["pair_ms"] >= rules.min_pair_ms[measure]))
            )
    code = np.zeros(n, dtype=np.int8)
    for reason, failed in reversed(fails):
        code[failed] = _CODE[reason]
    return code


def epoch_codes(
    quality: pd.DataFrame,
    arrays: dict[str, dict[str, np.ndarray]],
    rules: EligibilityProfile,
    epoch_ms: int = EPOCH_MS,
) -> dict[str, np.ndarray] | None:
    """Reason codes by target for one device and one rule set.

    Returns:
        target -> int8 codes into ``ELIGIBILITY_REASONS`` (0: passed). A
        ``per_feature`` set gives one target per stored measure. A ``common``
        set gives the single target ``common``, or None when one of its
        measures was never stored: a common mask is not formed from a subset.
    """
    codes = {
        m: _measure_code(m, arrays[m], quality, rules, epoch_ms)
        for m in rules.measures
        if m in arrays
    }
    if rules.kind == "per_feature":
        return codes
    if len(codes) != len(rules.measures):
        return None
    stacked = np.stack(list(codes.values()))
    # The first failing rule in reason order, over all measures.
    first = np.where(stacked > 0, stacked, np.int8(127)).min(axis=0)
    return {COMMON: np.where(first == 127, 0, first).astype(np.int8)}


def eligible(passed: np.ndarray, rules: EligibilityProfile) -> pd.arrays.BooleanArray:
    """What a rule set may say about eligibility: nothing, for a candidate."""
    silent = np.full(len(passed), rules.rule_status != "study_rule")
    return pd.arrays.BooleanArray(np.asarray(passed, dtype=bool), silent)


def eligibility_epoch_table(
    keys: dict[str, str],
    quality: pd.DataFrame,
    profile_name: str,
    rules: EligibilityProfile,
    target: str,
    code: np.ndarray,
    computable: np.ndarray,
) -> pd.DataFrame:
    """One row per epoch of one target: computability, rule result, eligibility."""
    passed = code == 0
    result = np.where(computable, np.where(passed, "passed", "failed"), "unavailable")
    return pd.DataFrame(
        {
            **keys,
            "epoch_start_ms": quality["epoch_start_ms"].to_numpy(),
            "profile": profile_name,
            "rule_version": rules.rule_version,
            "rule_status": rules.rule_status,
            "target": target,
            "is_computable": computable,
            "rule_result": pd.Categorical(result, categories=list(RULE_RESULTS)),
            "is_eligible": eligible(passed, rules),
            "reason": pd.Categorical.from_codes(code, list(ELIGIBILITY_REASONS)),
        }
    )


def measure_evidence(
    quality: pd.DataFrame, features: pd.DataFrame, rules: pd.DataFrame | None
) -> pd.DataFrame:
    """One measure's value beside its coverage and its rule results.

    A view of saved epoch tables; it computes no new evidence.

    Args:
        quality: ``quality_epoch`` rows.
        features: ``features_epoch`` rows of one measure.
        rules: ``eligibility_epoch`` rows whose target is that measure, of any
            number of rule sets; None or empty when no rule set covers it.

    Returns:
        One row per device, epoch and rule set. Without a rule set there is
        one row per epoch with ``rule_result`` ``unassessed``.
    """
    if features["measure_id"].nunique() > 1:
        raise ValueError("Pass the feature rows of one measure.")
    on = [*DEVICE_KEYS, "epoch_start_ms"]
    plain = dict.fromkeys(DEVICE_KEYS, object)
    out = (
        features[[*on, "measure_id", "unit", "value", "availability", "n_used"]]
        .astype(plain)
        .merge(
            quality[
                [
                    *on,
                    "window_ms",
                    "n_slots_expected",
                    "n_slots_occupied",
                    "slot_occupancy",
                    "supported_pair_ms",
                ]
            ].astype(plain),
            on=on,
            validate="one_to_one",
        )
    )
    out["is_computable"] = out["value"].notna()
    columns = ["profile", "rule_version", "rule_status"]
    columns += ["rule_result", "is_eligible", "reason"]
    if rules is None or rules.empty:
        out = out.assign(**dict.fromkeys(columns))
        out["is_eligible"] = out["is_eligible"].astype("boolean")
        out["rule_result"] = "unassessed"
        return out
    if set(rules["target"].astype(str)) != set(features["measure_id"].astype(str)):
        raise ValueError("The rule rows are of another target.")
    return out.merge(rules[[*on, *columns]].astype(plain), on=on, how="left")


def window_rule(
    coverage: np.ndarray, state: np.ndarray, rules: EligibilityProfile
) -> tuple[np.ndarray, pd.arrays.BooleanArray, list[str]]:
    """Window-level rule result, eligibility and reason from pooled epochs.

    Without ``min_window_epoch_coverage`` the window is ``unassessed`` with
    reason ``no_rule`` and its eligibility is missing. A window without usable
    input is ``unavailable`` and keeps its observation state as the reason. A
    candidate rule set never gives eligibility.
    """
    n = len(coverage)
    if rules.min_window_epoch_coverage is None:
        return (
            np.full(n, "unassessed", dtype=object),
            pd.array([pd.NA] * n, dtype="boolean"),
            [NO_RULE] * n,
        )
    seen = np.isin(state, ("observed", "valid_not_eligible"))
    with np.errstate(invalid="ignore"):
        ok = seen & (coverage >= rules.min_window_epoch_coverage)
    result = np.where(seen, np.where(ok, "passed", "failed"), "unavailable")
    reasons = [
        "rule_passed"
        if ok[i]
        else (str(state[i]) if not seen[i] else "insufficient_epoch_coverage")
        for i in range(n)
    ]
    return result.astype(object), eligible(ok, rules), reasons
