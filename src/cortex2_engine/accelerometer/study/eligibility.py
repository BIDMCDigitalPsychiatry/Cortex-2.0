"""Study eligibility, applied to saved epoch summaries only.

This stage reads the saved ``quality_epoch`` and ``features_epoch`` tables.
It never reads raw rows and never changes a measured value, a count or a
coverage figure, so a new rule needs neither raw data nor new quality.

The rules are decisions of a study, not general standards of quality. An
epoch is eligible for a measure when every rule that applies to the measure
holds; the first rule that fails, in :data:`tables.ELIGIBILITY_REASONS`
order, is its reason.

Accelerometer coverage here is supported 5 Hz grid slots over expected slots.
Occupied time bins, GPS support and light credit are other quantities and are
never used in its place.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.study.measures import MEASURES
from cortex2_engine.accelerometer.study.profile import EPOCH_MS, EligibilityProfile
from cortex2_engine.accelerometer.study.tables import ELIGIBILITY_REASONS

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
    """Reason code of one measure in every epoch; 0 is eligible."""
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
    covered = rules.min_slot_coverage is not None and (
        rules.slot_coverage_scope == "all" or MEASURES[measure].input == "grid"
    )
    if covered:
        coverage = quality["coverage"].to_numpy(dtype=np.float64)
        with np.errstate(invalid="ignore"):
            fails.append(("low_slot_coverage", ~(coverage >= rules.min_slot_coverage)))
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
        target -> int8 codes into ``ELIGIBILITY_REASONS`` (0: eligible). A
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


def eligibility_epoch_table(
    keys: dict[str, str],
    quality: pd.DataFrame,
    profile_name: str,
    codes: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Long table: one row per epoch and target."""
    slots = quality["epoch_start_ms"].to_numpy()
    parts = [
        pd.DataFrame(
            {
                **keys,
                "epoch_start_ms": slots,
                "profile": profile_name,
                "target": target,
                "is_eligible": code == 0,
                "reason": pd.Categorical.from_codes(code, list(ELIGIBILITY_REASONS)),
            }
        )
        for target, code in codes.items()
    ]
    return pd.concat(parts, ignore_index=True)


def range_sums(values: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum of ``values[a:b]`` per window, each window summed on its own."""
    n = np.maximum(b - a, 0)
    out = np.zeros(len(a), dtype=np.float64)
    keep = n > 0
    if keep.any():
        count = n[keep]
        opening = np.cumsum(count) - count
        rows = np.repeat(a[keep] - opening, count) + np.arange(int(count.sum()))
        out[keep] = np.add.reduceat(values[rows], opening)
    return out


def window_rule(
    coverage: np.ndarray, state: np.ndarray, rules: EligibilityProfile
) -> tuple[pd.arrays.BooleanArray, list[str]]:
    """Window-level eligibility and reason from pooled epoch coverage.

    Without ``min_window_epoch_coverage`` no rule applies: eligibility is
    missing with reason ``no_rule``. A window without usable input keeps its
    observation state as the reason.
    """
    n = len(coverage)
    if rules.min_window_epoch_coverage is None:
        return pd.array([pd.NA] * n, dtype="boolean"), [NO_RULE] * n
    seen = np.isin(state, ("observed", "valid_without_support"))
    with np.errstate(invalid="ignore"):
        enough = coverage >= rules.min_window_epoch_coverage
    ok = seen & enough
    reasons = [
        "eligible"
        if ok[i]
        else (str(state[i]) if not seen[i] else "insufficient_epoch_coverage")
        for i in range(n)
    ]
    return pd.array(ok, dtype="boolean"), reasons
