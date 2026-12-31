"""What accelerometer results mean in the common words of every sensor.

The shared modules ``windows/intervals.py`` and ``quality/common_fields.py`` do
the arithmetic and define the fields. The decisions are here, and each repeats a
rule the signal package already has:

* which time between two readings is supported: the package's supported pair
  (:func:`quality.is_supported_pair`), nothing else;
* that a period of 200 ms may be expected: this workflow is for the 5 Hz export
  protocol;
* which common category each accelerometer state and reason belongs to.

Nothing here changes a measure, a count, a mask or a rule.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.pipeline import AccPreprocessResult, bridges_missing
from cortex2_engine.accelerometer.quality import SLOT_MS, is_supported_pair
from cortex2_engine.accelerometer.sampling import INVALID_REASONS
from cortex2_engine.quality.common_fields import (
    account,
    account_words,
    common_windows,
    count_words,
)
from cortex2_engine.windows.intervals import (
    NOT_IDENTIFIABLE,
    SUPPORTED,
    UNSUPPORTED,
    IntervalClass,
    IntervalPolicy,
    IntervalTally,
    Pairs,
)

#: Increment when the classes below or their limits change.
INTERVAL_RULE_VERSION = "acc-pairs-1.0"
#: Observations taken into the tally at once. It changes no result.
_TALLY_ROWS = 1 << 18
_CLASSES = (
    IntervalClass("regular", SUPPORTED),
    IntervalClass("irregular", UNSUPPORTED, "outside_pair_tolerance"),
    IntervalClass("missing_expected", UNSUPPORTED, "reading_missing"),
    IntervalClass("other_rate", UNSUPPORTED, "rate_is_not_5hz"),
    IntervalClass("rate_unknown", NOT_IDENTIFIABLE, "rate_not_established"),
    IntervalClass(
        "segment_boundary",
        UNSUPPORTED,
        "rate_unit_source_or_block_changes",
        False,
        False,
    ),
    IntervalClass("recording_gap", UNSUPPORTED, "gap_above_max_gap", True, False),
)

STATE_CATEGORIES: Mapping[str, str] = {
    "observed": "included",
    "valid_not_eligible": "ineligible",
    "only_unusable_observations": "invalid_observation",
    "no_observation": "no_observation",
    "not_processed": "unassessed",
    "no_source_file": "no_source",
    "source_unreadable": "failed_read",
    "source_empty": "no_observation",
    "outside_declared_source": "outside_source",
    "outside_episode": "outside_request",
}
#: Reasons of an epoch or window without a value. ``available`` stands for one
#: with a value, ``rate_uncertain`` for a value the package calls limited.
FEATURE_CATEGORIES: Mapping[str, str] = {
    "available": "included",
    "rate_uncertain": "included",
    "no_rows": "no_observation",
    "ambiguous_zero_only": "ineligible",
    "no_eligible_rows": "invalid_observation",
    "rate_not_supported": "not_computable",
    "rate_unknown": "not_computable",
    "no_pairs": "unsupported_time",
    "no_delivered_pairs": "unsupported_time",
    "too_few_samples": "not_computable",
    "no_available_epoch": "not_computable",
    "no_whole_epoch_in_window": "unsupported_time",
    "not_processed": "unassessed",
    "no_source_file": "no_source",
    "source_unreadable": "failed_read",
    "source_empty": "no_observation",
    "outside_declared_source": "outside_source",
    "outside_episode": "outside_request",
}
#: Rule results and reasons of an epoch or window.
RULE_CATEGORIES: Mapping[str, str] = {
    "rule_passed": "included",
    "partial_epoch": "ineligible",
    "rate_not_binned": "ineligible",
    "other_rate": "ineligible",
    "value_unavailable": "not_computable",
    "low_occupancy": "ineligible",
    "low_input_count": "ineligible",
    "low_pair_time": "ineligible",
    "insufficient_epoch_coverage": "ineligible",
    "no_rule": "unassessed",
    **{k: v for k, v in STATE_CATEGORIES.items() if v != "included"},
}


def interval_policy(segments: pd.DataFrame, max_gap_ms: int) -> IntervalPolicy:
    """The package's decisions about readings that follow each other.

    Args:
        segments: ``pre.segments``. The key of a reading is its segment.
        max_gap_ms: A longer time without a reading ends the recording.
    """
    nominal = segments["nominal_hz"].to_numpy(np.float64)
    factor = segments["support_period_factor"].to_numpy(np.float64)

    def assign(pairs: Pairs) -> np.ndarray:
        dt, key = pairs.elapsed_ms, pairs.key
        rate = nominal[key]
        # The length alone tells a missing reading from an irregular one.
        at_5hz = is_supported_pair(np.full(len(pairs), SLOT_MS), rate)
        return np.select(
            [
                dt > max_gap_ms,
                ~pairs.same_key,
                np.isnan(rate),
                ~at_5hz,
                is_supported_pair(dt, rate),
                bridges_missing(dt, SLOT_MS, factor[key]),
            ],
            [6, 5, 4, 3, 0, 2],
            1,
        )

    return IntervalPolicy(
        INTERVAL_RULE_VERSION, _CLASSES, assign, expected_period_ms=float(SLOT_MS)
    )


def tally_block(tally: IntervalTally, pre: AccPreprocessResult) -> None:
    """Adds one block's feature-eligible readings; none is paired across blocks."""
    segment = pre.native["segment_id"].to_numpy()
    rows = np.flatnonzero(segment >= 0)
    times = pre.native["timestamp_ms"].to_numpy()
    policy = interval_policy(pre.segments, int(pre.report["config"]["max_gap_ms"]))
    tally.cut()
    tally.add(times[:0], segment[:0], policy)
    for a in range(0, len(rows), _TALLY_ROWS):
        part = rows[a : a + _TALLY_ROWS]
        tally.add(times[part], segment[part], policy)


def common_window_table(
    windows: pd.DataFrame, computable: np.ndarray, n_measures: int, keys: list[str]
) -> pd.DataFrame:
    """Common fields of one device's ``quality_<resolution>`` rows."""
    counted = not windows["processed_ms"].isna().any()

    def known(name: str):
        return windows[name].array if counted else None

    table = common_windows(
        requested_ms=windows["window_ms"].to_numpy(),
        is_partial=windows["is_clipped"].to_numpy(),
        source_status=windows["boundary_status"].astype(object).to_numpy(),
        source_available_ms=windows["source_available_ms"].array,
        sensor_state=windows["observation_state"].astype(object).to_numpy(),
        state_categories=STATE_CATEGORIES,
        n_measures=n_measures,
        n_measures_computable=computable,
        assessed_ms=known("processed_ms"),
        n_observed=known("n_native_rows"),
        n_valid=known("n_native_valid"),
        bin_ms=SLOT_MS,
        n_bins_expected=known("n_slots_expected"),
        n_bins_occupied=known("n_slots_occupied"),
        supported_ms=known("supported_pair_ms"),
        credits_time=True,
    )
    return pd.concat([windows[keys].reset_index(drop=True), table], axis=1)


def reading_accounts(reading: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What became of the rows that were read for an episode."""
    return account(
        "source_rows",
        "rows",
        reading["rows_read"],
        [
            ("included", "delivered", reading["rows_delivered"]),
            ("unusable_time", "without_time", reading["rows_without_time"]),
            ("outside_request", "outside_episode", reading["rows_outside_episode"]),
        ],
    )


def device_accounts(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What became of one device's delivered rows, down to admitted readings.

    Each population is the included part of the one before it, so a row that
    fails twice is counted at its first failure only.
    """
    merged = row["n_rows_in_window"] - row["n_ms"]
    withheld = row["n_native_valid"] - row["n_native_feature_eligible"]
    return [
        *account(
            "delivered_rows",
            "rows",
            row["n_rows_delivered"],
            [
                ("included", "processed", row["n_rows_processed"]),
                ("duplicate", "exact_replay", row["n_rows_exact_replay_dropped"]),
                ("unassessed", "isolated_block", row["n_rows_isolated_skipped"]),
            ],
        ),
        *account(
            "processed_rows",
            "rows",
            row["n_rows_processed"],
            [
                ("included", "in_window", row["n_rows_in_window"]),
                ("outside_request", "out_of_window", row["n_rows_out_of_window"]),
                ("unusable_time", "invalid_timestamp", row["n_rows_invalid_timestamp"]),
            ],
        ),
        *account(
            "rows_in_window",
            "rows",
            row["n_rows_in_window"],
            [
                ("included", "distinct_time", row["n_ms"]),
                ("duplicate", "same_time_as_another", merged),
            ],
        ),
        *account(
            "observed_times",
            "timestamps",
            row["n_ms"],
            [
                ("included", "feature_eligible", row["n_native_feature_eligible"]),
                ("ineligible", "ambiguous_zero", withheld),
                *(
                    ("invalid_observation", reason, row[f"n_invalid_{reason}"])
                    for reason in INVALID_REASONS
                ),
            ],
        ),
    ]


def state_accounts(state: pd.Series, resolution: str) -> list[dict[str, Any]]:
    """One device's windows by their observation state."""
    out = []
    for counts in count_words(state).values():
        out += account_words(
            "windows",
            "windows",
            counts,
            len(state),
            STATE_CATEGORIES,
            resolution=resolution,
        )
    return out


def _outcomes(words, table, names, empty) -> list[tuple[tuple, dict, dict, int]]:
    """Group, its words, those of members without an observation, its size."""
    by = [table[name] for name in names]
    counts = count_words(words, *by)
    bare = count_words(words[empty], *(column[empty] for column in by))
    # Sizes come from the group columns alone, so a lost word cannot hide.
    sizes = count_words(by[-1], *by[:-1])
    return [
        (group, found, bare.get(group, {}), sizes[group[:-1]][group[-1]])
        for group, found in counts.items()
    ]


def value_accounts(
    table: pd.DataFrame,
    empty: np.ndarray,
    population: str,
    unit: str,
    resolution: str | None = None,
) -> list[dict[str, Any]]:
    """Epochs or windows of one device with and without a value, by measure.

    Args:
        table: ``measure_id``, ``value`` and ``reason`` of every member.
        empty: True where the member holds no delivered reading.
    """
    reason = table["reason"].astype("category").cat.add_categories(["available"])
    words = reason.where(table["value"].isna(), "available")
    out = []
    for (measure,), counts, bare, n in _outcomes(words, table, ["measure_id"], empty):
        out += account_words(
            population,
            unit,
            counts,
            n,
            FEATURE_CATEGORIES,
            unobserved=bare,
            resolution=resolution,
            measure_id=measure,
        )
    return out


def rule_accounts(
    table: pd.DataFrame,
    empty: np.ndarray,
    population: str,
    unit: str,
    resolution: str | None = None,
) -> list[dict[str, Any]]:
    """Epochs or windows of one device that a rule set lets in, by target.

    Args:
        table: ``profile``, ``target`` and ``reason`` of every member, and
            ``measure_id`` where it has one.
        empty: True where the member holds no delivered reading.
    """
    names = ["profile", "target", *(n for n in ("measure_id",) if n in table)]
    out = []
    for group, counts, bare, n in _outcomes(table["reason"], table, names, empty):
        out += account_words(
            population,
            unit,
            counts,
            n,
            RULE_CATEGORIES,
            unobserved=bare,
            resolution=resolution,
            measure_id=group[2] if len(group) > 2 else None,
            rule=f"{group[0]}:{group[1]}",
        )
    return out
