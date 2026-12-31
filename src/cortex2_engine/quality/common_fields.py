"""Fields that mean the same for every sensor, beside each sensor's own.

A sensor keeps its detailed tables, states and reasons. This module gives the
part that can be put side by side: what was asked for, what a source declares,
what was delivered, valid, occupied and supported, and how many windows or
readings were included and why the others were not.

Rules that hold for every field:

* A null is never a zero. Each field says when it is null. A zero was counted.
* Declared availability, processing, observations, occupied bins, supported time
  and eligibility are separate. None stands in for another and there is no
  single score.
* Supported time rests on a sensor's interval policy
  (``windows/intervals.py``). Estimated time is a column of its own and stays
  null for a sensor that estimates none.
* A sensor's word is kept beside the :data:`CATEGORIES` word it maps to. A word
  without a mapping is refused, never put under "other".

:data:`COMMON_VERSION` is written into every row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.io.source_files import reconcile
from cortex2_engine.windows.intervals import (
    NOT_IDENTIFIABLE,
    SUPPORTED,
    UNSUPPORTED,
    overlap_ms,
)

COMMON_VERSION = "1.0"

#: Common word -> what it means.
CATEGORIES: Mapping[str, str] = {
    "included": "Observed, computed or passed: counted in.",
    "no_source": "The inventory lists no file of the source.",
    "failed_read": "A file exists and could not be read.",
    "outside_source": "Outside the interval the source is declared to cover.",
    "outside_request": "Outside the requested period.",
    "unusable_time": "A row without a time that can be placed.",
    "duplicate": "A repeat of what is already counted.",
    "no_observation": "The source was read and has nothing here.",
    "invalid_observation": "Observations exist and none is valid.",
    "unsupported_time": "Too little, or no, observed time to rest a value on.",
    "not_computable": "Observations exist and the measure is not defined on them.",
    "ineligible": "A value or observation exists and a rule leaves it out.",
    "unassessed": "Nothing was decided: not processed, or no rule applies.",
}
SOURCE_STATUSES = (
    "within_declared_boundary",
    "outside_declared_start",
    "outside_declared_end",
    "boundary_unknown",
    "not_applicable",
)
PROCESSING_STATUSES = ("processed", "not_processed", "not_applicable")
SUPPORT_STATES = (SUPPORTED, UNSUPPORTED, NOT_IDENTIFIABLE, "not_assessed")

#: name -> (dtype, unit, what it is and when it is null). One row is one window
#: of one device; ``assessed_ms`` is the denominator of all observed figures.
WINDOW_FIELDS: Mapping[str, tuple[str, str, str]] = {
    "common_version": ("category", "-", "Version of these definitions."),
    "requested_ms": ("int64", "ms", "Length of the window inside the request."),
    "is_partial": ("bool", "-", "The window was cut by the request."),
    "source_status": ("category", "-", "Relation to the declared source interval."),
    "source_available_ms": (
        "Int64",
        "ms",
        (
            "Requested time inside the declared interval. Null: nothing is declared, "
            "or neither end is. Never taken from the readings."
        ),
    ),
    "processing_status": (
        "category",
        "-",
        (
            "processed; not_processed: a device without a processed bin here; "
            "not_applicable: there is no source to process."
        ),
    ),
    "assessed_ms": (
        "Int64",
        "ms",
        "Time of the processed whole bins. Null: no source to process.",
    ),
    "n_observed": (
        "Int64",
        "timestamps",
        "Distinct observed times in the assessed time. Null: as assessed_ms.",
    ),
    "n_valid": ("Int64", "timestamps", "Of these, valid. Null: as assessed_ms."),
    "n_invalid": ("Int64", "timestamps", "Of these, not valid. Null: as assessed_ms."),
    "valid_per_s": (
        "float64",
        "1/s",
        "Valid times per assessed second. Null: no assessed time.",
    ),
    "bin_ms": (
        "Int64",
        "ms",
        "Width of an occupancy bin. Null: no bins are justified.",
    ),
    "n_bins_expected": (
        "Int64",
        "bins",
        (
            "Whole bins in the assessed time. Null: no source, or no cadence that "
            "justifies an expectation."
        ),
    ),
    "n_bins_occupied": (
        "Int64",
        "bins",
        "Bins with an admitted observation. Null: as n_bins_expected.",
    ),
    "bin_occupancy": ("float64", "ratio", "Occupied / expected. Null: none expected."),
    "support_status": (
        "category",
        "-",
        (
            "supported, unsupported (observed, no time supported), not_identifiable "
            "(the sensor's observations support no time by design), not_assessed."
        ),
    ),
    "supported_ms": (
        "Int64",
        "ms",
        (
            "Observed time the sensor's policy supports, divided at bin edges. Null: "
            "not identifiable, or no source."
        ),
    ),
    "estimated_ms": (
        "Int64",
        "ms",
        "Time credited by an estimate. Null: the sensor estimates none.",
    ),
    "n_measures": ("int64", "measures", "Measures asked for."),
    "n_measures_computable": ("int64", "measures", "Of these, with a value here."),
    "category": ("category", "-", "Common word for the state of the window."),
    "sensor_state": ("category", "-", "The sensor's own word for it."),
}

#: One row counts the members of one population that share an outcome. The rows
#: of a population add up to ``n_population``, so no member counts twice.
ACCOUNTING_FIELDS: Mapping[str, tuple[str, str, str]] = {
    "common_version": ("category", "-", "Version of these definitions."),
    "population": ("category", "-", "What is counted."),
    "count_unit": ("category", "-", "Unit of the counts."),
    "resolution": ("category", "-", "Kind of window. Null: not about windows."),
    "measure_id": ("category", "-", "Measure. Null: not about one."),
    "rule": ("category", "-", "Rule set and target. Null: not about a rule."),
    "is_included": ("bool", "-", "The members count in."),
    "category": ("category", "-", "Common word for the outcome."),
    "reason": ("category", "-", "The sensor's own word."),
    "n": ("int64", "count_unit", "Members with this outcome."),
    "n_population": ("int64", "count_unit", "Members in all; the denominator."),
}
ACCOUNTING_NULLABLE = ("resolution", "measure_id", "rule")


def nullable(fields: Mapping[str, tuple[str, str, str]]) -> list[str]:
    """Fields that may be null, from their definitions."""
    return [name for name, (_, _, text) in fields.items() if "Null:" in text]


def dtypes(fields: Mapping[str, tuple[str, str, str]]) -> dict[str, str]:
    """Field -> dtype, in order."""
    return {name: dtype for name, (dtype, _, _) in fields.items()}


def declared_availability(
    start: np.ndarray, end: np.ndarray, low: int | None, high: int | None
) -> tuple[np.ndarray, pd.arrays.IntegerArray]:
    """Declared-source status and available time of many windows at once.

    The same rule as ``quality.source_availability.classify_source_interval``
    and ``source_interval_overlap``, for arrays. One open end stays open. With
    both unknown there is no available time, rather than a guess from observed
    samples.

    Args:
        start, end: Half-open windows.
        low, high: Declared bounds of the source; None where unknown.
    """
    n = len(start)
    if low is None and high is None:
        status = np.full(n, "boundary_unknown", dtype=object)
        available = pd.array([pd.NA] * n, dtype="Int64")
    else:
        status = np.full(n, "within_declared_boundary", dtype=object)
        if low is not None:
            status[end <= low] = "outside_declared_start"
        if high is not None:
            status[start >= high] = "outside_declared_end"
        available = pd.array(overlap_ms(start, end, low, high), dtype="Int64")
    status[end <= start] = "not_applicable"
    return status, available


def categories_of(words, mapping: Mapping[str, str], what: str) -> np.ndarray:
    """The common word of each of a sensor's words.

    Raises:
        ValueError: A word has no mapping, or maps to no known category.
    """
    unknown = set(mapping.values()) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown common categories: {sorted(unknown)}")
    codes, found = pd.factorize(np.asarray(words, dtype=object))
    missing = sorted(str(w) for w in found if w not in mapping)
    if missing or (codes < 0).any():
        raise ValueError(f"No common category for the {what}: {missing or 'null'}")
    return np.array([mapping[w] for w in found], dtype=object)[codes]


def _whole_numbers(values, n: int, what: str) -> pd.arrays.IntegerArray:
    """Counts or milliseconds of ``n`` windows, null where they are.

    Raises:
        ValueError: Not one per window, not whole, or negative.
    """
    if values is None:
        return pd.array([pd.NA] * n, dtype="Int64")
    if np.ndim(values) != 1 or len(values) != n:
        raise ValueError(f"The {what} need one figure for each window.")
    kind = pd.array(values).dtype
    try:
        if pd.api.types.is_bool_dtype(kind):
            raise TypeError
        out = pd.array(values, dtype="Int64")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"The {what} must be whole numbers.") from error
    if (out < 0).fillna(False).any():
        raise ValueError(f"The {what} cannot be negative.")
    return out


def _one_whole_number(value, least: int, what: str) -> int:
    whole = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
    if not whole or value < least:
        raise ValueError(f"The {what} must be a whole number of at least {least}.")
    return int(value)


def _check_source_status(status, requested, available) -> None:
    """Holds statuses against available times by :func:`declared_availability`.

    Raises:
        ValueError: They contradict each other.
    """
    status = np.asarray(status, dtype=object)
    outside = np.isin(status, ("outside_declared_start", "outside_declared_end"))
    unknown = np.asarray(available.isna(), dtype=bool)
    if (outside & (available > 0).fillna(False).to_numpy(dtype=bool)).any():
        raise ValueError(
            "The source status and available time contradict each other: a window "
            "outside the declared boundary has none."
        )
    if (unknown & (outside | (status == "within_declared_boundary"))).any():
        raise ValueError(
            "The source status and available time contradict each other: a declared "
            "boundary gives an available time."
        )
    if (~unknown & (status == "boundary_unknown")).any():
        raise ValueError(
            "The source status and available time contradict each other: an unknown "
            "boundary gives none."
        )
    empty = (requested == 0).to_numpy(dtype=bool)
    if (~empty & (status == "not_applicable")).any():
        raise ValueError(
            "The source status and requested time contradict each other: only a "
            "window without length has no status."
        )


def common_windows(
    *,
    requested_ms: np.ndarray,
    is_partial: np.ndarray,
    source_status: np.ndarray,
    source_available_ms,
    sensor_state: np.ndarray,
    state_categories: Mapping[str, str],
    n_measures: int,
    n_measures_computable: np.ndarray,
    assessed_ms=None,
    n_observed=None,
    n_valid=None,
    bin_ms: int | None = None,
    n_bins_expected=None,
    n_bins_occupied=None,
    supported_ms=None,
    credits_time: bool,
    estimated_ms=None,
) -> pd.DataFrame:
    """The common fields of one device's windows (:data:`WINDOW_FIELDS`).

    Every window given comes back, in order. What the caller does not know stays
    null; nothing is derived from a cadence or a duration that was not given.

    Args:
        assessed_ms, n_observed, n_valid: None for a source that is missing.
        bin_ms, n_bins_expected, n_bins_occupied: None without a justified
            cadence.
        supported_ms: None where time was not assessed or cannot be supported.
        credits_time: Whether the sensor's interval policy can support time.
        estimated_ms: None for a sensor that estimates no time. An estimate is
            no observed support, so it is held against the request and the
            declared availability, not against ``supported_ms``.

    Observations outside the declared interval are kept as they are: supported
    and assessed time may be longer than the declared available time.

    Raises:
        ValueError: A figure is impossible (negative, not whole, not one per
            window), figures contradict each other, or time is claimed that the
            policy cannot support.
    """
    n = len(requested_ms)
    for values, what in (
        (is_partial, "partial flags"),
        (source_status, "source statuses"),
        (sensor_state, "sensor states"),
    ):
        if np.ndim(values) != 1 or len(values) != n:
            raise ValueError(f"The {what} need one entry for each window.")
    unknown = sorted({str(w) for w in source_status} - set(SOURCE_STATUSES))
    if unknown:
        raise ValueError(f"Unknown source status: {unknown}")
    n_measures = _one_whole_number(n_measures, 0, "number of measures")
    if bin_ms is not None:
        bin_ms = _one_whole_number(bin_ms, 1, "bin width")

    if (n_bins_expected is None) != (n_bins_occupied is None) or (
        n_bins_expected is not None and bin_ms is None
    ):
        raise ValueError("Expected bins need their width and the occupied bins.")
    if supported_ms is not None and not credits_time:
        raise ValueError("The interval policy of this sensor supports no time.")
    requested = _whole_numbers(requested_ms, n, "requested times")
    available = _whole_numbers(source_available_ms, n, "available times")
    computable = _whole_numbers(n_measures_computable, n, "computable measures")
    if requested.isna().any() or computable.isna().any():
        raise ValueError("Requested times and computable measures are never null.")
    assessed = _whole_numbers(assessed_ms, n, "assessed times")
    observed = _whole_numbers(n_observed, n, "observed times")
    valid = _whole_numbers(n_valid, n, "valid times")
    expected = _whole_numbers(n_bins_expected, n, "expected bins")
    occupied = _whole_numbers(n_bins_occupied, n, "occupied bins")
    supported = _whole_numbers(supported_ms, n, "supported times")
    estimated = _whole_numbers(estimated_ms, n, "estimated times")
    for part, all_of_it, what in (
        (valid, observed, "valid and observed times"),
        (occupied, expected, "occupied and expected bins"),
        (computable, n_measures, "computable and requested measures"),
        (supported, assessed, "supported and assessed time"),
        (assessed, requested, "assessed and requested time"),
        (available, requested, "available and requested time"),
        (estimated, requested, "estimated and requested time"),
        (estimated, available, "estimated and declared available time"),
    ):
        if (part > all_of_it).fillna(False).any():
            raise ValueError(f"The {what} contradict each other.")
    _check_source_status(source_status, requested, available)
    if ((assessed == 0) & (observed > 0)).fillna(False).any():
        raise ValueError("The observed times need assessed time.")
    if bin_ms is not None and (expected > assessed // bin_ms).fillna(False).any():
        raise ValueError("The expected bins do not fit into the assessed time.")
    # One time is in one bin. Supported time has no such rule: a pair of times
    # can lie across a window that holds neither of them.
    if (occupied > observed).fillna(False).any():
        raise ValueError("The occupied bins need an observed time each.")
    # A figure that was not given at all is unknown. One that was given is null
    # in the same windows as what it rests on.
    for given, base, both_ways, what in (
        (n_observed, assessed, True, "observed times and assessed time"),
        (n_valid, observed, True, "valid and observed times"),
        (n_bins_expected, assessed, False, "expected bins and assessed time"),
        (n_bins_occupied, expected, True, "occupied and expected bins"),
        (supported_ms, assessed, False, "supported and assessed time"),
    ):
        if given is None:
            continue
        null = np.asarray(pd.isna(given), dtype=bool)
        missing = np.asarray(base.isna(), dtype=bool)
        if (missing & ~null).any() or (both_ways and (null & ~missing).any()):
            raise ValueError(f"The {what} must be null together.")
    known = ~pd.isna(assessed)
    seconds = assessed.to_numpy(np.float64, na_value=np.nan) / 1000
    counted = valid.to_numpy(np.float64, na_value=np.nan)
    bins = expected.to_numpy(np.float64, na_value=np.nan)
    filled = occupied.to_numpy(np.float64, na_value=np.nan)
    has_observation = (observed > 0).fillna(False).to_numpy(dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        density = np.where(seconds > 0, counted / seconds, np.nan)
        occupancy = np.where(bins > 0, filled / bins, np.nan)
    support = np.select(
        [
            # First: a pair across the window supports it without a time in it.
            (supported > 0).fillna(False).to_numpy(dtype=bool),
            ~has_observation,
            np.full(n, not credits_time),
        ],
        [SUPPORTED, "not_assessed", NOT_IDENTIFIABLE],
        default=UNSUPPORTED,
    )
    return pd.DataFrame(
        {
            "common_version": COMMON_VERSION,
            "requested_ms": requested.to_numpy(np.int64),
            "is_partial": is_partial,
            "source_status": source_status,
            "source_available_ms": available,
            "processing_status": np.where(
                known,
                np.where((assessed > 0).fillna(False), "processed", "not_processed"),
                "not_applicable",
            ),
            "assessed_ms": assessed,
            "n_observed": observed,
            "n_valid": valid,
            "n_invalid": observed - valid,
            "valid_per_s": density,
            "bin_ms": pd.array([pd.NA if bin_ms is None else bin_ms] * n, "Int64"),
            "n_bins_expected": expected,
            "n_bins_occupied": occupied,
            "bin_occupancy": occupancy,
            "support_status": support,
            "supported_ms": supported,
            "estimated_ms": estimated,
            "n_measures": n_measures,
            "n_measures_computable": computable.to_numpy(np.int64),
            "category": categories_of(sensor_state, state_categories, "window state"),
            "sensor_state": sensor_state,
        }
    )


def account(
    population: str,
    count_unit: str,
    n_population: int,
    outcomes: Sequence[tuple[str, str, int]],
    *,
    resolution: str | None = None,
    measure_id: str | None = None,
    rule: str | None = None,
) -> list[dict[str, Any]]:
    """Rows of :data:`ACCOUNTING_FIELDS` for one population.

    Args:
        population: What is counted, for instance ``source_rows``.
        count_unit: ``rows``, ``timestamps``, ``bins`` or ``windows``.
        n_population: Members in all.
        outcomes: ``(category, reason, n)``. The first word of an outcome says
            whether it is included. An outcome of zero is kept.

    Raises:
        RuntimeError: The outcomes do not add up to the population: a member was
            lost or counted twice.
    """
    reconcile(
        n_population,
        [n for _, _, n in outcomes],
        f"The outcomes of {population} do not add up.",
    )
    for category, _, _ in outcomes:
        if category not in CATEGORIES:
            raise ValueError(f"Unknown common category: {category}")
    return [
        {
            "common_version": COMMON_VERSION,
            "population": population,
            "count_unit": count_unit,
            "resolution": resolution,
            "measure_id": measure_id,
            "rule": rule,
            "is_included": category == "included",
            "category": category,
            "reason": reason,
            "n": int(n),
            "n_population": int(n_population),
        }
        for category, reason, n in outcomes
    ]


def count_words(words: pd.Series, *by: pd.Series) -> dict[tuple, dict[str, int]]:
    """How often each word occurs, by group. Nulls are refused, not dropped.

    Word columns are counted by their codes, so no text column is built and the
    working memory is a few bytes per row.

    Returns:
        Group (one word per ``by`` column) -> word -> count, both sorted.

    Raises:
        ValueError: A row has no word or no group.
    """
    codes, names = [], []
    for column in (*by, words):
        if isinstance(column.dtype, pd.CategoricalDtype):
            code, found = column.cat.codes.to_numpy(), column.cat.categories
        else:
            code, found = pd.factorize(column)
        if (code < 0).any():
            raise ValueError("A member of the population has no word.")
        codes.append(code.astype(np.int32))
        names.append([str(w) for w in found])
    out: dict[tuple, dict[str, int]] = {}
    counted = pd.DataFrame(dict(enumerate(codes))).groupby(list(range(len(codes))))
    for key, n in counted.size().items():
        key = key if isinstance(key, tuple) else (key,)
        *group, word = (names[i][k] for i, k in enumerate(key))
        out.setdefault(tuple(group), {})[word] = int(n)
    return {g: dict(sorted(out[g].items())) for g in sorted(out)}


#: Categories that say something about observations, so need at least one.
_NEEDS_OBSERVATION = ("unsupported_time", "not_computable", "ineligible")


def account_words(
    population: str,
    count_unit: str,
    counts: Mapping[str, int],
    n_population: int,
    mapping: Mapping[str, str],
    *,
    unobserved: Mapping[str, int] | None = None,
    **where,
) -> list[dict[str, Any]]:
    """:func:`account` for one group of :func:`count_words`.

    Args:
        unobserved: The part of ``counts`` whose members hold no observation. A
            rule often reports such a member by the first test it fails. Its
            word is kept, and its category is ``no_observation``: a missing
            recording is not an observation that a rule left out.
    """
    outcomes = []
    kinds = categories_of(list(counts), mapping, population)
    for kind, (word, n) in zip(kinds, counts.items(), strict=True):
        empty = 0
        if kind in _NEEDS_OBSERVATION and unobserved:
            empty = unobserved.get(word, 0)
        if n > empty:
            outcomes.append((kind, word, n - empty))
        if empty:
            outcomes.append(("no_observation", word, empty))
    return account(population, count_unit, n_population, outcomes, **where)
