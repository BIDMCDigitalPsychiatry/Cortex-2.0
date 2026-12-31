"""Tables of the GPS workflows: fields, footers, saved stages, older layouts.

Every field is defined once, here: dtype, unit, meaning and when it is null
(``docs/gps/field_dictionary.md`` is made from these definitions). A null is
never a zero. No table holds a coordinate or the time of a single fix, except the
first and last time of a day.

:func:`older_layout` gives the tables their former columns, order and dtypes, for
the programs that read ``*_with_trips`` and ``daily_ema_gps_features`` files.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cortex2_engine.features.gps_windows import (
    EXACT_REPEAT,
    FIX_OUTCOMES,
    KEPT_OUT_OF_RANGE,
)
from cortex2_engine.io.checkpoints import CheckedProductStore
from cortex2_engine.quality.common_fields import (
    ACCOUNTING_FIELDS,
    ACCOUNTING_NULLABLE,
    WINDOW_FIELDS,
    nullable,
)
from cortex2_engine.windows.intervals import INTERVAL_CLASS_FIELDS, TIMING_FIELDS

SCHEMA_VERSION = "1.0"
#: Part of every stage key. Increment when a table changes for the same inputs
#: and settings.
CODE_VERSION = "gps-1.1"
METADATA_KEY = b"cortex2.gps"
OUTPUT_FOLDER = "gps_observed"
#: Bytes per row while a table is joined, checked, written or read.
BYTES_PER_TABLE_ROW = 6_000

EPISODE_KEYS = ("study_id", "participant_id", "episode_id")
#: Word of ``add_gps_spatial_semantics`` -> what it says of a supported pair.
SPATIAL_STATUSES = {
    "accuracy_overlap": "the accuracy circles overlap",
    "displacement_exceeds_accuracy": "the distance is longer than both accuracies",
    "accuracy_unavailable": "an accuracy is missing",
}

_C, _I, _N, _F, _B = "category", "int64", "Int64", "float64", "bool"
#: A number whose older dtype is that of what it was taken from.
_HALF = "number"
Fields = dict[str, tuple[str, str, str]]

_KEYS: Fields = {
    "study_id": (_C, "-", "Study."),
    "participant_id": (_C, "-", "Person."),
    "episode_id": (_C, "-", "Study period of the person and source."),
}
_DAY: Fields = {
    "date": (_C, "-", "UTC date."),
    "start_ms": (_I, "ms", "UTC midnight."),
    "end_ms": (_I, "ms", "The next one, not included."),
}
_LOCATION: Fields = {
    "location_entropy_nats": (_F, "nats", "Entropy of time over places. Null: none."),
    "location_entropy_status": (_C, "-", "observed_value, observed_zero or why not."),
    "effective_number_places": (_F, "places", "exp(entropy). Null: as the entropy."),
    "dominant_place_id": (_N, "-", "Place with most time. Null: no place."),
    "dominant_place_time_ms": (_F, "ms", "Its time. Null: no place."),
    "dominant_place_fraction": (_F, "ratio", "Of the time at places. Null: none."),
    "dominant_place_status": (_C, "-", "observed_value, or why there is none."),
    "n_observed_places": (_I, "places", "Places with time."),
    "assigned_place_time_ms": (_F, "ms", "Time at places."),
    "supported_duration_ms": (_F, "ms", "Time between supported pairs of fixes."),
    "place_time_fraction_of_supported": (
        _F,
        "ratio",
        "Time at places / supported time. Null: no supported time.",
    ),
    "unassigned_supported_duration_ms": (_F, "ms", "Supported time at no place."),
}
_AWAY: Fields = {
    "away_location_entropy_nats": (_F, "nats", "Entropy over places but home. Null: "),
    "away_effective_number_places": (_F, "places", "exp of it. Null: as it."),
    "away_place_count": (_N, "places", "Places but home. Null: home is not known."),
    "home_stationary_fraction": (_F, "ratio", "Time at home / at places. Null: so."),
    "home_away_binary_entropy_nats": (_F, "nats", "Entropy of home or not. Null: so."),
    "entropy_decomposition_residual": (_F, "nats", "Total less its parts. Null: so."),
    "away_location_entropy_status": (_C, "-", "Why it is null, or observed_*."),
}
_AWAY["away_location_entropy_nats"] = (
    _F,
    "nats",
    "Entropy over places but home. Null: home is not known, or no time away.",
)
_HOME: Fields = {
    "shared_home_status": (_C, "-", "State of the reference's home."),
    "shared_home_place_candidate_id": (_N, "-", "Its place. Null: none was found."),
    "shared_home_confidence": (_F, "ratio", "Share of nights at it. Null: none."),
    "shared_place_reference_scope": (_C, "-", "What the reference was made from."),
}
_ELIGIBLE: Fields = {
    "shared_entropy_day_eligible": (_B, "-", "Enough supported time and a place."),
    "shared_entropy_coverage_status": (_C, "-", "eligible, or why not."),
    "shared_eligible_location_entropy_nats": (_F, "nats", "Null: not eligible."),
    "shared_eligible_away_entropy_nats": (_F, "nats", "Null: not eligible, or away."),
}
_MOBILITY: Fields = {
    "supported_displacement_distance_m": (
        _F,
        "m",
        "Displacement beyond the accuracies, over supported pairs. Null: none.",
    ),
    "supported_radius_of_gyration_m": (_F, "m", "Weighted by time. Null: none."),
    "displacement_edge_count": (_N, "pairs", "Pairs behind it. Null: no support."),
    "implausible_transition_count": (_N, "pairs", "Faster than the limit. Null: so."),
    "implausible_transition_fraction": (_F, "ratio", "Of the pairs. Null: none."),
    "spatially_supported_duration_ms": (_F, "ms", "With coordinates. Null: none."),
}
_TRIPS: Fields = {
    "trip_count_obs": (
        _N,
        "trips",
        (
            "Trips that depart on the allocation date of this name. Null: "
            "unavailable. Zero needs supported time and places."
        ),
    ),
    "trip_path_length_obs_m": (
        _F,
        "m",
        "Smoothed length, divided over dates by a proxy. Null: unavailable.",
    ),
    "trip_path_raw_obs_m": (_F, "m", "Unsmoothed, likewise. Null: unavailable."),
    "trip_displacement_obs_m": (_F, "m", "Place to place, on departure. Null: so."),
    "trip_endpoint_displacement_obs_m": (_F, "m", "Fix to fix, likewise. Null: so."),
    "trip_smoothing_coverage": (_F, "ratio", "Share smoothed. Null: no trip."),
    "cross_midnight_trip": (_B, "-", "A trip passes midnight of the allocation zone."),
    "trip_allocation_proxy_method": (_C, "-", "whole_trip, a named proxy, no_trips."),
}
_OBSERVABILITY: Fields = {
    "status": (_C, "-", "State of the day's times. Null: no row."),
    **{
        name: (_N, unit, text + " Null: no row.")
        for name, unit, text in (
            ("window_start_ms", "ms", "Start of the day."),
            ("window_end_ms", "ms", "End of the day."),
            ("window_duration_ms", "ms", "Its length."),
            ("max_gap_ms", "ms", "The gap limit."),
            ("n_input_timestamps", "rows", "Rows after exact repeats."),
            ("n_invalid_timestamps", "rows", "Without a time."),
            ("n_outside_window", "rows", "Outside the day."),
            ("n_duplicate_timestamps", "rows", "At a time already seen."),
            ("n_observations", "timestamps", "Distinct times."),
            ("n_supported_edges", "pairs", "Within the limit."),
            ("n_observable_segments", "segments", "Between longer gaps."),
            ("observed_duration_ms", "ms", "Time of these pairs."),
            ("unobserved_duration_ms", "ms", "The rest of the day."),
        )
    },
    "observability": (_F, "ratio", "Observed / day. Null: no row."),
    **{
        name: (_N, "ms", text + " Null: no row.")
        for name, text in (
            ("longest_unobserved_gap_ms", "Longest gap, edges of the day included."),
            ("leading_gap_ms", "Before the first time."),
            ("trailing_gap_ms", "After the last time."),
            ("first_observation_ms", "First time."),
            ("last_observation_ms", "Last time."),
            ("observation_span_ms", "Between them."),
        )
    },
    "median_sampling_interval_ms": (_HALF, "ms", "Of all pairs. Null: no pair."),
}
_FIXES: Fields = {
    f"n_{word}": (
        _I,
        "rows",
        {
            "kept": "Fixes that intervals are made from.",
            KEPT_OUT_OF_RANGE: "Of a workflow without quality control: also used, with "
            "coordinates out of range or an accuracy not above zero.",
            EXACT_REPEAT: "Repeats of time, coordinates and accuracy.",
        }.get(word, f"Left out: {word}."),
    )
    for word in FIX_OUTCOMES
}

TABLES: dict[str, Fields] = {
    "status": {
        **_KEYS,
        "processing_state": (_C, "-", "complete or failed."),
        "source_state": (_C, "-", "What the source holds. Null: not known."),
        "raw_read": (_B, "-", "A source file was opened for its rows."),
        "raw_read_reason": (_C, "-", "Why. Null: it was not needed."),
        "n_files_opened": (_I, "files", "Opened for their rows."),
        "stage_evidence": (_C, "-", "computed or reused. Null: failed."),
        "stage_shared": (_C, "-", "Likewise. Null: failed."),
        "stage_features": (_C, "-", "Likewise. Null: failed."),
        "run_id": (_C, "-", "Digest of all dependencies. Null: failed."),
        "stop_reason": (_C, "-", "Of a memory stop. Null: none."),
        "error_type": (_C, "-", "Null: none."),
        "error": (_C, "-", "Text without a path or name. Null: none."),
    },
    "integrity": {
        **_KEYS,
        "source_state": (_C, "-", "observed, no_fix_on_requested_days, ..."),
        "episode_start_ms": (_I, "ms", "Start of the period that was read."),
        "episode_end_ms": (_I, "ms", "Its end, not included."),
        "n_files_source": (_I, "files", "Files listed for the source."),
        "n_files_readable": (_I, "files", "Readable, with a time."),
        "n_files_empty": (_I, "files", "Readable, without a time."),
        "n_files_unreadable": (_I, "files", "Not readable when listed."),
        "n_files_missing": (_I, "files", "Named by the inventory and gone."),
        "n_files_failed_on_read": (_I, "files", "Not readable when read."),
        "rows_read": (_I, "rows", "Of the files that can hold rows of the period."),
        "rows_without_time": (_I, "rows", "Without a time that can be placed."),
        "rows_outside_episode": (_I, "rows", "Outside the period."),
        "rows_outside_requested_days": (_I, "rows", "In it, on no requested date."),
        "rows_on_requested_days": (_I, "rows", "The rows that days are made from."),
        "n_requested_days": (_I, "days", "Distinct UTC dates."),
        "n_windows": (_I, "windows", "Windows asked for."),
        "boundary_status": (_C, "-", "Relation to the declared source interval."),
        "reference_digest": (_C, "-", "Content of the reference that was used."),
        "reference_integrity": (
            _C,
            "-",
            (
                "verified: its files have the content they were saved with. "
                "not_recorded: it was saved before that was written down."
            ),
        ),
    },
    "source_days": {
        **_KEYS,
        **_DAY,
        "n_windows": (_I, "windows", "Windows that hold the day."),
        "day_state": (_C, "-", "What is known of the day."),
        "n_rows": (_I, "rows", "Rows of the day. The next counts add up to it."),
        **_FIXES,
        "n_observed_times": (_N, "timestamps", "Distinct times. Null: no source."),
        "n_valid_times": (_N, "timestamps", "Used for intervals. Null: no source."),
        "n_raw_rows": (_I, "rows", "Rows the features count as raw."),
        "n_unique_timestamps": (_I, "timestamps", "Times that intervals rest on."),
        "n_intervals": (_I, "pairs", "Pairs of consecutive fixes."),
        "n_supported_edges": (_I, "pairs", "At most max_gap_ms apart."),
        "supported_duration_ms": (_F, "ms", "Their time."),
        "supported_fraction_of_day": (_F, "ratio", "Of the whole UTC day."),
        **_MOBILITY,
        "spatial_counts": (_C, "-", "Supported pairs by spatial status. Null: none."),
        "n_stays": (_N, "stays", "Anchor compatible stays. Null: no supported pair."),
    },
    "day_observability": {
        **_KEYS,
        "date": _DAY["date"],
        **{f"gps_observability_{k}": v for k, v in _OBSERVABILITY.items()},
    },
    "day_timing": {**_KEYS, "date": _DAY["date"], **TIMING_FIELDS},
    "day_intervals": {**_KEYS, "date": _DAY["date"], **INTERVAL_CLASS_FIELDS},
    "trip_allocation": {
        **_KEYS,
        "window_id": (_C, "-", "Clinical window."),
        "allocation_timezone": (_C, "-", "Calendar the trips are divided on."),
        "n_trips": (_I, "trips", "Trips found in the window."),
        "n_trips_in_window": (_I, "trips", "Depart on a date of the window."),
        "n_trips_outside_window": (_I, "trips", "Depart on another allocation date."),
        "n_dates_outside_window": (_I, "days", "Allocation dates of no window day."),
        "n_dates_without_support": (
            _I,
            "days",
            "Window dates that get a trip value and have no supported time.",
        ),
        "path_length_m": (_F, "m", "Smoothed length of all trips. Null: none."),
        "path_length_in_window_m": (
            _F,
            "m",
            "Given to dates of the window. Null: none.",
        ),
        "path_length_outside_window_m": (_F, "m", "Given to others: lost. Null: none."),
    },
    "common_window": {
        **_KEYS,
        "resolution": (_C, "-", "utc_day or clinical_window."),
        "window_id": (_C, "-", "The date, or the clinical window."),
        "start_ms": (_I, "ms", "Requested start."),
        "end_ms": (_I, "ms", "Requested end, not included."),
        **WINDOW_FIELDS,
    },
    "common_accounting": {**_KEYS, **ACCOUNTING_FIELDS},
    "window_days": {
        **_LOCATION,
        "shared_location_entropy_nats": (
            _F,
            "nats",
            "Entropy over the reference's places. Null: none.",
        ),
        **_AWAY,
        "shared_place_time_fraction": (_F, "ratio", "At them / supported. Null: none."),
        **_HOME,
        **_ELIGIBLE,
        "clinical_window_id": (_C, "-", "Clinical window."),
        "participant_id": _KEYS["participant_id"],
        "mindlamp_uid": (_C, "-", "Source."),
        "cohort": (_C, "-", "As requested."),
        "assessment_date": ("datetime64[us]", "-", "UTC date of the assessment."),
        "date": _DAY["date"],
        "window_day": (_I, "days", "-6 to 0, from the assessment date."),
        "compatibility_multiplier": (_F, "-", "Of the window's own places."),
        "n_window_place_candidates": (_I, "places", "Places of the window."),
        "has_raw_gps": (_B, "-", "The day has a row."),
        "supported_fraction_of_day": (_F, "ratio", "Of the whole UTC day."),
        "n_raw_rows": (_I, "rows", "Rows of the day."),
        "n_unique_timestamps": (_I, "timestamps", "Times that intervals rest on."),
        "n_intervals": (_I, "pairs", "Pairs of consecutive fixes."),
        "n_supported_edges": (_I, "pairs", "At most max_gap_ms apart."),
        **_MOBILITY,
        **{k: v for k, v in _TRIPS.items() if not k.startswith(("cross", "trip_al"))},
        "cross_midnight_trip": _TRIPS["cross_midnight_trip"],
        "trip_allocation_proxy_method": _TRIPS["trip_allocation_proxy_method"],
        "feature_day_usable": (_B, "-", "The day has the three place figures."),
        "study_id": _KEYS["study_id"],
        "episode_id": _KEYS["episode_id"],
    },
    "windows": {
        "clinical_window_id": (_C, "-", "Clinical window."),
        "participant_id": _KEYS["participant_id"],
        "mindlamp_uid": (_C, "-", "Source."),
        "cohort": (_C, "-", "As requested."),
        "assessment_date": ("datetime64[us]", "-", "UTC date of the assessment."),
        "requested_days": (_I, "days", "Dates of the window."),
        "days_with_raw": (_I, "days", "Of these, with a row."),
        "usable_feature_days": (_I, "days", "Of these, with the place figures."),
        **{
            f"{figure}_supported_fraction": (_F, "ratio", f"{figure} over the dates.")
            for figure in ("mean", "median")
        },
        **{
            f"{name}_{figure}{unit}": (
                _F,
                word,
                f"{figure} of the days with a value, each once. Null: none.",
            )
            for name, unit, word in (
                ("location_entropy", "", "nats"),
                ("effective_places", "", "places"),
                ("dominant_place_fraction", "", "ratio"),
                ("observed_places", "", "places"),
                ("displacement_distance", "_m", "m"),
                ("radius_of_gyration", "_m", "m"),
            )
            for figure in ("mean", "median")
        },
        **{
            f"pooled_{name}": (kind, unit, f"{text} Null: {why}.")
            for name, kind, unit, text, why in (
                ("location_entropy_nats", _F, "nats", "Of the pooled time.", "none"),
                ("away_location_entropy_nats", _F, "nats", "But home.", "home or away"),
                ("home_stationary_fraction", _F, "ratio", "At home.", "no home"),
                ("geographic_diameter_m", _F, "m", "Of its places.", "no place"),
                ("max_distance_from_home_m", _F, "m", "Of a place.", "no home"),
                ("n_significant_places", _N, "places", "Long stays.", "no stay"),
                ("n_significant_transitions", _N, "moves", "Between.", "no stay"),
                ("away_place_count", _N, "places", "But home.", "no home"),
                ("away_effective_number_places", _F, "places", "But home.", "no home"),
                ("entropy_decomposition_residual", _F, "nats", "Check.", "no home"),
                ("away_location_entropy_status", _C, "-", "State.", "never"),
                ("place_time_fraction", _F, "ratio", "At places.", "no support"),
            )
        },
        **_HOME,
        **{
            f"pooled_eligible_{name}": (kind, unit, f"{text} Null: {why}.")
            for name, kind, unit, text, why in (
                ("days", _I, "days", "Eligible days.", "never"),
                ("supported_duration_ms", _F, "ms", "Their time.", "never"),
                ("location_entropy_nats", _F, "nats", "Of these days.", "none"),
                ("place_count", _I, "places", "Of these days.", "never"),
                ("effective_number_places", _F, "places", "So.", "none"),
                ("away_place_count", _N, "places", "But home.", "no home"),
                ("away_effective_number_places", _F, "places", "So.", "no home"),
                ("entropy_decomposition_residual", _F, "nats", "Check.", "no home"),
                ("away_location_entropy_nats", _F, "nats", "But home.", "no home"),
                ("home_stationary_fraction", _F, "ratio", "At home.", "no home"),
                ("away_entropy_status", _C, "-", "State.", "never"),
                ("place_time_fraction", _F, "ratio", "At places.", "no support"),
            )
        },
        "trip_count_obs_weekly": (_N, "trips", "Sum over dates. Null: no value."),
        "trip_path_length_obs_weekly_m": (_F, "m", "Sum over dates. Null: no value."),
        "trip_path_raw_obs_weekly_m": (_F, "m", "Sum over dates. Null: no value."),
        "trip_displacement_obs_weekly_m": (_F, "m", "Sum over dates. Null: no value."),
        "trip_days_with_estimates": (_I, "days", "Dates with a length."),
        "trip_smoothing_coverage_mean": (
            _F,
            "ratio",
            "Of dates with a trip. Null: no.",
        ),
        "depression_score": (_F, "points", "As requested. Null: incomplete, or none."),
        "anxiety_score": (_F, "points", "As requested. Null: incomplete, or none."),
        "study_id": _KEYS["study_id"],
        "episode_id": _KEYS["episode_id"],
    },
    "ema_days": {
        "participant_id": _KEYS["participant_id"],
        "date": _DAY["date"],
        "anxiety": (_HALF, "points", "Daily survey, as given. Null: not given."),
        "mood": (_HALF, "points", "Daily survey, as given. Null: not given."),
        "daily_function": (_HALF, "points", "Daily survey, as given. Null: not given."),
        "n_raw_gps_points": (_I, "rows", "Rows of the day after exact repeats."),
        "has_raw_gps": (_B, "-", "There is one."),
        **{f"gps_observability_{k}": v for k, v in _OBSERVABILITY.items()},
        "n_gps_intervals": (_N, "pairs", "Pairs. Null: no row."),
        "n_supported_intervals": (_N, "pairs", "Within the limit. Null: no pair."),
        "supported_duration_ms": (_F, "ms", "Their time. Null: no pair."),
        "supported_fraction_of_day": (_F, "ratio", "Of the UTC day. Null: no pair."),
        **{
            f"n_spatial_{word}": (_N, "pairs", f"Pairs where {text}. Null: none.")
            for word, text in SPATIAL_STATUSES.items()
        },
        **_MOBILITY,
        "n_anchor_location_episodes": (_N, "stays", "Stays. Null: no support."),
        "n_place_candidates_model": (_N, "places", "Places of the day. Null: so."),
        **{
            k: (
                _N if t == _I else t,
                u,
                text if "Null:" in text else f"{text} Null: so.",
            )
            for k, (t, u, text) in _LOCATION.items()
            if k != "supported_duration_ms"
        },
        "gps_feature_status": (_C, "-", "ok, or the first step that had nothing."),
        "shared_location_entropy_nats": (
            _F,
            "nats",
            "Entropy over the reference's places. Null: none.",
        ),
        "shared_effective_number_places": (_F, "places", "exp of it. Null: none."),
        "shared_n_observed_places": (_I, "places", "Places with time."),
        "shared_assigned_place_time_ms": (_F, "ms", "Time at them."),
        "shared_place_time_fraction": (_F, "ratio", "At them / supported. Null: none."),
        **_HOME,
        **_ELIGIBLE,
        **_AWAY,
        "mindlamp_uid": (_C, "-", "Source."),
        "study_id": _KEYS["study_id"],
        "episode_id": _KEYS["episode_id"],
    },
    # Saved between stages and not published.
    "day_places": {
        **_KEYS,
        "window_id": (_C, "-", "Window."),
        "date": _DAY["date"],
        **_LOCATION,
        "n_places": (_I, "places", "Places of the window."),
    },
    "day_trips": {
        **_KEYS,
        "window_id": (_C, "-", "Window."),
        "date": _DAY["date"],
        **_TRIPS,
    },
    "day_shared": {
        **_KEYS,
        "date": _DAY["date"],
        "shared_location_entropy_nats": (_F, "nats", "Null: none."),
        "shared_effective_number_places": (_F, "places", "Null: none."),
        "shared_n_observed_places": (_I, "places", "Places with time."),
        "shared_assigned_place_time_ms": (_F, "ms", "Time at them."),
        "shared_place_time_fraction": (_F, "ratio", "Null: none."),
        **_AWAY,
        **_HOME,
        **_ELIGIBLE,
    },
}
TABLES["window_shared"] = {
    **_KEYS,
    "clinical_window_id": (_C, "-", "Clinical window."),
    **{
        k: v
        for k, v in TABLES["windows"].items()
        if k.startswith(("pooled_", "shared_"))
    },
}
TABLES["reading"] = {
    **_KEYS,
    **{
        k: v
        for k, v in TABLES["integrity"].items()
        if k.startswith(("rows_", "n_files_failed"))
    },
}
#: Tables that stay in the product store.
_INTERNAL = (
    "day_observability",
    "day_places",
    "day_trips",
    "day_shared",
    "window_shared",
    "reading",
)
PUBLISHED = tuple(name for name in TABLES if name not in _INTERNAL)
#: What one episode gives, by workflow, in the order it is published.
OLDER = {
    "clinical_weekly": ("window_days", "windows"),
    "daily_ema": ("ema_days",),
}


def gps_schema(name: str) -> dict:
    """Schema of a table: dtypes and nullable columns."""
    if name not in TABLES:
        raise ValueError(f"Unknown GPS table: {name}")
    fields = TABLES[name]
    free = {*nullable(fields), *(ACCOUNTING_NULLABLE if "account" in name else ())}
    return {
        "name": f"gps_{name}",
        "version": SCHEMA_VERSION,
        "dtypes": {k: _F if v[0] == _HALF else v[0] for k, v in fields.items()},
        "nullable": free,
    }


def conform(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """The table with the schema's columns, order and dtypes, checked.

    Raises:
        ValueError: A column is missing or not of the schema, or a value is null
            where the schema says it never is.
    """
    schema = gps_schema(name)
    missing = [c for c in schema["dtypes"] if c not in df.columns]
    if missing:
        raise ValueError(f"{name} lacks columns {missing}")
    extra = sorted(set(df.columns) - set(schema["dtypes"]))
    if extra:
        raise ValueError(f"{name} has unknown columns {extra}")
    out = {}
    for column, dtype in schema["dtypes"].items():
        series = df[column]
        if dtype == _C:
            series = series.astype(object).where(series.notna(), None)
            series = series.astype(_C)
        elif dtype in (_N, _F) and series.dtype == object:
            series = pd.to_numeric(series).astype(dtype)
        else:
            series = series.astype(dtype)
        if column not in schema["nullable"] and series.isna().any():
            raise ValueError(f"{name}.{column} holds nulls and may not.")
        out[column] = series
    return pd.DataFrame(out, index=df.index).reset_index(drop=True)


def table_of(rows: Iterable[Mapping[str, Any]], name: str) -> pd.DataFrame:
    """A table from rows; without a row, the empty table."""
    rows = list(rows)
    columns = None if rows else list(TABLES[name])
    return conform(pd.DataFrame(rows, columns=columns), name)


def write_parts(
    parts: Iterable[pd.DataFrame], path: Path, name: str, metadata: Mapping[str, Any]
) -> int:
    """Writes one table from parts, holding one at a time. Returns its rows."""
    writer, n_rows = None, 0
    schema = gps_schema(name)
    footer = {
        **metadata,
        "table": name,
        "schema": schema["name"],
        "schema_version": schema["version"],
    }
    text = json.dumps(footer, sort_keys=True, allow_nan=False)
    try:
        for part in itertools.chain(parts, [None]):
            if part is None:
                if writer is not None:
                    break
                part = table_of([], name)
            elif not len(part):
                continue
            table = pa.Table.from_pandas(conform(part, name), preserve_index=False)
            if writer is None:
                # Word columns differ in width between parts: one type for all.
                fields = [
                    f.with_type(pa.dictionary(pa.int32(), pa.string()))
                    if pa.types.is_dictionary(f.type)
                    else f
                    for f in table.schema
                ]
                common = pa.schema(
                    fields,
                    metadata={**(table.schema.metadata or {}), METADATA_KEY: text},
                )
                writer = pq.ParquetWriter(path, common, compression="zstd")
            writer.write_table(table.cast(common))
            n_rows += len(part)
    finally:
        if writer is not None:
            writer.close()
    return n_rows


def read_table(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Reads a table and its footer.

    Raises:
        ValueError: The file is no table of this workflow, or of another version.
    """
    table = pq.read_table(path)
    meta = table.schema.metadata or {}
    if METADATA_KEY not in meta:
        raise ValueError(f"{Path(path).name} has no {METADATA_KEY.decode()} footer.")
    footer = json.loads(meta[METADATA_KEY])
    if footer.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{Path(path).name} has GPS schema {footer.get('schema_version')!r}; "
            f"this version reads {SCHEMA_VERSION!r} only. Run the study again."
        )
    return conform(table.to_pandas(), footer["table"]), footer


class GPSProductStore(CheckedProductStore):
    """Saved stages whose tables carry the GPS footer."""

    bytes_per_row = BYTES_PER_TABLE_ROW

    def write_table(self, table, path, name, footer) -> None:
        write_parts(iter([table]), path, name, footer)

    def read_table(self, path):
        return read_table(path)

    def schema_version(self, name: str) -> str:
        return SCHEMA_VERSION

    def code_version(self) -> str:
        return CODE_VERSION

    def owner_columns(self, name: str) -> tuple[str, ...]:
        return EPISODE_KEYS


# Older layouts ------------------------------------------------------------------------

#: Columns that no older file has.
_NEW = ("study_id", "episode_id")


def _older_column(values: pd.Series, dtype: str, given: str | None) -> pd.Series:
    """Plain numpy columns, as a table made from Python values has them."""
    if dtype == _C:
        # None and nan both were nan.
        return pd.Series([np.nan if pd.isna(v) else str(v) for v in values])
    if dtype.startswith("datetime"):
        return pd.Series([pd.Timestamp(v) for v in values])
    if dtype == _HALF:
        return values.astype(given or _F)
    if dtype == _N:
        return values.astype(given or (_F if values.isna().any() else _I))
    return values.astype(dtype)


def _ema_columns(days: pd.DataFrame) -> list[str]:
    """Columns of the daily file: a step gives its columns from the first day that
    reached it, in the order of the days."""
    base = list(TABLES["ema_days"])
    observability = [c for c in base if c.startswith("gps_observability_")]
    support = [
        "n_supported_intervals",
        "supported_duration_ms",
        "supported_fraction_of_day",
    ]
    after = [
        *_MOBILITY,
        "n_anchor_location_episodes",
        "n_place_candidates_model",
        *(c for c in _LOCATION if c != "supported_duration_ms"),
    ]
    shared = base[base.index("shared_location_entropy_nats") :]
    out = dict.fromkeys(base[: base.index("has_raw_gps") + 1])
    for status, spatial in zip(
        days["gps_feature_status"], days["spatial_counts"], strict=True
    ):
        steps = [] if status == "no_raw_gps" else [*observability, "n_gps_intervals"]
        if status in ("no_supported_intervals", "ok"):
            steps += support
        if status == "ok":
            steps += [f"n_spatial_{w}" for w in json.loads(spatial)] + after
        out |= dict.fromkeys([*steps, "gps_feature_status"])
    return [*out, *(c for c in shared if c not in (*_NEW, "mindlamp_uid"))]


def older_layout(
    table: pd.DataFrame,
    name: str,
    *,
    spatial_counts: pd.Series | None = None,
    given: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """A published table as the builders before the shared pipeline wrote it.

    Args:
        table: ``window_days``, ``windows`` or ``ema_days`` of a whole study.
        name: Which one.
        spatial_counts: For ``ema_days``: the column of ``source_days``, in the
            order of the rows.
        given: Column -> dtype where the table alone does not say it: survey values
            as they were read, and sums of a column that held a null.
    """
    given = dict(given or {})
    if name == "ema_days":
        # The median of an odd number of pairs is one of them, a whole number.
        pairs = table["gps_observability_n_observations"] - 1
        if (pairs % 2 == 1).fillna(False).all():
            given["gps_observability_median_sampling_interval_ms"] = _I
        columns = _ema_columns(table.assign(spatial_counts=spatial_counts))
    else:
        columns = [c for c in TABLES[name] if c not in _NEW]
    fields = TABLES[name]
    return pd.DataFrame(
        {c: _older_column(table[c], fields[c][0], given.get(c)) for c in columns}
    )
