"""Tables of the ambient light workflow: fields, footers and saved stages.

Every field is defined once, here: name, dtype, unit, meaning and when it is
null. ``docs/ambient_light/field_dictionary.md`` is made from these definitions.
A null is never a zero: a zero was counted.

The tables hold counts, times of day and rule results. No single reading, light
level or color point is ever written.

:class:`LightProductStore` is the shared ``io.checkpoints.CheckedProductStore``
with this module's way to write and read a table.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cortex2_engine.io.checkpoints import CheckedProductStore
from cortex2_engine.quality.ambient_light_preprocessing import (
    COLOR_STATES,
    INVALID_REASONS,
)
from cortex2_engine.quality.ambient_light_segments import SUMS
from cortex2_engine.quality.common_fields import (
    ACCOUNTING_FIELDS,
    CATEGORIES,
    PROCESSING_STATUSES,
    SOURCE_STATUSES,
    SUPPORT_STATES,
    WINDOW_FIELDS,
    nullable,
)
from cortex2_engine.windows.intervals import (
    INTERVAL_CLASS_FIELDS,
    SUPPORT_STATUSES,
    TIMING_FIELDS,
)

#: Version of the tables. Version 1 held credited time.
SCHEMA_VERSION = "2.0"
#: Part of every stage key. Increment when a table changes for the same inputs
#: and settings.
CODE_VERSION = "light-2.0"
METADATA_KEY = b"cortex2.light"
#: Folder under a study's output folder. Results of version 1 are in
#: ``ambient_light/``. They are never read, reused or replaced from here.
OUTPUT_FOLDER = "ambient_light_observed"
#: Bytes per row while a table is joined, checked, written or read.
BYTES_PER_TABLE_ROW = 900

EPISODE_KEYS = ("study_id", "participant_id", "episode_id")
DEVICE_KEYS = (*EPISODE_KEYS, "device_id")
SOURCE_STATES = (
    "observed",
    "only_unusable_observations",
    "no_observation_in_episode",
    "no_source_file",
    "source_unreadable",
    "source_empty",
)
OBSERVATION_STATES = (
    "observed",
    "observed_outside_declared_source",
    "only_unusable_observations",
    "no_observation",
    "no_source_file",
    "source_unreadable",
    "source_empty",
    "outside_declared_source",
    "outside_episode",
)
RULE_STATUSES = ("study_rule", "candidate")
RULE_RESULTS = ("passed", "failed", "unavailable", "unassessed")
ANCHOR_STATES = ("fixed", "established", "not_established")
DEVICE_STATES = ("declared", "unknown", "unknown_isolated", "stated_one_device")
SCREEN_STATES = (
    "available",
    "no_events",
    "no_source_file",
    "not_configured",
    "not_read",
    "failed",
)

_C, _I, _N, _F, _B = "category", "int64", "Int64", "float64", "bool"
_KEYS = {
    "study_id": (_C, "-", "Study."),
    "participant_id": (_C, "-", "Person."),
    "episode_id": (_C, "-", "Study period of the person."),
}
_DEVICE = {
    **_KEYS,
    "device_id": (
        _C,
        "-",
        (
            "Device id as the export writes it; unknown, or <unidentified>-n for "
            "several files without one; none: there is no source."
        ),
    ),
}
_WINDOW = {
    **_DEVICE,
    "resolution": (_C, "-", "Kind of window."),
    "window_id": (_C, "-", "Name of the window within its kind and episode."),
    "start_ms": (_I, "ms", "Start, inside the episode; belongs to the window."),
    "end_ms": (_I, "ms", "End, inside the episode; does not belong to it."),
}
_UNKNOWN = "Null: no source, an unreadable one, or outside the episode."
_COLOR_TEXT = {
    "valid": "with x > 0, y > 0 and x + y < 1",
    "missing": "without a color point",
    "malformed": "with a color point that cannot be read",
    "invalid": "with an impossible color point",
}
_SUM_TEXT = {
    "n_valid": "Admitted readings: valid, distinct and undisputed.",
    "zero_n": "Of these, with a lux of exactly zero.",
    "interval_n": "Intervals to the next reading that interrupt nothing.",
    "interval_ms": "Their summed length.",
    "interval_ms2": "Their summed squared length.",
    "adjacent_n": "Readings with an earlier one in the same bout.",
    "repeat_n": "Of these, with the same lux as the earlier one.",
    "repeat_nonzero_n": "Of these, above zero.",
    "boundary_n": "Readings at a candidate boundary value. Kept as valid.",
    "n_invalid": "Rows without a usable lux.",
    "n_repeats": "Rows that repeat a reading exactly.",
    "n_conflicts": "Rows that share a time and differ. None of them is used.",
    "n_times_conflict": "Distinct times of these.",
    "n_times_invalid": "Distinct times with invalid rows only.",
    **{f"color_{k}_n": f"Admitted readings {v}." for k, v in _COLOR_TEXT.items()},
}


def _counted(name: str) -> tuple[str, str, str]:
    return _N, "ms" if "_ms" in name else "count", f"{_SUM_TEXT[name]} {_UNKNOWN}"


def _median_and_longest(name: str, unit: str, text: str) -> dict:
    none = "Null: none starts here, or nothing is known."
    return {
        f"{name}_median_{unit}": (_F, unit, f"Median {text}. {none}"),
        f"{name}_longest_{unit}": (_F, unit, f"Longest {text}. {none}"),
    }


#: Fields of ``quality_<resolution>``, beside the window keys.
QUALITY_FIELDS: dict[str, tuple[str, str, str]] = {
    "nominal_start_ms": (_I, "ms", "Start before the window was cut at the episode."),
    "nominal_end_ms": (_I, "ms", "End before the window was cut at the episode."),
    "is_clipped": (_B, "-", "The episode cut the window."),
    "local_date": (_C, "-", "Local day the window belongs to. Null: not one day."),
    "time_of_day": (_C, "-", "Name of the clock window. Null: not one."),
    "anchor": (_C, "-", "What weeks are counted from. Null: not a week."),
    "anchor_state": (
        _C,
        "-",
        (
            "fixed: does not depend on data; established: the first valid reading "
            "of the episode; not_established: there is none, and the first local "
            "day is used. Null: not a week."
        ),
    ),
    "window_ms": (_I, "ms", "Length inside the episode."),
    "observation_state": (_C, "-", "Why the window does or does not hold readings."),
    "source_status": (_C, "-", "Relation to the declared source interval."),
    "source_available_ms": (
        _N,
        "ms",
        "Time inside the declared interval. Null: none is declared.",
    ),
    "n_valid_outside_declared": (
        _N,
        "count",
        (
            "Admitted readings outside the declared source interval. They contradict "
            "the declaration and are kept. Null: nothing is declared, or nothing is "
            "known."
        ),
    ),
    "n_observed": (_N, "count", f"Distinct observed times. {_UNKNOWN}"),
    **{
        name: _counted(name)
        for name in SUMS
        if name.startswith("n_") or name in ("zero_n",)
    },
    "first_reading_ms": (_N, "ms", "Time of the first admitted reading. Null: none."),
    "last_reading_ms": (_N, "ms", "Time of the last admitted reading. Null: none."),
    "zero_fraction": (
        _F,
        "proportion",
        (
            "zero_n / n_valid. A share of readings, not of time. Null: n_valid is "
            "zero or unknown."
        ),
    ),
    **{f"color_{k}_n": _counted(f"color_{k}_n") for k in COLOR_STATES},
    "color_valid_fraction": (
        _F,
        "proportion",
        (
            "color_valid_n / n_valid. A share of readings, not of time. Null: n_valid "
            "is zero or unknown."
        ),
    ),
    "interval_n": _counted("interval_n"),
    "interval_mean_ms": (_F, "ms", "Mean of these intervals. Null: none."),
    "interval_sd_ms": (_F, "ms", "Their standard deviation. Null: fewer than two."),
    "bout_rate_hz": (
        _F,
        "Hz",
        (
            "interval_n / their summed time: the pace while readings follow each "
            "other. It expects nothing of the time without readings. Null: none."
        ),
    ),
    "occupancy_bin_ms": (_I, "ms", "Width of the UTC bins that occupancy counts."),
    "n_occupancy_bins": (
        _N,
        "bins",
        f"Bins that the window touches, cut ones included. {_UNKNOWN}",
    ),
    "n_occupancy_bins_cut": (
        _N,
        "bins",
        f"Of these, only partly inside the window. {_UNKNOWN}",
    ),
    "n_occupancy_bins_occupied": (
        _N,
        "bins",
        f"Bins with an admitted reading inside the window. {_UNKNOWN}",
    ),
    "occupancy_fraction": (
        _F,
        "proportion",
        (
            "Occupied / touched bins. Descriptive: no cadence is expected and an "
            "occupied bin is not a covered one. Null: no bin, or nothing is known."
        ),
    ),
    "n_empty_bin_runs": (_N, "count", f"Runs of bins without a reading. {_UNKNOWN}"),
    "longest_empty_bin_run": (_N, "bins", f"Longest such run. {_UNKNOWN}"),
    "n_bouts_started": (
        _N,
        "count",
        f"Bouts whose first reading is here. {_UNKNOWN}",
    ),
    **_median_and_longest("bout", "ms", "time from first to last reading of these"),
    "n_gaps_started": (
        _N,
        "count",
        f"Intervals above the bout gap that start here. {_UNKNOWN}",
    ),
    **_median_and_longest("gap", "ms", "of these"),
    "gap_ms": (_N, "ms", f"Time inside the window that lies in such gaps. {_UNKNOWN}"),
    "edge_silence_ms": (
        _N,
        "ms",
        (
            "Time inside the window before the first or after the last reading of the "
            f"episode. {_UNKNOWN}"
        ),
    ),
    "n_zero_runs_started": (
        _N,
        "count",
        (
            "Runs of consecutive zero readings that start here. A longer interval "
            f"than the bout gap ends a run. {_UNKNOWN}"
        ),
    ),
    **_median_and_longest("zero_run", "readings", "number of readings of these"),
    **{k: _counted(k) for k in ("adjacent_n", "repeat_n", "repeat_nonzero_n")},
    "repeat_fraction": (_F, "proportion", "repeat_n / adjacent_n. Null: none."),
    "repeat_run_longest_n": (
        _N,
        "count",
        f"Most readings in a run of one value above zero that starts here. {_UNKNOWN}",
    ),
    "boundary_n": _counted("boundary_n"),
    "boundary_fraction": (
        _F,
        "proportion",
        "boundary_n / n_valid. Null: n_valid is 0.",
    ),
    "n_hours": (_N, "count", f"Clock hours, or parts of them. {_UNKNOWN}"),
    "n_hours_with_reading": (_N, "count", f"Of these, with a reading. {_UNKNOWN}"),
    "n_days": (_N, "count", f"Local days, or parts of them. {_UNKNOWN}"),
    "n_days_with_reading": (_N, "count", f"Of these, with a reading. {_UNKNOWN}"),
    "reading_dispersion": (
        _F,
        "proportion",
        (
            "Evenness of the readings over the hours: entropy of the hours' shares of "
            "readings over its maximum. 1: all hours have as many. Null: fewer than "
            "two hours or no reading."
        ),
    ),
}
#: Fields of the quality table that need hours and days, so not for a minute.
HOUR_FIELDS = (
    "n_hours",
    "n_hours_with_reading",
    "n_days",
    "n_days_with_reading",
    "reading_dispersion",
)
_STAGE = ("computed", "reused", "not_requested")
_COMMON_WORDS = {
    "category": list(CATEGORIES),
    "source_status": list(SOURCE_STATUSES),
    "processing_status": list(PROCESSING_STATUSES),
    "support_status": list(SUPPORT_STATES),
    "sensor_state": list(OBSERVATION_STATES),
}
_CLASS = {
    "from_ms": (_F, "ms", "Lower end of the class, included."),
    "to_ms": (_F, "ms", "Upper end, not included. Infinite: the class is open."),
}

#: Table -> fields. A name with a resolution, as ``quality_hour``, uses the entry
#: without it.
TABLES: dict[str, dict[str, tuple[str, str, str]]] = {
    "status": {
        **_KEYS,
        "processing_state": (_C, "-", "complete or failed."),
        "source_state": (_C, "-", "What the source holds. Null: failed."),
        "n_devices": (_N, "count", "Devices with rows. Null: failed."),
        "raw_read": (_B, "-", "Whether a light file was opened for its rows."),
        "raw_read_reason": (_C, "-", "Why. Null: no read was needed."),
        "n_files_opened": (_I, "count", "Light files opened for their rows."),
        "n_screen_files_opened": (_I, "count", "Screen files opened."),
        **{
            f"stage_{name}": (_C, "-", "computed, reused, ... Null: failed.")
            for name in ("readings", "context", "windows", "eligibility")
        },
        "run_id": (_C, "-", "Identity of inputs and settings. Null: failed."),
        "stop_reason": (_C, "-", "Step a memory rule stopped. Null: none did."),
        "error_type": (_C, "-", "Null: complete."),
        "error": (_C, "-", "Text without paths or identifiers. Null: none."),
    },
    "integrity": {
        **_KEYS,
        "source_state": (_C, "-", "What the source holds for the episode."),
        "episode_start_ms": (_I, "ms", "Start, included."),
        "episode_end_ms": (_I, "ms", "End, not included."),
        "n_files_source": (_I, "count", "Listed files of the source."),
        "n_files_readable": (_I, "count", "Of these, with a dated row."),
        "n_files_empty": (_I, "count", "Of these, without a dated row."),
        "n_files_unreadable": (_I, "count", "Of these, that could not be scanned."),
        "n_files_in_episode": (_I, "count", "Files read for the episode."),
        "n_files_failed_on_read": (_I, "count", "Files that failed while read."),
        "rows_read": (_I, "rows", "Rows of the files that were read."),
        "rows_without_time": (_I, "rows", "Of these, without a usable time."),
        "rows_outside_episode": (_I, "rows", "Of these, outside the episode."),
        "rows_delivered": (_I, "rows", "Of these, inside it."),
        "n_devices": (_I, "count", "Devices with rows in the episode."),
        "n_rows_without_device": (_I, "rows", "Delivered rows without a device id."),
        "boundary_known": (_B, "-", "A source interval is declared."),
        "boundary_status": (_C, "-", "Relation of the episode to it."),
        "source_start_ms": (_N, "ms", "Its start. Null: not declared."),
        "source_end_ms": (_N, "ms", "Its end. Null: not declared."),
    },
    "devices": {
        **_DEVICE,
        "device_state": (_C, "-", "What makes the rows one device."),
        "n_files_delivering": (_I, "count", "Files with rows of the device."),
        "sensor_placements": (
            _C,
            "-",
            "Placement codes as the source writes them. Null: none is given.",
        ),
        "rows_in_episode": (_I, "rows", "Delivered rows."),
        **{
            f"lux_{name}": (_I, "rows", f"Rows without usable lux: {name}.")
            for name in INVALID_REASONS
        },
        "n_invalid": (_I, "rows", "Rows without usable lux, in all."),
        "n_repeats": (_I, "rows", _SUM_TEXT["n_repeats"]),
        "n_conflicts": (_I, "rows", _SUM_TEXT["n_conflicts"]),
        "n_valid": (_I, "count", _SUM_TEXT["n_valid"]),
        "n_times_conflict": (_I, "count", _SUM_TEXT["n_times_conflict"]),
        "n_times_invalid": (_I, "count", _SUM_TEXT["n_times_invalid"]),
        **{
            f"rows_color_{k}": (_I, "rows", f"Rows with valid lux and {v}.")
            for k, v in (
                ("valid", "a possible color point"),
                ("missing", "no color point"),
                ("malformed", "an unreadable color point"),
                ("invalid", "an impossible color point"),
            )
        },
        "first_reading_ms": (_N, "ms", "First admitted reading. Null: none."),
        "last_reading_ms": (_N, "ms", "Last admitted reading. Null: none."),
    },
    "sampling": {
        **_DEVICE,
        **{
            f"interval_p{p:02d}_ms": (
                _F,
                "ms",
                f"{p}th percentile of intervals that interrupt nothing. Null: none.",
            )
            for p in (5, 25, 50, 75, 95)
        },
        "repeat_runs_n": (_I, "count", "Runs of one value above zero."),
        "repeat_run_median_n": (_F, "readings", "Their median length. Null: none."),
        "positive_n": (_I, "count", "Admitted readings above zero."),
        "distinct_positive_n": (_I, "count", "Distinct values above zero."),
        "most_common_positive_fraction": (
            _F,
            "proportion",
            "Share of the commonest value above zero. Null: none.",
        ),
        "at_own_maximum_n": (_I, "count", "Readings at the device's highest value."),
        "own_maximum_is_boundary": (_B, "-", "That value is a candidate boundary."),
    },
    "timing": {
        **_DEVICE,
        **TIMING_FIELDS,
        "n_exact_repeats": (_I, "rows", _SUM_TEXT["n_repeats"]),
        "n_conflicts": (_I, "rows", _SUM_TEXT["n_conflicts"]),
    },
    "timing_class": {**_DEVICE, **INTERVAL_CLASS_FIELDS},
    "durations": {
        **_DEVICE,
        "kind": (_C, "-", "bout or gap."),
        **_CLASS,
        "n": (_I, "count", "Bouts or gaps of this length."),
        "elapsed_ms": (_I, "ms", "Their summed length from reading to reading."),
    },
    "boundaries": {
        **_DEVICE,
        "boundary_lux": (_F, "lux", "Candidate boundary value of the settings."),
        "n": (_I, "count", "Admitted readings at it."),
    },
    "quality": {**_WINDOW, **QUALITY_FIELDS},
    "intervals": {
        **_WINDOW,
        **_CLASS,
        "n": (_N, "count", f"Intervals, gaps included, that start here. {_UNKNOWN}"),
        "fraction": (_F, "proportion", "Share of all that start here. Null: none."),
    },
    "common_window": {**_WINDOW, **WINDOW_FIELDS},
    "common_accounting": {**_DEVICE, **ACCOUNTING_FIELDS},
    "eligibility": {
        **_WINDOW,
        "rule_version": (_C, "-", "Label of the rule set."),
        "rule_status": (_C, "-", "study_rule or candidate."),
        "is_computable": (_B, "-", "Holds a reading, so the fractions are defined."),
        "n_usable_hours": (
            _N,
            "hours",
            "Hours, or parts, that pass the hour rule. Null: it is not decided.",
        ),
        "n_eligible_days": (
            _N,
            "days",
            (
                "Days that pass the day rule. Null: not decided, or the window is a "
                "part of a day."
            ),
        ),
        "rule_result": (
            _C,
            "-",
            (
                "passed; failed; unavailable: nothing was observed to judge; "
                "unassessed: no rule applies or it is not decided."
            ),
        ),
        "is_eligible": (
            "boolean",
            "-",
            "The study may use the window. Null: a candidate rule, or unassessed.",
        ),
        "reasons": (
            _C,
            "-",
            "Rules that fail, joined by ';', or the state. Null: it passed.",
        ),
    },
    "usable_hours": {
        **_WINDOW,
        "time_of_day": (_C, "-", "Clock window of the rule."),
        "n_usable_hours": (_N, "hours", "Usable hours in it. Null: not decided."),
        "n_needed": (_N, "hours", "Hours an eligible day needs. Null: no rule."),
    },
    "context": {
        **_WINDOW,
        "screen_state": (_C, "-", "What is known about the screen stream."),
        "n_valid": _counted("n_valid"),
        **{
            f"n_valid_screen_{s}": (
                _N,
                "count",
                f"Readings while the screen was {s}. Null: no usable screen stream.",
            )
            for s in ("on", "off", "unknown")
        },
        "screen_on_fraction": (
            _F,
            "proportion",
            "On / (on + off) readings. A share of readings. Null: none of them.",
        ),
        "screen_known_fraction": (
            _F,
            "proportion",
            "(on + off) / n_valid. Null: no reading or no usable screen stream.",
        ),
        "screen_on_ms": (_N, "ms", "Time the screen is known on. Null: as above."),
        "screen_off_ms": (_N, "ms", "Time the screen is known off. Null: as above."),
    },
    "context_state": {
        **_KEYS,
        "stream": (_C, "-", "screen."),
        "stream_state": (_C, "-", "available, no_events, no_source_file, ..."),
        "stream_error": (_C, "-", "Type of the error. Null: none."),
    },
    # Saved between stages and not published.
    "reading": {
        **_KEYS,
        "n_files_in_episode": (_I, "count", "Files read for the episode."),
        "n_files_failed_on_read": (_I, "count", "Files that failed while read."),
        "rows_read": (_I, "rows", "Rows read."),
        "rows_without_time": (_I, "rows", "Without a usable time."),
        "rows_outside_episode": (_I, "rows", "Outside the episode."),
        "rows_delivered": (_I, "rows", "Inside it."),
        "n_devices": (_I, "count", "Devices with rows."),
        "n_rows_without_device": (_I, "rows", "Without a device id."),
    },
    "bouts": {
        **_DEVICE,
        "start_ms": (_I, "ms", "First reading."),
        "end_ms": (_I, "ms", "Last reading."),
        "samples": (_I, "count", "Readings."),
    },
    "zero_runs": {
        **_DEVICE,
        "start_ms": (_I, "ms", "First reading of zero."),
        "end_ms": (_I, "ms", "Last reading of zero."),
        "samples": (_I, "count", "Readings."),
    },
    "interval_counts": {
        **_DEVICE,
        "interval_ms": (_I, "ms", "Length."),
        "n": (_I, "count", "Intervals of it."),
    },
    "repeat_runs": {
        **_DEVICE,
        "samples": (_I, "count", "Readings in a run."),
        "n": (_I, "count", "Runs of it."),
    },
    "concentration": {
        **_DEVICE,
        "positive_n": (_I, "count", "Readings above zero."),
        "distinct_positive_n": (_I, "count", "Distinct values."),
        "most_common_positive_n": (_I, "count", "Readings at the commonest."),
        "at_own_maximum_n": (_I, "count", "Readings at the highest."),
        "own_maximum_is_boundary": (_B, "-", "It is a candidate boundary."),
    },
    "pieces": {
        **_DEVICE,
        "window": (_I, "-", "Row of the window in its table."),
        "inside": (_C, "-", "any, or the clock window the part lies in."),
        "day_index": (_I, "-", "Local day of the part."),
        "n_valid": (
            _I,
            "count",
            "Admitted readings in the part, inside the declared source.",
        ),
        "color_valid_n": (_I, "count", "Of these, with a valid color point."),
        "is_outside_source": (_B, "-", "Outside the declared source interval."),
    },
    "context_segments": {
        **_DEVICE,
        "start_ms": (_I, "ms", "Start."),
        "end_ms": (_I, "ms", "End."),
        **{f"n_valid_screen_{s}": (_I, "count", s) for s in ("on", "off", "unknown")},
        "screen_on_ms": (_I, "ms", "Known on."),
        "screen_off_ms": (_I, "ms", "Known off."),
    },
}
#: Tables of a study that is published; the others stay in the product store.
PUBLISHED = tuple(TABLES)[: tuple(TABLES).index("reading")]
_ALLOWED: dict[str, dict[str, list[str]]] = {
    "status": {
        "processing_state": ["complete", "failed"],
        "source_state": list(SOURCE_STATES),
        **{
            f"stage_{s}": list(_STAGE)
            for s in ("readings", "context", "windows", "eligibility")
        },
    },
    "integrity": {
        "source_state": list(SOURCE_STATES),
        "boundary_status": list(SOURCE_STATUSES),
    },
    "devices": {"device_state": list(DEVICE_STATES)},
    "timing_class": {"support_status": list(SUPPORT_STATUSES)},
    "durations": {"kind": ["bout", "gap"]},
    "quality": {
        "observation_state": list(OBSERVATION_STATES),
        "source_status": list(SOURCE_STATUSES),
        "anchor_state": list(ANCHOR_STATES),
    },
    "common_window": _COMMON_WORDS,
    "common_accounting": {"category": list(CATEGORIES)},
    "eligibility": {
        "rule_status": list(RULE_STATUSES),
        "rule_result": list(RULE_RESULTS),
    },
    "context": {"screen_state": list(SCREEN_STATES)},
    "context_state": {"stream_state": list(SCREEN_STATES)},
}
_BY_PREFIX = (
    "quality",
    "intervals",
    "eligibility",
    "usable_hours",
    "context",
    "pieces",
)


def _segments() -> dict[str, tuple[str, str, str]]:
    return {
        **_DEVICE,
        "start_ms": (_I, "ms", "Start."),
        "end_ms": (_I, "ms", "End."),
        **{name: (_I, "count", _SUM_TEXT[name]) for name in SUMS},
        "first_ms": (_I, "ms", "First reading, -1 without one."),
        "last_ms": (_I, "ms", "Last reading, -1 without one."),
        "repeat_run_longest_n": (_I, "count", "Longest run that starts here."),
    }


def light_schema(name: str, columns: Iterable[str] = ()) -> dict:
    """Schema of a table by its name; ``quality_hour`` is a ``quality`` table.

    ``segments`` has one further count for every interval class of the settings,
    so its class columns are taken from ``columns``.
    """
    kind = name
    if name not in TABLES and name != "segments":
        kind = next((p for p in _BY_PREFIX if name.startswith(f"{p}_")), "")
        if not kind:
            raise ValueError(f"Unknown ambient light table: {name}")
    if name == "segments":
        fields = _segments()
        classes = sorted(c for c in columns if c.startswith("interval_class_"))
        fields |= {c: (_I, "count", "Intervals of the class.") for c in classes}
    else:
        fields = TABLES[kind]
    return {
        "name": f"light_{kind}",
        "version": SCHEMA_VERSION,
        "required": {k: v[0] for k, v in fields.items()},
        "nullable": nullable(fields),
        "allowed": _ALLOWED.get(kind, {}),
    }


def conform(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """The table with the schema's columns, order and dtypes, checked.

    Raises:
        ValueError: A column is missing, a value is null where the schema says
            it never is, or a word is not one of the schema's.
    """
    schema = light_schema(name, df.columns)
    missing = [c for c in schema["required"] if c not in df.columns]
    if missing:
        raise ValueError(f"{name} lacks columns {missing}")
    out = {}
    for column, dtype in schema["required"].items():
        series = df[column]
        if dtype == "category":
            series = series.astype(object)
            words = schema["allowed"].get(column)
            if words is not None:
                extra = set(series.dropna().unique()) - set(words)
                if extra:
                    raise ValueError(f"{name}.{column} has unknown words: {extra}")
                series = pd.Series(
                    pd.Categorical(series, categories=words), index=df.index
                )
            else:
                series = series.astype("category")
        else:
            series = series.astype(dtype)
        if column not in schema["nullable"] and series.isna().any():
            raise ValueError(f"{name}.{column} holds nulls and may not.")
        out[column] = series
    return pd.DataFrame(out, index=df.index).reset_index(drop=True)


def empty_table(name: str) -> pd.DataFrame:
    """A table of the schema without rows."""
    return conform(pd.DataFrame(columns=list(light_schema(name)["required"])), name)


def stack(frames: list[pd.DataFrame], name: str) -> pd.DataFrame:
    """Joins tables of one schema."""
    filled = [f for f in frames if len(f)] or frames[:1]
    if not filled:
        return empty_table(name)
    plain = [
        f.astype({c: object for c in f if isinstance(f[c].dtype, pd.CategoricalDtype)})
        for f in filled
    ]
    return conform(pd.concat(plain, ignore_index=True), name)


def write_parts(
    parts: Iterable[pd.DataFrame], path: Path, name: str, metadata: Mapping[str, Any]
) -> int:
    """Writes one table from parts, holding one at a time. Returns its rows."""
    writer, n_rows, text = None, 0, None
    try:
        for part in itertools.chain(parts, [None]):
            if part is None:
                if writer is not None:
                    break
                part = empty_table(name)
            elif not len(part):
                continue
            part = conform(part, name)
            if text is None:
                schema = light_schema(name, part.columns)
                footer = {
                    **metadata,
                    "table": name,
                    "schema": schema["name"],
                    "schema_version": schema["version"],
                }
                text = json.dumps(footer, sort_keys=True, allow_nan=False)
            table = pa.Table.from_pandas(part, preserve_index=False)
            if writer is None:
                # Word columns differ in index width and word type between parts,
                # so all are written with one type.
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
        ValueError: The file is no table of this workflow or of another version.
            Tables of version 1 rest on credited time and are never read here.
    """
    table = pq.read_table(path)
    meta = table.schema.metadata or {}
    if METADATA_KEY not in meta:
        raise ValueError(
            f"{Path(path).name} has no {METADATA_KEY.decode()} footer. Tables of the "
            "former workflow with credited time are read with the version that made "
            "them."
        )
    footer = json.loads(meta[METADATA_KEY])
    if footer.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{Path(path).name} has light schema {footer.get('schema_version')!r}; "
            f"this version reads {SCHEMA_VERSION!r} only. Run the study again."
        )
    return conform(table.to_pandas(), footer["table"]), footer


class LightProductStore(CheckedProductStore):
    """Saved stages whose tables carry the ambient light footer."""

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
        required = light_schema(name)["required"]
        return tuple(c for c in DEVICE_KEYS if c in required)
