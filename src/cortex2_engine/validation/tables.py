"""Tables of a validation run: every column with its type, unit and null rule.

``docs/validation/field_dictionary.md`` is written from :data:`TABLES` by
:func:`dictionary`. A column may be null only where its text says ``Null:``. No table
holds a reading, a coordinate or a file name.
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

from cortex2_engine.io.checkpoints import CheckedProductStore
from cortex2_engine.quality.common_fields import dtypes, nullable

SCHEMA_VERSION = "2.0"
CODE_VERSION = "2.0"
#: Of the tables that compare lengths of windows, and of how they are compared. Saved
#: outcomes do not rest on it, so they stay in use when it changes.
SCALE_VERSION = "3.1"
_OF_SCALES = (
    "scales", "scale_comparisons", "scale_recordings", "scale_features",
    "scale_occupancy",
)  # fmt: skip
METADATA_KEY = b"cortex2_validation"
#: Memory of one table row while it is read or written.
BYTES_PER_TABLE_ROW = 1600

_C, _I, _N, _F, _B, _M = "category", "int64", "Int64", "float64", "bool", "boolean"

_LABEL = {"study_label": (_C, "-", "Reference study, as the study file calls it.")}
_OWNER = {
    **_LABEL,
    "study_id": (_C, "-", "Study."),
    "participant_id": (_C, "-", "Person."),
    "enrollment_id": (_C, "-", "Enrollment of the person."),
}
_EXPERIMENT = {
    "experiment_id": (_C, "-", "Experiment, a row of experiments."),
}
_WINDOW = {
    "window_id": (_C, "-", "Window, as the study names it."),
    "window_key": (_C, "-", "Names owner, bounds and members of the window."),
}
_STREAM = {"stream": (_C, "-", "Sensor.")}
_MEASURE = {
    **_STREAM,
    "source_participant_id": (_C, "-", "Source. Null: none, or several."),
    "device_id": (_C, "-", "Device. Null: not told apart, or none recorded."),
    "measure_id": (_C, "-", "Measure as its sensor names it."),
}
_COMBINATION = {
    "combination": (_C, "-", "Sensors joined by +. One sensor is one too."),
}
_BINS = {
    "bin_ms": (_I, "ms", "Width of a bin."),
    "bin_anchor": (_C, "-", "Where bin 0 starts: window_start or utc_epoch."),
    "partial_bins": (_C, "-", ("exclude: only bins wholly asked for. clip: cut bins "
                     "count with the part inside.")),
}  # fmt: skip
_KIND = {
    "family": (_C, "-", ("control, loss, placement, thinning, mechanism, synchrony or "
               "bins.")),
    "pattern": (_C, "-", ("none, distributed, contiguous, repeated, complete or "
                "thinned.")),
    "retained_target": (_F, "ratio", "Share of an affected day's slots that is kept."),
    "n_outages": (_I, "outages", "Outages in an affected day; 0: single slots."),
    "placement": (_C, "-", ("random, active or quiet hours, or the local clock time "
                  "at which the outage starts.")),
    "mechanism": (_C, "-", ("What decides which days are affected: random, calendar or "
                  "activity. all_days: all are.")),
    "synchronized": (_B, "-", "All sensors lose the same slots."),
}  # fmt: skip
_ESTIMATE = {
    "statistic": (_C, "-", "What is estimated; see the guide."),
    "weighting": (_C, "-", ("participant: every person counts once. pooled: every "
                  "value counts once. none: the statistic has no such choice.")),
    "unit": (_C, "-", "Unit of estimate and interval."),
    "estimate": (_F, "unit", "Null: see reason."),
    "ci_low": (_F, "unit", ("Lower end of the interval from drawing whole persons. "
               "Null: see reason.")),
    "ci_high": (_F, "unit", "Its upper end. Null: as ci_low."),
    "n_participants": (_I, "persons", "Persons with a value in it."),
    "n_windows": (_I, "windows", "Different windows in it; repeats count once."),
    "n_values": (_I, "values", "Values in it, repeats included."),
    "reason": (_C, "-", "Why the estimate or its interval is null. Null: neither is."),
}  # fmt: skip
_EVIDENCE = {
    "member_ms": (_I, "ms", "Time the window asks for."),
    "n_observations": (_N, "observations", "Admitted. Null: nothing was read."),
    "supported_ms": (_N, "ms", ("Time the sensor's rule supports. Null: the sensor "
                     "supports no duration, or nothing was read.")),
    "longest_gap_ms": (_N, "ms", ("Longest stretch without support where the source was "
                       "read. Null: as supported_ms, or no time is known.")),
    "n_hours_observed": (_N, "clock hours", ("Clock hours with an observation. Null: "
                         "nothing was read, or several devices are not joined.")),
    "n_quarters_observed": (_N, "quarters", ("Quarters of the time from start to end of "
                            "the window that hold the time of an observation. Null: as "
                            "n_hours_observed.")),
    "n_quarters_requested": (_I, "quarters", ("Quarters of which any time is requested: "
                             "4, or fewer for a window that was cut or has gaps.")),
    "n_days_observed": (_N, "days", ("Days from the window's start with one. Null: as "
                        "n_hours_observed.")),
    "n_days_supported": (_N, "days", ("Of these days, with at least "
                         "day_support_fraction of supported time. Null: as "
                         "supported_ms.")),
}  # fmt: skip
_FOUR_MEANS = {
    "complete_mean": (_F, "unit", ("A: mean of all persons with a value before the loss. "
                      "In every mean a person counts once. Null: nobody has one.")),
    "retained_persons_mean": (_F, "unit", ("B: the same windows, only of persons who "
                              "keep one. Null: nobody keeps one.")),
    "retained_windows_mean": (_F, "unit", ("C: before the loss, only the windows these "
                              "persons keep. Null: as B.")),
    "left_mean": (_F, "unit", "D: after the loss, the same windows. Null: as B."),
}  # fmt: skip
_SCALE = {
    "scale": (_C, "-", ("Exact length of the windows: 1_minute, 5_minutes, 1_hour, "
              "1_day, 1_week or whole_enrollment. No width of a bin.")),
    "population": (_C, "-", ("own: all windows of this length. same_persons: of persons "
                   "with windows of every length that is there; their times, enrollments "
                   "and sources can differ. same_time: windows of one comparison, which "
                   "cover the same time at every length in it, of the same verified "
                   "enrollments and sources.")),
    "comparison": (_C, "-", ("Which comparison, a row of scale_comparisons. Null: own and "
                   "same_persons, which compare nothing.")),
}  # fmt: skip
_RULE = {
    "rule": (_C, "-", ("shipped:<set>: a rule in use, unchanged. Any other name: a "
             "candidate of the study file.")),
}  # fmt: skip

TABLES: dict[str, dict[str, tuple[str, str, str]]] = {
    "references": {
        **_LABEL,
        "reference_id": (_C, "-", "Names the exact content of the study's tables."),
        "gps_workflow": (_C, "-", "clinical_weekly or daily_ema. Null: no GPS."),
        "window_kind": (_C, "-", "daily, weekly or supplied."),
        "is_hourly": (_B, "-", "It can be used by the hour."),
        "hourly_problem": (_C, "-", "Why it cannot. Null: it can."),
        "n_whole_hours": (_I, "clock hours", ("Whole local clock hours of its windows, "
                          "each once. Only these are used by the hour.")),
        "n_other_windows": (_I, "windows", "In the analysis and not a whole hour."),
        "n_repeated_hours": (_I, "windows", ("Further windows of an hour that is "
                             "counted already.")),
        "settings_hash": (_C, "-", "Settings of the study."),
        "plan_fingerprint": (_C, "-", "Its requested population and windows."),
        "n_participants": (_I, "persons", "Requested persons."),
        "n_enrollments": (_I, "enrollments", "Requested enrollments."),
        "n_windows": (_I, "windows", "Requested windows."),
    },
    "availability": {
        "question": (_C, "-", ("reliability, sampling, missingness, thresholds or "
                     "resolution.")),
        "analysis": (_C, "-", "Part of the question."),
        "study_label": (_C, "-", "Reference study. Null: none is needed."),
        "needs": (_C, "-", ("published: saved evidence is enough. observations: rows "
                  "are read again. made_up: a generated recording.")),
        "state": (_C, "-", "available, unavailable or not_requested."),
        "reason": (_C, "-", "Why it is not available. Null: it is."),
    },
    "experiments": {
        **_LABEL,
        **_EXPERIMENT,
        "experiment_group": (_C, "-", "The same for all repeats of one experiment."),
        **_KIND,
        "low_share": (_F, "ratio", "Share of the days that a mechanism affects."),
        "slot_ms": (_I, "ms", "Width of a slot; 0: no slots."),
        "replicate": (_I, "-", "Number of the random mask."),
        "is_random": (_B, "-", "A random number has a part in it."),
        "bin_anchor": (_C, "-", "Anchor of the bins. Null: that of the study."),
        "partial_bins": (_C, "-", "Treatment of cut bins. Null: that of the study."),
    },
    "reference_windows": {
        **_OWNER,
        **_WINDOW,
        **_STREAM,
        **_EVIDENCE,
        "is_reference": (_B, "-", ("The window meets every criterion of the study file. "
                         "They were fixed before any error was known.")),
        "failed_criteria": (_C, "-", "Those it does not meet, joined by |. Null: none."),
        "unavailable_criteria": (_C, "-", ("Those that cannot be told, because the value "
                                 "is not known, or why the sensor as a whole is not "
                                 "known. Null: none.")),
        "weekday": (_C, "-", "Local weekday on which the window starts."),
        "study_day": (_I, "days", "Study day on which it starts, from 1."),
        "phone_platform": (_C, "-", "As the study wrote it, mixed or not_given."),
        "cadence": (_C, "-", "As the study wrote it, mixed or not_given."),
    },
    "reference_measures": {
        **_OWNER,
        **_WINDOW,
        **_MEASURE,
        "unit": (_C, "-", "Unit. Null: no such measure."),
        "n_base": (_N, "-", ("What the value rests on: epochs, pairs or readings. Null: "
                   "not given.")),
        "epoch_rule_set": (_C, "-", ("The one rule for epochs that min_epoch_coverage is "
                           "about. Null: none, or no epochs.")),
        "n_epochs_passed": (_N, "epochs", "That pass it. Null: it does not cover this."),
        "n_epochs_expected": (_N, "epochs", ("Of the whole window. Denominator. Null: as "
                              "before.")),
        "epoch_coverage": (_F, "ratio", ("n_epochs_passed / n_epochs_expected. Null: as "
                           "before.")),
        "is_reference": (_B, "-", ("A reference window whose value meets min_n_base and "
                         "min_epoch_coverage too, where the study file has them.")),
        "failed_criteria": (_C, "-", ("Of the window and the value, joined by |. Null: "
                            "none.")),
        "unavailable_criteria": (_C, "-", ("Of both, that cannot be told. Null: none.")),
    },
    "outage_placements": {
        **_OWNER,
        **_EXPERIMENT,
        "study_date": (_C, "-", "Local date on which the study day begins."),
        "requested": (_C, "-", "active, quiet, or a local clock time."),
        "requested_local": (_C, "-", ("That time with its date, which is the next one "
                            "for a time before the day begins. Null: active or "
                            "quiet.")),
        "start_ms": (_N, "ms", "Start of the outage. Null: see reason."),
        "end_ms": (_N, "ms", "Its end. Null: see reason."),
        "start_local": (_C, "-", "Start by the local clock. Null: see reason."),
        "note": (_C, "-", ("rounded_up_to_a_slot: begins later, with the next slot. "
                 "clock_time_skipped: the clock never shows the time, so it begins "
                 "after the skip. first_of_two: the clock shows it twice. Null: "
                 "none of these.")),
        "reason": (_C, "-", ("Why the experiment is not made for the enrollment. Null: "
                   "it is.")),
    },
    "realized_loss": {
        **_OWNER,
        **_EXPERIMENT,
        **_WINDOW,
        **_STREAM,
        "evidence_state": (_C, "-", "State of the sensor after the loss."),
        "removed_ms": (_I, "ms", "Time of the window that was taken away."),
        "retained_time_fraction": (_F, "ratio", "1 - removed_ms / member_ms."),
        "n_reference": (_N, "observations", "Before the loss. Null: nothing was read."),
        **_EVIDENCE,
        "observations_retained": (_F, "ratio", ("n_observations / n_reference. Null: "
                                  "none before.")),
        "support_retained": (_F, "ratio", ("supported_ms over that before the loss. "
                             "Null: none before, or no duration.")),
    },
    "paired": {
        **_OWNER,
        **_EXPERIMENT,
        **_WINDOW,
        **_MEASURE,
        "unit": (_C, "-", "Unit of the values and the error."),
        "is_reference_window": (_B, "-", ("The value is a reference value by "
                                "reference_measures. Summaries of error use these "
                                "only.")),
        "reference_value": (_F, "unit", "Before the loss. Null: see reference_reason."),
        "reference_reason": (_C, "-", "Why there was none. Null: there was."),
        "value": (_F, "unit", "After it. Null: see reason."),
        "reason": (_C, "-", "Why there is none. Null: there is."),
        "error": (_F, "unit", "value - reference_value. Null: one of them is."),
        "relative_error": (_F, "ratio", ("error / reference_value. Null: no error, or "
                           "the unit or a reference of zero gives it no meaning.")),
        "computability": (_C, "-", "kept, lost, gained or never."),
        "reference_decision": (_C, "-", "Shipped rule before the loss."),
        "decision": (_C, "-", "The same rule after it."),
    },
    "loss_summary": {
        **_LABEL,
        "experiment_group": (_C, "-", "As in experiments."),
        **_KIND,
        **_STREAM,
        "measure_id": (_C, "-", "Measure."),
        "grouping": (_C, "-", "all, phone_platform, cadence or jitter_stratum."),
        "level": (_C, "-", "Value of it."),
        **_ESTIMATE,
    },
    "stability_pairs": {
        **_OWNER,
        **_STREAM,
        "device_id": (_C, "-", ("Device whose values are compared. Null: not told apart. "
                      "Two devices are never joined.")),
        "measure_id": (_C, "-", "Measure."),
        "unit": (_C, "-", "Unit of the values."),
        "method": (_C, "-", ("unadjusted: mean of all windows with a value. matched: "
                   "only weekdays, or local hours and weekdays, that both periods "
                   "have, each with the same weight.")),
        "period_a": (_I, "-", "Earlier period, from 1."),
        "period_b": (_I, "-", "Later period."),
        "n_requested_a": (_I, "windows", "Requested windows of the earlier period."),
        "n_requested_b": (_I, "windows", "Of the later one."),
        "n_a": (_I, "windows", "Used of the earlier one."),
        "n_b": (_I, "windows", "Used of the later one."),
        "n_cells": (_N, "cells", ("Weekdays, or hours and weekdays, in both. Null: "
                    "unadjusted.")),
        "value_a": (_F, "unit", "Earlier period. Null: see reason."),
        "value_b": (_F, "unit", "Later period. Null: see reason."),
        "change": (_F, "unit", "value_b - value_a. Null: see reason."),
        "ci_low": (_F, "unit", ("Interval of the change from drawing blocks of "
                   "consecutive days. Null: see reason.")),
        "ci_high": (_F, "unit", "Null: as ci_low."),
        "rank_a": (_F, "-", "Rank among persons, 1 lowest. Null: not ranked."),
        "rank_b": (_F, "-", "The same later. Null: not ranked."),
        "is_ranked": (_B, "-", ("Used for ranks and agreement: the first pair of a "
                      "person that has both values.")),
        "reason": (_C, "-", "Why a value or interval is null. Null: none is."),
    },
    "stability_summary": {
        **_LABEL,
        **_STREAM,
        "measure_id": (_C, "-", "Measure."),
        "method": (_C, "-", "unadjusted or matched."),
        "period_a": (_I, "-", "Earlier period."),
        "period_b": (_I, "-", "Later period."),
        **_ESTIMATE,
    },
    "cadence": {
        **_OWNER,
        **_STREAM,
        "device_id": (_C, "-", "Device."),
        "phone_platform": (_C, "-", "As the study wrote it, mixed or not_given."),
        "dimension": (_C, "-", "all, local_hour or study_day."),
        "level": (_C, "-", "Value of it, for the later of two readings."),
        "n_observations": (_I, "observations", "Admitted readings."),
        "n_intervals": (_I, "intervals", ("Between consecutive readings, none across a "
                        "boundary of the sensor's workflow.")),
        **{
            f"p{p:02d}_ms": (_F, "ms", (f"{p} of 100 intervals are at most so long, to "
                             "1 in 100. Null: no interval."))
            for p in (1, 5, 25, 50, 75, 95, 99)
        },
        "max_ms": (_N, "ms", "Longest. Null: no interval."),
        "jitter": (_F, "ratio", "(p75 - p25) / p50. Null: no interval."),
        "jitter_stratum": (_C, "-", ("Stratum by the limits of the study file. Null: no "
                           "interval.")),
        "n_bursts": (_I, "intervals", "Shorter than burst_ms."),
        "n_gaps": (_I, "intervals", "Longer than gap_ms."),
        "nominal_ms": (_N, "ms", ("Declared time between readings. Null: none is "
                       "declared, so nothing can be missing from a schedule.")),
        "nominal_departure": (_F, "ratio", ("p50 / nominal_ms - 1. A departure from the "
                              "schedule, not a drift of the clock. Null: no "
                              "nominal_ms, or no interval.")),
        "n_repeated_times": (_N, "observations", ("Exact repeats that the sensor's "
                             "workflow found. Null: it counts none, or not by this "
                             "dimension.")),
        "n_conflicting_times": (_N, "observations", ("Times with different readings. "
                                "Null: as before.")),
        "clock_drift": (_C, "-", ("Always not_identifiable: without an outside clock, a "
                        "drift cannot be told from another schedule.")),
    },
    "known_motion": {
        "schedule": (_C, "-", "How the one known motion was sampled."),
        "description": (_C, "-", "In words."),
        "measure_id": (_C, "-", "Measure."),
        "unit": (_C, "-", "Its unit."),
        "n_readings": (_I, "observations", "Generated readings."),
        "coverage": (_F, "ratio", "Supported time over the length of the motion."),
        "n_epochs": (_I, "epochs", "Whole epochs of the motion."),
        "n_epochs_available": (_I, "epochs", ("With a value, and at a rate that the "
                               "measure is defined for.")),
        "rate_admitted": (_B, "-", ("The sensor's workflow takes the readings for "
                          "5 Hz. Only Original Jerk, which divides by the time that "
                          "passed, is shown where it does not.")),
        "value": (_F, "unit", "Mean over them. Null: none."),
        "even_value": (_F, "unit", ("The same epochs sampled evenly at 5 Hz. Null: "
                       "none.")),
        "difference": (_F, "unit", "value - even_value. Null: one is."),
        "reason": (_C, "-", "Why there is no value. Null: there is."),
    },
    "missingness_profile": {
        **_LABEL,
        **_STREAM,
        "dimension": (_C, "-", ("hour_and_weekday, study_day, phone_platform or "
                      "cadence.")),
        "local_hour": (_N, "h", "Local clock hour. Null: another dimension."),
        "level": (_C, "-", "Weekday, or value of the dimension."),
        "n_participants": (_I, "persons", "Persons with such an hour."),
        "n_hours": (_I, "clock hours", "Requested. Denominator."),
        "n_unknown": (_I, "clock hours", ("Of these, in which it is not known whether "
                      "anything was recorded.")),
        "n_empty": (_I, "clock hours", "Known to have no reading."),
        "n_observed": (_I, "clock hours", "With a reading. The three add up."),
        "empty_fraction_of_known": (_F, "ratio", ("n_empty / (n_hours - n_unknown). "
                                    "Null: none is known.")),
        "participant_mean": (_F, "ratio", ("Mean of that over persons. Null: nobody has "
                             "a known hour.")),
        "n_in_participant_mean": (_I, "persons", "Persons in it."),
    },
    "outages": {
        **_OWNER,
        **_STREAM,
        "n_hours_known": (_I, "clock hours", "Requested hours that are known."),
        "n_hours_unknown": (_I, "clock hours", "The others. They break a run."),
        "n_hours_empty": (_I, "clock hours", "Known to have no reading."),
        "n_outages": (_I, "outages", "Runs of empty hours without a break."),
        "n_outages_cut": (_I, "outages", ("Of these, that touch an unknown or "
                          "unrequested hour, so that they may be longer.")),
        "outages_per_known_day": (_F, "1/d", "Null: no hour is known."),
        "mean_length_h": (_F, "h", "Null: no outage."),
        "longest_h": (_N, "h", "Null: no outage."),
        "p_stop": (_F, "ratio", ("Observed hours followed by an empty one, of observed "
                   "hours with a known next one. Null: none.")),
        "p_resume": (_F, "ratio", ("Empty hours followed by an observed one, of empty "
                     "hours with a known next one. Null: none.")),
        "clustering": (_F, "ratio", ("(1 - p_resume) / share of empty hours. 1: empty "
                       "hours follow each other as often as by chance. Null: none.")),
    },
    "co_missingness": {
        **_LABEL,
        "stream_a": (_C, "-", "One sensor."),
        "stream_b": (_C, "-", "Another one."),
        "n_participants": (_I, "persons", "Persons with an hour known for both."),
        "n_hours": (_I, "clock hours", "Hours known for both. Denominator."),
        "n_only_a": (_I, "clock hours", "Only the first has no reading."),
        "n_only_b": (_I, "clock hours", "Only the second."),
        "n_both": (_I, "clock hours", "Neither has one."),
        "expected_both": (_F, "clock hours", ("If the two were unrelated within each "
                          "person.")),
        "ratio": (_F, "ratio", "n_both / expected_both. Null: none is expected."),
    },
    "accounting": {
        **_LABEL,
        "scope": (_C, "-", ("requested: is it in the analysis. evidence: what is known "
                  "of the sensor. measure: is there a value. eligibility: what the "
                  "shipped rule says. joint: what it says of all sensors.")),
        "stream": (_C, "-", "Sensor. Null: the scope has none."),
        "item": (_C, "-", "Measure, or measure:rule, or set. Null: as stream."),
        "category": (_C, "-", "Answer, in the words of the study."),
        "reason": (_C, "-", "Why. Null: none is needed."),
        "n_windows": (_I, "windows", ("Windows with this answer, of several devices the "
                      "best one. Within a scope and item they add up to n_requested.")),
        "n_requested": (_I, "windows", "Requested windows. Denominator."),
        "n_participants": (_I, "persons", "Persons with such a window."),
    },
    "populations": {
        **_LABEL,
        "stream": (_C, "-", "Sensor, or joint."),
        "item": (_C, "-", "Measure, or eligibility set."),
        "population": (_C, "-", ("requested, observed, computable, eligible or "
                       "jointly_eligible. Each is a part of the requested one.")),
        "n_windows": (_I, "windows", "Windows in it."),
        "n_participants": (_I, "persons", "Persons with one."),
        "n_enrollments": (_I, "enrollments", "Enrollments with one."),
        "n_participants_without": (_I, "persons", "Requested persons without any."),
        "window_fraction": (_F, "ratio", "Of the requested windows. Null: none."),
    },
    "population_differences": {
        **_LABEL,
        "stream": (_C, "-", "Sensor, or joint."),
        "item": (_C, "-", "Measure, or eligibility set."),
        "population": (_C, "-", "Compared with all requested windows."),
        "characteristic": (_C, "-", ("weekend, study_day, ios or supported_fraction of "
                           "the sensor.")),
        "requested_mean": (_F, "unit", "Mean in all requested windows. Null: none."),
        "population_mean": (_F, "unit", "Mean in the population. Null: none."),
        **_ESTIMATE,
    },
    "associations": {
        **_LABEL,
        **_STREAM,
        "predictor": (_C, "-", "Earlier information, from an observed hour."),
        "outcome": (_C, "-", "Later observability of the sensor."),
        "level": (_C, "-", ("within: between hours of one person at the same clock hour "
                  "and kind of day. between: between persons.")),
        "adjusted_for": (_C, "-", "Null: nothing else."),
        "n_pairs": (_I, "hours", "Hours with a known outcome and an earlier value."),
        "n_excluded_unknown": (_I, "hours", "Left out: outcome not known."),
        "n_excluded_no_value": (_I, "hours", ("Left out: no earlier value. What is seen "
                                "holds only after observed hours.")),
        "n_without_contrast": (_I, "hours", ("In the pairs, but the only one of their "
                               "person, clock hour and kind of day, or without any "
                               "difference there.")),
        **_ESTIMATE,
    },
    "selection_effects": {
        **_LABEL,
        "experiment_group": (_C, "-", "As in experiments."),
        "mechanism": (_C, "-", ("Simulated: random, calendar or activity. It is known "
                      "here because it was made, and not seen in any recording.")),
        **_STREAM,
        "measure_id": (_C, "-", "Measure."),
        "rule": (_C, "-", ("Windows that are left: computable, or those that pass a "
                 "rule.")),
        "part": (_C, "-", ("participant_selection: retained_persons_mean - "
                 "complete_mean. window_selection: retained_windows_mean - "
                 "retained_persons_mean. selection: both. measurement: left_mean - "
                 "retained_windows_mean. total: all three.")),
        **_FOUR_MEANS,
        "n_participants_complete": (_I, "persons", "In complete_mean."),
        "n_participants_never_left": (_I, "persons", ("Of these, that keep no window in "
                                      "any repeat.")),
        "n_replicates": (_I, "repeats", "Repeats of the loss."),
        "n_replicates_without_anybody": (_I, "repeats", ("Of these, in which nobody "
                                         "keeps a window. They are in no mean.")),
        **_ESTIMATE,
    },
    "selection_replicates": {
        **_LABEL,
        "experiment_group": (_C, "-", "As in experiments."),
        "mechanism": (_C, "-", "Simulated: random, calendar or activity."),
        **_STREAM,
        "measure_id": (_C, "-", "Measure."),
        "rule": (_C, "-", "As in selection_effects."),
        "replicate": (_I, "-", "Number of the random mask."),
        "unit": (_C, "-", "Unit of the means and differences."),
        **_FOUR_MEANS,
        **{
            part: (_F, "unit", "As in selection_effects. Null: see reason.")
            for part in ("participant_selection", "window_selection", "selection",
                         "measurement", "total")
        },
        "n_participants": (_I, "persons", "Asked for."),
        "n_participants_complete": (_I, "persons", "With a value before the loss."),
        "n_participants_without_reference": (_I, "persons", "Without any."),
        "n_participants_left": (_I, "persons", "That keep a window."),
        "n_participants_dropped": (_I, "persons", ("With a value before and no window "
                                   "after.")),
        "n_values": (_I, "values", "Windows, sources and devices asked for."),
        "n_values_without_reference": (_I, "values", "Without a value before."),
        "n_values_left": (_I, "values", "Kept, with a value before and after."),
        "n_values_excluded": (_I, "values", "With a value before, and not kept."),
        "reason": (_C, "-", ("no_window_left or no_value: why means are null. Null: "
                   "none is.")),
    },
    "threshold_rules": {
        **_RULE,
        "version": (_C, "-", "Version of the rule."),
        "grid_version": (_C, "-", "Version of the grid. Null: shipped."),
        "status": (_C, "-", ("shipped_study_rule, shipped_candidate or "
                   "experimental_candidate.")),
        **_STREAM,
        "measures": (_C, "-", "Measures joined by |."),
        "definition": (_C, "-", "Every requirement as JSON."),
    },
    "threshold_splits": {
        **_LABEL,
        "participant_id": (_C, "-", "Person, as that study names them."),
        "person": (_C, "-", ("One name for a person in all studies. All their "
                   "enrollments and windows are in one part.")),
        "part": (_C, "-", "development or evaluation."),
    },
    "threshold_results": {
        **_LABEL,
        **_RULE,
        **_STREAM,
        "measure_id": (_C, "-", "Measure."),
        "part": (_C, "-", "development or evaluation."),
        "pattern": (_C, "-", "Pattern of loss, or all."),
        "subset": (_C, "-", ("own: windows that this rule keeps. common: windows that "
                   "every rule for the measure keeps, so that errors compare. "
                   "discarded: windows with a value that it leaves out.")),
        "n_kept": (_I, "values", "Windows and repeats that pass."),
        "n_failed": (_I, "values", "That do not."),
        "n_unassessed": (_I, "values", "On which the rule says nothing."),
        "n_unavailable": (_I, "values", "Without a value to judge."),
        "n_reference": (_I, "values", ("All with a reference value. The four add up to "
                        "it. Denominator of retention.")),
        **_ESTIMATE,
    },
    "threshold_exclusions": {
        **_LABEL,
        **_RULE,
        **_STREAM,
        "measure_id": (_C, "-", "Measure."),
        "grouping": (_C, "-", "phone_platform, weekend, pattern or part."),
        "level": (_C, "-", "Value of it."),
        "n_reference": (_I, "values", "With a reference value. Denominator."),
        "n_excluded": (_I, "values", "Not kept by the rule."),
        "excluded_fraction": (_F, "ratio", "Null: none to judge."),
        "n_participants": (_I, "persons", "Persons in the group."),
        "n_participants_lost": (_I, "persons", "Of these, with no window kept."),
    },
    "threshold_choices": {
        **_LABEL,
        **_STREAM,
        "measure_id": (_C, "-", "Measure."),
        "max_error": (_F, "unit", ("Largest mean absolute error accepted, fixed in the "
                      "study file. Null: none.")),
        "chosen_in_development": (_C, "-", "Rule that keeps most within it. Null: none."),
        "development_error": (_F, "unit", "Its error there. Null: none."),
        "evaluation_error": (_F, "unit", ("Its error in the persons held out. Null: "
                             "none.")),
        "meets_max_error": (_M, "-", "Also there. Null: no choice."),
        "min_participants": (_I, "persons", ("Persons with an error that each part needs, "
                             "from the study file.")),
        "n_development": (_I, "persons", ("Persons with a reference value there. "
                          "Denominator of retention.")),
        "n_development_with_error": (_I, "persons", ("Of these, with an error under the "
                                     "chosen rule; without a choice, the most under "
                                     "any candidate.")),
        "n_evaluation": (_I, "persons", "With a reference value in the other part."),
        "n_evaluation_with_error": (_I, "persons", ("Of these, with an error, as in "
                                    "development.")),
        "numerical_result": (_C, "-", ("passed, or what the figures fail at, whatever "
                             "the recordings are.")),
        "recommendation": (_C, "-", ("withheld: see reason. for_review: a researcher "
                           "may consider it. Nothing is adopted by itself.")),
        "reason": (_C, "-", "Null: for_review."),
    },
    "resolution": {
        **_LABEL,
        "window_kind": (_C, "-", ("Exact length of the windows: 1_minute, 5_minutes, "
                        "1_hour, 1_day, 1_week or whole_enrollment, on the study's "
                        "clock. other: cut, with gaps, or of another length.")),
        "experiment_group": (_C, "-", "As in experiments. Null: published bins."),
        "variant": (_C, "-", ("published, bins, control, independent_loss or "
                    "synchronized_loss.")),
        "pattern": (_C, "-", "Pattern of loss, or none."),
        "retained_target": (_F, "ratio", "1: nothing was taken away."),
        **_BINS,
        **_COMBINATION,
        "n_participants": (_I, "persons", "Persons with a window."),
        "n_windows": (_I, "windows", "Windows, repeats included."),
        "n_bins": (_I, "bins", "Bins asked for. Denominator."),
        "n_occupied": (_I, "bins", "Every sensor has a reading in it."),
        "n_unknown": (_I, "bins", "That may be so."),
        "occupied_fraction": (_F, "ratio", ("n_occupied / (n_bins - n_unknown). Null: "
                              "none is known.")),
        "participant_mean": (_F, "ratio", "Mean of that over persons. Null: nobody."),
        "member_ms": (_I, "ms", "Time asked for."),
        "supported_ms": (_N, "ms", ("Every sensor supports it at once. It does not "
                         "depend on bins. Null: a sensor supports no duration.")),
        "support_unknown_ms": (_N, "ms", "That may be so. Null: no duration."),
        "n_light_in_support": (_N, "observations", ("Light readings at a moment that the "
                               "other sensors support. Null: no light with another "
                               "sensor.")),
        "n_observed_together": (_I, "windows", ("With evidence that they recorded at "
                                "one moment. A shared bin is none.")),
        "n_shared_bins_only": (_I, "windows", "All recorded in one bin and no more."),
        "n_different_times": (_I, "windows", "Never at one moment."),
        "reason": (_C, "-", "Why there is no bin to count. Null: there is."),
    },
    "joint_retention": {
        **_LABEL,
        "window_kind": (_C, "-", "As in resolution."),
        "experiment_group": (_C, "-", "As in experiments. Null: published."),
        "variant": (_C, "-", "As in resolution."),
        **_COMBINATION,
        "eligibility_set": (_C, "-", "Choice of a measure and a rule for each sensor."),
        "decision": (_C, "-", "eligible, ineligible, unassessed, unavailable, failed."),
        "n_windows": (_I, "windows", "Windows, repeats included."),
        "n_total": (_I, "windows", "Denominator."),
        "n_participants": (_I, "persons", "Persons with one."),
    },
    "bin_changes": {
        **_LABEL,
        "bin_ms": (_I, "ms", "Width of a bin."),
        "bin_anchor": (_C, "-", "Anchor compared with the study's own."),
        "partial_bins": (_C, "-", "Treatment of cut bins compared with it."),
        **_COMBINATION,
        **_ESTIMATE,
    },
    "scales": {
        **_SCALE,
        "source": (_C, "-", ("published: windows of a reference study. computed: made of "
                   "its recordings for this comparison. missing: see reason.")),
        "study_label": (_C, "-", "That study. Null: missing."),
        "gps_workflow": (_C, "-", "As in references. Null: no GPS, or missing."),
        "n_participants": (_I, "persons", "With a window."),
        "n_participants_requested": (_I, "persons", "Of the study. Denominator."),
        "n_enrollments": (_I, "enrollments", "With a window."),
        "n_enrollments_requested": (_I, "enrollments", "Of the study. Denominator."),
        "n_windows": (_I, "windows", ("Different windows without common time. In "
                      "same_time: those compared for one sensor at least.")),
        "n_other_windows": (_I, "windows", ("Of the study, left out: cut, with gaps, not "
                            "in the analysis, or of another length.")),
        "n_overlapping_windows": (_I, "windows", ("Of this length, left out: they share "
                                  "time with a window that is counted.")),
        "elapsed_ms": (_I, "ms", "Time of the windows. Every moment counts once."),
        "requested_ms": (_I, "ms", "Time of all enrollments. Denominator."),
        "n_clock_hours": (_I, "clock hours", ("Local clock hours in which any of this "
                          "time lies, each once for a person.")),
        "reason": (_C, "-", "Why there is no window. Null: there is."),
        "required_input": (_C, "-", "What would give one. Null: as reason."),
    },
    "scale_comparisons": {
        "comparison": (_C, "-", ("Lengths that are compared at once. all_six_lengths, "
                       "minutes_to_day and hour_day_week have several, the others are "
                       "pairs with 1_day. None stands for another.")),
        "members": (_C, "-", "Its lengths, joined by +."),
        "scale": (_C, "-", "One of them."),
        **_COMBINATION,
        "study_label": (_C, "-", "Study of its windows. Null: there is none."),
        "state": (_C, "-", ("available: every length has windows over the same time. "
                  "unavailable: see reason.")),
        "reason": (_C, "-", ("Why nothing is compared, of several reasons the most common "
                   "among enrollments. Null: something is.")),
        "n_participants_requested": (_I, "persons", "Of that study. Denominator."),
        "n_participants": (_I, "persons", "Compared."),
        "n_enrollments_requested": (_I, "enrollments", "Of that study. Denominator."),
        "n_enrollments": (_I, "enrollments", "Compared."),
        "n_windows_requested": (_I, "windows", "Of this length. Denominator."),
        "n_windows": (_I, "windows", "Compared."),
        "requested_ms": (_I, "ms", "Time of the windows of this length."),
        "elapsed_ms": (_I, "ms", ("Time of the windows compared, whether observed or "
                       "not. It is the same at every length of the comparison.")),
        "n_observations": (_N, "observations", ("Admitted in that time. Null: several "
                           "sensors, or nothing is compared.")),
        "supported_ms": (_N, "ms", ("Of that time, supported by the sensor's rule. Null: "
                         "as n_observations, or the sensor supports no duration.")),
        "enrollments_left_out": (_C, "-", ("reason:enrollments, joined by |. "
                                 "Null: none is.")),
        "windows_left_out": (_C, "-", "reason:windows, joined by |. Null: none is."),
    },
    "scale_recordings": {
        "comparison": (_C, "-", "Comparison, a row of scale_comparisons."),
        **_STREAM,
        "scale": (_C, "-", "Length."),
        "study_label": (_C, "-", "Study of its windows."),
        "compared_with": (_C, "-", ("Study of the windows of 1 day, whose recordings the "
                          "others are held against.")),
        "state": (_C, "-", ("same_recording: every enrollment has a proof, and the same "
                  "rows. different_versions: at least one has other rows that count "
                  "in that time. not_proven: the study does not say for at least one what it "
                  "read. nothing_to_compare: no enrollment has common time.")),
        "n_enrollments": (_I, "enrollments", "With common time. Denominator."),
        "n_other_version": (_I, "enrollments", ("Of these, with time in it that holds an "
                            "hour of which the two studies read different rows, or that "
                            "such an hour may reach.")),
        "n_without_proof": (_I, "enrollments", "Of these, without a usable fingerprint."),
        "problem": (_C, "-", "Why the whole study has none. Null: it has."),
    },
    "scale_features": {
        **_SCALE,
        "study_label": (_C, "-", "Study of the windows."),
        **_STREAM,
        "measure_id": (_C, "-", "Measure as its sensor defines it at this length."),
        "n_windows_asked": (_I, "windows", ("Windows of the population; in same_time, "
                            "those compared for this sensor. Denominator.")),
        "n_windows_with_value": (_I, "windows", "Of these, with a value."),
        "why_without_value": (_C, "-", ("Most common reason among the others. Null: "
                              "every window has a value.")),
        "n_enrollments": (_I, "enrollments", "With a value in the estimate."),
        "compared_ms": (_N, "ms", ("Time of the windows that the estimate rests on. It is "
                        "the same at every length. Null: not same_time.")),
        "not_compared_ms": (_C, "-", ("Other time of the comparison, as reason:ms joined "
                            "by |. It is left out at every length at once. Null: none, "
                            "or not same_time.")),
        **_ESTIMATE,
    },
    "scale_occupancy": {
        **_SCALE,
        "study_label": (_C, "-", "Study of the windows."),
        **_BINS,
        **_COMBINATION,
        "n_participants": (_I, "persons", "Persons with a window."),
        "n_windows": (_I, "windows", "Windows without common time."),
        "n_bins": (_I, "bins", "Bins asked for. Denominator."),
        "n_occupied": (_I, "bins", "Every sensor has a reading in it."),
        "n_unknown": (_I, "bins", "That may be so."),
        "occupied_fraction": (_F, "ratio", ("n_occupied / (n_bins - n_unknown). Null: "
                              "none is known.")),
        "participant_mean": (_F, "ratio", "Mean of that over persons. Null: nobody."),
        "member_ms": (_I, "ms", "Time asked for. Every moment counts once."),
        "supported_ms": (_N, "ms", ("Every sensor supports it at once. Null: a sensor "
                         "supports no duration.")),
        "support_unknown_ms": (_N, "ms", "That may be so. Null: no duration."),
        "n_light_in_support": (_N, "observations", "As in resolution. Null: as there."),
        "n_observed_together": (_I, "windows", "As in resolution."),
        "n_shared_bins_only": (_I, "windows", "As in resolution."),
        "n_different_times": (_I, "windows", "As in resolution."),
        "reason": (_C, "-", "Why there is no bin to count. Null: there is."),
    },
    "measure_availability": {
        **_LABEL,
        "window_kind": (_C, "-", "As in resolution."),
        **_STREAM,
        "measure_id": (_C, "-", "Measure."),
        "status": (_C, "-", "available, unavailable or failed."),
        "reason": (_C, "-", "Why, in the study's words. Null: available."),
        "n_windows": (_I, "windows", "Windows with this answer."),
        "n_participants": (_I, "persons", "Persons with one."),
    },
    "status": {
        **_OWNER,
        "processing_state": (_C, "-", "complete or failed."),
        "n_experiments": (_I, "experiments", "Asked for in this enrollment."),
        "n_reused": (_I, "experiments", "Saved before."),
        "n_computed": (_I, "experiments", "Computed now."),
        "n_not_identifiable": (_I, "experiments", ("That the recordings give no basis "
                               "for, such as an active hour where none is known.")),
        "reasons": (_C, "-", "Why these are not. Null: none."),
        "control": (_C, "-", ("same: computing without loss gave the published tables. "
                    "not_run: no experiment was asked for.")),
        "n_files_opened": (_I, "files", "Source files opened."),
        "stop_reason": (_C, "-", "Step that did not fit in memory. Null: none."),
        "error_type": (_C, "-", "What failed. Null: nothing did."),
        "error": (_C, "-", "Its text, when that names nobody. Null: as error_type."),
    },
    # Saved for each enrollment and experiment, and not published.
    "outcome_windows": {
        **_OWNER,
        **_EXPERIMENT,
        **_WINDOW,
        **_STREAM,
        "evidence_state": (_C, "-", "State of the sensor."),
        "evidence_reason": (_C, "-", "Why it is not complete. Null: it is."),
        "removed_ms": (_I, "ms", "Taken away."),
        **_EVIDENCE,
    },
    "outcome_measures": {
        **_OWNER,
        **_EXPERIMENT,
        **_WINDOW,
        **_MEASURE,
        "unit": (_C, "-", "Unit. Null: no such measure."),
        "value": (_F, "unit", "Null: see reason."),
        "n_base": (_N, "-", "What it rests on. Null: not given."),
        "reason": (_C, "-", "Null: there is a value."),
    },
    "outcome_rules": {
        **_OWNER,
        **_EXPERIMENT,
        **_WINDOW,
        **_MEASURE,
        "rule_set": (_C, "-", "Rule set. Null: no rule."),
        "decision": (_C, "-", "Of the shipped logic."),
        "reason": (_C, "-", "Its reason."),
        "n_epochs_passed": (_N, "epochs", "That pass the rule. Null: no epochs."),
        "n_epochs_expected": (_N, "epochs", "Of the whole window. Null: no epochs."),
        "epoch_coverage": (_F, "ratio", ("n_epochs_passed / n_epochs_expected. Null: no "
                           "epochs.")),
        "value": (_F, "unit", "Mean over these epochs. Null: none."),
    },
    "outcome_joint": {
        **_OWNER,
        **_EXPERIMENT,
        **_WINDOW,
        **_BINS,
        **_COMBINATION,
        "n_bins": (_I, "bins", "Asked for."),
        "n_occupied": (_I, "bins", "By every sensor."),
        "n_unknown": (_I, "bins", "That may be so."),
        "member_ms": (_I, "ms", "Time asked for."),
        "supported_ms": (_N, "ms", "At once. Null: no duration."),
        "support_unknown_ms": (_N, "ms", "Null: no duration."),
        "n_light_in_support": (_N, "observations", "Null: not counted."),
        "state": (_C, "-", "Of co_observation."),
        "basis": (_C, "-", "Null: as there."),
        "decisions": (_C, "-", "set:decision joined by |. Null: no set."),
    },
}  # fmt: skip
_INTERNAL = tuple(name for name in TABLES if name.startswith("outcome_"))
PUBLISHED = tuple(name for name in TABLES if name not in _INTERNAL)


def dictionary() -> str:
    """The field dictionary as Markdown."""
    out = [
        "# Fields of the validation tables",
        "",
        (
            f"Schema {SCHEMA_VERSION}. Written from `validation/tables.py`. Times are "
            "UTC milliseconds, intervals half-open. A column is never null unless its "
            "text says when."
        ),
    ]
    for name in PUBLISHED:
        out += ["", f"## {name}", ""]
        if version_of(name) != SCHEMA_VERSION:
            out += [f"Schema {version_of(name)}.", ""]
        out += ["| Column | Type | Unit | Meaning |"]
        out.append("|---|---|---|---|")
        for column, (dtype, unit, text) in TABLES[name].items():
            text = text.replace("|", "\\|")
            out.append(f"| `{column}` | {dtype} | {unit} | {text} |")
    return "\n".join(out) + "\n"


def version_of(name: str | None) -> str:
    """The version of one table."""
    return SCALE_VERSION if name in _OF_SCALES else SCHEMA_VERSION


def conform(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """The table with the columns, order and dtypes of :data:`TABLES`, checked.

    Raises:
        ValueError: A column is missing or unknown, or null where it never may be.
    """
    fields = TABLES[name]
    if set(df.columns) != set(fields):
        odd = sorted(set(df.columns) ^ set(fields))
        raise ValueError(f"{name} lacks or does not know the columns {odd}")
    free = set(nullable(fields))
    out = {}
    for column, dtype in dtypes(fields).items():
        series = df[column]
        if dtype == _C:
            series = series.astype(object).where(series.notna(), None)
        elif dtype in (_N, _F, _M) and series.dtype == object:
            values = [pd.NA if pd.isna(v) else v for v in series]
            series = pd.Series(values, index=series.index)
            if dtype == _F:
                series = series.astype("Float64")
        series = series.astype(dtype)
        if column not in free and series.isna().any():
            raise ValueError(f"{name}.{column} holds nulls and may not.")
        if dtype == _F and np.isinf(series.to_numpy(np.float64)).any():
            raise ValueError(f"{name}.{column} holds an infinite number.")
        out[column] = series
    return pd.DataFrame(out, index=df.index).reset_index(drop=True)


def table_of(rows: Iterable[Mapping[str, Any]] | pd.DataFrame, name: str):
    """A table from rows; without a row, the empty table."""
    if not isinstance(rows, pd.DataFrame):
        rows = list(rows)
        rows = pd.DataFrame(rows, columns=None if rows else list(TABLES[name]))
    return conform(rows, name)


def write_parts(
    parts: Iterable[pd.DataFrame], path: Path, name: str, metadata: Mapping[str, Any]
) -> int:
    """Writes one table from parts, holding one at a time. Returns its rows."""
    writer, n_rows = None, 0
    footer = {**metadata, "table": name, "schema_version": version_of(name)}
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
                words = pa.dictionary(pa.int32(), pa.string())
                common = pa.schema(
                    [
                        f.with_type(words) if pa.types.is_dictionary(f.type) else f
                        for f in table.schema
                    ],
                    metadata={**(table.schema.metadata or {}), METADATA_KEY: text},
                )
                writer = pq.ParquetWriter(path, common, compression="zstd")
            writer.write_table(table.cast(common))
            n_rows += len(part)
    finally:
        if writer is not None:
            writer.close()
    return n_rows


def footer_of(metadata: Mapping[bytes, bytes] | None) -> dict:
    return json.loads((metadata or {}).get(METADATA_KEY, b"{}"))


def read_table(path: str | Path, columns=None) -> tuple[pd.DataFrame, dict]:
    """Reads a table, or some of its columns, and its footer.

    Raises:
        ValueError: The file is no table of this workflow, or of another version.
    """
    table = pq.read_table(path, columns=columns)
    footer = footer_of(table.schema.metadata)
    expected = version_of(footer.get("table"))
    if footer.get("schema_version") != expected:
        raise ValueError(
            f"{Path(path).name} is no validation table of schema {expected}."
        )
    df = table.to_pandas()
    return (conform(df, footer["table"]) if columns is None else df), footer


class OutcomeStore(CheckedProductStore):
    """Saved outcomes of the experiments. They hold no reading and no coordinate."""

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
        return ("study_label", "study_id", "participant_id", "enrollment_id")
