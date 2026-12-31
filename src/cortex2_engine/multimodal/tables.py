"""Tables of a multimodal run: every column with its type, unit and null rule.

``docs/multimodal/field_dictionary.md`` is written from :data:`TABLES` by :func:`dictionary`.
A column may be null only where its text says ``Null:``. A count that is null is
unknown; a zero was counted.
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
from cortex2_engine.io.recordings import RECORDING_VERSION
from cortex2_engine.quality.common_fields import dtypes, nullable

SCHEMA_VERSION = "2.0"
#: Tables whose figures changed after that. Those made before are not read.
LATER_VERSIONS = {
    "time_profile": "2.1",
    "cohort_summary": "2.1",
    "recordings": RECORDING_VERSION,
}
CODE_VERSION = "2.0"
METADATA_KEY = b"cortex2_multimodal"
#: Memory of one table row while it is read or written.
BYTES_PER_TABLE_ROW = 1600

_C, _I, _N, _F, _B, _M = "category", "int64", "Int64", "float64", "bool", "boolean"

_UNIT = {
    "study_id": (_C, "-", "Study."),
    "participant_id": (_C, "-", "Person."),
    "enrollment_id": (_C, "-", "Enrollment of the person."),
}
_WINDOW = {
    **_UNIT,
    "window_id": (_C, "-", "Window, as the study names it. Unique in an enrollment."),
    "window_key": (_C, "-", "Names owner, bounds and members of the window."),
}
_COMBINATION = {
    "combination": (_C, "-", ("Sensors joined by +, in the order gps, accelerometer, "
                    "ambient_light. A single sensor is a combination too.")),
    "n_sensors": (_I, "sensors", "Sensors in it."),
}  # fmt: skip
_SOURCE = {
    "stream": (_C, "-", "Sensor."),
    "source_participant_id": (_C, "-", "Source. Null: several, or none."),
    "device_id": (_C, "-", "Device in the source. Null: not told apart, or several."),
}

TABLES: dict[str, dict[str, tuple[str, str, str]]] = {
    "enrollments": {
        **_UNIT,
        "start_ms": (_I, "ms", "Start in UTC, included."),
        "end_ms": (_I, "ms", "End in UTC, excluded."),
    },
    "source_links": {
        **_UNIT,
        "stream": (_C, "-", "Sensor."),
        "source_platform": (_C, "-", "Platform of the source."),
        "source_participant_id": (_C, "-", "Source."),
        "start_ms": (_I, "ms", "Start of the link inside the enrollment, UTC."),
        "end_ms": (_I, "ms", "Its end, excluded."),
        "covers_enrollment": (_B, "-", "The link holds for the whole enrollment."),
        "evidence": (_C, "-", "How the link was verified, as the study wrote it."),
        "phone_platform": (_C, "-", "As the study wrote it. Null: not given."),
        "cadence": (_C, "-", "As the study wrote it. Null: not given."),
        "episode_id": (_C, "-", "The time this source is read for."),
        "source_state": (_C, "-", ("readable, partly_readable, source_unreadable, "
                         "source_empty, no_source_file or failed.")),
        "error_type": (_C, "-", "What failed. Null: nothing did."),
        "declared_start_ms": (_N, "ms", "Declared start. Null: none."),
        "declared_end_ms": (_N, "ms", "Declared end. Null: none."),
        "n_devices": (_N, "devices", "Devices with a row. Null: not read."),
        "n_observations": (_N, "observations",
                           "Admitted observations of the link's time. Null: not read."),
        "supported_ms": (_N, "ms", ("Supported time of all devices, each on its own. "
                         "Null: not read, or the sensor supports no duration.")),
    },
    "windows": {
        **_WINDOW,
        "window_kind": (_C, "-", "daily, weekly or supplied."),
        "timezone": (_C, "-", "Zone of the days."),
        "day_start": (_C, "-", "Local time at which a day starts."),
        "local_date": (_C, "-", "Day, or day of the assessment. Null: supplied."),
        "start_ms": (_I, "ms", "Outer start in UTC, included."),
        "end_ms": (_I, "ms", "Outer end in UTC, excluded."),
        "nominal_ms": (_I, "ms", "Time between the outer bounds."),
        "member_ms": (_I, "ms", ("Time the window asks for: the sum of its members. "
                      "Denominator of every duration.")),
        "n_parts": (_I, "intervals", "Members of the window."),
        "is_partial": (_B, "-", "The members are less than the outer bounds."),
        "is_included": (_B, "-", "Joint figures are made for it."),
        "exclusion_reason": (_C, "-", "Why none are. Null: they are."),
    },
    "window_parts": {
        "window_key": (_C, "-", "Window."),
        "part": (_I, "-", "Number of the interval, from 0."),
        "start_ms": (_I, "ms", "Start in UTC, included."),
        "end_ms": (_I, "ms", "End in UTC, excluded."),
    },
    "sensor_windows": {
        **_WINDOW,
        **_SOURCE,
        "scope": (_C, "-", ("device: one device of one source. combined: the sensor "
                  "under the device policy, one row for every included window and sensor.")),
        "evidence_state": (_C, "-", ("observed: there is an observation. "
                           "supported_only: there is none, and observations around the "
                           "window support time in it. absent: known to have neither. "
                           "insufficient_evidence, unavailable or failed: not known.")),
        "reason": (_C, "-", "Why there is no full evidence. Null: there is."),
        "n_sources": (_I, "sources", "Sources with a link that meets the window."),
        "n_devices": (_I, "devices", ("Devices with an observation or supported time in "
                      "the window.")),
        "member_ms": (_I, "ms", "Time asked for."),
        "linked_ms": (_I, "ms", "Of it, inside a verified link."),
        "known_ms": (_I, "ms", ("Of it, where the source was read and is not declared "
                     "absent, so that no observation means none was recorded.")),
        "n_observations": (_N, "observations",
                           "Admitted observations. Null: nothing was read."),
        "n_outside_declared": (_N, "observations", ("Of these, at times at which the "
                               "source is declared absent. Null: as above.")),
        "contradicts_declaration": (_B, "-", ("There are such observations. They are "
                                    "kept and counted.")),
        "supported_ms": (_N, "ms", ("Time the sensor's own rule supports, also between "
                         "observations that lie outside the window. Null: the "
                         "sensor supports no duration, or nothing was read.")),
        "support_unknown_ms": (_N, "ms", ("Time that may have been supported. Null: "
                               "the sensor supports no duration.")),
        "supported_fraction": (_F, "ratio", ("supported_ms / member_ms. "
                               "Null: supported_ms is null, or some time is unknown.")),
    },
    "sensor_features": {
        **_WINDOW,
        **_SOURCE,
        "measure_id": (_C, "-", "Measure as its sensor names it."),
        "unit": (_C, "-", "Unit of the value. Null: the sensor has no such measure."),
        "value": (_F, "unit", "Value over exactly the members. Null: see reason."),
        "n_base": (_N, "-", ("What the value rests on: epochs for the accelerometer, "
                   "readings for light. Null: the sensor gives none.")),
        "feature_status": (_C, "-", "available, unavailable or failed."),
        "reason": (_C, "-", "Why there is no value. Null: there is one."),
        "definition": (_C, "-", "Profile and version that define the measure."),
        "n_parts_joined": (_I, "intervals", "Members whose counts were added."),
    },
    "sensor_eligibility": {
        **_WINDOW,
        **_SOURCE,
        "measure_id": (_C, "-", "Measure."),
        "rule_set": (_C, "-", "Existing rule set. Null: no rule covers the measure."),
        "rule_version": (_C, "-", "Its version. Null: as rule_set."),
        "rule_status": (_C, "-", "study_rule or candidate. Null: as rule_set."),
        "decision": (_C, "-", "eligible, ineligible, unassessed, unavailable, failed."),
        "reason": (_C, "-", "Why, in the sensor's own words."),
    },
    "joint_occupancy": {
        **_WINDOW,
        **_COMBINATION,
        "bin_ms": (_I, "ms", "Width of a bin."),
        "bin_anchor": (_C, "-", "Where bin 0 starts: window_start or utc_epoch."),
        "partial_bins": (_C, "-", ("exclude: only bins wholly asked for. clip: cut bins "
                         "count with the part inside.")),
        "n_bins": (_I, "bins", "Bins asked for. Denominator."),
        "n_occupied": (_I, "bins", ("Bins in which every sensor of the combination has "
                       "an admitted observation. Numerator.")),
        "n_not_occupied": (_I, "bins", ("Bins that at least one sensor is known not to "
                           "have an observation in.")),
        "n_unknown": (_I, "bins", "The other bins."),
        "occupied_fraction": (_F, "ratio", ("n_occupied / n_bins. Null: a bin is "
                              "unknown, or there is none.")),
        "occupied_fraction_of_known": (_F, "ratio", ("n_occupied / (n_bins - "
                                       "n_unknown). Null: no bin is known.")),
        "reason": (_C, "-", "Why nothing was counted. Null: it was."),
    },
    "bin_patterns": {
        **_WINDOW,
        "bin_ms": (_I, "ms", "Width of a bin."),
        "gps": (_C, "-", "occupied, empty or unknown."),
        "accelerometer": (_C, "-", "occupied, empty or unknown."),
        "ambient_light": (_C, "-", "occupied, empty or unknown."),
        "n_bins": (_I, "bins", ("Bins with this pattern. They add up to n_bins of "
                   "joint_occupancy.")),
    },
    "joint_support": {
        **_WINDOW,
        **_COMBINATION,
        "member_ms": (_I, "ms", "Time asked for. Denominator."),
        "supported_ms": (_N, "ms", ("Time that every sensor of the combination "
                         "supports at once. Null: see reason.")),
        "unknown_ms": (_N, "ms", ("Time that may be so: no sensor is known to be "
                       "without. Null: see reason.")),
        "not_supported_ms": (_N, "ms", ("The rest: a sensor is known to be without. "
                             "Null: see reason.")),
        "supported_fraction": (_F, "ratio", ("supported_ms / member_ms. "
                               "Null: some time is unknown, or see reason.")),
        "supported_fraction_of_known": (_F, "ratio", ("supported_ms / (member_ms - "
                                        "unknown_ms). Null: none is known.")),
        "union_ms": (_N, "ms", ("Time that at least one of them supports. Null: see "
                     "reason.")),
        "shared_fraction_of_union": (_F, "ratio", ("supported_ms / union_ms. Null: no "
                                     "sensor supports any time, or see reason.")),
        "reason": (_C, "-", "Why there is no duration. Null: there is one."),
    },
    "light_in_support": {
        **_WINDOW,
        "gps_accelerometer_supported_ms": (_N, "ms", ("Time that both support. "
                                           "Null: see reason.")),
        "n_light_observations": (_N, "observations",
                                 "Light readings in the window. Null: see reason."),
        "n_light_in_support": (_N, "observations", ("Of these, at a moment that both "
                               "support. A count and never a duration. Null: see "
                               "reason.")),
        "is_lower_bound": (_B, "-", ("Some time of a sensor is unknown, so there may be "
                           "more.")),
        "reason": (_C, "-", "Why nothing was counted. Null: it was."),
    },
    "joint_eligibility": {
        **_WINDOW,
        "eligibility_set": (_C, "-", ("Named choice of a measure and a rule for each "
                            "sensor.")),
        **_COMBINATION,
        "decision": (_C, "-", ("eligible: every sensor is. Else the first that applies "
                     "of ineligible, failed, unavailable, unassessed.")),
        "reasons": (_C, "-", "sensor:decision:reason of every sensor, joined by |."),
    },
    "co_observation": {
        **_WINDOW,
        **_COMBINATION,
        "pattern": (_C, "-", "sensor:evidence_state of every sensor, joined by |."),
        "state": (_C, "-", ("One word for the window: observed_together, "
                  "different_times, some_absent, all_absent, insufficient_evidence, "
                  "source_unavailable or processing_failed. A single sensor "
                  "has observed or supported_only instead of observed_together, and "
                  "absent instead of all_absent.")),
        "basis": (_C, "-", ("What the word rests on. shared_support: a moment that all "
                  "support. light_in_support: a light reading at a moment that all "
                  "others support. separate_times: the times in which each can have "
                  "recorded have no moment in common. shared_bins_only: all recorded in "
                  "one bin, which does not say when. no_decisive_evidence: nor that. "
                  "Null: pattern says why.")),
        "shared_supported_ms": (_N, "ms", ("supported_ms of joint_support. Null: the "
                                "combination has light, which has no duration.")),
        "n_light_in_support": (_N, "observations", ("Light readings at a moment that all "
                               "other sensors of the combination support. Null: no "
                               "light with another sensor in it, a sensor without "
                               "evidence, or not asked for.")),
        "narrowest_shared_bin_ms": (_N, "ms", ("Narrowest bin that all of them occupy. "
                                    "Null: no assessed bin is.")),
        "n_observed": (_I, "sensors", "Sensors with an observation."),
        "n_supported_only": (_I, "sensors", ("Sensors without one that support time in "
                             "the window.")),
        "n_absent": (_I, "sensors", "Sensors known to have neither in the window."),
        "n_unknown": (_I, "sensors", "The other sensors. These four add up to n_sensors."),
        "n_unavailable": (_I, "sensors", "Of these, without a source to read."),
        "n_failed": (_I, "sensors", "Of these, whose processing failed."),
        "n_ineligible_sets": (_I, "sets", ("Eligibility sets that this combination "
                              "fails. Failing a rule is no missingness.")),
    },
    "time_profile": {
        **_UNIT,
        "population": (_C, "-", "requested, or eligible:<set>."),
        "dimension": (_C, "-", "all, study_day, local_hour or weekday."),
        "level": (_C, "-", "Value of it."),
        **_COMBINATION,
        "n_hours": (_I, "clock hours", ("Local clock hours of which the population asks "
                    "for any time. Each counts once, however many windows cut or hold "
                    "it. The hour repeated in autumn is two. Denominator.")),
        "n_hours_occupied": (_I, "clock hours", ("Of these, with an observation of "
                             "every sensor somewhere in the time asked for.")),
        "n_hours_unknown": (_I, "clock hours", "Of these, that may be so."),
        "requested_ms": (_I, "ms", "Time asked for, each moment once."),
        "supported_ms": (_N, "ms", "Every sensor supports it. Null: no duration."),
        "unknown_ms": (_N, "ms", ("That may be so, also where only windows with "
                       "several devices cover it, under devices: single. "
                       "Null: no duration.")),
    },
    "cohort_summary": {
        "population": (_C, "-", "requested, or eligible:<set>."),
        "grouping": (_C, "-", ("all, participant, study_day, local_hour, weekday, "
                     "phone_platform or cadence.")),
        "level": (_C, "-", "Value of it."),
        **_COMBINATION,
        "measure": (_C, "-", "occupied_hours or supported_time."),
        "unit": (_C, "-", "Unit of numerator, denominator and unknown."),
        "n_participants": (_I, "persons", "Persons with time in the group."),
        "n_enrollments": (_I, "enrollments", "Their enrollments."),
        "numerator": (_N, "unit", "Shared, over all of them. Null: no duration."),
        "denominator": (_I, "unit", "Asked for, each hour or moment once."),
        "unknown": (_N, "unit", "That may be shared. Null: no duration."),
        "pooled_fraction": (_F, "ratio", ("numerator / (denominator - unknown). A "
                            "person counts by known time. Null: none is known.")),
        "participant_mean": (_F, "ratio", ("Mean over persons of that fraction. Every "
                             "person counts once. Null: nobody has known time.")),
        "n_in_participant_mean": (_I, "persons", "Persons in it."),
    },
    "cohort_accounting": {
        "unit": (_C, "-", "participants, enrollments, windows or bins."),
        "scope": (_C, "-", "What is asked of the unit."),
        "category": (_C, "-", "Answer."),
        "reason": (_C, "-", "Why. Null: none is needed."),
        "n": (_I, "unit", "Units with the answer."),
        "n_total": (_I, "unit", "Units asked. The n of a scope add up to it."),
    },
    "status": {
        **_UNIT,
        "processing_state": (_C, "-", "complete or failed."),
        "failed_sensors": (_C, "-", "Sensors that failed, joined by +. Null: none."),
        "n_windows": (_I, "windows", "Requested windows."),
        "n_files_opened": (_I, "files", ("Source files opened, a file read twice "
                           "counted twice.")),
        "stages": (_C, "-", "stage:computed or reused, joined by |."),
        "stop_reason": (_C, "-", "Step that did not fit in memory. Null: none."),
        "error_type": (_C, "-", "What failed. Null: nothing did."),
        "error": (_C, "-", "Its text, when that names nobody. Null: as error_type."),
    },
    "recordings": {
        **_UNIT,
        "stream": (_C, "-", "Sensor."),
        "source_participant_id": (_C, "-", "Source."),
        "scope": (_C, "-", ("source: all that was read of the source for this link. "
                  "hour: a UTC hour of it. An hour without a row is not in the table: "
                  "the study was given none.")),
        "start_ms": (_I, "ms", "Start of the link or hour in UTC, included."),
        "end_ms": (_I, "ms", ("Its end, excluded. An hour that the link cuts has the part "
                   "inside.")),
        "n_rows": (_I, "rows", ("Rows that the study was given, before any was refused "
                   "or left out.")),
        "fingerprint": (_C, "-", ("SHA-256 of these rows: times, values, device and "
                        "order. Of a source: of its hours. It has no name, place or time "
                        "of a file.")),
        "unit": (_C, "-", ("Accelerometer, scope source: the unit in which all of its days "
                 "were read. Null: several, one is not known, or no measure was asked "
                 "for. Null for other rows and sensors.")),
    },
    # Saved between stages and not published.
    "recording": {
        "study_id": _UNIT["study_id"],
        "participant_id": _UNIT["participant_id"],
        "episode_id": (_C, "-", "Time the source is read for."),
        "start_ms": (_I, "ms", "Start of the hour."),
        "end_ms": (_I, "ms", "Its end, excluded."),
        "n_rows": (_I, "rows", "Rows in it."),
        "fingerprint": (_C, "-", "Of these rows."),
    },
    "support_runs": {
        "study_id": _UNIT["study_id"],
        "participant_id": _UNIT["participant_id"],
        "episode_id": (_C, "-", "Time the source is read for."),
        "device_id": (_C, "-", "Device."),
        "start_ms": (_I, "ms", "Start of supported time."),
        "end_ms": (_I, "ms", "Its end, excluded."),
    },
    "device_totals": {
        "study_id": _UNIT["study_id"],
        "participant_id": _UNIT["participant_id"],
        "episode_id": (_C, "-", "Time the source is read for."),
        "device_id": (_C, "-", "Device."),
        "n_observations": (_I, "observations", "Admitted observations."),
        "supported_ms": (_I, "ms", "Supported time; 0 for points."),
    },
    "counts": {
        "study_id": _UNIT["study_id"],
        "participant_id": _UNIT["participant_id"],
        "episode_id": (_C, "-", "Time the source is read for."),
        "device_id": (_C, "-", "Device."),
        "kind": (_C, "-", ("window, outside_declared, bin, hour, alone (in no supported "
                 "pair), or a count of light in the time of others: in_support, "
                 "in_reach, and both for gps and accelerometer alone.")),
        "window_key": (_C, "-", "Window. Null: an hour belongs to none."),
        "bin_ms": (_I, "ms", "Width of the bin; 0 for other kinds."),
        "number": (_I, "-", "Number of the bin, start of the hour, or 0."),
        "n": (_I, "observations", "Observations. Rows of zero are not written."),
    },
}  # fmt: skip
_INTERNAL = ("support_runs", "device_totals", "counts", "recording")
PUBLISHED = tuple(name for name in TABLES if name not in _INTERNAL)
#: Tables that the whole study has once, and those joined from the enrollments.
OF_STUDY = ("cohort_summary", "cohort_accounting", "status")
OF_UNIT = tuple(name for name in PUBLISHED if name not in OF_STUDY)


def dictionary() -> str:
    """The field dictionary as Markdown."""
    out = [
        "# Fields of the multimodal tables",
        "",
        (
            f"Schema {SCHEMA_VERSION}"
            + "".join(f", `{n}` {v}" for n, v in LATER_VERSIONS.items())
            + ". Written from `multimodal/tables.py`. Times are UTC milliseconds, "
            "intervals half-open. A column is never null unless its text says when."
        ),
    ]
    for name in PUBLISHED:
        out += ["", f"## {name}", "", "| Column | Type | Unit | Meaning |"]
        out.append("|---|---|---|---|")
        for column, (dtype, unit, text) in TABLES[name].items():
            text = text.replace("|", "\\|")
            out.append(f"| `{column}` | {dtype} | {unit} | {text} |")
    return "\n".join(out) + "\n"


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
            series = pd.Series(
                [pd.NA if pd.isna(v) else v for v in series], index=series.index
            )
            if dtype == _F:
                series = series.astype("Float64")
        series = series.astype(dtype)
        if column not in free and series.isna().any():
            raise ValueError(f"{name}.{column} holds nulls and may not.")
        out[column] = series
    return pd.DataFrame(out, index=df.index).reset_index(drop=True)


def table_of(rows: Iterable[Mapping[str, Any]], name: str) -> pd.DataFrame:
    """A table from rows; without a row, the empty table."""
    rows = list(rows)
    columns = None if rows else list(TABLES[name])
    return conform(pd.DataFrame(rows, columns=columns), name)


def version_of(name: str) -> str:
    """The version of one table."""
    return LATER_VERSIONS.get(name, SCHEMA_VERSION)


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
                # Word columns differ in width between parts: one type for all.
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


def read_table(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Reads a table and its footer.

    Raises:
        ValueError: The file is no table of this workflow, or of another version.
    """
    table = pq.read_table(path)
    meta = (table.schema.metadata or {}).get(METADATA_KEY)
    if meta is None:
        raise ValueError(f"{Path(path).name} is no multimodal table.")
    footer = json.loads(meta)
    expected = version_of(footer.get("table"))
    if footer.get("schema_version") != expected:
        raise ValueError(
            f"{Path(path).name} has multimodal schema {footer.get('schema_version')!r};"
            f" this version reads {expected!r} only. Run the study again."
        )
    return conform(table.to_pandas(), footer["table"]), footer


class MultimodalStore(CheckedProductStore):
    """Saved evidence of the sources. It holds no reading and no coordinate."""

    bytes_per_row = 200

    def write_table(self, table, path, name, footer) -> None:
        write_parts(iter([table]), path, name, footer)

    def read_table(self, path):
        return read_table(path)

    def schema_version(self, name: str) -> str:
        return SCHEMA_VERSION

    def code_version(self) -> str:
        return CODE_VERSION

    def owner_columns(self, name: str) -> tuple[str, ...]:
        names = ("study_id", "participant_id", "episode_id", "device_id")
        return tuple(n for n in names if n in TABLES[name])
