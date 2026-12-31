"""Schemas, footers and saved stages of the accelerometer study tables.

The study tables are derived summaries: counts, ten-second epoch values and
window values. They are checked with the package's ``tables.check_table`` and
written with the package's ``cortex2.acc`` footer and run stamp. Raw samples
and native arrays are never written.

The schemas live here, not in ``canonical/schemas.py``, so the shared schema
list stays as it is. :func:`study_schema` is the registry extension.

:class:`AccProductStore` is the shared ``io.checkpoints.CheckedProductStore``
with this module's way to write and read a table, so every saved table carries
its footer and is verified on reuse.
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

from cortex2_engine.accelerometer.features import AVAILABILITY, REASONS
from cortex2_engine.accelerometer.quality import MISSINGNESS_STATES
from cortex2_engine.accelerometer.sampling import INVALID_REASONS
from cortex2_engine.accelerometer.study.memory import BYTES_PER_TABLE_ROW
from cortex2_engine.accelerometer.tables import (
    METADATA_KEY,
    RUN_ID_ATTR,
    check_table,
)
from cortex2_engine.canonical.schemas import load_schema
from cortex2_engine.io.checkpoints import (
    CheckedProductStore,
    belongs_to,  # noqa: F401 - imported from here by callers
    words_of,  # noqa: F401
)
from cortex2_engine.quality.common_fields import (
    ACCOUNTING_FIELDS,
    CATEGORIES,
    PROCESSING_STATUSES,
    SOURCE_STATUSES,
    SUPPORT_STATES,
    WINDOW_FIELDS,
    dtypes,
    nullable,
)
from cortex2_engine.windows.intervals import (
    INTERVAL_CLASS_FIELDS,
    SUPPORT_STATUSES,
    TIMING_FIELDS,
)

STUDY_SCHEMA_VERSION = "2.2"
#: Part of every stage key. Increment when a study table changes for the same
#: inputs and settings.
STUDY_CODE_VERSION = "accs-3.2"
#: Folder under a study's output folder. Products of the retired 5 Hz grid are
#: in ``accelerometer/``; they are never read, reused or replaced from here.
OUTPUT_FOLDER = "accelerometer_observed"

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
    "valid_not_eligible",
    "only_unusable_observations",
    "no_observation",
    "not_processed",
    "no_source_file",
    "source_unreadable",
    "source_empty",
    "outside_declared_source",
    "outside_episode",
)
FEATURE_REASONS = (*REASONS, "no_delivered_pairs")
WINDOW_REASONS = (
    "no_available_epoch",
    "no_whole_epoch_in_window",
    "not_processed",
    *OBSERVATION_STATES[5:],
)
RULE_STATUSES = ("study_rule", "candidate")
RULE_RESULTS = ("passed", "failed", "unavailable", "unassessed")
ELIGIBILITY_REASONS = (
    "rule_passed",
    "partial_epoch",
    "rate_not_binned",
    "other_rate",
    "value_unavailable",
    "low_occupancy",
    "low_input_count",
    "low_pair_time",
)

_C, _I, _N, _F, _B = "category", "int64", "Int64", "float64", "bool"
_EPISODE = dict.fromkeys(EPISODE_KEYS, _C)
_DEVICE = dict.fromkeys(DEVICE_KEYS, _C)
_WINDOW = {
    **_DEVICE,
    "resolution": _C,
    "window_id": _C,
    "start_ms": _I,
    "end_ms": _I,
}


def _schema(name: str, columns: dict, nullable=(), allowed=None) -> dict:
    return {
        "name": f"acc_study_{name}",
        "version": STUDY_SCHEMA_VERSION,
        "required": columns,
        "optional": {},
        "nullable": list(nullable),
        "allowed": allowed or {},
    }


def _quality_epoch() -> dict:
    package = dict(load_schema("acc_quality_epoch")["required"])
    columns = {
        **_DEVICE,
        "block_index": "int32",
        "epoch_start_ms": package.pop("epoch_start_ms"),
        "window_ms": "int32",
        "other_rate": _B,
        **package,
        "state": _C,
        "n_slots_empty": "int32",
        "slot_occupancy": _F,
        "empty_onset": _B,
    }
    return _schema(
        "quality_epoch",
        columns,
        ["slot_occupancy"],
        {"state": list(MISSINGNESS_STATES)},
    )


def _schemas() -> dict[str, dict]:
    stage = ["computed", "reused", "partly_reused", "not_requested"]
    state_counts = {f"n_state_{s}": _N for s in MISSINGNESS_STATES}
    invalid = {f"n_invalid_{r}": _I for r in INVALID_REASONS}
    out = [
        _schema(
            "status",
            {
                **_EPISODE,
                "processing_state": _C,
                "source_state": _C,
                "n_devices": _N,
                "measures": _C,
                "raw_read": _B,
                "raw_read_reason": _C,
                "n_files_opened": _I,
                "n_screen_files_opened": _I,
                "stage_ingest": _C,
                "stage_quality": _C,
                "stage_features": _C,
                "stage_context": _C,
                "stage_windows": _C,
                "stage_eligibility": _C,
                "run_id": _C,
                "stop_reason": _C,
                "error_type": _C,
                "error": _C,
            },
            [
                "source_state",
                "n_devices",
                "run_id",
                "raw_read_reason",
                "stage_ingest",
                "stage_quality",
                "stage_features",
                "stage_context",
                "stage_windows",
                "stage_eligibility",
                "stop_reason",
                "error_type",
                "error",
            ],
            {
                "processing_state": ["complete", "failed"],
                "source_state": list(SOURCE_STATES),
                **{
                    f"stage_{s}": stage
                    for s in (
                        "ingest",
                        "quality",
                        "features",
                        "context",
                        "windows",
                        "eligibility",
                    )
                },
            },
        ),
        _schema(
            "integrity",
            {
                **_EPISODE,
                "source_state": _C,
                "episode_start_ms": _I,
                "episode_end_ms": _I,
                "n_files_source": _I,
                "n_files_readable": _I,
                "n_files_empty": _I,
                "n_files_unreadable": _I,
                "n_files_derived_non_axis": _I,
                "n_files_in_episode": _I,
                "n_files_opened": _I,
                "n_files_failed_on_read": _I,
                "rows_read": _I,
                "rows_without_time": _I,
                "rows_outside_episode": _I,
                "rows_delivered": _I,
                "rows_axis_unusable": _I,
                "device_column_present": _B,
                "n_rows_without_device": _I,
                "n_devices": _I,
                "n_unknown_sources": _I,
                "n_unknown_overlaps": _I,
                "n_unknown_duplicates": _I,
                "n_joins_withheld": _I,
                "boundary_status": _C,
                "boundary_known": _B,
                "source_start_ms": _N,
                "source_end_ms": _N,
            },
            ["source_start_ms", "source_end_ms"],
            {"source_state": list(SOURCE_STATES)},
        ),
        # What one read of the rows found. Facts about the listed files are
        # not here: they belong to the inventory and are taken from it anew.
        _schema(
            "reading",
            {
                **_EPISODE,
                "n_files_in_episode": _I,
                "n_files_opened": _I,
                "n_files_failed_on_read": _I,
                "rows_read": _I,
                "rows_without_time": _I,
                "rows_outside_episode": _I,
                "rows_delivered": _I,
                "rows_axis_unusable": _I,
                "device_column_present": _B,
                "n_rows_without_device": _I,
                "n_devices": _I,
                "n_unknown_sources": _I,
                "n_unknown_overlaps": _I,
                "n_unknown_duplicates": _I,
                "n_joins_withheld": _I,
            },
        ),
        _schema(
            "sampling",
            {
                **_DEVICE,
                "device_state": _C,
                "device_evidence": _C,
                "source_files": _C,
                "block_policy": _C,
                "unit_run_id": _C,
                "n_blocks": _I,
                "n_blocks_skipped": _I,
                "n_rows_delivered": _I,
                "n_rows_exact_replay_dropped": _I,
                "n_rows_isolated_skipped": _I,
                "n_rows_processed": _I,
                "n_rows_out_of_window": _I,
                "n_rows_invalid_timestamp": _I,
                "n_rows_in_window": _I,
                "n_exact_replay_rows": _I,
                "n_duplicate_time_rows": _I,
                "n_ms": _I,
                "n_native_valid": _I,
                "n_native_feature_eligible": _I,
                "n_multi_row_ms": _I,
                "n_same_ms_conflict": _I,
                **invalid,
                "n_ambiguous_zero": _I,
                "n_batch_ms": _I,
                "units_resolved": _C,
                "unit_sources": _C,
                "n_unit_days": _I,
                "n_unit_days_unknown": _I,
                "nominal_rates_hz": _C,
                "n_runs": _I,
                "n_segments": _I,
                "n_segments_other_rate": _I,
                "n_multi_source_tests_flagged": _I,
                "n_clock_backsteps": _I,
                "n_files_delivering": _I,
                "n_file_pairs_overlapping": _I,
                "files_chronological": _B,
                "n_backward_steps_in_files": _I,
                "n_cross_file_backsteps": _I,
            },
        ),
        _schema(
            "blocks",
            {
                **_DEVICE,
                "block_index": "int32",
                "block_state": _C,
                "window_start_ms": _N,
                "window_end_ms": _N,
                "window_source": _C,
                "n_rows": _I,
                "run_id": _C,
                "input_sha256": _C,
                "config_hash": _C,
                "code_version": _C,
                "quality_config_hash": _C,
                "units_resolved": _C,
                "rate_label": _C,
            },
            [
                "window_start_ms",
                "window_end_ms",
                "window_source",
                "run_id",
                "input_sha256",
                "config_hash",
                "code_version",
                "quality_config_hash",
                "units_resolved",
                "rate_label",
            ],
            {"block_state": ["processed", "isolated_skipped"]},
        ),
        _quality_epoch(),
        _schema(
            "feature_epoch",
            {
                **_DEVICE,
                "block_index": "int32",
                "epoch_start_ms": _I,
                "measure_id": _C,
                "feature_label": _C,
                "unit": _C,
                "value": _F,
                "availability": _C,
                "reason": _C,
                "n_used": "int32",
                "pair_ms": _N,
                "n_short_pairs": "Int32",
            },
            ["value", "reason", "pair_ms", "n_short_pairs"],
            {"availability": list(AVAILABILITY), "reason": list(FEATURE_REASONS)},
        ),
        _schema(
            "quality_window",
            {
                **_WINDOW,
                "nominal_start_ms": _I,
                "nominal_end_ms": _I,
                "window_ms": _I,
                "nominal_ms": _I,
                "is_clipped": _B,
                "local_date": _C,
                "expected_epochs": _F,
                "n_epochs_inside": _I,
                "n_epochs_straddling": _I,
                "n_epochs_processed": _N,
                **state_counts,
                "n_empty_onsets": _N,
                "n_slots_expected": _N,
                "n_slots_occupied": _N,
                "n_slots_empty": _N,
                "n_slot_collisions": _N,
                "slot_occupancy": _F,
                "n_supported_pairs": _N,
                "supported_pair_ms": _N,
                "n_native_rows": _N,
                "n_native_valid": _N,
                "n_native_invalid": _N,
                "processed_ms": _N,
                "source_available_ms": _N,
                "boundary_status": _C,
                "observation_state": _C,
            },
            [
                "local_date",
                "n_epochs_processed",
                *state_counts,
                "n_empty_onsets",
                "n_slots_expected",
                "n_slots_occupied",
                "n_slots_empty",
                "n_slot_collisions",
                "slot_occupancy",
                "n_supported_pairs",
                "supported_pair_ms",
                "n_native_rows",
                "n_native_valid",
                "n_native_invalid",
                "processed_ms",
                "source_available_ms",
            ],
            {"observation_state": list(OBSERVATION_STATES)},
        ),
        _schema(
            "feature_window",
            {
                **_WINDOW,
                "measure_id": _C,
                "unit": _C,
                "averaging": _C,
                "value": _F,
                "n_epochs_inside": _I,
                "n_epochs_available": _N,
                "n_used": _N,
                "pair_ms": _N,
                "reason": _C,
            },
            ["value", "n_epochs_available", "n_used", "pair_ms", "reason"],
            {"reason": list(WINDOW_REASONS)},
        ),
        _schema(
            "eligibility_epoch",
            {
                **_DEVICE,
                "epoch_start_ms": _I,
                "profile": _C,
                "rule_version": _C,
                "rule_status": _C,
                "target": _C,
                "is_computable": _B,
                "rule_result": _C,
                "is_eligible": "boolean",
                "reason": _C,
            },
            ["is_eligible"],
            {
                "reason": list(ELIGIBILITY_REASONS),
                "rule_status": list(RULE_STATUSES),
                "rule_result": list(RULE_RESULTS),
            },
        ),
        _schema(
            "eligibility_window",
            {
                **_WINDOW,
                "profile": _C,
                "rule_version": _C,
                "rule_status": _C,
                "target": _C,
                "measure_id": _C,
                "unit": _C,
                "expected_epochs": _F,
                "n_epochs_passed": _N,
                "epoch_coverage": _F,
                "value": _F,
                "rule_result": _C,
                "is_eligible": "boolean",
                "reason": _C,
            },
            ["n_epochs_passed", "epoch_coverage", "value", "is_eligible"],
            {
                "rule_status": list(RULE_STATUSES),
                "rule_result": list(RULE_RESULTS),
            },
        ),
        _schema(
            "context_day",
            {
                **_DEVICE,
                "day_start_ms": _I,
                "window_ms": _I,
                "observed_ms": _N,
                "inactive_duration_ms": _N,
                "total_low_ms": _N,
                "bout_count": _N,
                "screen_off_observed_ms": _N,
                "screen_off_inactive_duration_ms": _N,
                "screen_off_total_low_ms": _N,
                "screen_off_bout_count": _N,
                "screen_state": _C,
                "screen_policy": _C,
                "max_screen_gap_ms": _N,
                "threshold_g_s": _F,
            },
            [
                "observed_ms",
                "inactive_duration_ms",
                "total_low_ms",
                "bout_count",
                "screen_off_observed_ms",
                "screen_off_inactive_duration_ms",
                "screen_off_total_low_ms",
                "screen_off_bout_count",
                "max_screen_gap_ms",
            ],
        ),
        _schema(
            "context_state",
            {
                **_DEVICE,
                "stream": _C,
                "stream_state": _C,
                "stream_error": _C,
                "policy": _C,
            },
            ["stream_error"],
        ),
        # Comparable summaries. Their fields are defined in shared code and carry
        # versions of their own.
        _schema(
            "timing",
            {
                **_DEVICE,
                **dtypes(TIMING_FIELDS),
                "n_exact_repeats": _I,
                "n_conflicts": _I,
                "n_time_reversals": _I,
            },
            nullable(TIMING_FIELDS),
        ),
        _schema(
            "timing_class",
            {**_DEVICE, **dtypes(INTERVAL_CLASS_FIELDS)},
            nullable(INTERVAL_CLASS_FIELDS),
            {"support_status": list(SUPPORT_STATUSES)},
        ),
        _schema(
            "common_window",
            {**_WINDOW, **dtypes(WINDOW_FIELDS)},
            nullable(WINDOW_FIELDS),
            {
                "category": list(CATEGORIES),
                "source_status": list(SOURCE_STATUSES),
                "processing_status": list(PROCESSING_STATUSES),
                "support_status": list(SUPPORT_STATES),
                "sensor_state": list(OBSERVATION_STATES),
            },
        ),
        _schema(
            "common_accounting",
            {**_DEVICE, **dtypes(ACCOUNTING_FIELDS)},
            nullable(ACCOUNTING_FIELDS),
            {"category": list(CATEGORIES)},
        ),
        _schema(
            "products",
            {
                **_EPISODE,
                "episode_start_ms": _I,
                "episode_end_ms": _I,
                "identity": _C,
                "table": _C,
                "member": _C,
                "path": _C,
                "rows": _I,
                "sha256": _C,
            },
        ),
    ]
    return {schema["name"]: schema for schema in out}


_SCHEMAS: dict[str, dict] | None = None
_BY_TABLE = {
    "status": "status",
    "integrity": "integrity",
    "reading": "reading",
    "sampling": "sampling",
    "blocks": "blocks",
    "quality_epoch": "quality_epoch",
    "features_epoch": "feature_epoch",
    "eligibility_epoch": "eligibility_epoch",
    "context_day": "context_day",
    "context_state": "context_state",
    "timing": "timing",
    "timing_class": "timing_class",
    "common_window": "common_window",
    "common_accounting": "common_accounting",
    "products": "products",
}
_BY_PREFIX = {
    "quality_": "quality_window",
    "features_": "feature_window",
    "eligibility_": "eligibility_window",
}


def list_study_schemas() -> list[str]:
    """Names of the accelerometer study schemas."""
    return sorted(_all())


def _all() -> dict[str, dict]:
    global _SCHEMAS
    if _SCHEMAS is None:
        _SCHEMAS = _schemas()
    return _SCHEMAS


def study_schema(name: str) -> dict:
    """Schema of a study table, by schema name or by table name.

    ``quality_hour`` and every other ``quality_<resolution>`` table share
    ``acc_study_quality_window``; likewise ``features_`` and ``eligibility_``.
    """
    schemas = _all()
    if name in schemas:
        return schemas[name]
    short = _BY_TABLE.get(name)
    if short is None:
        short = next((s for p, s in _BY_PREFIX.items() if name.startswith(p)), None)
    if short is None:
        raise ValueError(f"Unknown accelerometer study table: {name}")
    return schemas[f"acc_study_{short}"]


def conform(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Returns the table with the schema's columns, order and dtypes."""
    schema = study_schema(name)
    columns = schema["required"]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} lacks columns {missing}")
    out = {}
    for column, dtype in columns.items():
        series = df[column]
        if dtype == "category":
            words = schema["allowed"].get(column)
            if words is not None:
                series = pd.Categorical(series.astype(object), categories=words)
            elif not isinstance(series.dtype, pd.CategoricalDtype):
                series = series.astype(object).astype("category")
            out[column] = pd.Series(series, index=df.index)
        else:
            out[column] = series.astype(dtype)
    table = pd.DataFrame(out, index=df.index).reset_index(drop=True)
    table.attrs = dict(df.attrs)
    return table


def empty_table(name: str) -> pd.DataFrame:
    """A table of the schema without rows."""
    return conform(pd.DataFrame(columns=list(study_schema(name)["required"])), name)


def stack(frames: list[pd.DataFrame], name: str) -> pd.DataFrame:
    """Joins tables of one schema, keeping word columns categorical."""
    filled = [f for f in frames if len(f)] or frames[:1]
    if not filled:
        return empty_table(name)
    plain = [
        f.astype(
            {
                c: object
                for c in f.columns
                if isinstance(f[c].dtype, pd.CategoricalDtype)
            }
        )
        for f in filled
    ]
    return conform(pd.concat(plain, ignore_index=True), name)


def write_study_table(
    df: pd.DataFrame, path: Path, name: str, metadata: Mapping[str, Any]
) -> None:
    """Checks a study table and writes it with the ``cortex2.acc`` footer.

    The rule of ``tables.write_table`` holds: a table stamped with a run id is
    written only with metadata of the same ``run_id``, and the reverse.
    """
    schema = study_schema(name)
    check_table(df, schema)
    stamped, meta_run = df.attrs.get(RUN_ID_ATTR), metadata.get("run_id")
    if stamped != meta_run:
        raise ValueError(
            f"the table is from run {stamped!r}, the metadata from run {meta_run!r}"
        )
    footer = {**metadata, "table": schema["name"], "schema_version": schema["version"]}
    text = json.dumps(footer, sort_keys=True, allow_nan=False)
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), METADATA_KEY: text}
    )
    pq.write_table(table, path, compression="zstd")


def write_study_parts(
    parts: Iterable[pd.DataFrame], path: Path, name: str, metadata: Mapping[str, Any]
) -> int:
    """Writes one study table from parts, holding one part at a time.

    The parts are checked like :func:`write_study_table` does; together they
    carry one footer. Returns the number of rows.
    """
    schema = study_schema(name)
    footer = {**metadata, "table": schema["name"], "schema_version": schema["version"]}
    text = json.dumps(footer, sort_keys=True, allow_nan=False)
    writer, n_rows = None, 0
    try:
        for part in itertools.chain(parts, [None]):
            if part is None:
                if writer is not None:
                    break
                part = empty_table(name)
            elif not len(part):
                continue
            check_table(part, schema)
            table = pa.Table.from_pandas(part, preserve_index=False)
            if writer is None:
                # Word columns differ in index width and word type between
                # parts, so all are written with one type.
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


def read_study_table(path: Path) -> tuple[pd.DataFrame, dict]:
    """Reads a study table and its footer.

    Raises:
        ValueError: The file has no footer, or is of another schema version.
            Tables of version 1 rest on reconstructed samples.
    """
    table = pq.read_table(path)
    meta = table.schema.metadata or {}
    if METADATA_KEY not in meta:
        raise ValueError(f"{path} has no {METADATA_KEY.decode()} footer metadata")
    footer = json.loads(meta[METADATA_KEY])
    if footer.get("schema_version") != STUDY_SCHEMA_VERSION:
        raise ValueError(
            f"{Path(path).name} has study schema {footer.get('schema_version')!r}; this "
            f"version reads {STUDY_SCHEMA_VERSION!r} only. Run the study again."
        )
    # A word column without a word comes back untyped.
    df = conform(table.to_pandas(), footer["table"])
    df.attrs = {} if footer.get("run_id") is None else {RUN_ID_ATTR: footer["run_id"]}
    return df, footer


class AccProductStore(CheckedProductStore):
    """Saved stages whose tables keep the accelerometer footer and run stamp."""

    bytes_per_row = BYTES_PER_TABLE_ROW

    def write_table(self, table, path, name, footer) -> None:
        if footer["run_id"] is None:
            table.attrs.pop(RUN_ID_ATTR, None)
        else:
            table.attrs[RUN_ID_ATTR] = footer["run_id"]
        write_study_table(table, path, name, footer)

    def read_table(self, path):
        return read_study_table(path)

    def schema_version(self, name: str) -> str:
        return study_schema(name)["version"]

    def code_version(self) -> str:
        return STUDY_CODE_VERSION

    def owner_columns(self, name: str) -> tuple[str, ...]:
        schema = study_schema(name)
        return tuple(
            c
            for c in DEVICE_KEYS
            if c in schema["required"] and c not in schema["nullable"]
        )
