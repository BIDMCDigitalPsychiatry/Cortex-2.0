"""Schema check, write-new-only Parquet output and column helpers for derived tables.

A schema is a YAML file in ``schema_specs/``, loaded by
:func:`cortex2_engine.canonical.schemas.load_schema`, with the canonical schema keys
(``name``, ``version``, ``description``, ``required``, ``optional``,
``constraints``) plus ``nullable`` (columns that may hold nulls), ``allowed``
(the allowed values of a categorical column), ``allowed_patterns``
(additional full matches for rate-dependent category names) and ``increasing`` (the one column
that must be strictly increasing). ``required`` and ``optional`` map each column to its
exact pandas dtype name, for example ``int64``, ``float32``, ``bool``,
``category``, ``Int64`` or ``boolean``. Run metadata travels in one Parquet
footer key, never in row columns.

Run identity (``docs/accelerometer/preprocessing.md``, API): every table of one
:func:`pipeline.preprocess` call carries the call's ``run_id``, in
``DataFrame.attrs`` in memory and in the footer on disk. :func:`write_table`,
:func:`check_same_run` (footers), :func:`check_same_stamp` (in-memory
tables) and :func:`read_table` keep the two in step. The id is a
label, not a check of the table's content.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cortex2_engine.canonical.schemas import load_schema

#: Parquet footer key holding the run metadata as sorted JSON.
METADATA_KEY = b"cortex2.acc"
CONFIG_HASH_HEX_LEN = 16
#: ``DataFrame.attrs`` key of the run id on in-memory tables (footers hold it
#: as ``run_id``).
RUN_ID_ATTR = "cortex2.acc.run_id"
#: Footer keys that must agree across the tables of one preprocess run.
IDENTITY_KEYS = (
    "run_id",
    "config_hash",
    "input_sha256",
    "window_start_ms",
    "window_end_ms",
)
# Rows per Parquet row group; the Arrow copy made while writing holds one.
WRITE_ROWS = 1 << 21
# Rows per block of input_sha256 (an 8 MB transient per float64 column).
HASH_ROWS = 1 << 20


def check_table(df: pd.DataFrame, schema: Mapping[str, Any]) -> None:
    """Checks a table against its schema without copying it.

    Args:
        df: The table.
        schema: A schema from :func:`~cortex2_engine.canonical.schemas.load_schema`.

    Raises:
        ValueError: Listing every problem found.
    """
    required = schema.get("required") or {}
    declared = {**required, **(schema.get("optional") or {})}
    nullable = set(schema.get("nullable") or ())
    problems = [f"missing column {c!r}" for c in required if c not in df.columns]
    problems += [
        f"column {c!r} is not in the schema" for c in df.columns if c not in declared
    ]
    for col in (c for c in df.columns if c in declared):
        series = df[col]
        if str(series.dtype) != declared[col]:
            problems.append(
                f"{col!r} has dtype {series.dtype}, expected {declared[col]}"
            )
            continue
        if col not in nullable and series.hasnans:
            problems.append(f"{col!r} holds nulls but is not nullable")
    for col, words in (schema.get("allowed") or {}).items():
        if col in df.columns and isinstance(df[col].dtype, pd.CategoricalDtype):
            extra = set(df[col].cat.categories) - set(words)
            pattern = schema.get("allowed_patterns", {}).get(col)
            if pattern:
                extra = {v for v in extra if not re.fullmatch(pattern, str(v))}
            if extra:
                problems.append(
                    f"{col!r} has words outside the schema: {sorted(extra)}"
                )
    for col, limits in (schema.get("constraints") or {}).items():
        if col not in df.columns or str(df[col].dtype) != declared.get(col):
            continue
        low, high = df[col].min(), df[col].max()  # nulls skipped, no copy
        if pd.isna(low):
            continue
        if "min" in limits and low < limits["min"]:
            problems.append(f"{col!r} is below its minimum {limits['min']}")
        if "max" in limits and high > limits["max"]:
            problems.append(f"{col!r} is above its maximum {limits['max']}")
    col = schema.get("increasing")
    if col in df.columns:
        values = df[col].to_numpy()
        if np.any(values[1:] <= values[:-1]):
            problems.append(f"{col!r} is not strictly increasing")
    if problems:
        raise ValueError(f"table does not match schema {schema['name']!r}: {problems}")


def write_table(
    df: pd.DataFrame, path: Path, schema_name: str, metadata: Mapping[str, Any]
) -> None:
    """Checks a table and writes it as a new zstd Parquet file.

    The footer key :data:`METADATA_KEY` holds ``metadata`` plus the table
    name and schema version, as sorted JSON; those two keys always come from
    the schema. Rows are written in groups of :data:`WRITE_ROWS`, so the Arrow
    copy stays small. A table stamped with a run id (:data:`RUN_ID_ATTR`) is
    written only with metadata of the same ``run_id``, and metadata with a
    ``run_id`` only with a table stamped with it.

    Args:
        df: The table.
        path: Destination; it must not exist yet.
        schema_name: Schema in ``schema_specs/``.
        metadata: Run metadata; plain JSON values (no NaN).

    Raises:
        FileExistsError: ``path`` exists. Outputs are never overwritten.
        ValueError: The table does not match the schema, the table and the
            metadata name different runs (or only one names a run), or the
            metadata holds NaN or infinity. No file is written.
        TypeError: The metadata holds a value JSON cannot encode.
    """
    schema = load_schema(schema_name)
    check_table(df, schema)
    stamped, meta_run = df.attrs.get(RUN_ID_ATTR), metadata.get("run_id")
    if stamped != meta_run:
        raise ValueError(
            f"the table is from run {stamped!r}, the metadata from run "
            f"{meta_run!r}: write each table with its own run's report"
        )
    footer = {**metadata, "table": schema["name"], "schema_version": schema["version"]}
    text = json.dumps(footer, sort_keys=True, allow_nan=False)
    arrow_schema = pa.Schema.from_pandas(df, preserve_index=False)
    arrow_schema = arrow_schema.with_metadata(
        {**arrow_schema.metadata, METADATA_KEY: text}
    )
    path = Path(path)
    with open(path, "xb") as fh:  # FileExistsError: outputs are never overwritten
        try:
            with pq.ParquetWriter(fh, arrow_schema, compression="zstd") as writer:
                for start in range(0, max(len(df), 1), WRITE_ROWS):  # >= 1 group
                    part = df.iloc[start : start + WRITE_ROWS]
                    writer.write_batch(
                        pa.RecordBatch.from_pandas(
                            part, schema=arrow_schema, preserve_index=False
                        )
                    )
        except BaseException:
            fh.close()
            path.unlink(missing_ok=True)  # never leave a half-written file behind
            raise


def read_table_metadata(path: Path) -> dict[str, Any]:
    """Returns the run metadata stored in a file's footer by :func:`write_table`."""
    meta = pq.read_schema(path).metadata or {}
    if METADATA_KEY not in meta:
        raise ValueError(f"{path} has no {METADATA_KEY.decode()} footer metadata")
    return json.loads(meta[METADATA_KEY])


def read_table(path: Path, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Reads a :func:`write_table` file, stamped with its footer's run id.

    Row groups are read one at a time, so the reader's temporary buffers stay
    about one group large. The decoded table (the columns asked for) is whole
    in Arrow memory until the conversion to pandas frees it column by column;
    the returned frame's buffers come from pyarrow's default memory pool
    (``docs/accelerometer/preprocessing.md``, API, Memory). Only the footer's
    presence is checked here;
    :func:`check_same_run` checks footers against each other.

    Args:
        path: The file.
        columns: Columns to read; all when None.

    Returns:
        The table, with ``attrs[RUN_ID_ATTR]`` set when the footer has a
        ``run_id``.

    Raises:
        ValueError: The file has no :data:`METADATA_KEY` footer.
    """
    run_id = read_table_metadata(path).get("run_id")
    cols = list(columns) if columns else None
    with pq.ParquetFile(path) as f:
        parts = [f.read_row_group(i, cols) for i in range(f.num_row_groups)]
        table = pa.concat_tables(parts)  # write_table writes >= 1 group
    del parts  # so self_destruct can free each column
    df = table.to_pandas(split_blocks=True, self_destruct=True)
    df.attrs = {} if run_id is None else {RUN_ID_ATTR: run_id}
    return df


def check_same_run(
    footers: Mapping[str, Mapping[str, Any]],
    tables: Mapping[str, str | None],
    keys: tuple[str, ...] = IDENTITY_KEYS,
) -> dict[str, Any]:
    """Raises ValueError unless the footers are of one run and today's schemas.

    Missing identity is rejected, never assumed to match. Equal row counts
    play no part. In-memory tables are checked by :func:`check_same_stamp`.

    Args:
        footers: Footer metadata (as :func:`read_table_metadata`), by key.
        tables: Expected table (schema) name by the same keys; None skips the
            table name and schema version check for that key.
        keys: Identity keys that must be present and equal in every footer.

    Returns:
        The shared values of ``keys``.
    """
    problems = []
    for key, name in tables.items():
        footer = footers[key]
        if name is not None:
            if footer.get("table") != name:
                problems.append(
                    f"{key} holds table {footer.get('table')!r}, not {name!r}"
                )
            version = load_schema(name)["version"]
            if footer.get("schema_version") != version:
                problems.append(
                    f"{key} has schema version {footer.get('schema_version')!r}, "
                    f"expected {version!r}"
                )
        missing = [k for k in keys if footer.get(k) is None]
        if missing:
            problems.append(
                f"{key} has no run identity ({', '.join(missing)}): re-run "
                "preprocess and write each table with its own run's report"
            )
    if not problems:
        for k in keys:
            values = {key: footers[key][k] for key in tables}
            if len({json.dumps(v, sort_keys=True) for v in values.values()}) > 1:
                problems.append(f"{k} differs: {_listing(values)}")
    if problems:
        raise ValueError(
            "the tables are not from one preprocess run: " + "; ".join(problems)
        )
    first = footers[next(iter(tables))]
    return {k: first[k] for k in keys}


def check_same_stamp(
    frames: Mapping[str, pd.DataFrame], run_id: str | None = None
) -> str:
    """Returns the run id that every in-memory table is stamped with (O(1)).

    Args:
        frames: Tables by name, each stamped in ``attrs[RUN_ID_ATTR]``.
        run_id: The id they must all carry (a report's), or None for any
            one id.

    Raises:
        ValueError: A table has no stamp (refused, never assumed to match),
            or the ids differ.
    """
    ids = {key: df.attrs.get(RUN_ID_ATTR) for key, df in frames.items()}
    if run_id is not None:
        ids = {"report": run_id, **ids}
    problems = [
        f"{key} has no run identity: pass the tables returned by preprocess, "
        "grid_5hz or read_table (pd.DataFrame(...) and merge drop the stamp)"
        for key, value in ids.items()
        if value is None
    ]
    if not problems and len(set(ids.values())) > 1:
        problems.append(f"run_id differs: {_listing(ids)}")
    if problems:
        raise ValueError(
            "the tables are not from one preprocess run: " + "; ".join(problems)
        )
    return next(iter(ids.values()))


def _listing(values: Mapping[str, Any]) -> str:
    return ", ".join(f"{key} {value}" for key, value in values.items())


def input_sha256(
    df: pd.DataFrame,
    numeric: tuple[str, ...],
    words: tuple[str, ...] = (),
    codes_only: tuple[str, ...] = (),
) -> str:
    """SHA-256 of the input columns a run reads, in row order (first 16 hex).

    Each column enters as the values the reader uses, so most loader dtype
    differences do not matter (an integer and a float column of the same
    numbers still differ): ``numeric`` columns as int64 when of an integer dtype,
    else as float64 after ``pd.to_numeric(errors="coerce")``; ``words``
    columns as codes in order of first appearance plus their words;
    ``codes_only`` columns as those codes alone, so no file name, or hash of
    one, is stored. Absent columns are skipped. Columns are read
    :data:`HASH_ROWS` rows at a time, so the transient is bounded per block:
    about 8 MB for numeric columns, up to about 100 MB for a text column. Row
    order counts: a shuffled copy gets another digest.

    Args:
        df: The raw input rows.
        numeric: Columns read as numbers, in this order.
        words: Columns read as words.
        codes_only: Columns whose words must not be stored.

    Returns:
        16 lower-case hex characters.

    Raises:
        ValueError: An integer column contains nulls.
    """
    h = hashlib.sha256()
    for col in (*numeric, *words, *codes_only):
        if col not in df.columns:
            continue
        series = df[col]
        integer = col in numeric and pd.api.types.is_integer_dtype(series.dtype)
        kind = "int64" if integer else "float64" if col in numeric else "codes"
        h.update(f"{col}:{kind}:{len(series)};".encode())
        seen: dict[Any, int] = {}  # word -> code, in order of first appearance
        for start in range(0, len(series), HASH_ROWS):
            part = series.iloc[start : start + HASH_ROWS]
            if integer:
                values = part.to_numpy(dtype=np.int64)
            elif col in numeric:
                values = pd.to_numeric(part, errors="coerce").to_numpy(
                    dtype=np.float64, na_value=np.nan
                )
            else:
                local, uniques = pd.factorize(part, use_na_sentinel=True)
                code = [seen.setdefault(w, len(seen)) for w in uniques]
                values = np.array([*code, -1], dtype=np.int64)[local]  # null: -1
            h.update(np.ascontiguousarray(values).data)
        if col in words:
            h.update(json.dumps([str(w) for w in seen]).encode())
    return h.hexdigest()[:CONFIG_HASH_HEX_LEN]


def config_hash(config: Mapping[str, Any]) -> str:
    """First 16 hex characters of SHA-256 of the config as compact sorted JSON."""
    text = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:CONFIG_HASH_HEX_LEN]


def category(codes: np.ndarray, words: tuple[str, ...]) -> pd.Categorical:
    """Categorical from int codes into ``words``; -1 is null."""
    return pd.Categorical.from_codes(codes, categories=list(words))


def word_counts(codes: np.ndarray, words: tuple[str, ...]) -> dict[str, int]:
    """Count of each word in ``codes`` (int codes into ``words``; -1 skipped)."""
    counts = np.bincount(codes[codes >= 0], minlength=len(words))
    return dict(zip(words, counts.tolist(), strict=True))


def json_float(value: float) -> float | None:
    """``value`` as a float, or None when it is not finite (valid JSON)."""
    value = float(value)
    return value if math.isfinite(value) else None


def is_int(value: object) -> bool:
    """Whether ``value`` is a Python or NumPy integer (bool is not)."""
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def is_real(value: object) -> bool:
    """Whether ``value`` is a finite Python or NumPy number (bool is not)."""
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(value)
    )
