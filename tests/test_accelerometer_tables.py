"""Tests for the derived-table schema check and Parquet output (``tables.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from cortex2_engine.accelerometer import tables
from cortex2_engine.accelerometer.tables import (
    check_table,
    config_hash,
    read_table_metadata,
    write_table,
)
from cortex2_engine.canonical.schemas import load_schema

SCHEMA = {
    "name": "toy",
    "version": "1.0",
    "required": {"t": "int64", "v": "float32", "word": "category", "flag": "boolean"},
    "optional": {"n": "Int64"},
    "nullable": ["v", "flag", "n"],
    "allowed": {"word": ["a", "b"]},
    "increasing": "t",
    "constraints": {"v": {"min": 0, "max": 1}, "n": {"min": 1}},
}


def toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "t": np.array([1, 2, 3], dtype=np.int64),
            "v": np.array([0.0, np.nan, 1.0], dtype=np.float32),
            "word": pd.Categorical(["a", "b", "a"], categories=["a", "b"]),
            "flag": pd.array([True, None, False], dtype="boolean"),
        }
    )


def test_valid_table_passes():
    check_table(toy(), SCHEMA)
    check_table(toy().assign(n=pd.array([1, None, 3], dtype="Int64")), SCHEMA)


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda df: df.drop(columns="word"), "missing column 'word'"),
        (lambda df: df.assign(extra=1), "'extra' is not in the schema"),
        (lambda df: df.assign(v=df["v"].astype("float64")), "'v' has dtype float64"),
        (lambda df: df.assign(t=df["t"].astype("int32")), "'t' has dtype int32"),
        (lambda df: df.assign(t=[1, 3, 3]), "'t' is not strictly increasing"),
        (lambda df: df.assign(v=np.float32([0, 2, 0])), "above its maximum"),
        (lambda df: df.assign(v=np.float32([0, -1, 0])), "below its minimum"),
        (
            lambda df: df.assign(word=pd.Categorical(["a", "c", "a"])),
            "words outside the schema",
        ),
        (lambda df: df.assign(t=pd.array([1, None, 3], dtype="Int64")), "dtype Int64"),
        (lambda df: df.assign(word=df["word"].astype(str)), "'word' has dtype"),
        (lambda df: df.assign(flag=[1.0, np.nan, 0.0]), "'flag' has dtype"),
        (
            lambda df: df.assign(n=pd.array([None, 0, None], dtype="Int64")),
            "'n' is below its minimum",
        ),
    ],
)
def test_check_table_failures(change, message):
    with pytest.raises(ValueError, match=message):
        check_table(change(toy()), SCHEMA)


def test_check_table_rejects_nulls_in_non_nullable_column():
    schema = {**SCHEMA, "nullable": ["flag"]}
    with pytest.raises(ValueError, match="'v' holds nulls"):
        check_table(toy(), schema)


def test_check_table_lists_every_problem():
    with pytest.raises(ValueError) as err:
        check_table(toy().drop(columns="word").assign(extra=1, t=[3, 2, 1]), SCHEMA)
    text = str(err.value)
    assert "missing column" in text and "not in the schema" in text
    assert "strictly increasing" in text


@pytest.fixture
def toy_schema(monkeypatch):
    monkeypatch.setattr(tables, "load_schema", lambda name: SCHEMA)


@pytest.mark.parametrize("n_rows,write_rows", [(3, 1 << 21), (3, 2), (0, 2)])
def test_write_round_trip_with_metadata(tmp_path, toy_schema, n_rows, write_rows):
    tables.WRITE_ROWS, before = write_rows, tables.WRITE_ROWS
    try:
        path = tmp_path / "toy.parquet"
        meta = {"config": {"max_gap_ms": 1000}, "config_hash": "abc", "n": None}
        # The table name and schema version always come from the schema.
        write_table(toy().iloc[:n_rows], path, "toy", {**meta, "table": "other"})
    finally:
        tables.WRITE_ROWS = before
    back = pd.read_parquet(path)
    if n_rows:
        pd.testing.assert_frame_equal(back, toy())
    else:  # an empty category column loses its words, as with pq.write_table
        assert back.columns.tolist() == toy().columns.tolist() and back.empty
    assert read_table_metadata(path) == {
        "table": "toy",
        "schema_version": "1.0",
        **meta,
    }
    parquet = pq.ParquetFile(path).metadata
    assert parquet.num_row_groups == max(1, -(-n_rows // write_rows))
    if n_rows:
        assert parquet.row_group(0).column(0).compression == "ZSTD"


def test_write_never_overwrites(tmp_path, toy_schema):
    path = tmp_path / "toy.parquet"
    write_table(toy(), path, "toy", {})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_table(toy(), path, "toy", {"other": 1})
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "df,meta,error",
    [
        (toy().assign(t=[3, 2, 1]), {}, ValueError),
        (toy(), {"bad": float("nan")}, ValueError),
    ],
)
def test_write_leaves_no_file_on_failure(tmp_path, toy_schema, df, meta, error):
    path = tmp_path / "toy.parquet"
    with pytest.raises(error):
        write_table(df, path, "toy", meta)
    assert not path.exists()


def test_read_metadata_needs_the_footer(tmp_path):
    path = tmp_path / "plain.parquet"
    toy().to_parquet(path)
    with pytest.raises(ValueError, match="footer"):
        read_table_metadata(path)


def test_config_hash():
    a = {"b": 1, "a": [1.5, "x"]}
    assert config_hash(a) == config_hash({"a": [1.5, "x"], "b": 1})
    assert len(config_hash(a)) == 16
    assert config_hash(a) != config_hash({**a, "b": 2})


@pytest.mark.parametrize(
    "name", ["acc_native", "acc_grid_5hz", "acc_runs", "acc_segments"]
)
def test_schemas_are_well_formed(name):
    schema = load_schema(name)
    assert schema["name"] == name
    assert set(schema["nullable"]) <= set(schema["required"])
    assert set(schema["allowed"]) <= set(schema["required"])
    assert schema["increasing"] in schema["required"]
    assert set(schema["constraints"]) <= set(schema["required"])
