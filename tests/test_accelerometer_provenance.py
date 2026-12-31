"""Run identity: tables of different runs are refused, even with equal row counts."""

from __future__ import annotations

import dataclasses
import itertools
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from cortex2_engine.accelerometer import (
    AccPreprocessConfig,
    preprocess,
    quality_tables,
    read_preprocess_outputs,
    sampling,
    tables,
)
from cortex2_engine.accelerometer import pipeline as pp
from cortex2_engine.accelerometer.tables import (
    METADATA_KEY,
    RUN_ID_ATTR,
    check_same_run,
    read_table,
    write_table,
)

T0 = 1_700_000_400_000
T = T0 + np.arange(5 * 120, dtype=np.int64) * 200  # 5 Hz, 2 min
SCHEMAS = {
    "native": "acc_native",
    "runs": "acc_runs",
    "segments": "acc_segments",
}
WIDE = (T0 - 60_000, int(T[-1]) + 60_001)


def rows(scale=1.0, noise=0.0, seed=0):
    xyz = np.tile([0.0, 0.2, 1.0], (T.size, 1)) * scale
    xyz += np.random.default_rng(seed).normal(0, noise, xyz.shape)
    df = pd.DataFrame(
        {"timestamp_ms": T, "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}
    )
    df["unit"] = "g"
    return df


def write(folder, tag, res, report=None):
    paths = {}
    tables = {"native": res.native, "runs": res.runs, "segments": res.segments}
    for key, table in tables.items():
        paths[key] = folder / f"{tag}_{key}.parquet"
        write_table(table, paths[key], SCHEMAS[key], report or res.report)
    return paths


def unstamped(df):
    out = df.copy()
    out.attrs = {}
    return out


@pytest.fixture(scope="module")
def pair():
    """Two runs with equal timestamps, row and segment counts, other values."""
    a = preprocess(rows())
    b = preprocess(rows(scale=1.1, noise=0.002))
    assert len(a.native) == len(b.native)
    assert len(a.runs) == len(b.runs) and len(a.segments) == len(b.segments)
    assert a.report["config_hash"] == b.report["config_hash"]
    assert a.report["run_id"] != b.report["run_id"]
    return a, b


@pytest.fixture(scope="module")
def files(tmp_path_factory, pair):
    a, b = pair
    folder = tmp_path_factory.mktemp("runs")
    return write(folder, "a", a), write(folder, "b", b)


# ------------------------------------------------------------------ identity
def test_run_id_deterministic_and_content_sensitive():
    a = preprocess(rows())
    again = preprocess(rows())
    assert again.report["run_id"] == a.report["run_id"]
    assert a.report["run_id"] == pp.run_identity(a.report)
    for table in (a.native, a.runs, a.segments):
        assert table.attrs == {RUN_ID_ATTR: a.report["run_id"]}
    bumped = rows()
    bumped.loc[7, "x"] = np.nextafter(bumped.loc[7, "x"], 1.0)  # one ULP
    assert preprocess(bumped).report["input_sha256"] != a.report["input_sha256"]
    # File names never enter the digest, only their codes; participant and
    # device ids are not hashed at all.
    digest = [
        preprocess(rows().assign(source_file=name)).report["input_sha256"]
        for name in ("first_name.csv", "renamed.csv")
    ]
    assert digest[0] == digest[1]
    ids = rows().assign(participant_id="p", device_id="d")
    assert preprocess(ids).report["input_sha256"] == a.report["input_sha256"]
    # Row order counts: a shuffled copy gives the same tables, another run id
    # (run identity includes input order).
    shuffled = preprocess(rows().sample(frac=1.0, random_state=1))
    pd.testing.assert_frame_equal(shuffled.native, a.native)
    assert shuffled.report["run_id"] != a.report["run_id"]


def _files(n_first):
    """The same two file names, the first ``n_first`` rows from the first."""
    return np.where(np.arange(T.size) < n_first, "first.csv", "second.csv")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (rows(), rows().assign(unit="m_s2")),  # same numbers, another unit
        (rows().assign(sampling_hz=5.0), rows().assign(sampling_hz=10.0)),
        (
            rows().assign(source_file=_files(300)),
            rows().assign(source_file=_files(200)),
        ),
        (rows(), rows().assign(y=rows()["z"], z=rows()["y"])),  # axes swapped
        # Equal bytes in other columns (0.0 rates, one file's codes 0): the
        # column names and kinds keep them apart.
        (
            rows().drop(columns="unit").assign(sampling_hz=0.0),
            rows().drop(columns="unit").assign(source_file="one.csv"),
        ),
    ],
    ids=["unit", "sampling_hz", "rows_by_file", "axis_order", "column_header"],
)
def test_digest_covers_every_column_read(before, after):
    a, b = preprocess(before).report, preprocess(after).report
    assert a["input_sha256"] != b["input_sha256"]
    assert a["run_id"] != b["run_id"]


def test_run_id_covers_window_source():
    # An explicit window equal to the inferred one: the same tables, another
    # run (window_source enters the id).
    inferred = preprocess(rows())
    ws, we = inferred.report["window_start_ms"], inferred.report["window_end_ms"]
    explicit = preprocess(rows(), window=(ws, we))
    pd.testing.assert_frame_equal(explicit.native, inferred.native)
    assert explicit.report["window_source"] != inferred.report["window_source"]
    assert explicit.report["run_id"] != inferred.report["run_id"]


def test_digest_ignores_the_loader_dtype():
    # The digest hashes the values annotate reads, not the dtype a loader
    # chose, and an unread column does not enter it.
    a = preprocess(rows()).report["input_sha256"]
    same = [
        rows().assign(unit=pd.Categorical(["g"] * T.size)),
        rows().assign(timestamp_ms=pd.array(T, dtype="Int64")),
        rows().assign(x=rows()["x"].astype(str)),  # text axis, same numbers
        rows().assign(note="anything"),
    ]
    assert [preprocess(df).report["input_sha256"] for df in same] == [a] * 4


def test_digest_does_not_depend_on_the_block_size(monkeypatch):
    # Codes are numbered across blocks, so the digest is the same whatever
    # the block size (two files, blocks of 7 rows).
    df = rows().assign(unit=np.where(np.arange(T.size) % 3, "g", "G"))
    df["source_file"] = _files(300)
    a = preprocess(df).report["input_sha256"]
    monkeypatch.setattr(tables, "HASH_ROWS", 7)
    assert preprocess(df).report["input_sha256"] == a


_READ: set[str] = set()


class _Spy(pd.DataFrame):
    """Records in ``_READ`` every column read with ``df[...]``."""

    def __getitem__(self, key):
        _READ.update([key] if isinstance(key, str) else key)
        return super().__getitem__(key)


def test_digest_columns_are_the_columns_annotate_reads():
    # A new raw column read by annotate must be added to the digest.
    df = rows().assign(
        sampling_hz=5.0, source_file="f.csv", participant_id="p", device_id="d"
    )
    _READ.clear()
    sampling.annotate(_Spy(df))
    hashed = {
        *sampling.INPUT_NUMERIC_COLUMNS,
        *sampling.INPUT_WORD_COLUMNS,
        *sampling.INPUT_CODE_COLUMNS,
    }
    checked_only = {"participant_id", "device_id"}  # must hold one value
    assert _READ - checked_only == hashed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"config": AccPreprocessConfig(max_gap_ms=2_000)},
        {"window": WIDE},
        {"device_metadata": {"declared_sampling_hz": 5.0}},
        {"record_unit": "g"},
    ],
    ids=["config", "window", "device_metadata", "record_unit"],
)
def test_run_id_covers_every_argument(kwargs):
    a = preprocess(rows())
    assert preprocess(rows(), **kwargs).report["run_id"] != a.report["run_id"]


def test_run_id_covers_code_version(monkeypatch):
    a = preprocess(rows())
    monkeypatch.setattr(pp, "CODE_VERSION", "acc-test")
    assert preprocess(rows()).report["run_id"] != a.report["run_id"]


# --------------------------------------------------------------- memory mode
_PARTS = ("native", "runs", "segments", "report")


@pytest.mark.parametrize(
    "swapped",
    [s for n in range(1, len(_PARTS)) for s in itertools.combinations(_PARTS, n)],
    ids="+".join,
)
def test_memory_mode_equal_counts_other_run_refused(pair, swapped):
    a, b = pair
    take = {key: (b if key in swapped else a) for key in _PARTS}
    pre = dataclasses.replace(
        a,
        native=take["native"].native,
        runs=take["runs"].runs,
        segments=take["segments"].segments,
        report=take["report"].report,
    )
    with pytest.raises(ValueError, match="run_id differs"):
        quality_tables(pre)


def test_memory_mode_matching_sets_pass(pair):
    a, b = pair
    qa, qb = quality_tables(a), quality_tables(b)
    assert len(qa.epochs) == len(qb.epochs)
    assert qa.report["run_id"] != qb.report["run_id"]


def test_memory_mode_window_and_config_swaps_refused():
    a = preprocess(rows())
    wide = preprocess(rows(), window=WIDE)
    other = preprocess(rows(), config=AccPreprocessConfig(max_gap_ms=7_000))
    for pre in (
        dataclasses.replace(a, report=wide.report),
        dataclasses.replace(a, segments=other.segments),
    ):
        with pytest.raises(ValueError, match="run_id differs"):
            quality_tables(pre)


def test_memory_mode_absent_or_edited_identity_refused(pair):
    # Absent metadata in memory mode is refused, never assumed to match.
    a, _ = pair
    with pytest.raises(ValueError, match="no run identity"):
        bare = pd.DataFrame({c: a.native[c] for c in a.native.columns})
        quality_tables(dataclasses.replace(a, native=bare))
    with pytest.raises(ValueError, match="no run identity"):
        quality_tables(dataclasses.replace(a, runs=unstamped(a.runs)))
    no_id = {k: v for k, v in a.report.items() if k != "run_id"}
    edited = {**a.report, "window_end_ms": a.report["window_end_ms"] + 1_000}
    for report in (no_id, edited, {**a.report, "units": {}}):
        with pytest.raises(ValueError, match="does not match its fields"):
            quality_tables(dataclasses.replace(a, report=report))


# ----------------------------------------------------------------- writing
def test_write_table_refuses_another_or_missing_run(tmp_path, pair):
    a, b = pair
    path = tmp_path / "g.parquet"
    for table, meta in [
        (b.native, a.report),  # stamped, other run
        (a.native, {"config_hash": a.report["config_hash"]}),  # stamped, no run id
        (unstamped(b.native), a.report),  # unstamped under a run's report
    ]:
        with pytest.raises(ValueError, match="from run"):
            write_table(table, path, "acc_native", meta)
        assert not path.exists()


def test_quality_tables_written_only_with_their_report(tmp_path, pair):
    a, b = pair
    qa, qb = quality_tables(a, tz_name="UTC"), quality_tables(b, tz_name="UTC")
    names = {
        "epochs": "acc_quality_epoch",
        "days": "acc_quality_day",
        "histograms": "acc_quality_hist",
        "record": "acc_quality_record",
    }
    for key, name in names.items():
        table = getattr(qa, key)
        assert table.attrs == {RUN_ID_ATTR: a.report["run_id"]}
        write_table(table, tmp_path / f"{key}.parquet", name, qa.report)
        with pytest.raises(ValueError, match="from run"):
            write_table(table, tmp_path / f"{key}_b.parquet", name, qb.report)
    # Reuse by features: a quality footer joins its preprocess footers by the
    # identity keys, and refuses another run's.
    check_same_run({"q": qa.report, "native": a.report}, {"q": None, "native": None})
    with pytest.raises(ValueError, match="differs"):
        check_same_run(
            {"q": qb.report, "native": a.report}, {"q": None, "native": None}
        )


# ----------------------------------------------------------------- file mode
_KEYS = tuple(SCHEMAS)


@pytest.mark.parametrize(
    "swapped",
    [s for n in range(1, len(_KEYS)) for s in itertools.combinations(_KEYS, n)],
    ids="+".join,
)
def test_file_mode_equal_counts_other_run_refused(files, swapped):
    pa_, pb = files
    with pytest.raises(ValueError, match="run_id differs"):
        read_preprocess_outputs({**pa_, **{key: pb[key] for key in swapped}})


def test_file_mode_matching_set_equals_memory_mode(files, pair):
    a, _ = pair
    pre = read_preprocess_outputs(files[0])
    for table in (pre.native, pre.runs, pre.segments):
        assert table.attrs == {RUN_ID_ATTR: a.report["run_id"]}
    pd.testing.assert_frame_equal(quality_tables(pre).epochs, quality_tables(a).epochs)


def test_file_mode_window_and_config_swaps_refused(tmp_path, files):
    wide = preprocess(rows(), window=WIDE)
    other = preprocess(rows(), config=AccPreprocessConfig(max_gap_ms=7_000))
    for tag, res, differs in [
        ("w", wide, "window_end_ms differs"),
        ("c", other, "config_hash differs"),
    ]:
        paths = write(tmp_path, tag, res)
        with pytest.raises(ValueError, match=differs):
            read_preprocess_outputs({**files[0], "segments": paths["segments"]})


def test_file_mode_absent_or_wrong_metadata_refused(tmp_path, files, pair):
    a, _ = pair
    paths = files[0]
    bare = tmp_path / "bare.parquet"
    a.native.to_parquet(bare)  # no cortex2.acc footer
    with pytest.raises(ValueError, match="no cortex2.acc footer"):
        read_preprocess_outputs({**paths, "native": bare})
    old = tmp_path / "old.parquet"  # a footer without run identity
    write_table(unstamped(a.native), old, "acc_native", {"config_hash": "0" * 16})
    with pytest.raises(ValueError, match="no run identity"):
        read_preprocess_outputs({**paths, "native": old})
    swapped = {**paths, "runs": paths["segments"], "segments": paths["runs"]}
    with pytest.raises(ValueError, match="holds table"):
        read_preprocess_outputs(swapped)
    table = pq.read_table(paths["native"])
    footer = json.loads(table.schema.metadata[METADATA_KEY])
    footer["schema_version"] = "0.9"
    meta = {**table.schema.metadata, METADATA_KEY: json.dumps(footer).encode()}
    stale = tmp_path / "stale.parquet"
    pq.write_table(table.replace_schema_metadata(meta), stale)
    with pytest.raises(ValueError, match="schema version"):
        read_preprocess_outputs({**paths, "native": stale})


def test_file_mode_forged_footers_refused(tmp_path, pair):
    # Three files that agree with each other but carry an edited window.
    a, _ = pair
    forged = {**a.report, "window_end_ms": a.report["window_end_ms"] + 1_000}
    pre = read_preprocess_outputs(write(tmp_path, "f", a, forged))
    with pytest.raises(ValueError, match="does not match its fields"):
        quality_tables(pre)


def test_stamp_read_back_from_files(tmp_path, files, pair):
    # read_table takes the stamp from the footer. pyarrow also keeps attrs in
    # its pandas metadata, so pd.read_parquet restores the stamp of a stamped
    # table; write_table makes the two agree.
    a, _ = pair
    stamp = {RUN_ID_ATTR: a.report["run_id"]}
    native, segments = (read_table(files[0][k]) for k in ("native", "segments"))
    pd.testing.assert_frame_equal(native, a.native, check_exact=True)
    assert native.attrs == segments.attrs == stamp
    assert pd.read_parquet(files[0]["native"]).attrs == stamp
    # A table written unstamped reads back unstamped and is refused.
    path = tmp_path / "plain_segments.parquet"
    write_table(unstamped(a.segments), path, "acc_segments", {})
    assert read_table(path).attrs == pd.read_parquet(path).attrs == {}
    with pytest.raises(ValueError, match="no run identity"):
        quality_tables(dataclasses.replace(a, segments=read_table(path)))


# ------------------------------------------------- pandas attrs
def test_pandas_attrs_behaviour_relied_on(pair):
    """Pins how pandas carries the stamp; the stamp is a label, not a content check."""
    a, b = pair
    native, stamp = a.native, a.native.attrs
    kept = [
        native.copy(),
        native.reset_index(drop=True),
        native.assign(extra=1),
        native[["timestamp_ms", "x_g"]],
        native[native["is_valid"]],
        native.iloc[:10],
        pd.concat([native.iloc[:10], native.iloc[10:]]),
    ]
    assert all(df.attrs == stamp for df in kept)
    lost = [
        pd.DataFrame(native),
        pd.DataFrame({c: native[c] for c in native.columns}),
        pd.concat([native, b.native]),  # two different stamps
        pd.concat([native, pd.DataFrame({"x_g": [0.0]})]),  # a foreign frame
    ]
    assert all(df.attrs == {} for df in lost)
    # The label survives a change of values: another run's values assigned
    # into this run's table pass. Only a run of preprocess vouches for content.
    mixed = native.assign(x_g=b.native["x_g"].to_numpy())
    assert mixed.attrs == stamp
    quality_tables(dataclasses.replace(a, native=mixed))
