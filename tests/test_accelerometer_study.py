"""Focused checks of the accelerometer study workflow. Synthetic data only.

The reference in every comparison is the untouched package function called
directly on the same rows, or an equation restated from the study scripts.
"""

import hashlib
import inspect
import io
import itertools
import json
import multiprocessing
import operator
import os
import select
import shutil
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml

from cortex2_engine.accelerometer import (
    acc_intensity_features,
    acc_missingness,
    inactive_duration,
    intensity_feature_names,
    preprocess,
    quality_tables,
)
from cortex2_engine.accelerometer.study import (
    MEASURES,
    REPORTING_MEASURES,
    AccelerometerExportAdapter,
    AccProductStore,
    AccStudyProfile,
    BlockTooLargeError,
    ExportFile,
    InventoryError,
    MemoryBudgetError,
    MemoryGuard,
    RawAccess,
    RawReadNotAllowed,
    SourceReadError,
    build_accelerometer_manifest,
    list_study_schemas,
    load_profile,
    read_epoch_table,
    read_study_table,
    run_accelerometer_study,
    run_episode,
    study_schema,
)
from cortex2_engine.accelerometer.study import blocks as blocks_module
from cortex2_engine.accelerometer.study import episode as episode_module
from cortex2_engine.accelerometer.study import memory as memory_module
from cortex2_engine.accelerometer.study import study as study_module
from cortex2_engine.accelerometer.study.__main__ import main
from cortex2_engine.accelerometer.study.episode import (
    AccEpisodeRunner,
    boundary_columns,
)
from cortex2_engine.accelerometer.study.ingest import (
    DevicePartition,
    read_episode_rows,
)
from cortex2_engine.accelerometer.study.measures import HISTORICAL_FIELDS
from cortex2_engine.accelerometer.study.memory import (
    MIB,
    MemoryBreachError,
    PeakSampler,
    episode_bytes,
    tree_rss_bytes,
)
from cortex2_engine.accelerometer.study.profile import TimeSettings
from cortex2_engine.accelerometer.study.study import PARENT_RESERVE_BYTES
from cortex2_engine.accelerometer.study.tables import (
    MISSINGNESS_STATES,
    write_study_table,
)
from cortex2_engine.accelerometer.study.windows import build_windows
from cortex2_engine.accelerometer.tables import METADATA_KEY
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.canonical.storage import sha256_file
from cortex2_engine.quality.source_availability import (
    classify_source_interval,
    source_interval_overlap,
)

REPO = Path(__file__).resolve().parents[1]
T0 = 1735689600000  # 2025-01-01T00:00:00Z, the start of the review's fixture
HOUR = 3_600_000
DAY = 24 * HOUR
G = 9.80665
FOUR = list(REPORTING_MEASURES)
ALL = list(MEASURES)


# Synthetic recordings ---------------------------------------------------------


def rows(start, seconds, *, hz=5.0, seed=0, jitter=0.0, scale=1.0):
    """Static gravity for the first half, movement for the second."""
    rng = np.random.default_rng(seed)
    n = int(seconds * hz)
    t = start + np.round(np.arange(n) * 1000 / hz + rng.normal(0, jitter, n)).astype(
        np.int64
    )
    t = np.sort(t)
    s = (t - start) / 1000.0
    moving = s >= seconds / 2
    amp = np.where(moving, 0.3, 0.002)
    x = amp * np.sin(2 * np.pi * 1.1 * s) + rng.normal(0, 0.001, n)
    y = amp * np.sin(2 * np.pi * 0.7 * s + 1) + rng.normal(0, 0.001, n)
    z = 1 + amp * np.sin(2 * np.pi * 1.7 * s + 2) + rng.normal(0, 0.001, n)
    return pd.DataFrame(
        {"timestamp": t, "x": x * scale, "y": y * scale, "z": z * scale}
    )


def profile(**section):
    section.setdefault("time", {})
    section["time"].setdefault("timezone", "UTC")
    section["time"].setdefault("resolutions", ["hour", "day", "study"])
    return AccStudyProfile.model_validate(section)


def reader_for(tmp_path, files, episodes, *, settings=None, allow_reads=True):
    """An episode reader over synthetic export files.

    files: name -> frame, text, or None for a zero-byte file.
    episodes: (episode_id, participant_id, source_id, start_ms, end_ms).
    """
    folder = tmp_path / "raw" / "acc"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in files.items():
        path = folder / name
        if content is None:
            path.write_bytes(b"")
        elif isinstance(content, str):
            path.write_text(content)
        else:
            content.to_csv(path, index=False, float_format="%.17g")
        paths.append(path)
    adapter = AccelerometerExportAdapter(
        study_id="synthetic",
        records=build_accelerometer_manifest(paths),
        settings=settings,
        allow_reads=allow_reads,
    )
    table = pd.DataFrame(
        [
            {
                "study_id": "synthetic",
                "episode_id": e,
                "participant_id": p,
                "source_participant_id": s,
                "start_ms": a,
                "end_ms": b,
            }
            for e, p, s, a, b in episodes
        ]
    )
    return EpisodeReader(adapter, table)


def one(tmp_path, files, start, end, prof=None, *, measures=None, store="store", **kw):
    reader = reader_for(
        tmp_path,
        files,
        [("E1", "P1", "U1", start, end)],
        settings=(prof or profile()).ingestion,
    )
    return run_episode(
        reader, "E1", prof or profile(), tmp_path / store, measures=measures, **kw
    )


def direct(frame, window):
    """The package functions, called directly in their supported order."""
    raw = frame.rename(columns={"timestamp": "timestamp_ms"})
    if "unit" not in raw:
        raw = raw.assign(unit="unknown")
    pre = preprocess(raw, window=window)
    q = quality_tables(pre, epoch_ms=10_000)
    names = intensity_feature_names(pre)
    features = acc_intensity_features(pre, q.report).epochs
    return raw, pre, q.epochs, acc_missingness(q.epochs), names, features


def study_replay(raw, pre, first_epoch_ms, n_epochs):
    """The historical jerk, restated from the study extractor."""
    scales = {d["unit_window_id"]: d["scale_to_g"] for d in pre.report["units"]["days"]}
    raw = raw.sort_values("timestamp_ms", kind="stable", ignore_index=True)
    u = raw.drop_duplicates("timestamp_ms")
    t = u.timestamp_ms.to_numpy()
    dt = np.diff(t)
    scale = (u.timestamp_ms // 86400000).map(scales).to_numpy(dtype=float)
    step = np.sqrt(sum(np.diff(u[c].to_numpy() * scale) ** 2 for c in "xyz"))
    keep = (dt > 0) & (dt < 500) & np.isfinite(step) & (scale[1:] == scale[:-1])
    k = (t[1:][keep] - first_epoch_ms) // 10000
    v = 1000 * step[keep] / dt[keep]
    n = np.bincount(k, minlength=n_epochs)
    total = np.bincount(k, weights=v, minlength=n_epochs)
    value = np.divide(total, n, out=np.full(n_epochs, np.nan), where=n > 0)
    return value, n, np.bincount(k, weights=dt[keep] < 150, minlength=n_epochs)


def measure(table, name, column="value"):
    part = table[table["measure_id"] == name].sort_values("epoch_start_ms")
    return part[column].to_numpy(dtype=float, na_value=np.nan)


def same(a, b):
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


def plain(table, by):
    """Sorted, with word columns as plain words, for exact comparison."""
    words = [c for c in table if isinstance(table[c].dtype, pd.CategoricalDtype)]
    return (
        table.astype(dict.fromkeys(words, object))
        .sort_values(by)
        .reset_index(drop=True)
    )


# 1. Units ---------------------------------------------------------------------


def test_runner_equals_direct_calls_for_every_measure(tmp_path):
    frame = rows(T0 + 60_000, 3600, jitter=8, seed=1)
    result = one(tmp_path, {"acc_U1_1.csv": frame}, T0, T0 + 2 * HOUR, measures=ALL)
    raw, pre, q, miss, names, features = direct(frame, (T0, T0 + 2 * HOUR))
    quality = result.tables["quality_epoch"]
    assert np.array_equal(quality["epoch_start_ms"], q["epoch_start_ms"])
    for column in q.columns:
        assert np.array_equal(quality[column].to_numpy(), q[column].to_numpy()), column
    assert list(quality["state"].astype(str)) == list(miss["state"].astype(str))
    for column in ("n_slots_empty",):
        assert np.array_equal(quality[column], miss[column])
    assert same(quality["slot_occupancy"], miss["slot_occupancy"])
    assert np.array_equal(quality["empty_onset"], miss["empty_onset"])
    epochs = result.tables["features_epoch"]
    for name in ALL[1:]:
        part = features[features["feature"] == names[name]]
        got = epochs[epochs["measure_id"] == name]
        assert same(got["value"], part["value"]), name  # max abs difference 0
        assert np.array_equal(got["n_used"], part["n_used"])
        assert list(got["reason"].astype(object).fillna("")) == list(
            part["reason"].astype(object).fillna("")
        )
        assert set(got["unit"].astype(str)) == {MEASURES[name].unit}
    value, n, _ = study_replay(raw, pre, int(q["epoch_start_ms"].iloc[0]), len(q))
    assert same(measure(epochs, "original_jerk"), value)
    assert np.array_equal(measure(epochs, "original_jerk", "n_used"), n)
    # The run stamp is the package's own, for the same rows and file column.
    stamped = preprocess(
        raw.assign(source_file=np.int32(0)), window=(T0, T0 + 2 * HOUR)
    )
    assert result.run_id == stamped.report["run_id"]
    assert quality.attrs == {"cortex2.acc.run_id": result.run_id}


def test_equivalent_g_and_m_s2_recordings_agree(tmp_path):
    out = {}
    for unit, scale in (("g", 1.0), ("m_s2", G)):
        frame = rows(T0 + 60_000, 3600, seed=2, scale=scale)
        result = one(
            tmp_path / unit, {"acc_U1_1.csv": frame}, T0, T0 + 2 * HOUR, measures=ALL
        )
        assert result.tables["sampling"]["units_resolved"].iloc[0] == unit
        out[unit] = result.tables["features_epoch"]
    worst = 0.0
    for name in ALL:
        a, b = measure(out["g"], name), measure(out["m_s2"], name)
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
        both = ~np.isnan(a)
        worst = max(worst, float(np.max(np.abs(a[both] - b[both]) / np.abs(a[both]))))
    # Only the division by 9.80665 differs: round-off, far below any reported digit.
    assert worst < 1e-11
    # Static gravity: about 1 g and almost no ENMO. Movement: more of both.
    vm = measure(out["g"], "vector_magnitude_native_5hz")
    enmo = measure(out["g"], "enmo_native_5hz")
    mad = measure(out["g"], "mad_native_5hz")
    still, moving = slice(10, 170), slice(200, 360)
    assert np.all(np.abs(vm[still] - 1) < 0.01)
    assert np.all(enmo[still] < 5) and np.all(enmo[moving] > 20)
    assert np.all(mad[still] < 5) and np.all(mad[moving] > 50)


# 2. The review's 60-second fixture ---------------------------------------------


def fixture():
    t = T0 + 200 * np.arange(300)
    s = np.arange(300) / 5
    return pd.DataFrame(
        {
            "timestamp": t,
            "x": 0.2 * np.sin(s),
            "y": 0.1 * np.cos(1.3 * s),
            "z": 1 + 0.05 * np.sin(0.7 * s),
            "unit": "g",
        }
    )


def test_one_missing_x_keeps_299_of_300_slots(tmp_path):
    frame = fixture()
    frame.loc[120, "x"] = np.nan
    result = one(tmp_path, {"acc_U1_1.csv": frame}, T0, T0 + 60_000)
    tables = result.tables
    assert tables["integrity"]["rows_axis_unusable"].iloc[0] == 1
    assert tables["integrity"]["rows_delivered"].iloc[0] == 300
    assert tables["sampling"]["n_invalid_non_finite"].iloc[0] == 1
    study = tables["quality_study"].iloc[0]
    assert (study["n_slots_occupied"], study["n_slots_expected"]) == (299, 300)
    assert study["slot_occupancy"] == 299 / 300  # pooled first, divided once
    assert study["n_native_invalid"] == 1 and study["n_native_valid"] == 299
    assert study["observation_state"] == "observed"


def test_duplicates_and_short_intervals_keep_three_jerks_apart(tmp_path):
    frame = fixture()
    conflict = frame.iloc[100:105].copy()
    conflict[["x", "y", "z"]] *= 1.5  # same timestamps, other values
    short = frame.iloc[200:220].copy()
    short["timestamp"] += 40  # 40 ms after a sample
    full = pd.concat([frame, conflict, short], ignore_index=True)
    jerks = ["original_jerk", "jerk_lamp_native_5hz", "jerk_native_5hz"]
    result = one(tmp_path, {"acc_U1_1.csv": full}, T0, T0 + 60_000, measures=jerks)
    raw, pre, _, _, names, features = direct(full, (T0, T0 + 60_000))
    epochs = result.tables["features_epoch"]
    sampling = result.tables["sampling"].iloc[0]
    assert sampling["n_duplicate_time_rows"] == 5
    assert sampling["n_same_ms_conflict"] == 5
    assert sampling["n_exact_replay_rows"] == 0
    # The replay: stable keep-first, equal pair weights, short pairs counted.
    value, n, short_pairs = study_replay(raw, pre, T0, 6)
    assert same(measure(epochs, "original_jerk"), value)
    assert np.array_equal(measure(epochs, "original_jerk", "n_used"), n)
    assert np.array_equal(
        measure(epochs, "original_jerk", "n_short_pairs"), short_pairs
    )
    assert short_pairs.sum() == 20  # each added row is 40 ms after a sample
    # The two package jerks, each equal to its own direct call.
    for name in jerks[1:]:
        part = features[features["feature"] == names[name]]
        assert same(measure(epochs, name), part["value"])
    # Three identities: no two series are the same.
    series = [measure(epochs, name) for name in jerks]
    for i in range(3):
        for j in range(i + 1, 3):
            assert not same(series[i], series[j])
    assert "jerk_native_5hz" not in REPORTING_MEASURES


# 3. Files, devices, episodes and sources --------------------------------------


def irregular():
    # 100 ms into the 200 ms bins, so jitter does not cross a bin edge.
    frame = rows(T0 + 5 * 60_000 + 100, 3000, jitter=15, seed=3)
    keep = np.ones(len(frame), bool)
    keep[2000:2040] = False  # 8 s gap
    keep[6000:9000] = False  # 10 min gap
    keep[np.random.default_rng(3).random(len(frame)) < 0.02] = False
    return frame[keep].reset_index(drop=True)


def test_split_and_unsplit_input_agree(tmp_path):
    # The device id, not the timing, makes the three files one recording.
    frame = irregular().assign(device_id="phone")
    whole = one(tmp_path / "a", {"acc_U1_1.csv": frame}, T0, T0 + HOUR)
    cuts = [0, 1234, 7001, len(frame)]
    parts = {
        f"acc_U1_{i + 1}.csv": frame.iloc[a:b]
        for i, (a, b) in enumerate(itertools.pairwise(cuts))
    }
    small = profile(ingestion={"chunk_rows": 997})
    split = one(tmp_path / "b", parts, T0, T0 + HOUR, small)
    drop = ["study_id", "participant_id", "episode_id"]
    for name in ("quality_epoch", "features_epoch", "quality_hour", "features_hour"):
        a, b = (
            whole.tables[name].drop(columns=drop),
            split.tables[name].drop(columns=drop),
        )
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    audit = split.tables["sampling"].iloc[0]
    assert audit["n_files_delivering"] == 3 and audit["files_chronological"]
    assert audit["n_file_pairs_overlapping"] == 0
    # A file edge is not a gap: both runs see the same gaps, no more.
    assert (
        whole.tables["quality_study"]["n_empty_onsets"].iloc[0]
        == split.tables["quality_study"]["n_empty_onsets"].iloc[0]
    )


def test_overlapping_files_are_audited_before_any_sort(tmp_path):
    frame = irregular().assign(device_id="phone")
    files = {
        "acc_U1_1.csv": frame.iloc[4000:],  # the later part is exported first
        "acc_U1_2.csv": frame.iloc[:5000],  # 1000 rows replayed
    }
    result = one(tmp_path / "a", files, T0, T0 + HOUR)
    audit = result.tables["sampling"].iloc[0]
    assert audit["n_rows_delivered"] == len(frame) + 1000
    assert audit["n_exact_replay_rows"] == 1000
    assert audit["n_file_pairs_overlapping"] == 1
    assert not audit["files_chronological"]
    assert audit["n_cross_file_backsteps"] == 1
    clean = one(tmp_path / "b", {"acc_U1_1.csv": frame}, T0, T0 + HOUR)
    assert same(
        result.tables["features_epoch"]["value"],
        clean.tables["features_epoch"]["value"],
    )


def test_devices_are_never_mixed(tmp_path):
    a = rows(T0 + 60_000, 1800, seed=4).assign(device_id="phone_a", unit="g")
    b = rows(T0 + 60_100, 1800, seed=5).assign(device_id="phone_b", unit="g")
    both = pd.concat([a, b]).sort_values("timestamp", kind="stable", ignore_index=True)
    mixed = one(tmp_path / "ab", {"acc_U1_1.csv": both}, T0, T0 + HOUR)
    assert mixed.tables["integrity"]["n_devices"].iloc[0] == 2
    assert mixed.status["source_state"] == "observed"
    for device, frame in (("phone_a", a), ("phone_b", b)):
        alone = one(tmp_path / device, {"acc_U1_1.csv": frame}, T0, T0 + HOUR)
        for name in ("features_epoch", "quality_epoch"):
            got = mixed.tables[name]
            got = got[got["device_id"] == device].reset_index(drop=True)
            want = alone.tables[name]
            column = "value" if name == "features_epoch" else "n_slots_occupied"
            assert same(got[column], want[column]), (device, name)
    # Without the column the device is unknown, and says so.
    plain = one(
        tmp_path / "plain", {"acc_U1_1.csv": a.drop(columns="device_id")}, T0, T0 + HOUR
    )
    assert plain.tables["sampling"]["device_id"].iloc[0] == "unknown"
    assert plain.tables["sampling"]["device_state"].iloc[0] == "unknown"
    assert not plain.tables["integrity"]["device_column_present"].iloc[0]


def test_episode_bounds_are_half_open_and_rows_reconcile(tmp_path):
    # 20 minutes from T0, a row every 200 ms. The unit is declared: the second
    # episode holds movement only, so its unit could not be detected.
    frame = rows(T0, 1200, seed=6).assign(unit="g")
    cut = T0 + 600_000
    text = (
        frame.to_csv(index=False, float_format="%.17g")
        + "not-a-time,0,0,1,g\n,0,0,1,g\n"
    )
    reader = reader_for(
        tmp_path,
        {"acc_U1_1.csv": text},
        [("E1", "P1", "U1", T0, cut), ("E2", "P1", "U1", cut, T0 + 1_200_000)],
    )
    first = run_episode(reader, "E1", profile(), tmp_path / "s")
    second = run_episode(reader, "E2", profile(), tmp_path / "s")
    for result, n in ((first, 3000), (second, 3000)):
        row = result.tables["integrity"].iloc[0]
        assert row["rows_read"] == 6002 and row["rows_without_time"] == 2
        assert row["rows_delivered"] == n
        assert row["rows_read"] == (
            row["rows_without_time"]
            + row["rows_outside_episode"]
            + row["rows_delivered"]
        )
        assert result.tables["sampling"]["n_rows_processed"].iloc[0] == n
    # The row at the cut belongs to the second episode only; no epoch is shared.
    a, b = first.tables["quality_epoch"], second.tables["quality_epoch"]
    assert a["epoch_start_ms"].max() + 10_000 == cut == b["epoch_start_ms"].min()
    # No pair crosses the cut: the second episode's first epoch has 49 pairs.
    jerk = second.tables["features_epoch"]
    assert measure(jerk, "original_jerk", "n_used")[0] == 49


@pytest.mark.parametrize(
    "files, state",
    [
        ({}, "no_source_file"),
        ({"acc_U1_1.csv": None}, "source_empty"),
        ({"acc_U1_1.csv": "timestamp,x,y,z\n"}, "source_empty"),
        ({"acc_U1_1.csv": "time,a,b\n1,2,3\n"}, "source_unreadable"),
    ],
)
def test_missing_input_is_not_an_empty_window(tmp_path, files, state):
    result = one(tmp_path, files, T0, T0 + HOUR)
    assert result.status["processing_state"] == "complete"
    assert result.status["source_state"] == state
    assert len(result.tables["quality_epoch"]) == 0
    hour = result.tables["quality_hour"].iloc[0]
    assert hour["observation_state"] == state and pd.isna(hour["n_slots_expected"])
    assert np.isnan(hour["slot_occupancy"])
    feature = result.tables["features_hour"]
    assert feature["value"].isna().all() and set(feature["reason"]) == {state}
    eligible = result.tables["eligibility_hour"]
    assert eligible["n_epochs_passed"].isna().all()  # unknown, not zero


def test_known_empty_episode_gives_valid_zeros(tmp_path):
    elsewhere = rows(T0 + 5 * HOUR, 600, seed=7)
    result = one(tmp_path, {"acc_U1_1.csv": elsewhere}, T0, T0 + HOUR)
    assert result.status["source_state"] == "no_observation_in_episode"
    assert result.tables["integrity"]["n_files_opened"].iloc[0] == 0
    quality = result.tables["quality_epoch"]
    assert len(quality) == 360 and set(quality["state"]) == {"no_samples"}
    hour = result.tables["quality_hour"].iloc[0]
    assert hour["observation_state"] == "no_observation"
    assert hour["n_slots_occupied"] == 0 and hour["slot_occupancy"] == 0.0
    assert hour["n_state_no_samples"] == 360
    eligible = result.tables["eligibility_hour"]
    assert (eligible["n_epochs_passed"] == 0).all()
    assert (eligible["epoch_coverage"] == 0).all() and eligible["value"].isna().all()
    assert set(result.tables["features_hour"]["reason"]) == {"no_available_epoch"}


def test_unreadable_file_is_reported_or_fatal(tmp_path):
    files = {
        "acc_U1_1.csv": rows(T0 + 60_000, 900, seed=8),
        "acc_U1_2.csv": "time,a,b\n1,2,3\n",
    }
    result = one(tmp_path / "skip", files, T0, T0 + HOUR)
    row = result.tables["integrity"].iloc[0]
    assert result.status["source_state"] == "observed"
    assert (row["n_files_unreadable"], row["n_files_readable"]) == (1, 1)
    strict = profile(ingestion={"unreadable_files": "fail"})
    with pytest.raises(OSError, match="cannot be read"):
        one(tmp_path / "fail", files, T0, T0 + HOUR, strict)


def test_seven_states_and_onsets_pool_without_loss(tmp_path):
    result = one(tmp_path, {"acc_U1_1.csv": irregular()}, T0, T0 + HOUR)
    quality = result.tables["quality_epoch"]
    assert list(quality["state"].cat.categories) == list(MISSINGNESS_STATES)
    hours = result.tables["quality_hour"]
    counts = hours[[f"n_state_{s}" for s in MISSINGNESS_STATES]].sum(axis=1)
    assert (counts == hours["n_epochs_processed"]).all()
    assert hours["n_empty_onsets"].sum() == quality["empty_onset"].sum() > 0
    study = result.tables["quality_study"].iloc[0]
    assert (
        study["slot_occupancy"]
        == quality["n_slots_occupied"].sum() / quality["n_slots_expected"].sum()
    )
    assert study["n_slots_empty"] == quality["n_slots_empty"].sum()


# 4. Clock, windows and screen --------------------------------------------------


def ny(text):
    return int(pd.Timestamp(text, tz="America/New_York").value // 1_000_000)


@pytest.mark.parametrize(
    "start, end, hours",
    [
        ("2025-03-08 04:00", "2025-03-10 04:00", 23),
        ("2025-11-01 04:00", "2025-11-03 04:00", 25),
    ],
)
def test_new_york_study_days_of_23_and_25_hours(start, end, hours):
    time = TimeSettings(
        timezone="America/New_York", resolutions=["hour", "day", "elapsed_day", "study"]
    )
    windows = build_windows(ny(start), ny(end), time)
    day = windows["day"]
    assert list(day["end_ms"] - day["start_ms"]) == [hours * HOUR, 24 * HOUR]
    assert list(day["window_id"]) == [
        start[:10],
        str(pd.Timestamp(start[:10]).date() + pd.Timedelta(days=1)),
    ]
    assert day["start_ms"].iloc[0] == ny(start) and day["end_ms"].iloc[1] == ny(end)
    # Elapsed days are 24 h from the episode start: not the study days.
    elapsed = windows["elapsed_day"]
    total = hours + 24
    assert len(elapsed) == -(-total // 24)
    assert (elapsed["nominal_end_ms"] - elapsed["nominal_start_ms"] == DAY).all()
    assert not set(elapsed["window_id"]) & set(day["window_id"])
    assert (
        elapsed["end_ms"].iloc[0] - elapsed["start_ms"].iloc[0] == DAY != hours * HOUR
    )
    assert (elapsed["end_ms"].iloc[-1] - elapsed["start_ms"].iloc[-1]) == (
        total - 1
    ) % 24 * HOUR + HOUR
    hour = windows["hour"]
    assert len(hour) == hours + 24 and (hour["end_ms"] - hour["start_ms"] == HOUR).all()
    assert hour["window_id"].is_unique  # the repeated autumn hour is two windows
    assert (hour.groupby("local_date").size() == [hours, 24]).all()


def test_partial_edges_keep_nominal_bounds():
    time = TimeSettings(timezone="America/New_York", resolutions=["hour", "day"])
    start, end = ny("2025-06-02 10:20"), ny("2025-06-03 02:45")
    windows = build_windows(start, end, time)
    day, hour = windows["day"].iloc[0], windows["hour"]
    assert len(windows["day"]) == 1
    assert (day["start_ms"], day["end_ms"]) == (start, end)
    assert (day["nominal_start_ms"], day["nominal_end_ms"]) == (
        ny("2025-06-02 04:00"),
        ny("2025-06-03 04:00"),
    )
    assert hour["start_ms"].iloc[0] == start and hour["nominal_start_ms"].iloc[0] == ny(
        "2025-06-02 10:00"
    )
    assert hour["end_ms"].iloc[-1] == end and hour["nominal_end_ms"].iloc[-1] == ny(
        "2025-06-03 03:00"
    )


def test_supplied_windows_are_clipped_not_rounded_and_never_prorated(tmp_path):
    frame = rows(T0, 1800, seed=9)
    supplied = pd.DataFrame(
        {
            "participant_id": ["P1", "P1", "P1", "P2"],
            "window_id": ["odd", "before", "tiny", "other"],
            "start_ms": [T0 + 123_457, T0 - HOUR, T0 + 5_001, T0],
            "end_ms": [T0 + 987_654, T0 + 60_000, T0 + 9_999, T0 + HOUR],
        }
    )
    prof = profile(time={"timezone": "UTC", "resolutions": ["window"]})
    result = one(
        tmp_path,
        {"acc_U1_1.csv": frame},
        T0,
        T0 + HOUR,
        prof,
        supplied_windows=supplied,
        # Windows without an episode_id need every episode of the study.
        all_episodes=pd.DataFrame(
            {
                "episode_id": ["E1", "E2"],
                "participant_id": ["P1", "P2"],
                "source_participant_id": ["U1", "U2"],
                "start_ms": T0,
                "end_ms": T0 + HOUR,
            }
        ),
    )
    quality = result.tables["quality_window"].set_index("window_id")
    assert list(quality.index) == ["odd", "before", "tiny"]  # P2's window is not P1's
    odd = quality.loc["odd"]
    assert (odd["start_ms"], odd["end_ms"]) == (T0 + 123_457, T0 + 987_654)
    assert odd["expected_epochs"] == (987_654 - 123_457) / 10_000
    assert (odd["n_epochs_inside"], odd["n_epochs_straddling"]) == (85, 2)
    before = quality.loc["before"]
    assert before["is_clipped"] and before["start_ms"] == T0
    assert before["nominal_start_ms"] == T0 - HOUR and before["n_epochs_inside"] == 6
    tiny = quality.loc["tiny"]
    assert (tiny["n_epochs_inside"], tiny["n_epochs_straddling"]) == (0, 1)
    features = result.tables["features_window"]
    assert set(features[features["window_id"] == "tiny"]["reason"]) == {
        "no_whole_epoch_in_window"
    }
    # Equal-epoch mean of the whole epochs inside: no weight, no share of an edge.
    epochs = result.tables["features_epoch"]
    for name in FOUR:
        part = epochs[epochs["measure_id"] == name]
        inside = part[
            (part["epoch_start_ms"] >= T0 + 123_457)
            & (part["epoch_start_ms"] + 10_000 <= T0 + 987_654)
        ]
        got = features[
            (features["window_id"] == "odd") & (features["measure_id"] == name)
        ]
        assert got["n_epochs_available"].iloc[0] == 85
        # Summation order differs from numpy's pairwise mean: a few ulp.
        assert got["value"].iloc[0] == pytest.approx(inside["value"].mean(), rel=1e-13)


class Screen:
    """A screen source for tests."""

    def __init__(self, events=None, error=None):
        self.table = events
        self.error = error

    def fingerprint(self, source_id):
        return "test"

    def events(self, episode_id):
        if self.error is not None:
            raise self.error
        return self.table


def screen_events(*pairs):
    return pd.DataFrame(
        {
            "timestamp_ms": np.array([T0 + t for t, _ in pairs], dtype="int64"),
            "event": [e for _, e in pairs],
        }
    )


def test_lock_then_unlock_is_not_screen_off(tmp_path):
    frame = fixture().drop(columns="unit")
    frame = pd.concat(
        [frame.assign(timestamp=frame["timestamp"] + 60_000 * i) for i in range(10)]
    )
    frame[["x", "y"]] = 0.0
    frame["z"] = 1.0
    frame["unit"] = "g"
    prof = profile(context={})
    files = {"acc_U1_1.csv": frame}
    locked = one(
        tmp_path / "lock",
        files,
        T0,
        T0 + 600_000,
        prof,
        screen=Screen(screen_events((60_000, "lock"), (120_000, "unlock"))),
    )
    day = locked.tables["context_day"].iloc[0]
    assert day["screen_state"] == "available"
    assert day["screen_off_observed_ms"] == 0  # the light policy would give 60 s
    assert pd.isna(day["screen_off_inactive_duration_ms"])
    assert day["inactive_duration_ms"] == day["observed_ms"] == 599_800
    off = one(
        tmp_path / "off",
        files,
        T0,
        T0 + 600_000,
        prof,
        screen=Screen(screen_events((60_000, "screen_off"), (120_000, "screen_on"))),
    )
    day = off.tables["context_day"].iloc[0]
    assert day["screen_off_observed_ms"] == 60_000
    assert day["screen_off_inactive_duration_ms"] == 60_000
    # Low motion is found without any screen stream; screen fields stay empty.
    none = one(tmp_path / "none", files, T0, T0 + 600_000, prof)
    day = none.tables["context_day"].iloc[0]
    assert (
        day["screen_state"] == "not_configured"
        and day["inactive_duration_ms"] == 599_800
    )
    assert pd.isna(day["screen_off_observed_ms"])


# 5. Requests, reuse and optional streams ---------------------------------------


def test_single_measure_request_agrees_with_combined_call(tmp_path):
    files = {"acc_U1_1.csv": irregular()}
    combined = one(tmp_path / "all", files, T0, T0 + HOUR)
    keys = ["device_id", "measure_id"]
    for name in FOUR:
        single = one(tmp_path / name, files, T0, T0 + HOUR, measures=name)
        assert single.measures == (name,)
        for table, by in (
            ("features_epoch", [*keys, "epoch_start_ms"]),
            ("features_hour", [*keys, "window_id"]),
        ):
            a = combined.tables[table]
            a = plain(a[a["measure_id"] == name], by)
            pd.testing.assert_frame_equal(
                a, plain(single.tables[table], by), check_exact=True
            )
        mad = name == "mad_native_5hz"
        own = "mad_candidate_v1" if mad else "per_feature_v2"
        a = combined.tables["eligibility_epoch"]
        a = a[(a["profile"] == own) & (a["target"] == name)]
        b = single.tables["eligibility_epoch"]
        assert set(b["profile"]) == {own}  # no common mask from a subset
        for column in ("rule_result", "is_computable", "is_eligible", "reason"):
            assert list(a[column].astype(str)) == list(b[column].astype(str))
        assert set(single.status["eligibility_skipped"]) == {
            "three_measure_common_v1",
            "four_measure_common_candidate_v2",
        }
    # A measure's rows equal the package's all-feature call, whatever was asked.
    _, _, _, _, names, features = direct(files["acc_U1_1.csv"], (T0, T0 + HOUR))
    part = features[features["feature"] == names["mad_native_5hz"]]
    got = single.tables["features_epoch"]
    assert list(got["reason"].astype(object).fillna("")) == list(
        part["reason"].astype(object).fillna("")
    )
    assert "no_rows" in set(part["reason"].dropna())
    # Quality and missingness on their own: no measure is needed for them.
    assert same(
        combined.tables["quality_epoch"]["slot_occupancy"],
        single.tables["quality_epoch"]["slot_occupancy"],
    )


def test_stored_measures_are_reused_and_a_new_one_rereads(tmp_path):
    files = {"acc_U1_1.csv": irregular()}
    reader = reader_for(tmp_path, files, [("E1", "P1", "U1", T0, T0 + HOUR)])
    store = AccProductStore(tmp_path / "store")
    first = run_episode(reader, "E1", profile(), store)
    assert first.status["raw_read"] and first.status["raw_read_reason"] == "first_run"
    again = run_episode(reader, "E1", profile(), store, measures="mad_native_5hz")
    assert not again.status["raw_read"] and again.status["stage_features"] == "reused"
    assert reader.adapter.n_files_opened == 1
    more = run_episode(
        reader, "E1", profile(), store, measures=["mad_native_5hz", "jerk_native_5hz"]
    )
    assert more.status["raw_read_reason"] == "measure_not_stored"
    assert more.status["stage_quality"] == "reused"
    assert more.status["stage_features"] == "partly_reused"
    assert more.run_id == first.run_id
    a = first.tables["features_epoch"]
    assert same(
        measure(a, "mad_native_5hz"),
        measure(more.tables["features_epoch"], "mad_native_5hz"),
    )


def test_eligibility_change_reuses_saved_quality_without_raw(tmp_path):
    files = {"acc_U1_1.csv": irregular()}
    episodes = [("E1", "P1", "U1", T0, T0 + HOUR)]
    store = tmp_path / "store"
    opened = reader_for(tmp_path, files, episodes)
    first = run_episode(opened, "E1", profile(), store)
    saved = AccProductStore(store).folder("quality", first.unit)
    saved = saved / "quality_epoch.parquet"
    before = saved.read_bytes()
    strict = profile(
        eligibility={
            "strict": {
                "kind": "common",
                "measures": FOUR,
                "rule_status": "candidate",
                "min_occupied_slots": {"mad_native_5hz": 50},
                "min_n_used": {"original_jerk": 50},
                "min_window_epoch_coverage": 0.5,
            }
        }
    )
    closed = EpisodeReader(
        AccelerometerExportAdapter(
            study_id="synthetic", records=opened.adapter.records, allow_reads=False
        ),
        opened.episodes,
    )
    second = run_episode(closed, "E1", strict, store)
    assert closed.adapter.n_files_opened == 0 and not second.status["raw_read"]
    assert second.status["stage_quality"] == second.status["stage_features"] == "reused"
    assert second.status["stage_windows"] == "reused"
    assert second.status["stage_eligibility"] == "computed"
    assert saved.read_bytes() == before
    pd.testing.assert_frame_equal(
        first.tables["quality_epoch"], second.tables["quality_epoch"]
    )
    pd.testing.assert_frame_equal(
        first.tables["features_hour"], second.tables["features_hour"]
    )
    loose = first.tables["eligibility_epoch"]
    loose = loose[loose["profile"] == "four_measure_common_candidate_v2"]
    loose = (loose["rule_result"] == "passed").sum()
    tight = (second.tables["eligibility_epoch"]["rule_result"] == "passed").sum()
    assert 0 < tight < loose
    hour = second.tables["eligibility_hour"]
    assert set(hour["reason"]) <= {"rule_passed", "insufficient_epoch_coverage"}
    assert set(hour["rule_result"]) <= {"passed", "failed"}
    assert hour["is_eligible"].isna().all()  # a candidate decides nothing
    # A measure that was never stored cannot come from summaries.
    with pytest.raises(RawReadNotAllowed):
        run_episode(closed, "E1", strict, store, measures=["jerk_native_5hz"])


def test_rules_never_change_a_value_or_a_count(tmp_path):
    result = one(tmp_path, {"acc_U1_1.csv": irregular()}, T0, T0 + HOUR)
    quality = result.tables["quality_epoch"]
    epochs = result.tables["features_epoch"]
    mask = result.tables["eligibility_epoch"]
    passed = {}
    for name in FOUR:
        own = "mad_candidate_v1" if name == "mad_native_5hz" else "per_feature_v2"
        part = mask[(mask["profile"] == own) & (mask["target"] == name)]
        value = measure(epochs, name)
        ok = (part["rule_result"] == "passed").to_numpy()
        assert not np.isnan(value[ok]).any() and ok.any()
        assert np.array_equal(part["is_computable"], ~np.isnan(value))
        missing = (part["rule_result"] == "unavailable").to_numpy()
        assert np.array_equal(missing, np.isnan(value)) and missing.any()
        full = (quality["window_ms"] == 10_000) & (quality["ms_run_binned"] == 10_000)
        want = full.to_numpy() & ~np.isnan(value) & ~quality["other_rate"].to_numpy()
        want &= measure(epochs, name, "n_used") >= 45
        if own == "mad_candidate_v1":
            want &= quality["n_slots_occupied"].to_numpy() >= 45
            assert set(part["rule_status"]) == {"candidate"}
            assert part["is_eligible"].isna().all()  # it decides nothing
            # MAD exists in epochs its candidate rule fails.
            assert (~np.isnan(value) & ~ok).any()
        else:
            assert set(part["rule_status"]) == {"study_rule"}
            assert np.array_equal(part["is_eligible"].to_numpy(dtype=bool), ok)
        assert np.array_equal(ok, want), name
        passed[name] = ok
    for rule, names in (
        ("three_measure_common_v1", FOUR[:3]),
        ("four_measure_common_candidate_v2", FOUR),
    ):
        common = mask[mask["profile"] == rule]
        got = (common["rule_result"] == "passed").to_numpy()
        assert np.array_equal(got, np.logical_and.reduce([passed[n] for n in names]))
        assert common["is_eligible"].isna().all() == rule.startswith("four")
    # No window rule is set: a window is unassessed, not False.
    hour = result.tables["eligibility_hour"]
    assert hour["is_eligible"].isna().all() and set(hour["reason"]) == {"no_rule"}
    assert set(hour["rule_result"]) == {"unassessed"}


def test_failed_optional_stream_leaves_the_four_measures_unchanged(tmp_path):
    files = {"acc_U1_1.csv": irregular()}
    plain = one(tmp_path / "plain", files, T0, T0 + HOUR)
    broken = one(
        tmp_path / "broken",
        files,
        T0,
        T0 + HOUR,
        profile(context={}),
        screen=Screen(error=KeyError("representation")),
    )
    assert broken.status["processing_state"] == "complete"
    state = broken.tables["context_state"].set_index("stream")
    assert state.loc["screen", "stream_state"] == "failed"
    assert state.loc["screen", "stream_error"] == "KeyError"
    assert state.loc["low_motion", "stream_state"] == "available"
    day = broken.tables["context_day"]
    assert (
        day["screen_off_observed_ms"].isna().all() and day["observed_ms"].notna().all()
    )
    for name in (
        "features_epoch",
        "quality_epoch",
        "features_hour",
        "eligibility_hour",
    ):
        pd.testing.assert_frame_equal(
            plain.tables[name], broken.tables[name], check_exact=True
        )
    odd = one(
        tmp_path / "odd",
        files,
        T0,
        T0 + HOUR,
        profile(context={}),
        screen=Screen(screen_events((1000, "not_an_event"))),
    )
    assert (
        odd.tables["context_state"].set_index("stream").loc["screen", "stream_state"]
        == "failed"
    )
    pd.testing.assert_frame_equal(
        plain.tables["features_epoch"], odd.tables["features_epoch"]
    )


# Policies, bounds and published tables ----------------------------------------


def restated_study(frames):
    """The study's per-UTC-day policy, restated from its scripts."""
    raw_all = pd.concat(frames, ignore_index=True).rename(
        columns={"timestamp": "timestamp_ms"}
    )
    out = []
    for _, raw in raw_all.groupby(raw_all["timestamp_ms"] // 86400000, sort=True):
        raw = raw.drop_duplicates().sort_values(
            "timestamp_ms", kind="stable", ignore_index=True
        )
        raw["unit"] = "unknown"
        groups = raw.timestamp_ms // (
            3600000 * max(1, 24 // int(np.ceil(len(raw) / 520000)))
        )
        for _, r in raw.groupby(groups, sort=False):
            if len(r) < 2 or r.timestamp_ms.nunique() < 2:
                continue
            r = r.reset_index(drop=True)
            pre = preprocess(r)
            q = quality_tables(pre, epoch_ms=10000)
            e = acc_missingness(q.epochs)
            names = intensity_feature_names(pre)
            f = acc_intensity_features(pre, q.report).epochs
            for column, name in HISTORICAL_FIELDS.items():
                if column == "original":
                    e[column], _, _ = study_replay(
                        r, pre, int(e.epoch_start_ms.iloc[0]), len(e)
                    )
                    continue
                part = f[f.feature == names[name]]
                e[column] = part.value.to_numpy()
            out.append(e)
    return pd.concat(out, ignore_index=True)


def test_historical_profile_repeats_the_study_policy(tmp_path):
    day1 = rows(T0 + 23 * HOUR, 3 * 3600, seed=10, jitter=10)  # crosses midnight UTC
    day2 = rows(T0 + 2 * DAY + 6 * HOUR, 1800, seed=11)
    lone = pd.DataFrame(
        {"timestamp": [T0 + 3 * DAY + HOUR], "x": [0.0], "y": [0.0], "z": [1.0]}
    )
    files = [pd.concat([day1, day1.iloc[-500:]]), day2, lone]
    section = load_profile(
        REPO / "configs/accelerometer/digital_clinic_historical_v2.yaml"
    )
    section["time"].update(timezone="UTC", resolutions=["day"])
    prof = AccStudyProfile.model_validate(section)
    named = {f"acc_U1_{i + 1}.csv": f for i, f in enumerate(files)}
    result = one(tmp_path, named, T0, T0 + 4 * DAY, prof)
    want = restated_study(files)
    quality, epochs = result.tables["quality_epoch"], result.tables["features_epoch"]
    # Files on other UTC days, without a device id: each is its own source. The
    # study's blocks end at midnight UTC, so no value depends on it here.
    audit = result.tables["sampling"]
    assert list(audit["device_state"]) == ["unknown_isolated"] * 3
    assert np.array_equal(quality["epoch_start_ms"], want["epoch_start_ms"])
    assert list(quality["state"].astype(str)) == list(want["state"].astype(str))
    for column, name in HISTORICAL_FIELDS.items():
        assert same(measure(epochs, name), want[column]), column  # max abs difference 0
    # The study's masks needed retired fields: this profile sets no mask.
    assert len(result.tables["eligibility_epoch"]) == 0
    audit = audit.sum(numeric_only=True)
    assert audit["n_rows_exact_replay_dropped"] == 500
    assert audit["n_rows_isolated_skipped"] == 1 and audit["n_blocks_skipped"] == 1
    # Blocks: UTC days 0 and 1, day 2, and the skipped lone row.
    assert audit["n_blocks"] == 4
    units = result.tables["sampling"]["units_resolved"].astype(str)
    assert list(units)[:2] == ["g", "g"]
    blocks = result.tables["blocks"]
    assert set(blocks["window_source"].dropna()) == {"inferred"}
    # The lone row's day was never processed, and its window says so.
    last = result.tables["quality_day"].iloc[-1]
    assert (
        last["observation_state"] == "not_processed" and last["n_epochs_processed"] == 0
    )


def test_utc_day_blocks_do_not_read_a_block_edge_as_an_interruption(tmp_path):
    frame = rows(T0 + 23 * HOUR + 1_800_000, 3600, seed=12)  # across midnight UTC
    files = {"acc_U1_1.csv": frame.assign(unit="g")}
    whole = one(tmp_path / "a", files, T0, T0 + 2 * DAY)
    daily = one(
        tmp_path / "b",
        files,
        T0,
        T0 + 2 * DAY,
        profile(signal={"block_policy": "utc_day"}),
    )
    assert daily.tables["sampling"]["n_blocks"].iloc[0] == 2
    a, b = whole.tables["quality_epoch"], daily.tables["quality_epoch"]
    assert np.array_equal(a["epoch_start_ms"], b["epoch_start_ms"])
    assert a["empty_onset"].sum() == b["empty_onset"].sum() == 1  # the true end only
    # Native measures differ only where a pair or the filter would cross midnight.
    va, vb = (
        measure(t.tables["features_epoch"], "vector_magnitude_native_5hz")
        for t in (whole, daily)
    )
    assert same(va, vb)


def test_block_and_memory_bounds_stop_before_work(tmp_path):
    small = profile(computation={"max_rows_per_block": 100})
    with pytest.raises(BlockTooLargeError, match="utc_day"):
        one(tmp_path, {"acc_U1_1.csv": rows(T0, 600)}, T0, T0 + HOUR, small)
    with pytest.raises(ValueError):
        profile(computation={"memory_fraction": 0.6})


def test_boundary_columns_equal_the_shared_classifier():
    start = np.array([0, 50, 100, 150, 250, 300])
    end = np.array([50, 120, 200, 260, 300, 400])
    for low, high in ((100, 250), (None, 250), (100, None), (None, None)):
        boundary = {"source_start_ms": low, "source_end_ms": high}
        status, available = boundary_columns(start, end, boundary)
        for i in range(len(start)):
            args = {
                "requested_start_ms": int(start[i]),
                "requested_end_ms": int(end[i]),
                "source_start_ms": low,
                "source_end_ms": high,
            }
            assert status[i] == classify_source_interval(**args).value
            if low is None and high is None:
                assert pd.isna(available[i])
            else:
                assert available[i] == source_interval_overlap(**args)["overlap_ms"]


def test_declared_source_interval_marks_windows_outside_it(tmp_path):
    intervals = pd.DataFrame(
        {
            "episode_id": ["E1"],
            "stream": ["accelerometer"],
            "boundary_source": ["export_log"],
            "source_start_ms": [T0 + HOUR],
            "source_end_ms": [T0 + 3 * HOUR],
        }
    )
    frame = rows(T0 + HOUR + 60_000, 1800, seed=13)
    result = one(
        tmp_path, {"acc_U1_1.csv": frame}, T0, T0 + 4 * HOUR, source_intervals=intervals
    )
    hour = result.tables["quality_hour"]
    assert list(hour["observation_state"]) == [
        "outside_declared_source",
        "observed",
        "no_observation",
        "outside_declared_source",
    ]
    assert list(hour["source_available_ms"]) == [0, HOUR, HOUR, 0]
    assert result.tables["quality_study"]["source_available_ms"].iloc[0] == 2 * HOUR
    reasons = (
        result.tables["features_hour"]
        .groupby("window_id", observed=True)["reason"]
        .first()
    )
    assert list(reasons.astype(object).fillna("")) == [
        "outside_declared_source",
        "",
        "no_available_epoch",
        "outside_declared_source",
    ]


def write_study(root, files, section, *, windows, screen=None, timezone="UTC"):
    (root / "raw" / "acc").mkdir(parents=True)
    for name, frame in files.items():
        frame.to_csv(root / "raw" / "acc" / name, index=False, float_format="%.17g")
    streams = {"accelerometer": {"path": "raw/acc", "filename_pattern": "acc_*.csv"}}
    if screen is not None:
        (root / "raw" / "screen").mkdir()
        for name, frame in screen.items():
            frame.to_csv(root / "raw" / "screen" / name, index=False)
        streams["screen"] = {"path": "raw/screen", "filename_pattern": "screen_*.csv"}
    pd.DataFrame(
        windows,
        columns=["participant_id", "mindlamp_uid", "clinical_start", "clinical_end"],
    ).to_csv(root / "windows.csv", index=False)
    config = root / "study.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "name": "synthetic",
                "timezone": timezone,
                "output_dir": "out",
                "windows": {"path": "windows.csv"},
                "streams": streams,
                "accelerometer": section,
            }
        )
    )
    return config


def test_study_command_publishes_checked_tables_without_raw_data(tmp_path):
    start = ny("2025-03-08 04:00")
    files = {
        "acc_U100_1.csv": rows(start + HOUR, 1800, seed=14).assign(device_id="phone"),
        "acc_U100_2.csv": rows(start + 30 * HOUR, 1800, seed=15).assign(
            device_id="phone"
        ),
        "acc_U999_1.csv": rows(start, 60, seed=16),  # not in the study: never scanned
    }
    screen = {
        "screen_U100_1.csv": pd.DataFrame(
            {
                "timestamp": [start + HOUR + 60_000, start + HOUR + 120_000],
                "representation": ["screen_off", "screen_on"],
            }
        )
    }
    config = write_study(
        tmp_path,
        files,
        str(REPO / "configs/accelerometer/four_measure_v2.yaml"),
        windows=[
            ("P1", "U100", "2025-03-08", "2025-03-09"),
            ("P2", "U200", "2025-03-08", "2025-03-08"),
        ],
        screen=screen,
        timezone="America/New_York",
    )
    assert main(["--config", str(config)]) == 0
    root = tmp_path / "out" / "accelerometer_observed" / "four_measure"
    status, footer = read_study_table(root / "tables" / "status.parquet")
    assert footer["table"] == "acc_study_status" and footer["stage"] == "study"
    assert list(status["source_state"]) == ["observed", "no_source_file"]
    assert list(status["raw_read"]) == [True, False]
    # Local study days: 23 h then 24 h, from 04:00 New York time.
    day, _ = read_study_table(root / "tables" / "quality_day.parquet")
    own = day[day["participant_id"] == "P1"]
    assert list(own["window_ms"]) == [23 * HOUR, 24 * HOUR]
    assert own["start_ms"].iloc[0] == start
    context, _ = read_study_table(root / "tables" / "context_day.parquet")
    assert context["screen_off_observed_ms"].iloc[0] == 60_000
    # Every published and saved table: footer, schema name, and no raw column.
    raw_names = {"timestamp_ms", "timestamp", "x", "y", "z", "x_g", "y_g", "z_g"}
    paths = sorted((root / "tables").glob("*.parquet")) + sorted(
        (root / "products").rglob("*.parquet")
    )
    assert len(paths) > 30
    for path in paths:
        schema = pq.read_schema(path)
        footer = json.loads(schema.metadata[METADATA_KEY])
        assert footer["table"] in list_study_schemas(), path
        assert footer["schema_version"] == study_schema(footer["table"])["version"]
        assert not raw_names & set(schema.names), path
    epochs = read_epoch_table(root, "features_epoch", member="mad_native_5hz")
    assert set(epochs["measure_id"]) == {"mad_native_5hz"} and len(epochs) > 0
    assert (epochs["epoch_start_ms"] % 10_000 == 0).all()
    # Nothing that names a person or a path in the run summary or stage records.
    text = (root / "run.json").read_text() + "".join(
        p.read_text() for p in (root / "products").rglob("record.json")
    )
    for word in ("U100", "P1__", str(tmp_path)):
        assert word not in text
    assert not list(root.rglob("*.tmp")) and not list(root.glob(".tables*"))
    summary = json.loads((root / "run.json").read_text())
    assert summary["n_raw_reads"] == 1 and summary["measures"] == FOUR
    manifest = pd.read_parquet(root / "inventory" / "source_files.parquet")
    assert set(manifest["source_participant_id"]) == {"U100"}
    # Again: nothing is read, everything is reused, the tables are the same.
    before = (root / "tables" / "features_day.parquet").read_bytes()
    again = run_accelerometer_study(config, eligibility_only=True)
    assert again["n_raw_reads"] == 0 and again["processing_state"] == {"complete": 2}
    assert set(again["stages"]["quality"]) == {"reused"}
    assert (root / "tables" / "features_day.parquet").read_bytes() == before


def test_study_run_records_a_failed_episode_and_goes_on(tmp_path):
    files = {
        "acc_U1_1.csv": rows(T0 + HOUR, 600, seed=17),
        "acc_U2_1.csv": rows(T0 + HOUR, 60, seed=18),
    }
    section = {
        "computation": {"max_rows_per_block": 1000},
        "time": {"study_dates": "utc"},
    }
    config = write_study(
        tmp_path,
        files,
        section,
        windows=[
            ("P1", "U1", "2025-01-01", "2025-01-01"),
            ("P2", "U2", "2025-01-01", "2025-01-01"),
        ],
    )
    summary = run_accelerometer_study(config)
    assert summary["processing_state"] == {"failed": 1, "complete": 1}
    assert summary["errors"]["BlockTooLargeError"] == 1
    status, _ = read_study_table(Path(summary["root"]) / "tables" / "status.parquet")
    failed = status[status["processing_state"] == "failed"].iloc[0]
    assert failed["participant_id"] == "P1" and "max_rows_per_block" in failed["error"]
    with pytest.raises(BlockTooLargeError):
        run_accelerometer_study(config, fail_fast=True)


# Registry, schemas and the public package -------------------------------------


def test_measure_registry_file_matches_the_code():
    registry = yaml.safe_load(
        (REPO / "feature_registry" / "accelerometer_measures.yaml").read_text()
    )
    entries = registry["features"]
    assert list(entries) == [f"acc_{m}" for m in MEASURES]
    for name, m in MEASURES.items():
        entry = entries[f"acc_{name}"]
        assert entry["unit"] == m.unit and entry["display_name"] == m.display_name
        assert entry["source_stream"] == "accelerometer" and entry["measure_id"] == name
    reporting = [k for k, v in entries.items() if v["reporting_default"]]
    assert reporting == [f"acc_{m}" for m in MEASURES if m in REPORTING_MEASURES]
    shared = yaml.safe_load((REPO / "feature_registry" / "features.yaml").read_text())
    assert not set(entries) & set(shared["features"])


def test_four_reporting_measures_and_their_units():
    assert [
        (m, MEASURES[m].display_name, MEASURES[m].unit) for m in REPORTING_MEASURES
    ] == [
        ("original_jerk", "Original Jerk", "g/s"),
        ("vector_magnitude_native_5hz", "Vector Magnitude", "g"),
        ("enmo_native_5hz", "ENMO", "mg"),
        ("mad_native_5hz", "MAD", "mg"),
    ]
    assert AccStudyProfile().requested_measures() == tuple(
        m for m in MEASURES if m in FOUR
    )
    with pytest.raises(ValueError, match="Unknown measures"):
        AccStudyProfile().requested_measures(["mad"])
    for name in ("four_measure_v2", "digital_clinic_historical_v2"):
        AccStudyProfile.model_validate(
            load_profile(REPO / f"configs/accelerometer/{name}.yaml")
        )


def test_public_package_functions_keep_their_defaults():
    features = inspect.signature(acc_intensity_features).parameters
    assert features["features"].default is None
    assert "include_gap_filled" not in features and "grid" not in features
    inactive = inspect.signature(inactive_duration).parameters
    assert inactive["day_boundary_local"].default == "04:00"
    assert inactive["threshold_g_s"].default == 0.5
    assert (
        inactive["screen"].default is None
        and inactive["max_screen_gap_ms"].default is None
    )


def test_runner_needs_a_time_zone(tmp_path):
    reader = reader_for(tmp_path, {}, [("E1", "P1", "U1", T0, T0 + HOUR)])
    with pytest.raises(ValueError, match="time zone"):
        AccEpisodeRunner(reader, AccStudyProfile(), AccProductStore(tmp_path / "s"))


# 6. Review findings ------------------------------------------------------------
#
# Raw files are watched from outside the workflow: an audit hook sees every
# Python-level open in this process, and files without read permission stop a
# read in any process. The workflow's own counters are compared with that.

_WATCHED: list | None = None


def _watch(event, arguments):
    if _WATCHED is not None and event == "open":
        _WATCHED.append(str(arguments[0]))


sys.addaudithook(_watch)


@contextmanager
def watched(root):
    """Paths under ``root/raw`` opened inside the block."""
    global _WATCHED
    seen, _WATCHED = [], []
    try:
        yield seen
    finally:
        prefix = str((Path(root) / "raw").resolve())
        seen.extend(p for p in _WATCHED if str(Path(p).resolve()).startswith(prefix))
        _WATCHED = None


def two_person_study(root, section=None, **more):
    files = {
        "acc_U1_1.csv": rows(T0 + HOUR, 600, seed=21),
        "acc_U2_1.csv": rows(T0 + 2 * HOUR, 600, seed=22),
    }
    screen = {
        f"screen_{u}_1.csv": pd.DataFrame(
            {
                "timestamp": [T0 + 60_000, T0 + 3 * HOUR],
                "representation": ["screen_off", "screen_on"],
            }
        )
        for u in ("U1", "U2")
    }
    return write_study(
        root,
        files,
        {"time": {"study_dates": "utc"}, "context": {}, **(section or {}), **more},
        windows=[
            ("P1", "U1", "2025-01-01", "2025-01-01"),
            ("P2", "U2", "2025-01-01", "2025-01-01"),
        ],
        screen=screen,
    )


def reconfigure(config, **section):
    raw = yaml.safe_load(config.read_text())
    raw["accelerometer"].update(section)
    config.write_text(yaml.safe_dump(raw))


STRICT = {
    "strict": {
        "kind": "common",
        "measures": FOUR,
        "rule_status": "candidate",
        "min_occupied_slots": {"mad_native_5hz": 50},
    },
}


def tree(folder):
    """Every file under a folder with its content hash, links followed once."""
    folder = Path(folder).resolve()
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def published(root):
    """The published study: its files and what its epoch index reads."""
    root = Path(root)
    epochs = {
        name: read_epoch_table(root, name)
        for name in ("quality_epoch", "features_epoch", "eligibility_epoch")
    }
    return tree(root / "published"), epochs, (root / "run.json").read_text()


def unchanged(root, before):
    files, epochs, run = published(root)
    assert files == before[0] and run == before[2]
    for name, table in epochs.items():
        pd.testing.assert_frame_equal(table, before[1][name], check_exact=True)


def bump(path):
    """Changes a file's modification time and nothing else."""
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


# 6.1 Eligibility-only runs open nothing


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "case, error",
    [
        ("empty_store", "InventoryError"),
        ("changed_file", "InventoryError"),
        ("added_file", "InventoryError"),
        ("new_measure", "RawReadNotAllowed"),
        ("changed_screen", "RawReadNotAllowed"),
        ("changed_rule", None),
        ("reuse", None),
    ],
)
def test_eligibility_only_opens_no_source_file(tmp_path, case, error, workers):
    config = two_person_study(tmp_path, computation={"workers": workers})
    acc, measures = tmp_path / "raw" / "acc", None
    if case != "empty_store":
        with watched(tmp_path) as seen:
            first = run_accelerometer_study(config)
        assert first["published"]
        if workers == 1:  # two scans, two reads, two screen files
            assert first["raw_access"]["total"] == len(seen) == 6
        assert first["raw_access"] == {
            "inventory_scans": 2,
            "accelerometer_files_opened": 2,
            "screen_files_opened": 2,
            "total": 6,
        }
        root = Path(first["root"])
        inventory = root / "inventory" / "source_files.parquet"
        listed = inventory.read_bytes()
        saved = {
            k: v
            for k, v in tree(root / "products").items()
            if not k.startswith("eligibility")
        }
    if case == "changed_file":
        bump(acc / "acc_U1_1.csv")
    if case == "added_file":
        rows(T0, 60).to_csv(acc / "acc_U1_2.csv", index=False)
    if case == "changed_screen":
        bump(tmp_path / "raw" / "screen" / "screen_U1_1.csv")
    if case == "changed_rule":
        reconfigure(config, eligibility=STRICT)
    if case == "new_measure":
        measures = [*FOUR, "jerk_native_5hz"]
    sources = [p for p in (tmp_path / "raw").rglob("*.csv")]
    for path in sources:
        path.chmod(0)  # Any open, in any process, now fails loudly.
    try:
        with watched(tmp_path) as seen:
            out = run_accelerometer_study(
                config, measures=measures, eligibility_only=True
            )
    finally:
        for path in sources:
            path.chmod(0o600)
    assert seen == [] and set(out["raw_access"].values()) == {0}
    assert out["n_raw_reads"] == out["n_files_opened"] == 0
    status, _ = read_study_table(Path(out["root"]) / "tables" / "status.parquet")
    assert not status["raw_read"].any()
    if error is None:
        assert out["published"] and out["processing_state"] == {"complete": 2}
        now = tree(root / "products")
        assert {k: now[k] for k in saved} == saved  # quality, features: untouched
        made = {"computed": 2} if case == "changed_rule" else {"reused": 2}
        assert out["stages"]["eligibility"] == made
    else:
        assert not out["published"]
        # Only the person whose input changed is refused.
        one_person = case in ("changed_file", "added_file", "changed_screen")
        assert out["errors"][error] == (1 if one_person else 2)
        text = " ".join(status["error"].dropna().astype(str))
        assert ("inventory" in text) == (error == "InventoryError")
    if case == "empty_store":
        assert not (Path(out["study_root"]) / "inventory").exists()
    else:
        assert inventory.read_bytes() == listed


def test_eligibility_only_raises_at_once_when_asked(tmp_path):
    config = two_person_study(tmp_path)
    with watched(tmp_path) as seen, pytest.raises(InventoryError, match="No saved"):
        run_accelerometer_study(config, eligibility_only=True, fail_fast=True)
    assert seen == []


@pytest.mark.parametrize("workers", [1, 2])
def test_reads_of_a_failed_episode_are_counted(tmp_path, workers):
    limits = {"max_rows_per_block": 1000, "workers": workers}
    config = two_person_study(tmp_path, computation=limits)
    with watched(tmp_path) as seen:
        out = run_accelerometer_study(config)
    assert out["processing_state"] == {"failed": 2}
    assert out["n_raw_reads"] == out["n_files_opened"] == 2
    if workers == 1:
        assert out["raw_access"]["total"] == len(seen) == 4  # two scans, two reads
    status, _ = read_study_table(Path(out["root"]) / "tables" / "status.parquet")
    assert list(status["n_files_opened"]) == [1, 1] and status["raw_read"].all()


# 6.2 The last complete study survives


def test_stale_eligibility_run_keeps_the_published_study(tmp_path):
    """The review's case: a new modification time, then eligibility only."""
    config = two_person_study(tmp_path)
    root = run_accelerometer_study(config)["root"]
    before = published(root)
    bump(tmp_path / "raw" / "acc" / "acc_U1_1.csv")
    bump(tmp_path / "raw" / "acc" / "acc_U2_1.csv")
    out = run_accelerometer_study(config, eligibility_only=True)
    assert out["processing_state"] == {"failed": 2} and not out["published"]
    assert out["root"] != root == out["study_root"]
    unchanged(root, before)
    note = json.loads((Path(root) / "attempts" / f"{out['attempt']}.json").read_text())
    assert note["state"] == "not_published" and note["errors"] == {"InventoryError": 2}


def test_no_unfinished_or_partial_run_replaces_the_study(tmp_path, monkeypatch):
    config = two_person_study(tmp_path)
    root = Path(run_accelerometer_study(config)["root"])
    before = published(root)
    ids = list(before[1]["quality_epoch"]["episode_id"].astype(str).unique())
    raw = tmp_path / "raw" / "acc"

    # A subset of the episodes, and a subset of the measures: own output only.
    part = run_accelerometer_study(config, episodes=ids[:1])
    assert not part["published"] and part["processing_state"] == {"complete": 1}
    assert set(read_epoch_table(part["root"], "features_epoch")["episode_id"]) == {
        ids[0]
    }
    unchanged(root, before)
    mad = run_accelerometer_study(config, measures="mad_native_5hz")
    assert not mad["published"] and mad["stages"]["features"] == {"reused": 2}
    unchanged(root, before)

    # Partial failure: one changed recording is too long for the limit. The
    # other one is recomputed and saved over its cached stages.
    rows(T0 + HOUR, 900, seed=31).to_csv(raw / "acc_U1_1.csv", index=False)
    rows(T0 + HOUR, 100, seed=32).to_csv(raw / "acc_U2_1.csv", index=False)
    reconfigure(config, computation={"max_rows_per_block": 4000})
    out = run_accelerometer_study(config)
    assert out["processing_state"] == {"failed": 1, "complete": 1}
    unchanged(root, before)

    # Every episode fails.
    reconfigure(config, computation={"max_rows_per_block": 10})
    rows(T0 + HOUR, 300, seed=33).to_csv(raw / "acc_U2_1.csv", index=False)
    assert run_accelerometer_study(config)["processing_state"] == {"failed": 2}
    unchanged(root, before)

    # Writing stops at each step between the first table and the switch.
    reconfigure(config, computation={})
    for name in ("write_study_parts", "_check_generation", "_point"):
        real = getattr(study_module, name)
        calls = []

        def stop(*args, real=real, calls=calls, name=name, **kwargs):
            calls.append(1)
            if name != "write_study_parts" or len(calls) == 5:
                raise KeyboardInterrupt if name == "_check_generation" else OSError(28)
            return real(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(study_module, name, stop)
            with pytest.raises((OSError, KeyboardInterrupt)):
                run_accelerometer_study(config)
        assert calls
        unchanged(root, before)
    notes = [json.loads(p.read_text()) for p in (root / "attempts").glob("*.json")]
    assert {"failed", "interrupted", "published", "not_published"} == {
        n["state"] for n in notes
    }
    text = json.dumps(notes)
    assert "U1" not in text and str(tmp_path) not in text

    # A successful full run does replace it, tables, index and epochs together.
    last = run_accelerometer_study(config)
    assert last["published"] and Path(last["root"]) == root
    files, epochs, _ = published(root)
    assert files != before[0]
    assert set(epochs["features_epoch"]["episode_id"]) == set(ids)
    assert not epochs["features_epoch"].equals(before[1]["features_epoch"])
    summary = json.loads((root / "run.json").read_text())
    assert summary["attempt"] == last["attempt"]
    assert not list(root.rglob(".*tmp*")) and len(list(root.glob("generations/*"))) == 2


def test_tables_of_the_earlier_layout_are_set_aside(tmp_path):
    config = two_person_study(tmp_path)
    root = tmp_path / "out" / "accelerometer_observed" / "four_measure"
    (root / "tables").mkdir(parents=True)
    (root / "tables" / "status.parquet").write_bytes(b"earlier")
    (root / "run.json").write_text("earlier")
    assert not run_accelerometer_study(config, eligibility_only=True)["published"]
    assert (root / "run.json").read_text() == "earlier"
    run_accelerometer_study(config)
    published(root)
    kept = {p.name.split(".", 1)[1]: p for p in (root / "legacy").iterdir()}
    assert kept["run.json"].read_text() == "earlier"
    assert (kept["tables"] / "status.parquet").read_bytes() == b"earlier"


# 6.3 Identity


def test_reused_episode_id_never_returns_another_identity(tmp_path):
    frame = irregular()
    files = {"acc_U1_1.csv": frame, "acc_U2_1.csv": frame}
    base = reader_for(tmp_path, files, [("X", "P1", "U1", T0, T0 + HOUR)])
    store = tmp_path / "store"

    def ask(study="synthetic", person="P1", source="U1"):
        adapter = AccelerometerExportAdapter(
            study_id=study, records=base.adapter.records
        )
        episodes = base.episodes.assign(
            study_id=study, participant_id=person, source_participant_id=source
        )
        result = run_episode(EpisodeReader(adapter, episodes), "X", profile(), store)
        for name, table in result.tables.items():
            for column, word in (("study_id", study), ("participant_id", person)):
                assert set(table[column].astype(str)) == {word}, (name, column)
            assert set(table["episode_id"].astype(str)) == {"X"}, name
        return result

    first = ask()
    assert first.status["raw_read"]
    others = [ask(person="P2"), ask(study="other"), ask(source="U2")]
    for other in others:
        # Same rows, another identity: read and computed for itself.
        assert other.status["raw_read"] and other.status["stage_quality"] == "computed"
        assert other.unit != first.unit
        assert same(
            other.tables["features_epoch"]["value"],
            first.tables["features_epoch"]["value"],
        )
    for again in (ask(), ask(person="P2"), ask(study="other"), ask(source="U2")):
        assert not again.status["raw_read"]
        stages = {v for k, v in again.status.items() if k.startswith("stage_")}
        assert stages == {"reused", "not_requested"}
    # Other bounds are another input too.
    moved = base.episodes.assign(end_ms=T0 + HOUR - 60_000)
    result = run_episode(EpisodeReader(base.adapter, moved), "X", profile(), store)
    assert result.status["stage_quality"] == "computed"
    # An episode and an adapter that name two studies are refused.
    with pytest.raises(ValueError, match="two studies"):
        run_episode(
            EpisodeReader(base.adapter, base.episodes.assign(study_id="other")),
            "X",
            profile(),
            store,
        )


def test_a_saved_table_with_foreign_rows_is_not_reused(tmp_path):
    files = {"acc_U1_1.csv": irregular()}
    reader = reader_for(tmp_path, files, [("X", "P1", "U1", T0, T0 + HOUR)])
    store = AccProductStore(tmp_path / "store")
    first = run_episode(reader, "X", profile(), store)
    for stage, table, column in (
        ("quality", "quality_epoch", "participant_id"),
        ("features.mad_native_5hz", "features_epoch", "device_id"),
        ("windows.quality", "quality_hour", "study_id"),
    ):
        # A complete, correctly hashed entry whose rows name someone else.
        folder = store.folder(stage, first.unit)
        record = json.loads((folder / "record.json").read_text())
        path = folder / f"{table}.parquet"
        frame, footer = read_study_table(path)
        frame[column] = pd.Categorical(["someone else"] * len(frame))
        write_study_table(
            frame,
            path,
            table,
            {k: v for k, v in footer.items() if k not in ("table", "schema_version")},
        )
        record["tables"][table]["sha256"] = sha256_file(path)
        (folder / "record.json").write_text(json.dumps(record))
        again = run_episode(reader, "X", profile(), store)
        for name, got in again.tables.items():
            pd.testing.assert_frame_equal(got, first.tables[name], check_exact=True)
    with pytest.raises(RuntimeError, match="another identity"):
        store.save(
            "quality",
            "u",
            {},
            {"quality_epoch": first.tables["quality_epoch"]},
            identity={"participant_id": "P2"},
        )


# 6.4 Source precedence


def stream_order(sources):
    """Ordered inputs of the study's stream script: export, number, row."""
    parts = []
    for _, _, frame in sorted(sources, key=lambda s: s[:2]):
        if {"x", "y", "z"} <= set(frame.columns):
            parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def write_exports(root, sources):
    out = []
    for old, number, frame in sources:
        folder = root / "raw" / ("older/U1" if old else "current")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"acc_U1_{number}.csv"
        frame.to_csv(path, index=False, float_format="%.17g")
        out.append(
            ExportFile(path, priority=old, may_lack_axes=bool(old) and number == 100)
        )
    return out


@pytest.mark.parametrize("policy", ["episode", "historical_utc_day"])
def test_current_export_precedes_the_older_one(tmp_path, policy):
    current = rows(T0, 1200, seed=29)  # long enough to infer the unit
    current["device_id"] = "phone"  # both exports are of this device
    current[["x", "y"]] *= 0.05  # nearly still, so a conflict shows in the jerk
    older = current.iloc[2000:4000].copy()
    older.loc[older.index[20:23], "x"] += 0.4  # conflicts at three timestamps
    replay = current.iloc[800:1200]  # exact repeats in both exports
    derived = pd.DataFrame({"timestamp": [T0], "jerk": [9.0]})
    sources = [
        (1, 1, pd.concat([older, replay])),  # sorts first by number
        (0, 7, current.iloc[:3000]),
        (0, 12, pd.concat([current.iloc[3000:], replay])),
        (1, 100, derived),
    ]
    files = write_exports(tmp_path, sources)
    raw = stream_order(sources).rename(columns={"timestamp": "timestamp_ms"})
    kept = raw.drop_duplicates().sort_values(
        "timestamp_ms", kind="stable", ignore_index=True
    )
    kept["unit"] = "unknown"
    pre = preprocess(kept, window=None)
    value, n, short = study_replay(kept, pre, T0, 120)
    prof = profile(signal={"block_policy": policy})
    episodes = pd.DataFrame(
        [("synthetic", "E1", "P1", "U1", T0, T0 + 1_200_000)],
        columns=["study_id", "episode_id", "participant_id"]
        + ["source_participant_id", "start_ms", "end_ms"],
    )

    def ask(listed, store, chunk_rows=1_000_000):
        adapter = AccelerometerExportAdapter(
            study_id="synthetic", records=build_accelerometer_manifest(listed)
        )
        reader = EpisodeReader(adapter, episodes)
        found = (
            read_episode_rows(reader, "E1", chunk_rows=chunk_rows, by_utc_day=False)
            .partitions["phone"]
            .take(0)
        )
        return run_episode(reader, "E1", prof, tmp_path / store), found

    for chunk_rows in (1_000_000, 997):
        result, delivered = ask(files, f"s{chunk_rows}", chunk_rows)
        # The very rows of the reference, in its order.
        assert np.array_equal(delivered[:, :4], raw[["timestamp_ms", *"xyz"]])
        jerk = result.tables["features_epoch"]
        assert np.isfinite(value).all()
        assert same(measure(jerk, "original_jerk"), value)
        assert np.array_equal(measure(jerk, "original_jerk", "n_used"), n)
        assert np.array_equal(measure(jerk, "original_jerk", "n_short_pairs"), short)
    facts = result.tables["integrity"].iloc[0]
    assert facts["n_files_derived_non_axis"] == 1 and facts["n_files_unreadable"] == 0
    # Numeric order over both folders keeps the older values: another jerk.
    flat, _ = ask(
        [ExportFile(f.location, 0, may_lack_axes=True) for f in files], "flat"
    )
    wrong = measure(flat.tables["features_epoch"], "original_jerk")
    assert not same(wrong, value) and np.nanmax(np.abs(wrong - value)) > 0.05
    # The source order is part of the saved input: the same store recomputes.
    other, _ = ask(
        [ExportFile(f.location, 1 - f.priority, may_lack_axes=True) for f in files],
        "s997",
    )
    assert other.status["raw_read_reason"] == "input_or_settings_changed"
    back, _ = ask(files, "s997")
    assert same(measure(back.tables["features_epoch"], "original_jerk"), value)


def test_study_file_lists_ordered_export_folders(tmp_path):
    # A device id establishes that both exports are of one device.
    current = rows(T0 + HOUR, 600, seed=23).assign(device_id="phone")
    older = current.iloc[1000:2000].copy()
    older["x"] += 0.3
    config = write_study(
        tmp_path,
        {},
        {"time": {"study_dates": "utc"}},
        windows=[("P1", "U1", "2025-01-01", "2025-01-01")],
    )
    write_exports(
        tmp_path,
        [(0, 9, current), (1, 1, older), (1, 100, pd.DataFrame({"timestamp": [1]}))],
    )
    raw = yaml.safe_load(config.read_text())
    raw["accelerometer_sources"] = [
        {"path": "raw/current"},
        {
            "path": "raw/older",
            "filename_pattern": "*/acc_*.csv",
            "exports_without_axes": [100],
        },
    ]
    config.write_text(yaml.safe_dump(raw))
    root = run_accelerometer_study(config)["root"]
    want = one(tmp_path / "alone", {"acc_U1_1.csv": current}, T0, T0 + DAY)
    got = read_epoch_table(root, "features_epoch", member="original_jerk")
    assert same(
        got.sort_values("epoch_start_ms")["value"],
        measure(want.tables["features_epoch"], "original_jerk"),
    )
    # Swapping the folders makes an eligibility-only run refuse the inventory.
    raw["accelerometer_sources"].reverse()
    config.write_text(yaml.safe_dump(raw))
    out = run_accelerometer_study(config, eligibility_only=True)
    assert out["errors"] == {"InventoryError": 1}


# 6.5 Source evidence


def test_source_evidence_is_never_older_than_the_inventory(tmp_path):
    folder = tmp_path / "live" / "raw" / "acc"
    folder.mkdir(parents=True)
    observed = rows(T0 + 60_000, 1200, seed=24)
    steps = {
        "none": {},
        "empty": {"acc_U1_1.csv": None},
        "outside": {"acc_U1_1.csv": rows(T0 + 5 * HOUR, 300, seed=25)},
        "gap": {  # overlaps the episode by its bounds, without a row inside
            "acc_U1_1.csv": pd.DataFrame(
                {"timestamp": [T0 - 1, T0 + 2 * HOUR], "x": 0.0, "y": 0.0, "z": 1.0}
            )
        },
        "gap_bad": {
            "acc_U1_1.csv": pd.DataFrame(
                {"timestamp": [T0 - 1, T0 + 2 * HOUR], "x": 0.0, "y": 0.0, "z": 1.0}
            ),
            "acc_U1_2.csv": "time,a\n1,2\n",
        },
        "rows": {"acc_U1_2.csv": observed},
        "rows_more": {"acc_U1_1.csv": None, "acc_U1_2.csv": observed},
        "rows_bad": {"acc_U1_2.csv": observed, "acc_U1_3.csv": "time,a\n1,2\n"},
    }
    state = {
        "none": "no_source_file",
        "empty": "source_empty",
        "outside": "no_observation_in_episode",
        "gap": "no_observation_in_episode",
        "gap_bad": "source_unreadable",
        "rows": "observed",
        "rows_more": "observed",
        "rows_bad": "observed",
    }
    walk = ["none", "empty", "outside", "rows", "rows_more", "rows_bad", "rows"]
    walk += ["outside", "empty", "none", "gap", "gap_bad", "gap", "none", "rows"]
    changing = {f"stage_{s}" for s in ("ingest", "quality", "features", "windows")} | {
        "stage_eligibility",
        "raw_read",
        "raw_read_reason",
        "n_files_opened",
    }
    previous = None
    for i, step in enumerate(walk):
        contents = {}
        for name, content in steps[step].items():
            contents[name] = (
                b""
                if content is None
                else content.encode()
                if isinstance(content, str)
                else content.to_csv(index=False, float_format="%.17g").encode()
            )
        for path in folder.iterdir():
            if path.name not in contents:
                path.unlink()
        for name, data in contents.items():
            path = folder / name
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)

        def ask(store):
            reader = EpisodeReader(
                AccelerometerExportAdapter(
                    study_id="synthetic",
                    records=build_accelerometer_manifest(sorted(folder.iterdir())),
                ),
                pd.DataFrame(
                    [("synthetic", "E1", "P1", "U1", T0, T0 + HOUR)],
                    columns=["study_id", "episode_id", "participant_id"]
                    + ["source_participant_id", "start_ms", "end_ms"],
                ),
            )
            return run_episode(reader, "E1", profile(), tmp_path / store)

        cached, fresh = ask("cached"), ask(f"fresh{i}")
        assert cached.status["source_state"] == state[step], step
        for key in set(cached.status) - changing:
            assert cached.status[key] == fresh.status[key], (step, key)
        assert set(cached.tables) == set(fresh.tables)
        for name, table in cached.tables.items():
            pd.testing.assert_frame_equal(
                table, fresh.tables[name], check_exact=True, obj=f"{step} {name}"
            )
        hour = cached.tables["quality_hour"].iloc[0]
        eligible = cached.tables["eligibility_hour"]["n_epochs_passed"]
        if state[step] == "no_observation_in_episode":  # known: a true zero
            assert hour["n_slots_occupied"] == 0 and (eligible == 0).all()
        elif state[step] != "observed":  # unknown: missing
            assert pd.isna(hour["n_slots_occupied"]) and eligible.isna().all()
        if previous in ("rows", "rows_more", "rows_bad") and state[step] == "observed":
            # Another empty or unreadable file changes no signal stage.
            assert not cached.status["raw_read"]
            assert cached.status["stage_quality"] == "reused"
            assert cached.status["stage_features"] == "reused"
        previous = step


# 6.6 Memory


class FakeMemory:
    """A process size that a test sets, with the requests it saw."""

    def __init__(self, used, limit):
        self.used = used
        self.guard = MemoryGuard(limit, measure=lambda: self.used)


@pytest.mark.parametrize("policy", ["episode", "utc_day", "historical_utc_day"])
def test_a_block_that_cannot_fit_is_refused_before_it_is_expanded(
    tmp_path, monkeypatch, policy
):
    files = {"acc_U1_1.csv": rows(T0 + HOUR, 1200, seed=26)}  # 6,000 rows
    reader = reader_for(tmp_path, files, [("E1", "P1", "U1", T0, T0 + 2 * HOUR)])
    prof = profile(signal={"block_policy": policy})
    calls = []
    for name in ("block_frame", "preprocess", "_duplicate_counts"):
        monkeypatch.setattr(
            blocks_module, name, lambda *a, n=name, **k: calls.append(n)
        )
    monkeypatch.setattr(DevicePartition, "take", lambda *a: calls.append("take"))
    # Room for a read chunk, not for the block.
    fake = FakeMemory(100 * MIB, 100 * MIB + 30 * MIB)
    with pytest.raises(MemoryBudgetError, match="processing a block"):
        run_episode(reader, "E1", prof, tmp_path / "store", memory=fake.guard)
    assert calls == [] and fake.guard.stop_reason == "processing a block"
    assert not (tmp_path / "store").exists()  # nothing half done was saved
    # No room for a single chunk: the file is not even opened.
    opened = reader.adapter.n_files_opened
    fake = FakeMemory(100 * MIB, 100 * MIB + 1)
    with pytest.raises(MemoryBudgetError, match="reading source rows"):
        run_episode(reader, "E1", prof, tmp_path / "store", memory=fake.guard)
    assert reader.adapter.n_files_opened == opened and calls == []


def test_long_sparse_time_is_counted_like_rows(tmp_path, monkeypatch):
    two = pd.DataFrame(
        {"timestamp": [T0, T0 + 364 * DAY], "x": 0.0, "y": 0.0, "z": 1.0}
    )
    reader = reader_for(
        tmp_path, {"acc_U1_1.csv": two}, [("E1", "P1", "U1", T0, T0 + 365 * DAY)]
    )
    calls = []
    monkeypatch.setattr(blocks_module, "preprocess", lambda *a, **k: calls.append(1))
    fake = FakeMemory(200 * MIB, 4096 * MIB)  # two rows, but 3.2 million epochs
    with pytest.raises(MemoryBudgetError, match="processing a block"):
        run_episode(reader, "E1", profile(), tmp_path / "store", memory=fake.guard)
    assert calls == []
    assert fake.guard.largest_request_bytes > 3_000 * MIB


def test_short_memory_gives_smaller_chunks_and_the_same_result(tmp_path, monkeypatch):
    files = {"acc_U1_1.csv": rows(T0, 9000, seed=27)}  # 45,000 rows
    reader = reader_for(tmp_path, files, [("E1", "P1", "U1", T0, T0 + 3 * HOUR)])
    seen = []
    real = AccelerometerExportAdapter._chunks

    def spy(self, record, chunksize):
        for chunk in real(self, record, chunksize):
            seen.append(len(chunk))
            yield chunk

    monkeypatch.setattr(AccelerometerExportAdapter, "_chunks", spy)
    fake = FakeMemory(0, 80 * MIB)
    small = run_episode(reader, "E1", profile(), tmp_path / "a", memory=fake.guard)
    assert max(seen) < 45_000 and sum(seen) == 45_000
    whole = run_episode(reader, "E1", profile(), tmp_path / "b")
    assert seen[-1] == 45_000
    for name, table in small.tables.items():
        pd.testing.assert_frame_equal(table, whole.tables[name], check_exact=True)


CHILD_BYTES = 120_000_000
#: Allowed gap between the tree total and the separate readings. It covers what
#: moves between the two readings, the KiB rounding of ``ps`` and, where the
#: tree is itself read with ``ps``, that short-lived helper of a few MiB. It is
#: far below the child, so a missing or repeated child cannot pass.
TREE_ALLOWANCE_BYTES = 8 * MIB

TREE_CHILD = f"""
import mmap, sys
block = bytearray({CHILD_BYTES})
for start in range(0, len(block), mmap.PAGESIZE):
    block[start] = 1
print("ready", flush=True)
sys.stdin.read()  # holds the block until the parent lets go or is gone
"""

# Starts one child, reads its own tree the way a run does and then stays as it
# is until its input closes. The child is always stopped and reaped.
TREE_PARENT = """
import select, subprocess, sys
from cortex2_engine.accelerometer.study.memory import tree_rss_bytes
child = subprocess.Popen(
    [sys.executable, "-c", sys.argv[1]],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
)
try:
    if not select.select([child.stdout], [], [], 30)[0]:
        sys.exit("The child was not ready in time.")
    if child.stdout.readline() != b"ready\\n":
        sys.exit("The child stopped before it was ready.")
    print(child.pid, tree_rss_bytes(), flush=True)
    sys.stdin.read()
    child.stdin.close()
    child.wait(timeout=10)
finally:
    if child.poll() is None:
        child.kill()
    child.wait()
sys.exit(child.returncode)
"""


def separate_rss_bytes(*pids):
    """Parent id and resident memory now of each process alone, from the OS."""
    text = subprocess.run(
        [
            "ps",
            "-o",
            "pid=",
            "-o",
            "ppid=",
            "-o",
            "rss=",
            "-p",
            ",".join(map(str, pids)),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout
    found = {}
    for line in text.splitlines():
        pid, ppid, kib = map(int, line.split())
        found[pid] = (ppid, kib * 1024)
    assert set(found) == set(pids), "A process ended before it was measured."
    return [found[pid] for pid in pids]


def check_tree_total(parent, child, total):
    """The total holds the parent once and the child once."""
    expected = parent + child
    seen = (
        f"parent {parent:,}, child {child:,}, expected sum {expected:,}, "
        f"measured total {total:,}, discrepancy {total - expected:+,} bytes"
    )
    assert total - parent > 110_000_000, f"The child is missing: {seen}"
    assert abs(total - expected) <= TREE_ALLOWANCE_BYTES, f"Wrong total: {seen}"


def test_process_tree_includes_children():
    # A process of its own: nothing pytest allocates or starts can take part.
    parent = subprocess.Popen(
        [sys.executable, "-c", TREE_PARENT, TREE_CHILD],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
        start_new_session=True,
    )
    try:
        assert select.select([parent.stdout], [], [], 60)[0], "No reading in time."
        line = parent.stdout.readline()
        assert line, "The parent stopped before its reading."
        child_pid, total = map(int, line.split())
        # Both wait for input now, as they did when the tree was read.
        (_, parent_rss), (ppid, child_rss) = separate_rss_bytes(parent.pid, child_pid)
        parent.stdin.close()
        assert parent.wait(timeout=30) == 0  # the child ended normally too
    finally:
        parent.stdin.close()
        try:
            parent.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass  # stopped below; the failure that led here stays the reported one
        finally:
            if parent.poll() is None:
                os.killpg(parent.pid, signal.SIGKILL)  # the parent and its child
                parent.wait()
            parent.stdout.close()
    assert ppid == parent.pid
    assert child_rss >= CHILD_BYTES, f"Only {child_rss:,} child bytes are resident."
    print(f"parent {parent_rss:,} child {child_rss:,} total {total:,}")

    check_tree_total(parent_rss, child_rss, total)
    # The same readings with the child left out, and with it counted twice.
    with pytest.raises(AssertionError, match="The child is missing"):
        check_tree_total(parent_rss, child_rss, parent_rss)
    with pytest.raises(AssertionError, match="Wrong total"):
        check_tree_total(parent_rss, child_rss, parent_rss + 2 * child_rss)


def test_workers_share_one_budget(tmp_path, monkeypatch):
    names = [f"U{i}" for i in range(4)]
    files = {
        f"acc_{u}_1.csv": rows(T0 + HOUR, 300, seed=40 + i) for i, u in enumerate(names)
    }
    section = {"time": {"study_dates": "utc"}, "computation": {"workers": 4}}
    config = write_study(
        tmp_path,
        files,
        section,
        windows=[(f"P{u}", u, "2025-01-01", "2025-01-01") for u in names],
    )
    wide = run_accelerometer_study(config)
    assert wide["published"] and wide["memory"]["max_workers_at_once"] == 4
    assert (
        0 < wide["memory"]["peak_aggregate_rss_bytes"] < wide["memory"]["budget_bytes"]
    )
    # More than one process was measured together.
    alone = wide["memory"]["peak_rss_bytes_per_process"]
    assert wide["memory"]["peak_aggregate_rss_bytes"] > 1.5 * alone
    before = published(wide["root"])

    # Room for the parent and two grants: the others wait, nothing fails.
    grant = episode_bytes(1500, DAY, 4)
    room = tree_rss_bytes() + PARENT_RESERVE_BYTES + int(2.6 * grant)
    monkeypatch.setattr(memory_module, "physical_memory_bytes", lambda: 2 * room)
    shutil.rmtree(Path(wide["root"]) / "products")
    tight = run_accelerometer_study(config)
    assert tight["processing_state"] == {"complete": 4}
    assert 1 <= tight["memory"]["max_workers_at_once"] <= 2
    assert tight["memory"]["n_waits_for_memory"] > 0
    assert (
        tight["memory"]["peak_aggregate_rss_bytes"] <= tight["memory"]["budget_bytes"]
    )
    after = published(tight["root"])
    for name, table in after[1].items():
        pd.testing.assert_frame_equal(table, before[1][name], check_exact=True)

    # No room for any worker: every episode is refused, the study stays.
    little = tree_rss_bytes() + PARENT_RESERVE_BYTES + 8 * MIB
    monkeypatch.setattr(memory_module, "physical_memory_bytes", lambda: 2 * little)
    none = run_accelerometer_study(config)
    assert none["errors"] == {"MemoryBudgetError": 4} and not none["published"]
    assert none["memory"]["max_workers_at_once"] == 0
    assert none["memory"]["stop_reason"] == "starting a worker"
    unchanged(tight["study_root"], after)


def test_memory_stop_while_publishing_keeps_the_study(tmp_path, monkeypatch):
    config = two_person_study(tmp_path)
    root = Path(run_accelerometer_study(config)["root"])
    before = published(root)
    real = MemoryGuard.require

    def full(self, extra, stage):
        return real(self, 2**50 if stage == "joining study tables" else extra, stage)

    monkeypatch.setattr(MemoryGuard, "require", full)
    with pytest.raises(MemoryBudgetError, match="joining study tables"):
        run_accelerometer_study(config)
    unchanged(root, before)
    notes = [json.loads(p.read_text()) for p in (root / "attempts").glob("*.json")]
    note = next(n for n in notes if n["state"] == "failed")
    assert note["memory"]["stop_reason"] == "joining study tables"
    assert note["memory"]["budget_bytes"] > note["memory"]["peak_aggregate_rss_bytes"]


def test_a_stream_that_ends_early_fails_and_saves_nothing(tmp_path):
    data = rows(T0, 600, seed=28).to_csv(index=False).encode()
    listed = [ExportFile("remote/acc_U1_1.csv", size_bytes=len(data), modified_ns=1)]
    cut = {"at": None}

    @contextmanager
    def opener(location):
        yield io.BytesIO(data[: cut["at"]])

    records = build_accelerometer_manifest(listed, access=RawAccess(opener))
    adapter = AccelerometerExportAdapter(
        study_id="synthetic", records=records, open_source=opener
    )
    episodes = reader_for(tmp_path, {}, [("E1", "P1", "U1", T0, T0 + HOUR)]).episodes
    reader = EpisodeReader(adapter, episodes)
    cut["at"] = len(data) // 2
    with pytest.raises(SourceReadError):
        run_episode(reader, "E1", profile(), tmp_path / "store")
    assert not (tmp_path / "store").exists()
    cut["at"] = None
    streamed = run_episode(reader, "E1", profile(), tmp_path / "store")
    assert streamed.tables["integrity"]["rows_delivered"].iloc[0] == 3000


def test_a_dead_worker_and_a_tree_over_the_limit_keep_the_study(tmp_path, monkeypatch):
    config = two_person_study(tmp_path, computation={"workers": 2})
    root = run_accelerometer_study(config)["root"]
    before = published(root)
    with monkeypatch.context() as patch:
        patch.setattr(study_module, "_worker", operator.is_)  # ends, no answer
        out = run_accelerometer_study(config)
    assert out["errors"] == {"WorkerStoppedError": 2} and not out["published"]
    unchanged(root, before)

    real = MemoryGuard.sample

    def grown(self):
        return 2**50 if multiprocessing.active_children() else real(self)

    with monkeypatch.context() as patch:
        patch.setattr(MemoryGuard, "sample", grown)
        with pytest.raises(MemoryBudgetError, match="processes together"):
            run_accelerometer_study(config)
    assert multiprocessing.active_children() == []  # every worker was stopped
    unchanged(root, before)


# 7. Second review --------------------------------------------------------------

BAD = "time,x,y,z\n1,2,3,4\n"  # an export without a timestamp column
STRICT_FILES = {"ingestion": {"unreadable_files": "fail"}}


def into(config, folder):
    """The same study with another output folder: a fresh store."""
    raw = yaml.safe_load(config.read_text())
    raw["output_dir"] = folder
    fresh = config.with_name(f"study_{folder}.yaml")
    fresh.write_text(yaml.safe_dump(raw))
    return fresh


def table_of(out, name):
    return read_study_table(Path(out["root"]) / "tables" / f"{name}.parquet")[0]


# 7.1 The unreadable-file setting holds in every run


@pytest.mark.parametrize("workers", [1, 2])
def test_strict_unreadable_file_fails_cached_and_fresh_runs(tmp_path, workers):
    section = {**STRICT_FILES, "computation": {"workers": workers}}
    config = two_person_study(tmp_path, section)
    root = run_accelerometer_study(config)["root"]
    before = published(root)
    bad = tmp_path / "raw" / "acc" / "acc_U1_2.csv"
    bad.write_text(BAD)
    for study in (config, into(config, "fresh")):
        out = run_accelerometer_study(study)
        assert out["processing_state"] == {"failed": 1, "complete": 1}
        assert out["errors"] == {"OSError": 1, "None": 1} and not out["published"]
        status = table_of(out, "status").set_index("participant_id")
        assert status.loc["P1", "processing_state"] == "failed"
        assert status.loc["P2", "processing_state"] == "complete"
        assert not (Path(out["study_root"]) / "published").exists() or study == config
        unchanged(root, before)
    with pytest.raises(OSError, match="cannot be read"):
        run_accelerometer_study(config, fail_fast=True)
    unchanged(root, before)
    # Eligibility only, from the saved inventory: refused, with nothing opened.
    with watched(tmp_path) as seen:
        out = run_accelerometer_study(config, eligibility_only=True)
    assert out["errors"] == {"OSError": 1, "None": 1} and seen == []
    bad.unlink()
    out = run_accelerometer_study(config)
    assert out["published"] and out["n_files_opened"] == 0


def test_strict_unreadable_only_source_fails_until_it_is_repaired(tmp_path):
    strict = profile(**STRICT_FILES)
    good = rows(T0 + 60_000, 600, seed=51)
    folder = tmp_path / "raw" / "acc"

    def ask(files, store="store"):
        shutil.rmtree(folder, ignore_errors=True)
        return one(tmp_path, files, T0, T0 + HOUR, strict, store=store)

    # The store knows this episode without any file, so nothing would be read.
    assert ask({}).status["source_state"] == "no_source_file"
    for store in ("store", "new"):
        with pytest.raises(OSError, match="cannot be read"):
            ask({"acc_U1_1.csv": BAD}, store)
    assert not (tmp_path / "new").exists()
    assert ask({}).status["source_state"] == "no_source_file"  # removed
    assert ask({"acc_U1_1.csv": good}).status["source_state"] == "observed"  # repaired
    with pytest.raises(OSError, match="cannot be read"):
        ask({"acc_U1_1.csv": good, "acc_U1_2.csv": BAD})
    again = ask({"acc_U1_1.csv": good}, "other")
    assert again.status["source_state"] == "observed"

    # Not unreadable: empty, wholly outside, and a known derived export.
    late = rows(T0 + 5 * HOUR, 300, seed=52)
    assert ask({"acc_U1_1.csv": None}).status["source_state"] == "source_empty"
    outside = ask({"acc_U1_1.csv": late}).status
    assert outside["source_state"] == "no_observation_in_episode"
    reader = reader_for(tmp_path, {"acc_U1_1.csv": good}, [("E1", "P1", "U1", 0, 1)])
    derived = folder / "acc_U1_100.csv"
    derived.write_text("timestamp,magnitude\n1,2\n")
    records = build_accelerometer_manifest(
        [folder / "acc_U1_1.csv", ExportFile(derived, may_lack_axes=True)]
    )
    adapter = AccelerometerExportAdapter(
        study_id="synthetic", records=records, settings=strict.ingestion
    )
    episodes = reader.episodes.assign(start_ms=T0, end_ms=T0 + HOUR)
    out = run_episode(EpisodeReader(adapter, episodes), "E1", strict, tmp_path / "d")
    facts = out.tables["integrity"].iloc[0]
    assert (facts["n_files_derived_non_axis"], facts["n_files_unreadable"]) == (1, 0)
    assert out.status["source_state"] == "observed"


def test_skip_and_report_agrees_between_cached_and_fresh_runs(tmp_path):
    config = two_person_study(tmp_path, {"eligibility": STRICT})
    first = run_accelerometer_study(config)
    values = published(first["root"])[1]
    raw = tmp_path / "raw"
    (raw / "acc" / "acc_U1_2.csv").write_text(BAD)
    cached = run_accelerometer_study(config)
    fresh = run_accelerometer_study(into(config, "fresh"))
    assert cached["published"] and fresh["published"]
    assert cached["n_files_opened"] == 0 and fresh["n_files_opened"] == 2
    assert cached["stages"]["quality"] == cached["stages"]["features"] == {"reused": 2}
    assert cached["source_state"] == fresh["source_state"] == {"observed": 2}
    assert set(cached["tables"]) == set(fresh["tables"])
    for name in set(cached["tables"]) - {"status", "products"}:
        pd.testing.assert_frame_equal(
            table_of(cached, name), table_of(fresh, name), check_exact=True, obj=name
        )
    assert list(table_of(cached, "integrity")["n_files_unreadable"]) == [1, 0]
    for out in (cached, fresh):
        for name, table in published(out["root"])[1].items():
            pd.testing.assert_frame_equal(table, values[name], check_exact=True)

    # Eligibility only: the listed unreadable file is no reason to open one.
    sources = list(raw.rglob("*.csv"))
    for path in sources:
        path.chmod(0)
    try:
        with watched(tmp_path) as seen:
            same_files = run_accelerometer_study(config, eligibility_only=True)
            bump(raw / "acc" / "acc_U1_2.csv")
            stale = run_accelerometer_study(config, eligibility_only=True)
    finally:
        for path in sources:
            path.chmod(0o600)
    assert seen == [] and same_files["published"]
    assert stale["errors"] == {"InventoryError": 1, "None": 1}
    for out in (same_files, stale):
        assert set(out["raw_access"].values()) == {0}


# 7.2 A detected overrun ends the attempt

LIMIT, LOW, HIGH = 1024 * MIB, 128 * MIB, 1152 * MIB


class Meter:
    """A simulated process size. A spike lasts until the sampler has read it."""

    def __init__(self, high=HIGH):
        self.now, self.high = LOW, high
        self.seen = threading.Event()
        self.by_foreground = []

    def __call__(self, pid=None):
        if pid is not None:
            return 0  # a worker, seen from its parent
        now = self.now
        if threading.current_thread() is threading.main_thread():
            self.by_foreground.append(now)
        elif now == self.high:
            self.seen.set()
        return now

    def spike(self):
        self.now = self.high
        try:
            assert self.seen.wait(20), "the sampler never read the spike"
        finally:
            self.now = LOW


def with_spike(real, meter, after=False):
    """``real``, with one spike before or after its first call."""

    def run(*args, **kwargs):
        out = real(*args, **kwargs) if after else None
        if not meter.seen.is_set():
            meter.spike()
        return out if after else real(*args, **kwargs)

    return run


def simulate(patch, meter):
    patch.setattr(memory_module, "tree_rss_bytes", meter)
    patch.setattr(memory_module, "physical_memory_bytes", lambda: 2 * LIMIT)


def spiking_worker(connection, job, high=HIGH):
    """The real worker, with a simulated size of its own process."""
    meter = Meter(high)
    memory_module.tree_rss_bytes = meter
    blocks_module.process_block = with_spike(blocks_module.process_block, meter)
    REAL_WORKER(connection, job)


def slightly_large_worker(connection, job):
    spiking_worker(connection, job, high=600 * MIB)


REAL_WORKER = study_module._worker


def failed_note(root):
    notes = [json.loads(p.read_text()) for p in (root / "attempts").glob("*.json")]
    (note,) = [n for n in notes if n["state"] == "failed"]
    return note


@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize(
    "where, workers",
    [("block", 1), ("tables", 1), ("tables", 2), ("check", 1), ("check", 2)]
    + [("worker", 2)],
)
def test_a_passing_overrun_fails_the_attempt(
    tmp_path, monkeypatch, where, workers, prior
):
    config = two_person_study(tmp_path, computation={"workers": workers})
    root = tmp_path / "out" / "accelerometer_observed" / "four_measure"
    if prior:
        run_accelerometer_study(config)
        before = published(root)
        shutil.rmtree(root / "products")  # the blocks run again
    meter = Meter()
    with monkeypatch.context() as patch:
        simulate(patch, meter)
        if where == "worker":
            patch.setattr(study_module, "_worker", spiking_worker)
        else:
            owner, name = {
                "block": (blocks_module, "process_block"),
                "tables": (study_module, "write_study_parts"),
                "check": (study_module, "_check_generation"),
            }[where]
            real = getattr(owner, name)
            patch.setattr(owner, name, with_spike(real, meter, after=where == "check"))
        with pytest.raises(MemoryBreachError, match="processes together"):
            run_accelerometer_study(config)
    assert meter.seen.is_set() or where == "worker"
    assert set(meter.by_foreground) == {LOW}  # no foreground check saw it
    assert multiprocessing.active_children() == []
    note = failed_note(root)
    memory = note["memory"]
    assert note["error_type"] == "MemoryBreachError" and not note["published"]
    assert memory["peak_aggregate_rss_bytes"] >= HIGH
    assert memory["stop_reason"].startswith("memory limit passed")
    assert memory["breach"]["measured_bytes"] == HIGH
    if where == "block":
        assert memory["breach"]["stage"] == "processing a block"
        assert note["raw_access"]["accelerometer_files_opened"] == 1  # no second one
    attempt = root / "attempts" / note["attempt"]
    assert not (attempt / ".parts").exists() and not (attempt / "run.json").exists()
    if prior:
        unchanged(root, before)
    else:
        assert not (root / "published").exists() and not (root / "tables").exists()

    # A new attempt starts clean.
    with monkeypatch.context() as patch:
        simulate(patch, Meter())
        out = run_accelerometer_study(config)
    assert out["published"] and out["memory"]["breach"] is None
    assert out["memory"]["stop_reason"] is None
    # With two workers the peak is that of the real, small worker processes.
    peak = out["memory"]["peak_aggregate_rss_bytes"]
    assert peak == LOW if workers == 1 else LOW <= peak < LIMIT
    published(root)


def test_a_worker_above_its_estimate_but_inside_the_budget_runs_alone(
    tmp_path, monkeypatch
):
    config = two_person_study(tmp_path, computation={"workers": 2})
    with monkeypatch.context() as patch:
        simulate(patch, Meter())
        patch.setattr(study_module, "_worker", slightly_large_worker)
        out = run_accelerometer_study(config)
    assert out["published"] and out["memory"]["n_rerun_alone"] == 2
    assert out["memory"]["breach"] is None
    assert out["memory"]["peak_aggregate_rss_bytes"] == 600 * MIB


def test_a_breach_is_kept_and_a_refusal_is_not_one():
    fake = FakeMemory(LOW, LIMIT)
    guard = fake.guard
    with pytest.raises(MemoryBudgetError) as refused:
        guard.require(LIMIT, "a large step")
    assert not isinstance(refused.value, MemoryBreachError)
    assert guard.breach is None and guard.stop_reason == "a large step"
    guard.require(MIB, "a small step")  # a refusal does not end the run
    for used in (HIGH, LOW, HIGH + MIB, LOW):
        fake.used = used
        guard.sample()
    assert (guard.breach.measured_bytes, guard.breach.stage) == (HIGH, "a small step")
    assert guard.breach.limit_bytes == LIMIT and guard.peak_bytes == HIGH + MIB
    guard.stop_reason = "something later"
    assert guard.stop_reason == "memory limit passed: a small step"
    for step in (guard.require, lambda n, stage: guard.check(stage)):
        with pytest.raises(MemoryBreachError):
            step(0, "the next step")
    with pytest.raises(MemoryBreachError), guard.deciding("publishing"):
        pytest.fail("the decision was taken after a breach")


def test_no_reading_falls_between_the_last_check_and_the_switch():
    fake = FakeMemory(LOW, LIMIT)
    done = []
    late = threading.Thread(target=lambda: done.append(fake.guard.sample()))
    with fake.guard.deciding("publishing"):
        fake.used = HIGH
        late.start()
        late.join(0.2)
        assert late.is_alive() and done == []  # waits for the switch
    late.join()
    # Read after the switch: part of no attempt.
    assert done == [HIGH] and fake.guard.breach is None
    assert fake.guard.peak_bytes == LOW


def test_a_breach_closes_the_source_stream(tmp_path):
    data = rows(T0, 9000, seed=53).to_csv(index=False).encode()
    listed = [ExportFile("remote/acc_U1_1.csv", size_bytes=len(data), modified_ns=1)]
    fake, state = FakeMemory(LOW, LIMIT), []

    @contextmanager
    def opener(location):
        state.append("open")
        try:
            yield io.BytesIO(data)
        finally:
            state.append("closed")

    records = build_accelerometer_manifest(listed, access=RawAccess(opener))
    adapter = AccelerometerExportAdapter(
        study_id="synthetic", records=records, open_source=opener
    )
    episodes = reader_for(tmp_path, {}, [("E1", "P1", "U1", T0, T0 + HOUR)]).episodes
    real = adapter._canonical

    def grown(*args):
        fake.used = HIGH
        return real(*args)

    adapter._canonical = grown
    state.clear()
    with pytest.raises(MemoryBreachError) as error:
        run_episode(
            EpisodeReader(adapter, episodes),
            "E1",
            profile(ingestion={"chunk_rows": 10_000}),
            tmp_path / "store",
            memory=fake.guard,
        )
    # Closed at once, although the error still holds every frame.
    assert state == ["open", "closed"] and error.value is not None
    assert not (tmp_path / "store").exists()


# 8. One episode on its own ------------------------------------------------------
#
# Reader and profile are built independently here, as a caller would. ``one``
# gives them the same settings.


def standalone(root, files, settings=None, **more):
    """A reader over new files; ``settings`` are the adapter's, not a profile's."""
    shutil.rmtree(root / "raw", ignore_errors=True)
    episodes = [("E1", "P1", "U1", T0, T0 + HOUR)]
    return reader_for(root, files, episodes, settings=settings, **more)


def permissive():
    return profile(ingestion={"unreadable_files": "skip_and_report"})


# 8.1 One ingestion policy


@pytest.mark.parametrize("files", ["bad", "mixed", "valid"])
@pytest.mark.parametrize("direction", ["strict_profile", "strict_reader"])
def test_a_reader_with_another_policy_is_refused(tmp_path, files, direction):
    good, strict = rows(T0 + 60_000, 600, seed=71), profile(**STRICT_FILES)
    listed = {
        "bad": {"acc_U1_1.csv": BAD},
        "mixed": {"acc_U1_1.csv": good, "acc_U1_2.csv": BAD},
        "valid": {"acc_U1_1.csv": good},
    }[files]
    # A store the profile's own reader filled, before any file went bad.
    prof, other = (
        (strict, permissive())
        if direction == "strict_profile"
        else (permissive(), strict)
    )
    filled = standalone(tmp_path, {"acc_U1_1.csv": good}, prof.ingestion)
    run_episode(filled, "E1", prof, tmp_path / "cached")
    before = tree(tmp_path / "cached")
    for store, allow_reads in itertools.product(("cached", "new"), (True, False)):
        reader = standalone(tmp_path, listed, other.ingestion, allow_reads=allow_reads)
        adapter = reader.adapter
        state = (adapter.settings, adapter.access, adapter.last_audit)
        with (
            watched(tmp_path) as seen,
            pytest.raises(ValueError, match=r"settings=profile\.ingestion") as error,
        ):
            run_episode(reader, "E1", prof, tmp_path / store)
        assert "unreadable_files" in str(error.value)
        assert seen == [] and adapter.n_files_opened == 0
        now = (adapter.settings, adapter.access, adapter.last_audit)
        assert reader.adapter is adapter
        assert all(a is b for a, b in zip(state, now, strict=True))
    assert tree(tmp_path / "cached") == before and not (tmp_path / "new").exists()


def test_the_default_reader_cannot_weaken_a_strict_profile(tmp_path):
    """The review's case, with an adapter built without any settings."""
    strict = profile(**STRICT_FILES)
    good = rows(T0 + 60_000, 600, seed=72)
    for files in ({"acc_U1_1.csv": BAD}, {"acc_U1_1.csv": good, "acc_U1_2.csv": BAD}):
        for _ in ("fresh", "again"):
            with pytest.raises(ValueError, match="skip_and_report"):
                run_episode(standalone(tmp_path, files), "E1", strict, tmp_path / "s")
        # As the message says: now the strict policy itself decides.
        with pytest.raises(OSError, match="cannot be read"):
            reader = standalone(tmp_path, files, strict.ingestion)
            run_episode(reader, "E1", strict, tmp_path / "s")
    assert not (tmp_path / "s").exists()
    fixed = standalone(tmp_path, {"acc_U1_1.csv": good}, strict.ingestion)
    first = run_episode(fixed, "E1", strict, tmp_path / "s")
    again = run_episode(fixed, "E1", strict, tmp_path / "s")
    assert first.status["source_state"] == again.status["source_state"] == "observed"
    assert first.status["raw_read"] and not again.status["raw_read"]
    # A default reader and a default profile agree: counted, values kept.
    mixed = standalone(tmp_path, {"acc_U1_1.csv": good, "acc_U1_2.csv": BAD})
    for store in ("skip", "skip"):
        out = run_episode(mixed, "E1", profile(), tmp_path / store)
        assert out.tables["integrity"]["n_files_unreadable"].iloc[0] == 1
        for name in ("features_epoch", "quality_epoch"):
            pd.testing.assert_frame_equal(
                out.tables[name], first.tables[name], check_exact=True
            )
    alone = standalone(tmp_path, {"acc_U1_1.csv": BAD})
    out = run_episode(alone, "E1", profile(), tmp_path / "alone")
    assert out.status["source_state"] == "source_unreadable"


def test_only_settings_that_change_the_reading_must_agree(tmp_path):
    files = {"acc_U1_1.csv": rows(T0 + 60_000, 600, seed=73)}
    small = profile(ingestion={"chunk_rows": 700})
    first = run_episode(standalone(tmp_path, files), "E1", profile(), tmp_path / "s")
    kept = tree(tmp_path / "s")
    reader = standalone(tmp_path, files)
    # Another chunk size: the same values, and the stored stages stay valid.
    again = run_episode(reader, "E1", small, tmp_path / "t")
    pd.testing.assert_frame_equal(
        again.tables["features_epoch"], first.tables["features_epoch"], check_exact=True
    )
    before = reader.adapter.n_files_opened
    assert not run_episode(reader, "E1", profile(), tmp_path / "t").status["raw_read"]
    assert reader.adapter.n_files_opened == before and tree(tmp_path / "s") == kept
    for change in ({"use_declared_columns": False}, {"unit_column": "units"}):
        with pytest.raises(ValueError, match=next(iter(change))):
            run_episode(reader, "E1", profile(ingestion=change), tmp_path / "t")
    # Columns that neither side reads make no difference.
    off = {"use_declared_columns": False}
    reader = standalone(tmp_path, files, profile(ingestion=off).ingestion)
    run_episode(
        reader, "E1", profile(ingestion={**off, "unit_column": "u"}), tmp_path / "u"
    )


# 8.2 Memory is watched during the whole call


def sampler_threads():
    return [t for t in threading.enumerate() if t.name == "cortex2-memory-sampler"]


@pytest.mark.parametrize("guard_from", ["default", "supplied", "monitored"])
@pytest.mark.parametrize("where", ["read", "block"])
def test_a_passing_overrun_fails_a_standalone_episode(
    tmp_path, monkeypatch, guard_from, where
):
    data = rows(T0, 3000, seed=74).to_csv(index=False).encode()
    listed = [ExportFile("remote/acc_U1_1.csv", size_bytes=len(data), modified_ns=1)]
    opened = []

    @contextmanager
    def opener(location):
        opened.append("open")
        try:
            yield io.BytesIO(data)
        finally:
            opened.append("closed")

    adapter = AccelerometerExportAdapter(
        study_id="synthetic",
        records=build_accelerometer_manifest(listed, access=RawAccess(opener)),
        open_source=opener,
    )
    reader = EpisodeReader(adapter, standalone(tmp_path, {}).episodes)
    prof, meter = profile(ingestion={"chunk_rows": 10_000}), Meter()
    opened.clear()
    simulate(monkeypatch, meter)
    guard = None if guard_from == "default" else MemoryGuard(LIMIT, measure=meter)
    if guard is None:
        made = []
        real = episode_module.guard_for
        monkeypatch.setattr(
            episode_module, "guard_for", lambda c: made.append(real(c)) or made[-1]
        )
    owner, name = (
        (AccelerometerExportAdapter, "_canonical")
        if where == "read"
        else (blocks_module, "process_block")
    )
    with monkeypatch.context() as patch:
        real_step = getattr(owner, name)
        threads = []

        def step(*args, **kwargs):
            if not meter.seen.is_set():
                threads.extend(sampler_threads())
                meter.spike()
            return real_step(*args, **kwargs)

        patch.setattr(owner, name, step)
        outside = PeakSampler(guard) if guard_from == "monitored" else nullcontext()
        with outside:
            with pytest.raises(MemoryBreachError, match="1024 MiB"):
                run_episode(reader, "E1", prof, tmp_path / "s", memory=guard)
            # The caller's sampler goes on; one started by the call is gone.
            assert len(sampler_threads()) == (guard_from == "monitored")
    assert len(threads) == 1  # never two for one guard
    assert sampler_threads() == []
    assert meter.seen.is_set() and set(meter.by_foreground) == {LOW}
    guard = guard or made[0]
    step_name = {"read": "reading source rows", "block": "processing a block"}[where]
    assert guard.peak_bytes == guard.breach.measured_bytes == HIGH
    assert (guard.breach.limit_bytes, guard.breach.stage) == (LIMIT, step_name)
    assert guard.stop_reason == f"memory limit passed: {step_name}"
    assert opened == ["open", "closed"]
    # A kept breach also ends the next call with this guard; a fresh one works.
    with pytest.raises(MemoryBreachError):
        run_episode(reader, "E1", prof, tmp_path / "s", memory=guard)
    fresh = MemoryGuard(LIMIT, measure=Meter())
    out = run_episode(reader, "E1", prof, tmp_path / "s", memory=fresh)
    assert out.status["source_state"] == "observed" and fresh.breach is None
    assert sampler_threads() == []


def test_the_reading_at_sampler_shutdown_counts(tmp_path, monkeypatch):
    reader = standalone(tmp_path, {"acc_U1_1.csv": rows(T0, 300, seed=75)})
    meter = Meter()
    real = PeakSampler.__exit__

    def leave(self, *error):
        meter.now = HIGH
        real(self, *error)
        meter.now = LOW  # low again for every later check

    monkeypatch.setattr(PeakSampler, "__exit__", leave)
    guard = MemoryGuard(LIMIT, measure=meter)
    with pytest.raises(MemoryBreachError):
        run_episode(reader, "E1", profile(), tmp_path / "s", memory=guard)
    assert guard.breach.measured_bytes == HIGH and sampler_threads() == []


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_other_failures_stop_only_the_calls_own_sampler(tmp_path, monkeypatch, error):
    reader = standalone(tmp_path, {"acc_U1_1.csv": rows(T0, 300, seed=76)})
    seen = []

    def broken(*args, **kwargs):
        seen.append(len(sampler_threads()))
        raise error("not about memory")

    with monkeypatch.context() as patch:
        patch.setattr(blocks_module, "process_block", broken)
        guard = MemoryGuard(LIMIT, measure=Meter())
        with pytest.raises(error, match="not about memory"):
            run_episode(reader, "E1", profile(), tmp_path / "s", memory=guard)
        assert sampler_threads() == [] and guard.breach is None
        with PeakSampler(guard):
            (mine,) = sampler_threads()
            with pytest.raises(error, match="not about memory"):
                run_episode(reader, "E1", profile(), tmp_path / "s", memory=guard)
            assert sampler_threads() == [mine]
    assert seen == [1, 1] and sampler_threads() == []
    # A refusal in advance stays a refusal, and the guard stays usable.
    fake = FakeMemory(LOW, LOW + 30 * MIB)
    with pytest.raises(MemoryBudgetError) as refused:
        run_episode(reader, "E1", profile(), tmp_path / "s", memory=fake.guard)
    assert not isinstance(refused.value, MemoryBreachError)
    assert fake.guard.breach is None and sampler_threads() == []
    with PeakSampler(guard):
        run_episode(reader, "E1", profile(), tmp_path / "s", memory=guard)
        guard.sample()
        assert guard.breach is None and len(sampler_threads()) == 1


def test_overlapping_samplers_of_one_guard_take_turns():
    """Two calls that share a guard: the one that stays is still watched."""
    meter = Meter()
    guard = MemoryGuard(LIMIT, measure=meter)
    first, second = PeakSampler(guard), PeakSampler(guard)
    with second:
        pass
    second = PeakSampler(guard)
    first.__enter__()
    second.__enter__()
    assert len(sampler_threads()) == 1
    first.__exit__(None, None, None)
    assert len(sampler_threads()) == 1
    meter.spike()
    second.__exit__(None, None, None)
    assert guard.breach.measured_bytes == HIGH and sampler_threads() == []


@pytest.mark.parametrize("workers", [1, 2])
def test_the_study_runner_keeps_one_sampler(tmp_path, monkeypatch, workers):
    config = two_person_study(tmp_path, computation={"workers": workers})
    counts, real = [], AccEpisodeRunner.run

    def run(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        counts.append(len(sampler_threads()))
        return out

    def check(*args, real=study_module._check_generation):
        counts.append(len(sampler_threads()))
        return real(*args)

    monkeypatch.setattr(AccEpisodeRunner, "run", run)
    monkeypatch.setattr(study_module, "_check_generation", check)
    assert run_accelerometer_study(config)["published"]
    assert counts == [1] * (3 if workers == 1 else 1) and sampler_threads() == []
