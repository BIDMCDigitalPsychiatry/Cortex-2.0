"""Admitted readings do not depend on how the rows are divided."""

import numpy as np
import pandas as pd
import pytest
from ambient_light_synthetic import (
    HOUR,
    episode_reader,
    messy_day,
    ms,
    roomy_guard,
    settings,
    write_light,
)

from cortex2_engine.quality.ambient_light_pipeline import run_episode
from cortex2_engine.quality.ambient_light_preprocessing import (
    FileBounds,
    LightPreprocessor,
)

T0 = 1_700_000_000_000


def rows(times, lux, place=0, **more):
    return pd.DataFrame(
        {"timestamp_ms": times, "lux": lux, "file_index": place, **more}
    )


def admitted(work, chunks, bounds=None):
    found = [r for r, _ in work.run(chunks, bounds)]
    return (
        np.concatenate([r.times for r in found]).tolist(),
        np.concatenate([r.lux for r in found]).tolist(),
    )


def write_parts(root, parts):
    for number, part in enumerate(parts, start=1):
        write_light(
            root,
            part["t"],
            part["lux"],
            list(zip(part["x"], part["y"], strict=True)),
            number=number,
        )


def run(root, parts, **changes):
    write_parts(root, parts)
    reader = episode_reader(root, ms("2024-01-09 04:00"), ms("2024-01-13 04:00"))
    config = settings(context=..., **changes)
    return run_episode(
        reader, "E1", config, root / "store", memory=roomy_guard()
    ).tables


def test_chunks_files_and_order_do_not_change_results(tmp_path):
    table = messy_day(hours=12)
    whole = run(tmp_path / "whole", [table])
    # Small chunks: every run of repeats and every bout crosses an edge.
    small = run(tmp_path / "small", [table], computation__chunk_rows=37)
    # Overlapping files, each out of order, in no useful file order.
    order = np.random.default_rng(1).permutation(len(table))
    parts = [table.iloc[order[i::3]] for i in range(3)]
    split = run(tmp_path / "split", parts, computation__chunk_rows=101)
    assert whole["devices"]["n_valid"][0] > 2000
    for other in (small, split):
        assert set(other) == set(whole)
        for name in set(whole) - {"integrity", "status", "devices"}:
            pd.testing.assert_frame_equal(whole[name], other[name], obj=name)
        skip = ["n_files_delivering"]
        pd.testing.assert_frame_equal(
            whole["devices"].drop(columns=skip), other["devices"].drop(columns=skip)
        )


def test_no_reading_is_created_or_moved(tmp_path):
    table = messy_day(hours=6)
    times, lux = table["t"].to_numpy(), table["lux"].to_numpy(float)
    given = set(zip(times.tolist(), lux.tolist(), strict=True))
    found = admitted(LightPreprocessor(), [rows(times, lux)])
    assert len(found[0]) == len(set(found[0])) and found[0] == sorted(found[0])
    assert set(zip(*found, strict=True)) <= given
    # Taking one reading away takes one away: nothing stands in for it.
    gone = found[0][100]
    left = admitted(LightPreprocessor(), [rows(times, lux)[times != gone]])
    assert left[0] == [t for t in found[0] if t != gone]


def test_repeats_conflicts_and_invalid_rows_across_chunks_and_files():
    a = rows([T0, T0 + 1, T0 + 2, T0 + 3], [0.0, 5.0, np.nan, -1.0])
    b = rows([T0, T0 + 1, T0 + 2], [0.0, 6.0, 7.0], place=1)
    work = LightPreprocessor()
    assert admitted(work, [a, b]) == ([T0, T0 + 2], [0.0, 7.0])
    counts = work.counts
    assert counts["n_repeats"] == 1
    assert (counts["n_conflicts"], counts["n_times_conflict"]) == (2, 1)
    # T0 + 2 has a valid reading as well, so only T0 + 3 has none.
    assert (counts["n_invalid"], counts["n_times_invalid"]) == (2, 1)
    assert (counts["lux_missing"], counts["lux_negative"]) == (1, 1)


def test_color_never_decides_about_lux():
    x = [0.3, 0.5, 0.0, np.nan, 0.6]
    y = [0.3, 0.5, 0.2, 0.2, 0.6]
    chunk = rows(T0 + np.arange(5), np.arange(5.0), chromaticity_x=x, chromaticity_y=y)
    found = list(LightPreprocessor().run([chunk]))
    assert np.concatenate([r.lux for r, _ in found]).tolist() == [0, 1, 2, 3, 4]
    color = np.concatenate([r.color for r, _ in found]).tolist()
    assert color == [0, 3, 3, 1, 3]  # valid, invalid, invalid, missing, invalid


def test_sequential_files_do_not_all_wait_in_memory():
    times = T0 + np.arange(1000) * 1000
    chunks = [rows(p, 1.0, i // 5) for i, p in enumerate(np.split(times, 10))]
    bounds = FileBounds([times[0], times[500]], [0, 0])
    work = LightPreprocessor()
    assert admitted(work, chunks, bounds)[0] == times.tolist()
    assert work.peak_waiting_rows <= 101


def test_too_many_waiting_rows_and_changed_files_stop_the_run():
    chunk = rows([T0 + 1, T0 + 2, T0 + 3], 1.0)
    with pytest.raises(MemoryError, match="max_buffered_rows"):
        list(LightPreprocessor(max_waiting_rows=2).run([chunk]))
    wrong = FileBounds([T0 + 1], [0])  # claims that rows are in order
    with pytest.raises(ValueError, match="does not match its manifest"):
        list(LightPreprocessor().run([chunk, chunk], wrong))


def test_the_buffer_limit_holds_for_all_devices_together(tmp_path):
    times = ms("2024-01-10 12:00") + np.arange(300)[::-1] * 1000
    write_light(tmp_path, times, np.ones(300), device=["a", "b"] * 150)
    reader = episode_reader(tmp_path, times.min(), times.min() + HOUR)
    config = settings(context=..., computation__max_buffered_rows=200)
    with pytest.raises(MemoryError, match="several devices"):
        run_episode(reader, "E1", config, tmp_path / "store")
    assert not list((tmp_path / "store").rglob("*.parquet"))
