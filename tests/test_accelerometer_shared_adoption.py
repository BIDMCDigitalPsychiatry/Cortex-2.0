"""The accelerometer routes use the shared modules, and what they report.

Values and masks are covered by the other accelerometer tests. Here: which
shared functions the public routes really call, the comparable tables, and that
those tables agree with the detailed ones. Synthetic data only.
"""

from __future__ import annotations

import importlib
import itertools
import json
import multiprocessing
import os
import shutil
import sys
import threading
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import test_accelerometer_study as study_tests
from test_accelerometer_observed_only import (
    T0,
    profile,
    reader_for,
    regular,
    run,
    signal,
)

from cortex2_engine.accelerometer.features import REASONS
from cortex2_engine.accelerometer.pipeline import preprocess
from cortex2_engine.accelerometer.quality import quality_tables
from cortex2_engine.accelerometer.study import (
    common,
    read_study_table,
    run_accelerometer_study,
    run_episode,
)
from cortex2_engine.accelerometer.study import episode as episode_module
from cortex2_engine.accelerometer.study import ingest as ingest_module
from cortex2_engine.accelerometer.study import memory as memory_module
from cortex2_engine.accelerometer.study import study as study_module
from cortex2_engine.accelerometer.study.memory import (
    MemoryBudgetError,
    MemoryGuard,
    MemoryMeasurementError,
)
from cortex2_engine.accelerometer.study.tables import (
    ELIGIBILITY_REASONS,
    FEATURE_REASONS,
    OBSERVATION_STATES,
    WINDOW_REASONS,
)
from cortex2_engine.io.checkpoints import sha256_file
from cortex2_engine.quality.common_fields import (
    ACCOUNTING_FIELDS,
    CATEGORIES,
    WINDOW_FIELDS,
)
from cortex2_engine.windows.intervals import (
    INTERVAL_CLASS_FIELDS,
    TIMING_FIELDS,
    IntervalTally,
)

HOUR = 3_600_000
COMMON = ("timing", "timing_class", "common_window", "common_accounting")
#: module -> functions the accelerometer workflow must get its work done by.
SHARED_CALLS = {
    "io.source_files": (
        "build_source_manifest",
        "check_listed",
        "read_source_rows",
        "dated_rows",
        "owned_chunks",
        "input_files",
        "reconcile",
    ),
    "windows.intervals": (
        "consecutive_pairs",
        "classify",
        "shared_over_bins",
        "longest_in_bins",
        "bins_touched",
        "clip_bounds",
        "count_overlapping",
    ),
    "windows.pooling": ("whole_bins", "pooled", "equal_bin_means", "ratio"),
    "quality.common_fields": (
        "declared_availability",
        "common_windows",
        "account",
        "count_words",
    ),
}
STUDY_CALLS = {
    "io.publication": ("file_facts", "link_or_copy", "check_files", "check_references"),
}


def spy(monkeypatch, calls):
    """Replaces shared functions wherever they were imported; counts calls."""
    seen = {}
    loaded = [m for n, m in sys.modules.items() if n.startswith("cortex2_engine")]
    for path, names in calls.items():
        module = importlib.import_module(f"cortex2_engine.{path}")
        for name in names:
            real, key = getattr(module, name), f"{path}.{name}"
            seen[key] = 0

            def counted(*args, real=real, key=key, **kwargs):
                seen[key] += 1
                return real(*args, **kwargs)

            for other in loaded:
                for own, value in list(vars(other).items()):
                    if value is real:
                        monkeypatch.setattr(other, own, counted)
    return seen


def test_a_direct_run_is_done_by_the_shared_functions(tmp_path, monkeypatch):
    seen = spy(monkeypatch, SHARED_CALLS)
    fast = study_tests.rows(T0 + HOUR // 2, 60, hz=20).assign(unit="g")
    run(tmp_path, [signal(regular(T0, 600)), fast])
    assert not [name for name, n in seen.items() if n == 0]


def test_the_study_route_is_done_by_the_shared_functions(tmp_path, monkeypatch):
    seen = spy(monkeypatch, {**SHARED_CALLS, **STUDY_CALLS})
    config = study_tests.two_person_study(tmp_path / "s")
    fast = study_tests.rows(T0 + 5 * HOUR, 60, hz=20).assign(unit="g")
    fast.to_csv(tmp_path / "s" / "raw" / "acc" / "acc_U1_2.csv", index=False)
    run_accelerometer_study(config)
    assert not [name for name, n in seen.items() if n == 0]


def test_the_superseded_private_code_is_gone():
    from cortex2_engine.accelerometer import quality
    from cortex2_engine.accelerometer.study import eligibility, episode, windows
    from cortex2_engine.windows import pooling

    for name in ("_by_epoch", "_longest"):
        assert not hasattr(quality, name)
    assert eligibility.range_sums is pooling.range_sums
    assert windows.pooled is episode.pooled is pooling.pooled


# The reference window -------------------------------------------------------------


def test_the_reference_window_in_the_comparable_tables(tmp_path):
    # As in the observed-only tests: 800 ms are missing before the window, so
    # its first reading ends no pair of it.
    a = T0 + 600_000
    case = a + np.array([0, 200, 400, 600, 1000, 1200])
    frame = signal(np.r_[T0 + 200 * np.arange(2997), case])
    tables = run(tmp_path, [frame], end=a + 1400).tables
    epoch = tables["quality_epoch"].iloc[-1]
    assert (epoch["n_slots_occupied"], epoch["n_slots_expected"]) == (6, 7)
    assert (epoch["n_supported_pairs"], epoch["supported_pair_ms"]) == (4, 800)
    jerk = tables["features_epoch"].query("measure_id == 'original_jerk'")
    assert jerk["n_used"].iloc[-1] == 5
    kinds = tables["timing_class"].set_index("interval_class")
    assert kinds.loc["missing_expected", ["n_intervals", "elapsed_ms"]].tolist() == [
        2,
        1200,
    ]
    timing = tables["timing"].iloc[0]
    assert timing["n_observations"] == 2997 + 6  # none is added at 800 ms
    assert timing["supported_ms"] == 2996 * 200 + 800
    assert timing["longest_gap_ms"] == 800 and not timing["longest_gap_at_edge"]


# Interval classes -----------------------------------------------------------------


@pytest.mark.parametrize(
    "frame, words",
    [
        (signal(regular(T0, 600)), {"regular"}),
        (
            signal(np.r_[regular(T0, 600), regular(T0 + 1_200_000, 600)]),
            {"regular", "recording_gap"},
        ),
        (study_tests.rows(T0, 600, hz=20), {"other_rate"}),
        (study_tests.rows(T0, 600, jitter=45, seed=6), {"regular", "irregular"}),
        (signal(T0 + np.array([0, 200, 400])), {"rate_unknown"}),
    ],
)
def test_each_pair_has_the_class_the_package_would_give_it(frame, words):
    end = T0 + HOUR
    raw = frame.rename(columns={"timestamp": "timestamp_ms"}).assign(unit="g")
    pre = preprocess(raw, window=(T0, end))
    tally = IntervalTally(T0, end)
    common.tally_block(tally, pre)
    found = {c["interval_class"]: c for c in tally.classes()}
    assert words <= {k for k, c in found.items() if c["n_intervals"]}
    quality = quality_tables(pre).epochs
    assert found["regular"]["n_intervals"] == quality["n_supported_pairs"].sum()
    assert found["regular"]["elapsed_ms"] == quality["supported_pair_ms"].sum()
    eligible = int((pre.native["segment_id"] >= 0).sum())
    assert sum(c["n_intervals"] for c in found.values()) == eligible - 1


def test_reading_chunks_change_no_timing(tmp_path):
    rng = np.random.default_rng(4)
    frame = study_tests.rows(T0, 1200, jitter=20, seed=8)
    frame = frame[rng.random(len(frame)) > 0.05]
    outs = []
    for size in (7, 1000, 1_000_000):
        prof = profile(ingestion={"chunk_rows": size})
        reader = reader_for(tmp_path / f"r{size}", [frame], T0, T0 + HOUR)
        outs.append(run_episode(reader, "E1", prof, tmp_path / f"s{size}").tables)
    for other in outs[1:]:
        for name in COMMON:
            pd.testing.assert_frame_equal(other[name], outs[0][name])


# The comparable tables ------------------------------------------------------------


def test_every_word_has_a_common_category():
    pairs = (
        (common.STATE_CATEGORIES, OBSERVATION_STATES),
        (common.FEATURE_CATEGORIES, (*REASONS, *FEATURE_REASONS, *WINDOW_REASONS)),
        (common.RULE_CATEGORIES, ELIGIBILITY_REASONS),
    )
    for mapping, words in pairs:
        assert set(words) <= set(mapping), sorted(set(words) - set(mapping))
        assert set(mapping.values()) <= set(CATEGORIES)


@pytest.fixture(scope="module")
def many(tmp_path_factory):
    """Recorded, silent, unreadable, absent and declared-short sources."""
    root = tmp_path_factory.mktemp("many")
    T = study_tests
    files = {
        "acc_U1_1.csv": pd.concat(
            [T.rows(T0 + HOUR, 1200, seed=1), T.rows(T0 + 5 * HOUR, 600, seed=2, hz=20)]
        ),
        "acc_U2_1.csv": T.rows(T0 - 50 * HOUR, 60, seed=3),
        "acc_U3_1.csv": pd.DataFrame({"time": [1], "x": [2]}),
    }
    config = T.write_study(
        root,
        files,
        {
            "time": {"study_dates": "utc", "resolutions": ["hour", "day", "study"]},
        },
        windows=[(f"P{i}", f"U{i}", "2025-01-01", "2025-01-01") for i in (1, 2, 3, 4)],
    )
    folder = run_accelerometer_study(config)["root"]
    tables = {
        p.stem: read_study_table(p)[0]
        for p in (Path(folder) / "tables").glob("*.parquet")
    }
    return config, tables


def test_missing_silent_and_unreadable_sources_stay_apart(many):
    table = many[1]["common_window"].astype({"participant_id": str})
    whole = table[table["resolution"] == "study"].set_index("participant_id")
    assert whole["category"].astype(str).to_dict() == {
        "P1": "included",
        "P2": "no_observation",
        "P3": "failed_read",
        "P4": "no_source",
    }
    for person in ("P3", "P4"):  # no reading was possible: unknown, not zero
        row = whole.loc[person]
        assert row["processing_status"] == "not_applicable"
        assert (
            row[["n_observed", "n_valid", "supported_ms", "assessed_ms"]].isna().all()
        )
    silent = whole.loc["P2"]
    assert silent["n_observed"] == 0 and silent["n_bins_occupied"] == 0
    assert silent["support_status"] == "not_assessed" and silent["assessed_ms"] > 0
    assert whole["estimated_ms"].isna().all()
    assert (whole["source_status"] == "boundary_unknown").all()
    assert whole["source_available_ms"].isna().all()


def test_the_comparable_tables_repeat_the_detailed_ones(many):
    tables = many[1]
    keys = ["participant_id", "device_id", "resolution", "start_ms"]
    table = tables["common_window"].astype({k: str for k in keys[:3]})
    detail = pd.concat(
        [tables[f"quality_{r}"] for r in ("hour", "day", "study")], ignore_index=True
    ).astype({k: str for k in keys[:3]})
    both = table.merge(detail, on=keys, validate="one_to_one", suffixes=("", "_d"))
    assert len(both) == len(table) == len(detail)  # no window is dropped
    for ours, theirs in (
        ("n_observed", "n_native_rows"),
        ("n_valid", "n_native_valid"),
        ("n_bins_occupied", "n_slots_occupied"),
        ("n_bins_expected", "n_slots_expected"),
        ("supported_ms", "supported_pair_ms"),
        ("requested_ms", "window_ms"),
    ):
        assert both[ours].astype("Int64").equals(both[theirs].astype("Int64")), ours
    assert (
        both["sensor_state"].astype(str) == both["observation_state"].astype(str)
    ).all()


def test_the_accounts_add_up_and_follow_each_other(many):
    table = many[1]["common_accounting"].astype(object)
    by = [
        "participant_id",
        "device_id",
        "population",
        "resolution",
        "measure_id",
        "rule",
    ]
    group = table.fillna({k: "-" for k in by}).groupby(by)
    assert (group["n"].sum() == group["n_population"].first()).all()
    assert (group["n_population"].nunique() == 1).all()
    own = table[(table["participant_id"] == "P1") & (table["device_id"] != "none")]
    chain = ["delivered_rows", "processed_rows", "rows_in_window", "observed_times"]
    for earlier, later in itertools.pairwise(chain):
        kept = own[(own["population"] == earlier) & own["is_included"]]["n"].sum()
        assert kept == own[own["population"] == later]["n_population"].iloc[0]
    # Epochs without a reading are missing recordings, not failed rules.
    rules = own[(own["population"] == "epochs") & own["rule"].notna()]
    empty = rules[rules["category"] == "no_observation"].groupby("rule")["n"].sum()
    quality = many[1]["quality_study"].astype({"participant_id": str})
    n_empty = quality[quality["participant_id"] == "P1"]["n_state_no_samples"].iloc[0]
    assert len(empty) and (empty == n_empty).all()


def test_a_run_without_raw_reads_gives_the_same_comparable_tables(many):
    config, before = many
    with study_tests.watched(config.parent) as opened:
        out = run_accelerometer_study(config, eligibility_only=True)
    assert not opened
    for name in COMMON:
        after = read_study_table(Path(out["root"]) / "tables" / f"{name}.parquet")[0]
        pd.testing.assert_frame_equal(after, before[name])


def test_every_reported_field_is_documented():
    text = (Path(__file__).parents[1] / "docs" / "shared_processing.md").read_text()
    for fields in (
        TIMING_FIELDS,
        INTERVAL_CLASS_FIELDS,
        WINDOW_FIELDS,
        ACCOUNTING_FIELDS,
    ):
        for name, (dtype, unit, meaning) in fields.items():
            assert f"| `{name}` | {dtype} | {unit} | {meaning} |" in text, name
    for name, meaning in CATEGORIES.items():
        assert f"| `{name}` | {meaning} |" in text


# Corrections of the shared modules, seen from the public routes ------------------


def bumped(config):
    """Makes every recording new, so that the next run reads it again."""
    for path in (config.parent / "raw" / "acc").glob("*.csv"):
        study_tests.bump(path)


def attempts(root, state):
    notes = [json.loads(p.read_text()) for p in (root / "attempts").glob("*.json")]
    return [n for n in notes if n["state"] == state]


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("how", ["contract", "legacy", "platform"])
def test_an_inventory_of_another_scan_is_refused_without_a_read(
    tmp_path, monkeypatch, how, workers
):
    config = study_tests.two_person_study(
        tmp_path, computation={"workers": workers if how != "contract" else 1}
    )
    first = run_accelerometer_study(config)
    root = Path(first["root"])
    before = study_tests.published(root)
    saved = root / "inventory" / "source_files.parquet"
    if how == "contract":
        monkeypatch.setitem(ingest_module.SCAN_CONTRACT, "version", "another")
    else:
        table = pd.read_parquet(saved)
        table = (
            table.drop(columns="scan_contract")
            if how == "legacy"
            else table.assign(source_platform="another")
        )
        table.to_parquet(saved, index=False)
    with study_tests.watched(tmp_path) as seen:
        out = run_accelerometer_study(config, eligibility_only=True)
    assert seen == [] and set(out["raw_access"].values()) == {0}
    assert out["errors"] == {"InventoryError": 2} and not out["published"]
    study_tests.unchanged(root, before)
    # A normal run scans once more and reads what rested on the old scan.
    again = run_accelerometer_study(config)
    assert again["published"] and again["raw_access"]["inventory_scans"] == 2
    values = study_tests.published(root)[1]
    for name, table in before[1].items():
        pd.testing.assert_frame_equal(values[name], table, check_exact=True)
    warm = run_accelerometer_study(config)
    only = run_accelerometer_study(config, eligibility_only=True)
    assert warm["published"] and only["published"]
    assert warm["raw_access"]["total"] == only["raw_access"]["total"] == 0


@pytest.mark.parametrize("policy", ["fail", "skip_and_report"])
def test_a_file_that_fails_late_leaves_no_half_result(tmp_path, monkeypatch, policy):
    config = study_tests.two_person_study(
        tmp_path, {"ingestion": {"unreadable_files": policy, "chunk_rows": 500}}
    )
    first = run_accelerometer_study(config)
    root = Path(first["root"])
    before = study_tests.published(root)
    bumped(config)
    real, calls = ingest_module.AccelerometerExportAdapter._canonical, []

    def late(self, chunk, source_id, *args):
        calls.append(source_id)
        if calls.count(source_id) == 3 and source_id == "U1":
            raise ValueError("cannot convert")
        return real(self, chunk, source_id, *args)

    with monkeypatch.context() as patch:
        patch.setattr(ingest_module.AccelerometerExportAdapter, "_canonical", late)
        out = run_accelerometer_study(config)
    assert out["errors"] == {"SourceReadError": 1, "None": 1} and not out["published"]
    study_tests.unchanged(root, before)
    status = study_tests.table_of(out, "status").set_index("participant_id")
    assert status.loc["P1", "processing_state"] == "failed"
    again = run_accelerometer_study(config)  # clean: the file can be read now
    assert again["published"] and again["errors"] == {"None": 2}
    values = study_tests.published(root)[1]
    for name, table in before[1].items():
        pd.testing.assert_frame_equal(values[name], table, check_exact=True)


@pytest.mark.parametrize("place", ["first", "middle", "last"])
@pytest.mark.parametrize("column", ["participant_id", "study_id"])
def test_one_row_without_its_owner_fails_the_episode(
    tmp_path, monkeypatch, place, column
):
    reader = reader_for(tmp_path / "raw", [signal(regular(T0, 600))], T0, T0 + HOUR)
    real, closed = type(reader).iter_stream, []

    def damaged(self, *args, **kwargs):
        try:
            for chunk in real(self, *args, **kwargs):
                row = {"first": 0, "middle": len(chunk) // 2, "last": len(chunk) - 1}
                words = chunk[column].astype(object).to_numpy(copy=True)
                words[row[place]] = None
                yield chunk.assign(**{column: words})
        finally:
            closed.append(1)

    with monkeypatch.context() as patch:
        patch.setattr(type(reader), "iter_stream", damaged)
        with pytest.raises(RuntimeError, match=column):
            run_episode(reader, "E1", profile(), tmp_path / "store")
    assert closed == [1] and not (tmp_path / "store").exists()


@pytest.mark.parametrize("column", ["participant_id", "study_id", "device_id"])
def test_a_saved_stage_that_lost_an_owner_is_computed_again(tmp_path, column):
    files = [signal(regular(T0, 600))]
    first = run(tmp_path, files)
    for name in ("quality_epoch", "features_epoch"):
        path = next((tmp_path / "store").rglob(f"{name}.parquet"))
        table = pq.read_table(path)
        words = table[column].to_pylist()
        words[len(words) // 2] = None
        i, kind = table.schema.get_field_index(column), table.schema.field(column).type
        table = table.set_column(i, pa.field(column, kind), pa.array(words, kind))
        pq.write_table(table, path)
        record = json.loads((path.parent / "record.json").read_text())
        record["tables"][name]["sha256"] = sha256_file(path)
        (path.parent / "record.json").write_text(json.dumps(record))
    again = run(tmp_path, files)
    assert again.status["raw_read"]
    for name in ("quality_epoch", "features_epoch"):
        pd.testing.assert_frame_equal(
            again.tables[name], first.tables[name], check_exact=True
        )


@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize("fails", ["tables", "links", "run.json", "published"])
def test_a_link_that_cannot_be_made_keeps_the_study(
    tmp_path, monkeypatch, fails, prior
):
    config = study_tests.two_person_study(tmp_path)
    root = tmp_path / "out" / "accelerometer_observed" / "four_measure"
    if prior:
        run_accelerometer_study(config)
        before = study_tests.published(root)
        if fails != "published":
            (root / fails).unlink()  # its repair will fail
    kept = sorted(p.name for p in root.glob("generations/*"))
    real = study_module._point

    def broken(link, target):
        if link.name == fails:
            raise OSError("disk")
        real(link, target)

    with monkeypatch.context() as patch:
        patch.setattr(study_module, "_point", broken)
        with pytest.raises(OSError, match="disk"):
            run_accelerometer_study(config)
    (note,) = attempts(root, "failed")
    folder = root / "attempts" / note["attempt"]
    assert (folder / "tables").is_dir() and not (folder / "run.json").exists()
    assert not note["published"]
    assert sorted(p.name for p in root.glob("generations/*")) == kept
    if prior:
        assert study_tests.tree(root / "published") == before[0]
        assert (root / fails).exists() == (fails == "published")
    else:
        names = ("published", "tables", "links", "run.json")
        assert not any(os.path.lexists(root / n) for n in names)
    out = run_accelerometer_study(config)
    assert out["published"] and out["housekeeping_problems"] == []
    study_tests.published(root)


def test_a_study_is_published_even_if_old_ones_stay(tmp_path, monkeypatch):
    config = study_tests.two_person_study(tmp_path)
    for _ in range(2):
        root = Path(run_accelerometer_study(config)["root"])
    from cortex2_engine.io import publication

    def denied(path, *args, **kwargs):
        if Path(path).parent.name == "generations":
            raise PermissionError(str(path))

    with monkeypatch.context() as patch:
        patch.setattr(publication.shutil, "rmtree", denied)
        out = run_accelerometer_study(config)
    assert out["published"] and Path(out["root"]) == root
    assert out["housekeeping_problems"] == ["old generation: PermissionError"]
    note = json.loads((root / "attempts" / f"{out['attempt']}.json").read_text())
    assert note["state"] == "published" and note["housekeeping_problems"]
    assert (root / "published").resolve().name == out["attempt"]
    assert run_accelerometer_study(config)["housekeeping_problems"] == []
    assert len(list((root / "generations").iterdir())) == 2


class Blind:
    """Memory that cannot be read once, by the sampler or at one step."""

    def __init__(self, stage=None):
        self.stage, self.guard, self.failed = stage, None, threading.Event()

    def __call__(self, pid=None):
        if pid is not None:
            return 0
        sampling = threading.current_thread() is not threading.main_thread()
        if self.stage is None and sampling and not self.failed.is_set():
            self.failed.set()
            raise MemoryMeasurementError("for a moment")
        return 128 * memory_module.MIB

    def once(self, real):
        """``real``, during which the sampler fails once."""

        def wrapped(*args, **kwargs):
            out = real(*args, **kwargs)
            assert self.failed.wait(20)
            return out

        return wrapped


REAL_WORKER = study_module._worker


def blind_worker(connection, job):
    """The real worker, whose own sampler fails once while a block runs."""
    from cortex2_engine.accelerometer.study import blocks

    blind = Blind()
    memory_module.tree_rss_bytes = blind
    blocks.process_block = blind.once(blocks.process_block)
    REAL_WORKER(connection, job)


def blind_from_the_start(connection, job):
    def refuse(pid=None):
        raise MemoryMeasurementError("never")

    memory_module.tree_rss_bytes = refuse
    REAL_WORKER(connection, job)


@pytest.mark.parametrize(
    "where", ["tables", "check", "decision", "worker", "worker_start"]
)
def test_a_run_that_was_blind_publishes_nothing(tmp_path, monkeypatch, where):
    workers = 2 if where.startswith("worker") else 1
    config = study_tests.two_person_study(tmp_path, computation={"workers": workers})
    root = Path(run_accelerometer_study(config)["root"])
    before = study_tests.published(root)
    shutil.rmtree(root / "products")
    blind = Blind()
    with monkeypatch.context() as patch:
        if where.startswith("worker"):
            target = blind_worker if where == "worker" else blind_from_the_start
            patch.setattr(study_module, "_worker", target)
        elif where == "decision":
            real, sample = MemoryGuard.deciding, MemoryGuard.sample

            def deciding(self, stage):
                def lost():
                    raise PermissionError("denied")

                self._measure = lost  # after all preparation
                assert len(list((root / "generations").iterdir())) == 2
                assert sample is MemoryGuard.sample
                return real(self, stage)

            patch.setattr(MemoryGuard, "deciding", deciding)
        else:
            patch.setattr(memory_module, "tree_rss_bytes", blind)
            name = {"tables": "write_study_parts", "check": "_check_generation"}[where]
            patch.setattr(study_module, name, blind.once(getattr(study_module, name)))
        with pytest.raises(MemoryMeasurementError):
            run_accelerometer_study(config)
    assert multiprocessing.active_children() == []
    study_tests.unchanged(root, before)
    (note,) = attempts(root, "failed")
    assert note["error_type"] == "MemoryMeasurementError"
    assert note["memory"]["breach"] is None and note["memory"]["failure"]["stage"]
    assert note["memory"]["stop_reason"].startswith("memory could not be measured")
    assert not (root / "attempts" / note["attempt"] / "run.json").exists()
    out = run_accelerometer_study(config)
    assert out["published"] and out["memory"]["failure"] is None
    study_tests.published(root)


def test_a_blind_moment_fails_a_direct_episode(tmp_path, monkeypatch):
    blind = Blind()
    guard = MemoryGuard(2**40, measure=blind)
    real = episode_module.build_windows
    monkeypatch.setattr(episode_module, "build_windows", blind.once(real))
    with pytest.raises(MemoryMeasurementError):
        run(tmp_path, [signal(regular(T0, 600))], memory=guard)
    assert guard.failure is not None and guard.breach is None
    assert not [t for t in threading.enumerate() if "sampler" in t.name]


DAY = 24 * HOUR


def overlapping(n, days=1):
    """Windows that all end with the period, each starting 1 ms later."""

    def iso(ms):
        return pd.Timestamp(ms, unit="ms", tz="UTC").isoformat()

    return pd.DataFrame(
        {
            "participant_id": "P1",
            "episode_id": "E1",
            "window_id": [f"w{i}" for i in range(n)],
            "start_utc": [iso(T0 + i) for i in range(n)],
            "end_utc": iso(T0 + days * DAY),
        }
    )


def devices(n):
    return {
        f"acc_U1_{i}.csv": study_tests.rows(T0 + HOUR, 600, seed=i).assign(
            device_id=f"d{i}", unit="g"
        )
        for i in range(n)
    }


@pytest.mark.parametrize(
    "n_devices, n_windows, rules, resolutions",
    [
        (1, 200, False, ["window"]),  # the reviewed case
        (3, 200, True, ["window"]),
        (1, 5000, True, ["window"]),
        (2, 3, True, ["minute", "window", "day"]),
    ],
)
def test_window_work_is_estimated_before_it_begins(
    tmp_path, monkeypatch, n_devices, n_windows, rules, resolutions
):
    reader = study_tests.reader_for(
        tmp_path, devices(n_devices), [("E1", "P1", "U1", T0, T0 + DAY)]
    )
    section = {} if rules else {"eligibility": {}}
    prof = profile(time={"timezone": "UTC", "resolutions": resolutions}, **section)
    windows, seen = overlapping(n_windows), {}

    class Watching(MemoryGuard):
        def require(self, extra, stage):
            super().require(extra, stage)
            if stage == "building window tables":
                seen["estimate"] = extra
                tracemalloc.start()

    def ask(guard, allow_reads=True):
        reader.adapter.access.allow_reads = allow_reads
        return run_episode(
            reader, "E1", prof, tmp_path / "s", supplied_windows=windows, memory=guard
        )

    try:
        first = ask(Watching(2**40))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= seen["estimate"]
    assert len(first.tables["quality_window"]) == n_devices * n_windows

    # The same with stored stages, and with room for one byte less.
    built = []
    real = episode_module.build_windows
    monkeypatch.setattr(
        episode_module, "build_windows", lambda *a: built.append(1) or real(*a)
    )
    used = 10**9
    fits = MemoryGuard(used + seen["estimate"], measure=lambda: used)
    again = ask(fits, allow_reads=False)
    for name, table in first.tables.items():
        if name not in ("status", "products"):
            pd.testing.assert_frame_equal(again.tables[name], table, check_exact=True)
    built.clear()
    tight = MemoryGuard(used + seen["estimate"] - 1, measure=lambda: used)
    with pytest.raises(MemoryBudgetError, match="building window tables"):
        ask(tight, allow_reads=False)
    assert built == [] and tight.breach is tight.failure is None


# Inventories that are used without their file list -------------------------------


def vector_magnitudes(result):
    table = result.tables["features_epoch"]
    own = table["measure_id"] == "vector_magnitude_native_5hz"
    return int(np.isfinite(table.loc[own, "value"].to_numpy(float)).sum())


class Screen:
    """A screen source that counts how often it is asked for anything."""

    def __init__(self):
        self.asked = 0

    def fingerprint(self, source_id):
        self.asked += 1
        return "f"

    def events(self, episode_id):
        self.asked += 1
        return pd.DataFrame({"timestamp_ms": [T0], "event": ["screen_off"]})


def change_scan(monkeypatch, records):
    monkeypatch.setitem(ingest_module.SCAN_CONTRACT, "version", "another")
    return records


INVENTORIES = {
    "contract": change_scan,
    "stream": lambda _, r: r.assign(stream="gps"),
    "platform": lambda _, r: r.assign(source_platform="another"),
    "owner": lambda _, r: r.assign(source_participant_id="U2"),
    "no_contract": lambda _, r: r.drop(columns="scan_contract").assign(
        min_timestamp_ms=100, max_timestamp_ms=200
    ),
    "bounds": lambda _, r: r.assign(min_timestamp_ms=200, max_timestamp_ms=100),
    "twice": lambda _, r: pd.concat([r, r], ignore_index=True),
    "order": lambda _, r: r.assign(order_key=7),
    "version": lambda _, r: r.assign(modified_ns=1),
    "state": lambda _, r: r.assign(file_state="empty"),
}


@pytest.mark.parametrize("allow_reads", [False, True])
@pytest.mark.parametrize("warm", [True, False])
@pytest.mark.parametrize("how", list(INVENTORIES))
def test_a_direct_run_refuses_an_inventory_that_does_not_hold(
    tmp_path, monkeypatch, how, warm, allow_reads
):
    reader = reader_for(tmp_path / "raw", [signal(regular(T0, 600))], T0, T0 + HOUR)
    prof, store, screen = profile(context={}), tmp_path / "store", Screen()

    def ask():
        return run_episode(reader, "E1", prof, store, screen=screen)

    if warm:
        assert vector_magnitudes(ask()) == 60
    before = study_tests.tree(store) if warm else None
    adapter, good = reader.adapter, reader.adapter.records
    opened, screen.asked = adapter.n_files_opened, 0
    adapter.access.allow_reads = allow_reads
    with monkeypatch.context() as patch:
        # The reader exists already: its manifest is replaced behind its back.
        adapter.records = INVENTORIES[how](patch, good)
        with (
            study_tests.watched(tmp_path) as seen,
            pytest.raises(
                ingest_module.InventoryError, match="List its files"
            ) as caught,
        ):
            ask()
        text = str(caught.value)
        assert "U1" not in text and str(tmp_path) not in text
    assert seen == [] and screen.asked == 0 and adapter.access.n_scans == 0
    assert adapter.n_files_opened == opened
    assert (study_tests.tree(store) if warm else store.exists()) == (before or False)
    adapter.records = good
    adapter.access.allow_reads = not warm
    again = ask()
    assert vector_magnitudes(again) == 60 and again.status["raw_read"] == (not warm)


def test_a_file_that_changed_since_is_no_cached_result(tmp_path):
    reader = reader_for(tmp_path / "raw", [signal(regular(T0, 600))], T0, T0 + HOUR)
    run_episode(reader, "E1", profile(), tmp_path / "store")
    study_tests.bump(tmp_path / "raw" / "acc_U1_1.csv")
    with pytest.raises(ingest_module.InventoryError, match="changed after"):
        run_episode(reader, "E1", profile(), tmp_path / "store")
    (tmp_path / "raw" / "acc_U1_1.csv").unlink()
    with pytest.raises(ingest_module.InventoryError, match="gone"):
        run_episode(reader, "E1", profile(), tmp_path / "store")


def test_an_empty_inventory_is_valid_and_says_only_that_none_was_listed(tmp_path):
    reader = reader_for(tmp_path / "raw", [], T0, T0 + HOUR)
    out = run_episode(reader, "E1", profile(), tmp_path / "store")
    assert out.status["source_state"] == "no_source_file"
    reader.adapter.records = pd.DataFrame()
    with pytest.raises(ingest_module.InventoryError, match="lacks"):
        run_episode(reader, "E1", profile(), tmp_path / "store")


@pytest.mark.parametrize("workers", [1, 2])
def test_study_runs_check_the_inventory_their_episodes_use(
    tmp_path, monkeypatch, workers
):
    config = study_tests.two_person_study(tmp_path, computation={"workers": workers})
    first = run_accelerometer_study(config)
    root = Path(first["root"])
    before = study_tests.published(root)
    stored = study_tests.tree(root / "products")
    real = study_module.AccStudyRun._inventory

    def damaged(self, eligibility_only):
        table = real(self, eligibility_only)
        self.refused = {}  # what the study found out itself is not relied on
        return table.assign(
            stream=np.where(
                table["source_participant_id"] == "U1", "gps", "accelerometer"
            )
        )

    with monkeypatch.context() as patch:
        patch.setattr(study_module.AccStudyRun, "_inventory", damaged)
        with study_tests.watched(tmp_path) as seen:
            out = run_accelerometer_study(config, eligibility_only=True)
    assert out["errors"] == {"InventoryError": 1, "None": 1} and not out["published"]
    assert seen == [] and set(out["raw_access"].values()) == {0}
    study_tests.unchanged(root, before)
    assert study_tests.tree(root / "products") == stored
    # No worker scans again, and an unchanged inventory needs no read at all.
    assert first["raw_access"]["inventory_scans"] == 2
    warm = run_accelerometer_study(config)
    assert warm["published"] and warm["raw_access"]["total"] == 0


@pytest.mark.parametrize("fails", [None, "published", "memory", "exchange"])
def test_a_study_replaces_folders_of_an_earlier_layout_in_sight_of_readers(
    tmp_path, monkeypatch, fails
):
    from cortex2_engine.io import publication

    config = study_tests.two_person_study(tmp_path)
    root = tmp_path / "out" / "accelerometer_observed" / "four_measure"
    for name in ("tables", "links"):
        (root / name).mkdir(parents=True)
        (root / name / "sentinel").write_text("old")
    (root / "run.json").write_text("old")
    paths = [root / p for p in ("tables/sentinel", "links/sentinel", "run.json")]
    seen, prepared = [], []

    def look(real):
        def call(*args, **kwargs):
            seen.append([p.read_text() for p in paths])
            out = real(*args, **kwargs)
            seen.append([p.read_text() for p in paths if p.exists()])
            return out

        return call

    real_deciding, real_point = MemoryGuard.deciding, study_module._point

    def deciding(self, stage):
        prepared.append(os.readlink(root / "tables"))
        assert [p.read_text() for p in paths] == ["old"] * 3
        assert [t for t in threading.enumerate() if "sampler" in t.name]
        if fails == "memory":
            self.record(2**50)
        return real_deciding(self, stage)

    def switch(link, target):
        if fails == "published" and link.name == "published":
            raise OSError("disk")
        real_point(link, target)

    def refuse(one, other):
        raise OSError(publication.errno.ENOTSUP, "no")

    with monkeypatch.context() as patch:
        patch.setattr(MemoryGuard, "deciding", deciding)
        patch.setattr(study_module, "_point", switch)
        patch.setattr(
            publication,
            "exchange",
            refuse if fails == "exchange" else look(publication.exchange),
        )
        if fails is None:
            out = run_accelerometer_study(config)
        else:
            error = {
                "published": OSError,
                "memory": memory_module.MemoryBreachError,
                "exchange": publication.UnsafeMigrationError,
            }[fails]
            with pytest.raises(error):
                run_accelerometer_study(config)
    assert all(s == ["old"] * 3 for s in seen)
    assert prepared == ([] if fails == "exchange" else ["published/tables"])
    if fails is None:
        assert out["published"] and not paths[0].exists()
        study_tests.published(root)
        kept = [p.read_text() for p in root.glob("legacy/*/sentinel")]
        assert kept == ["old", "old"]
        return
    assert [p.read_text() for p in paths] == ["old"] * 3
    assert not (root / "tables").is_symlink() and not (root / "published").exists()
    assert not (root / "legacy").exists()
    (note,) = attempts(root, "failed")
    assert str(tmp_path) not in json.dumps(note)
    assert run_accelerometer_study(config)["published"]
