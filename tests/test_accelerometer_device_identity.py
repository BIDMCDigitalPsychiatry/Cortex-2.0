"""Device identity from the CSV cell to the saved tables. Synthetic data only.

Only a device id joins rows of two files. The recordings here line up in every
other respect, so a join on timing, size or shared readings would be seen.
"""

from __future__ import annotations

import io
import itertools
import json
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cortex2_engine.accelerometer.study import (
    AccelerometerExportAdapter,
    AccStudyProfile,
    build_accelerometer_manifest,
    read_epoch_table,
    read_study_table,
    run_accelerometer_study,
    run_episode,
)
from cortex2_engine.accelerometer.study import episode as episode_module
from cortex2_engine.accelerometer.study.continuity import (
    MISSING_ID_WORDS,
    UNIDENTIFIED_PREFIX,
    SourceFacts,
    is_missing_id,
    separate_sources,
)
from cortex2_engine.accelerometer.study.ingest import (
    RawReadNotAllowed,
    _csv_chunks,
    read_episode_rows,
)
from cortex2_engine.canonical.reader import EpisodeReader

T0 = 1_735_689_600_000  # 2025-01-01T00:00:00Z
N = 3_000  # ten minutes at 5 Hz
FIRST = T0 + 100 + 200 * np.arange(N)
SECOND = FIRST[-1] + 200 + 200 * np.arange(N)
END = T0 + 1_210_000
ABSENT = object()


def recording(t, z, device=ABSENT, column="device_id"):
    """A still phone, z up or down, with its id as written in the file."""
    lines = pd.DataFrame({"timestamp": t, "x": 0, "y": 0, "z": z})
    return lines if device is ABSENT else lines.assign(**{column: device})


def reader_for(folder, files, settings=None, *, allow_reads=True):
    """Writes files that are not there yet; files on disk are left alone."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, frame in enumerate(files):
        path = folder / f"acc_U1_{i + 1}.csv"
        if not path.exists():
            path.write_text(
                frame if isinstance(frame, str) else frame.to_csv(index=False)
            )
        paths.append(path)
    adapter = AccelerometerExportAdapter(
        study_id="s",
        records=build_accelerometer_manifest(paths),
        settings=settings,
        allow_reads=allow_reads,
    )
    episodes = pd.DataFrame(
        [("s", "E1", "P1", "U1", T0, END)],
        columns=["study_id", "episode_id", "participant_id"]
        + ["source_participant_id", "start_ms", "end_ms"],
    )
    return EpisodeReader(adapter, episodes)


def profile(**section):
    return AccStudyProfile.model_validate(
        {
            "time": {"timezone": "UTC", "resolutions": ["study"]},
            "context": {"streams": []},
            **section,
        }
    )


def run(tmp_path, files, *, allow_reads=True, **section):
    prof = profile(**section)
    reader = reader_for(
        tmp_path / "raw", files, prof.ingestion, allow_reads=allow_reads
    )
    return run_episode(reader, "E1", prof, tmp_path / "store")


def devices(result):
    return sorted(result.tables["sampling"]["device_id"].astype(str))


def jerk(result):
    table = result.tables["features_epoch"]
    return table[table["measure_id"] == "original_jerk"]


def facts(result):
    row = result.tables["integrity"].iloc[0]
    names = ("sources", "overlaps", "duplicates")
    return tuple(int(row[f"n_unknown_{n}"]) for n in names) + (
        int(row["n_joins_withheld"]),
    )


# Two phones that hand over within one sampling period ---------------------------


@pytest.mark.parametrize("policy", ["episode", "utc_day"])
@pytest.mark.parametrize(
    "ids, names",
    [
        (("A", "B"), ["A", "B"]),
        ((ABSENT, ABSENT), ["<unidentified>-1", "<unidentified>-2"]),
        (("001", "1"), ["001", "1"]),
        (("001", "002"), ["001", "002"]),
        (("a", "A"), ["A", "a"]),
        (("1", "1.0"), ["1", "1.0"]),
        (("A", ABSENT), ["A", "unknown"]),
    ],
)
def test_two_phones_form_no_pair(tmp_path, ids, names, policy):
    files = [recording(FIRST, 1, ids[0]), recording(SECOND, -1, ids[1])]
    result = run(tmp_path, files, signal={"block_policy": policy})
    assert devices(result) == names
    # Every computable epoch, before any eligibility rule.
    table = jerk(result)
    assert table["n_used"].sum() == 5_998
    assert table["value"].notna().sum() == 120 and table["value"].max() == 0
    quality = result.tables["quality_epoch"]
    assert quality["supported_pair_ms"].sum() == 1_199_600
    assert quality["n_native_eligible"].sum() == 6_000  # no reading is lost
    if policy == "episode":
        # The low-motion bout of each phone ends at its own last reading.
        days = result.tables["context_day"].set_index("device_id")
        assert (days["bout_count"] == 1).all()
        assert days["total_low_ms"].tolist() == [599_800, 599_800]


def test_one_device_keeps_the_pair_across_its_files(tmp_path):
    # The control: with a shared id the turn of the phone is a real pair.
    files = [recording(FIRST, 1, "001"), recording(SECOND, -1, "001")]
    result = run(tmp_path / "split", files)
    whole = run(tmp_path / "whole", [pd.concat(files)])
    assert devices(result) == ["001"] and facts(result) == (0, 0, 0, 0)
    assert jerk(result)["n_used"].sum() == 5_999
    assert jerk(result)["value"].max() == pytest.approx(0.2)
    for name in ("quality_epoch", "features_epoch", "context_day"):
        pd.testing.assert_frame_equal(result.tables[name], whole.tables[name])


# Agreement is a diagnostic, not an identity -------------------------------------


def moving(t):
    s = (np.asarray(t) - T0) / 1000
    frame = recording(t, 1 + 0.02 * np.sin(1.7 * s))
    return frame.assign(x=0.05 * np.sin(1.3 * s))


def test_shared_readings_join_nothing(tmp_path):
    base = moving(FIRST)
    # One matching reading, then ten shared times with nine matching readings.
    one = moving(np.r_[FIRST[-1], SECOND])
    ten = moving(np.r_[FIRST[-10:], SECOND])
    ten.loc[4, "x"] += 0.3
    for i, other in enumerate((one, ten)):
        result = run(tmp_path / str(i), [base, other])
        assert facts(result) == (2, 1, 0, 0)
        assert jerk(result)["n_used"].sum() == len(base) + len(other) - 2
        sampling = result.tables["sampling"]
        assert set(sampling["device_state"]) == {"unknown_isolated"}
        assert set(sampling["device_evidence"]) == {"single_file"}
        assert sampling["n_same_ms_conflict"].tolist() == [0, 0]


def test_an_exact_copy_is_reported_and_kept_apart(tmp_path):
    result = run(tmp_path, [moving(FIRST), moving(FIRST)], ingestion={"chunk_rows": 7})
    assert facts(result) == (2, 1, 1, 0)
    assert result.tables["quality_epoch"]["n_native_eligible"].sum() == 2 * N


def test_no_join_through_a_file_in_between(tmp_path):
    third = recording(SECOND[-1] + 200 + 200 * np.arange(10), 1)
    files = [recording(FIRST, 1), recording(SECOND, 1), third]
    # The unit is declared: ten readings alone could not show it.
    result = run(tmp_path / "a", [f.assign(unit="g") for f in files])
    assert facts(result) == (3, 0, 0, 2)
    assert jerk(result)["n_used"].sum() == 2 * (N - 1) + 9
    # Nor through a file that also holds a declared device.
    both = pd.concat([recording(FIRST, 1, "A"), recording(SECOND[:10], 1, "")])
    result = run(tmp_path / "b", [both, recording(SECOND[10:], 1, "A")])
    sampling = result.tables["sampling"].set_index("device_id")
    assert sampling["n_rows_delivered"].to_dict() == {"A": 2 * N - 10, "unknown": 10}
    assert sampling["source_files"].astype(str).to_dict() == {
        "A": "0+1",
        "unknown": "0",
    }


def test_generated_names_never_equal_a_real_id(tmp_path):
    files = [
        recording(FIRST, 1),
        recording(FIRST, 1, "unknown-1"),
        recording(SECOND, -1),
    ]
    result = run(tmp_path / "a", files)
    assert devices(result) == ["<unidentified>-1", "<unidentified>-2", "unknown-1"]
    reserved = f"{UNIDENTIFIED_PREFIX}1"
    with pytest.raises(ValueError, match="reserved") as error:
        run(tmp_path / "b", [recording(FIRST, 1, reserved)])
    assert reserved not in str(error.value)


# The id is the text of the cell -------------------------------------------------

IDS = ["001", "1", "1.0", "1e3", "NA", "N/A", "n/a", "#N/A", "-nan", "True", "0"]
IDS += ["9007199254740993", "9007199254740992", "000123456789012345678901234567890"]
IDS += ["Ab", "aB", " x", "x", "é", "a,b", 'q"q']
MISSING = ["", " ", "\t", "unknown", " Unknown ", "NaN", "nan", "None", "NULL", "<NA>"]


def partitions(reader, chunk_rows):
    rows = read_episode_rows(reader, "E1", chunk_rows=chunk_rows, by_utc_day=False)
    return rows, {k: p.n_rows for k, p in rows.partitions.items()}


@pytest.mark.parametrize("column", ["device_id", "Phone serial"])
def test_every_id_survives_the_read(tmp_path, column):
    words = [w for w in IDS + MISSING for _ in range(3)]
    order = np.random.default_rng(1).permutation(len(words))
    device = [words[i] for i in order]
    frame = recording(FIRST[: len(words)], 1, device, column)
    prof = profile(ingestion={"device_column": column})
    reader = reader_for(tmp_path, [frame], prof.ingestion)
    want = {**dict.fromkeys(IDS, 3), "unknown": 3 * len(MISSING)}
    for chunk_rows in (1, 2, 7, 1_000):
        rows, got = partitions(reader, chunk_rows)
        assert got == want
        assert rows.n_rows_without_device == 3 * len(MISSING)


def test_missing_ids_are_the_documented_words():
    assert all(map(is_missing_id, [*MISSING, *MISSING_ID_WORDS, None, np.nan, pd.NA]))
    assert not any(map(is_missing_id, IDS))


def test_a_short_line_has_no_id(tmp_path):
    text = "timestamp,x,y,z,device_id\n"
    text += f"{FIRST[0]},0,0,1,007\n{FIRST[1]},0,0,1\n{FIRST[2]},0,0,1,\n"
    assert partitions(reader_for(tmp_path, [text]), 10)[1] == {"007": 1, "unknown": 2}


def test_an_id_does_not_depend_on_the_rows_around_it(tmp_path):
    for i, other in enumerate(["2", "2.5", "x", ""]):
        frame = recording(FIRST[:4], 1, ["001", other, "001", other])
        for chunk_rows in (1, 3, 100):
            got = partitions(reader_for(tmp_path / str(i), [frame]), chunk_rows)[1]
            assert got == {"001": 2, other or "unknown": 2}


def test_text_ids_leave_the_other_columns_alone():
    # Every word pandas reads as missing, in every column, and hard numbers.
    words = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan"]
    words += ["1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a"]
    words += ["nan", "null", "0.1", "-0.30000000000000004", "1e-3", "1735689600123"]
    lines = [",".join([w] * 6 + [f"{i:03d}"]) for i, w in enumerate(words)]
    text = "timestamp,x,y,z,unit,sampling_hz,device_id\n" + "\n".join(lines) + "\n"
    names = ["timestamp", "x", "y", "z", "unit", "sampling_hz", "device_id"]
    frames = [
        next(_csv_chunks(io.BytesIO(text.encode()), names, 100, column)[1])
        for column in (None, "device_id")
    ]
    pd.testing.assert_frame_equal(*(f[names[:-1]] for f in frames), check_exact=True)
    assert frames[1]["device_id"].tolist() == [f"{i:03d}" for i in range(len(words))]


# Saved products -----------------------------------------------------------------


def study_file(tmp_path, frames, **ingestion):
    """A one-person study over these files."""
    (tmp_path / "raw").mkdir()
    for i, frame in enumerate(frames):
        frame.to_csv(tmp_path / f"raw/acc_U1_{i}.csv", index=False)
    pd.DataFrame(
        [("P1", "U1", "2025-01-01", "2025-01-01")],
        columns=["participant_id", "mindlamp_uid", "clinical_start", "clinical_end"],
    ).to_csv(tmp_path / "windows.csv", index=False)
    config = tmp_path / "study.yaml"
    stream = {"path": "raw", "filename_pattern": "acc_*.csv"}
    config.write_text(
        yaml.safe_dump(
            {
                "name": "s",
                "timezone": "UTC",
                "output_dir": "out",
                "windows": {"path": "windows.csv"},
                "streams": {"accelerometer": stream},
                "accelerometer": {
                    "time": {"study_dates": "utc"},
                    "ingestion": ingestion,
                },
            }
        )
    )
    return config


def saved_integrity(root):
    table = read_study_table(Path(root) / "tables" / "integrity.parquet")
    return (table[0] if isinstance(table, tuple) else table).iloc[0]


def test_ids_survive_the_study_and_a_reread(tmp_path):
    ids = ("001", "1", "NA", "9007199254740993")
    config = study_file(tmp_path, [recording(FIRST, 1, i) for i in ids])
    first = run_accelerometer_study(config)
    again = run_accelerometer_study(config)
    assert (first["n_raw_reads"], again["n_raw_reads"]) == (1, 0)
    root = Path(again["root"])
    assert saved_integrity(root)["n_rows_without_device"] == 0
    tables = [
        read_study_table(root / "tables" / f"{name}.parquet")
        for name in ("sampling", "features_day", "quality_day", "eligibility_day")
    ]
    tables = [t[0] if isinstance(t, tuple) else t for t in tables]
    tables.append(read_epoch_table(root, "features_epoch", member="original_jerk"))
    for table in tables:
        assert set(table["device_id"].astype(object)) == set(ids)


def test_products_of_the_earlier_identity_rules_are_not_reused(tmp_path, monkeypatch):
    files = [recording(FIRST, 1), recording(SECOND, -1)]
    codes = dict(episode_module.stage_code())
    with monkeypatch.context() as earlier:
        # As the earlier version saved it: its version and its code hash.
        for module in ("episode", "tables"):
            target = f"cortex2_engine.accelerometer.study.{module}.STUDY_CODE_VERSION"
            earlier.setattr(target, "accs-3.1")
        old = {**codes, "ingest": "earlier"}
        earlier.setattr(episode_module, "stage_code", lambda: old)
        run(tmp_path, files)
        assert run(tmp_path, files).status["raw_read"] is False
    with pytest.raises(RawReadNotAllowed):
        run(tmp_path, files, allow_reads=False)
    fresh = run(tmp_path, files)
    assert fresh.status["raw_read_reason"] == "input_or_settings_changed"
    # The new products serve a warm run and a change of rules without a read.
    warm = run(tmp_path, files, allow_reads=False)
    assert warm.status["raw_read"] is False and devices(warm) == devices(fresh)
    rules = {"loose": {"kind": "per_feature", "measures": ["original_jerk"]}}
    changed = run(tmp_path, files, allow_reads=False, eligibility=rules)
    assert changed.status["raw_read"] is False
    assert changed.status["stage_eligibility"] == "computed"
    assert changed.tables["features_epoch"].equals(fresh.tables["features_epoch"])
    records = [json.loads(p.read_text()) for p in tmp_path.rglob("record.json")]
    assert {r["dependencies"]["study_code"] for r in records} == {"accs-3.2"}


# Rows without an id ------------------------------------------------------------


@pytest.mark.parametrize(
    "ids, want, present",
    [
        ((ABSENT, ABSENT), 6_000, False),
        (("A", ABSENT), 3_000, True),
        ((ABSENT, "A"), 3_000, True),
        (("", " "), 6_000, True),
        (("001", "NA"), 0, True),
    ],
)
def test_every_row_without_an_id_is_counted(tmp_path, ids, want, present):
    files = [recording(FIRST, 1, ids[0]), recording(SECOND, -1, ids[1])]
    row = run(tmp_path / "a", files).tables["integrity"].iloc[0]
    assert row["n_rows_without_device"] == want
    assert bool(row["device_column_present"]) is present
    # The same number is in the saved study, also after a warm run.
    (tmp_path / "b").mkdir()
    config = study_file(tmp_path / "b", files)
    for n_reads in (1, 0):
        out = run_accelerometer_study(config)
        assert out["n_raw_reads"] == n_reads
        saved = saved_integrity(out["root"])
        assert saved["n_rows_without_device"] == want
        assert bool(saved["device_column_present"]) is present


def test_an_ignored_id_column_leaves_every_row_without_an_id(tmp_path):
    files = [recording(FIRST, 1, "A"), recording(SECOND, -1, "A")]
    for i, ingestion in enumerate(
        ({"use_declared_columns": False}, {"device_column": None})
    ):
        row = run(tmp_path / str(i), files, ingestion=ingestion)
        row = row.tables["integrity"].iloc[0]
        assert row["n_rows_without_device"] == row["rows_delivered"] == 6_000
        assert not row["device_column_present"]


@pytest.mark.parametrize("chunk_rows", [1, 3, 1_000])
def test_mixed_rows_reconcile(tmp_path, chunk_rows):
    # Outside rows and undated rows are not delivered, so they do not count.
    head = "timestamp,x,y,z,Phone\n"
    cells = ["001", "", "NA", " nan ", "9007199254740993", "unknown", "1"]
    lines = [f"{t},0,0,1,{c}" for t, c in zip(FIRST, cells, strict=False)]
    lines += [f"{FIRST[7]},0,0,1", f"{T0 - 1},0,0,1,", f"{END},0,0,1,", ",0,0,1,"]
    plain = "timestamp,x,y,z\n" + "".join(f"{t},0,0,1\n" for t in FIRST[10:15])
    prof = profile(ingestion={"device_column": "Phone"})
    reader = reader_for(tmp_path, [head + "\n".join(lines), plain], prof.ingestion)
    rows, got = partitions(reader, chunk_rows)
    assert got == {
        **dict.fromkeys(["001", "NA", "9007199254740993", "1"], 1),
        "<unidentified>-1": 4,
        "<unidentified>-2": 5,
    }
    assert rows.n_rows_without_device == 9 and rows.device_column_present


# Duplicate recordings -----------------------------------------------------------


def duplicates(tmp_path, files, chunk_rows=1_000_000):
    rows, _ = partitions(reader_for(tmp_path, files), chunk_rows)
    assert len(rows.partitions) == len(files)  # a copy is never merged
    return rows.n_unknown_duplicates


def test_copies_are_counted_in_pairs(tmp_path):
    frame = moving(FIRST[:500]).assign(unit="g", sampling_hz=5)
    other = moving(FIRST[:499]).assign(unit="g", sampling_hz=5)
    for i, chunk_rows in enumerate((1, 7, 499, 1_000_000)):
        folder = tmp_path / str(i)
        assert duplicates(folder / "2", [frame] * 2, chunk_rows) == 1
        assert duplicates(folder / "3", [frame] * 3, chunk_rows) == 3
        assert duplicates(folder / "m", [other, frame, frame], chunk_rows) == 1
        assert duplicates(folder / "r", [frame, frame, other], chunk_rows) == 1


def test_a_copy_is_found_beside_other_units(tmp_path):
    # Units get their codes in the order they are met; the codes do not count.
    a, b = (moving(FIRST[:50]).assign(unit=u) for u in ("g", "m/s^2"))
    assert duplicates(tmp_path / "1", [a, b, a, b], 7) == 2
    assert duplicates(tmp_path / "2", [b, a, a, b], 7) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"unit": "m/s^2"},
        {"unit": ""},
        {"unit": "unknown"},
        {"unit": None},
        {"sampling_hz": 6},
        {"sampling_hz": ""},
        {"sampling_hz": "fast"},
        {"sampling_hz": None},
        {"x": 0.25},
    ],
)
def test_other_metadata_is_another_recording(tmp_path, change):
    base = moving(FIRST[:50]).assign(unit="g", sampling_hz=5)
    (name, value), *_ = change.items()
    other = base.drop(columns=name) if value is None else base.assign(**change)
    assert duplicates(tmp_path / "all", [base, other], 7) == 0
    last = base.astype({name: object})  # the same in one row only
    last.loc[49, name] = "" if value is None else value
    assert duplicates(tmp_path / "one", [base, last], 7) == 0
    assert duplicates(tmp_path / "same", [other, other], 7) == 1


def test_missing_states_are_compared(tmp_path):
    # No column, an empty cell, the word itself and no number are four states.
    base = moving(FIRST[:20])
    units = [base, base.assign(unit=""), base.assign(unit="unknown")]
    rates = [base, base.assign(sampling_hz=""), base.assign(sampling_hz="fast")]
    assert duplicates(tmp_path / "u", units) == duplicates(tmp_path / "r", rates) == 0


def test_the_order_of_the_rows_is_content(tmp_path):
    frame = moving(FIRST[:50])
    assert duplicates(tmp_path, [frame, frame.iloc[::-1]]) == 0


def test_the_digest_ignores_how_a_chunk_was_parsed(tmp_path):
    # -0 is 0 among whole numbers and -0.0 beside a fraction, 1 is 1.0 beside a
    # blank, and "-nan" beside a word is a NaN with another sign bit.
    head = "timestamp,x,y,z,unit\n"
    cells = [("-0", "1"), ("0.5", "1"), ("-nan", ""), ("bad", "1"), ("0", "1")]
    text = head + "".join(
        f"{t},{x},0,1,{u}\n" for t, (x, u) in zip(FIRST, cells, strict=False)
    )

    def digests(chunk_rows):
        from cortex2_engine.accelerometer.study import ingest

        seen = []
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                ingest,
                "separate_sources",
                lambda files, limit: (
                    seen.extend(files) or separate_sources(files, limit)
                ),
            )
            partitions(reader_for(tmp_path, [text]), chunk_rows)
        return [f.sha256 for f in seen]

    assert digests(1) == digests(2) == digests(3) == digests(100)


# Counts of source pairs ---------------------------------------------------------


def exhaustive(files, limit):
    """The definition: every unordered pair, one after the other."""
    counts = [0, 0, 0]
    for a, b in itertools.combinations(files, 2):
        gap = max(a.lo, b.lo) - min(a.hi, b.hi)
        counts[0] += gap <= 0
        counts[1] += a.sha256 == b.sha256
        counts[2] += 0 < gap < limit
    return tuple(counts)


def counted(files, limit=500):
    found = separate_sources(files, limit)
    return found.n_overlaps, found.n_duplicates, found.n_withheld


def test_pair_counts_match_the_exhaustive_reference():
    rng = np.random.default_rng(0)
    for case in range(400):
        n = case % 13
        lo = rng.integers(0, 3_000, n) * (1 if case % 2 else 250)
        hi = lo + rng.integers(0, 6, n) * 250
        names = rng.integers(0, 4, n)
        files = [
            SourceFacts(i, int(a), int(b), str(s))
            for i, (a, b, s) in enumerate(zip(lo, hi, names, strict=True))
        ]
        want = exhaustive(files, 500)
        assert counted(files) == want and counted(files[::-1]) == want
        found = separate_sources(files[::-1], 500)
        order = sorted(files, key=lambda f: (f.lo, f.index))
        assert list(found.names) == [f.index for f in order]
        assert found == separate_sources(files, 500)


def test_pair_counts_at_their_limits():
    def bounds(*pairs):
        return [SourceFacts(i, a, b, str(i)) for i, (a, b) in enumerate(pairs)]

    assert counted([]) == counted(bounds((0, 9))) == (0, 0, 0)
    assert separate_sources(bounds((0, 9)), 500).names == {0: "unknown"}
    for gap, want in {0: (1, 0, 0), 1: (0, 0, 1), 499: (0, 0, 1)}.items():
        assert counted(bounds((0, 1_000), (1_000 + gap, 2_000))) == want
    assert counted(bounds((0, 1_000), (1_500, 2_000))) == (0, 0, 0)
    assert counted(bounds((0, 9_000), (10, 20), (30, 40))) == (2, 0, 1)  # nested
    assert counted(bounds(*[(5, 10)] * 4)) == (6, 0, 0)  # identical


def test_pair_counts_need_memory_per_file_only():
    # Every pair overlaps, is a duplicate, and none is listed.
    peaks = {}
    for n in (2_000, 4_000, 16_000):
        files = [SourceFacts(i, i, 10**6 + i, "same") for i in range(n)]
        tracemalloc.start()
        found = separate_sources(files, 500)
        peaks[n] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert found.n_overlaps == found.n_duplicates == n * (n - 1) // 2
    assert peaks[16_000] < 500 * 16_000
    assert peaks[16_000] < 1.5 * 4 * peaks[4_000]


def test_saved_tables_of_the_earlier_counts_are_refused(tmp_path):
    import pyarrow.parquet as pq

    from cortex2_engine.accelerometer.tables import METADATA_KEY

    config = study_file(tmp_path, [recording(FIRST, 1)])
    path = Path(run_accelerometer_study(config)["root"]) / "tables/integrity.parquet"
    table = pq.read_table(path)
    footer = json.loads(table.schema.metadata[METADATA_KEY])
    footer["schema_version"] = "2.1"
    old = {**table.schema.metadata, METADATA_KEY: json.dumps(footer).encode()}
    pq.write_table(table.replace_schema_metadata(old), tmp_path / "old.parquet")
    with pytest.raises(ValueError, match="2.1"):
        read_study_table(tmp_path / "old.parquet")
