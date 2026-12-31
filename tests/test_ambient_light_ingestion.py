"""Source decoding, file handling, devices and row accounting."""

import numpy as np
import pandas as pd
import pytest
from ambient_light_synthetic import (
    SECOND,
    episode_reader,
    lux_text,
    ms,
    profile,
    settings,
    study,
    tables_of,
    write_light,
)

from cortex2_engine.adapters.mindlamp_ambient_light import (
    AmbientLightExportAdapter,
    build_light_manifest,
    decode_ambient_light,
    stale_sources,
)
from cortex2_engine.canonical.validation import validate_canonical
from cortex2_engine.io.source_files import (
    InventoryError,
    RawAccess,
    RawReadNotAllowed,
    SourceReadError,
)
from cortex2_engine.quality.ambient_light_pipeline import run_episode
from cortex2_engine.quality.ambient_light_study import run_ambient_light_study

NOON = ms("2024-01-10 12:00")
DAY = 86_400_000


@pytest.mark.parametrize(
    "text, value, state",
    [
        (lux_text(12.5), 12.5, "decoded"),
        (lux_text(0), 0.0, "decoded"),
        (lux_text(-3), -3.0, "decoded"),  # read as given, rejected later
        (lux_text("1.5e3"), 1500.0, "decoded"),
        ('{"value": 4}', 4.0, "decoded"),
        ("7", 7.0, "decoded"),
        ("{'value': 4, 'unit': 'lux'}", 4.0, "decoded"),
        (None, None, "missing"),
        ("{}", None, "missing"),
        (lux_text(None), None, "missing"),
        (lux_text("12abc"), None, "malformed"),
        ("bright", None, "malformed"),
        ("__import__('os')", None, "malformed"),  # never evaluated
        (lux_text("nan"), None, "non_finite"),
        (lux_text("inf"), None, "non_finite"),
        (lux_text("1e999"), None, "non_finite"),
        ("{'value': 4, 'unit': {'symbol': 'fc'}}", None, "other_unit"),
        ("{'value': 4, 'unit': 'klx'}", None, "other_unit"),
        ("{'value': None, 'unit': {'symbol': 'fc'}}", None, "missing"),
    ],
)
def test_lux_decoding(text, value, state):
    chunk = pd.DataFrame({"timestamp": [NOON], "lux": pd.array([text], dtype="string")})
    found = decode_ambient_light(chunk)
    assert found["lux_decoding"][0] == state
    assert found["chromaticity_decoding"][0] == "missing"  # no such column
    if value is None:
        assert np.isnan(found["lux"][0])
    else:
        assert found["lux"][0] == value


@pytest.mark.parametrize(
    "text, state",
    [
        ("{'x': 0.3, 'y': 0.4}", "decoded"),
        ("{'y': 0.4, 'x': 0.3}", "decoded"),
        ("{'x': 0.3}", "malformed"),
        ("{'x': 'a', 'y': 'b'}", "malformed"),
        (None, "missing"),
    ],
)
def test_chromaticity_decoding(text, state):
    chunk = pd.DataFrame({"timestamp": [NOON], "lux": ["1"]}, dtype="string")
    chunk["chromaticity"] = pd.array([text], dtype="string")
    assert decode_ambient_light(chunk)["chromaticity_decoding"][0] == state


def adapter_of(root, **options):
    files = sorted((root / "ambient_light").glob("*.csv"))
    return AmbientLightExportAdapter(
        study_id="S", records=build_light_manifest(files), **options
    )


def rows_of(adapter, lo=0, hi=2**45, **options):
    options = {"source_participant_id": "U1", "start_ms": lo, "end_ms": hi, **options}
    return pd.concat(adapter.iter_canonical("ambient_light", **options))


@pytest.mark.parametrize("time", [None, "soon", NOON // 1000, NOON * 1000])
def test_unusable_times_are_counted_not_guessed(tmp_path, time):
    write_light(tmp_path, [NOON, time], [1, 2])
    adapter = adapter_of(tmp_path)
    rows = rows_of(adapter)
    assert rows["timestamp_ms"].tolist() == [NOON]
    audit = adapter.last_audit.rows
    assert (audit.rows_read, audit.rows_without_time) == (2, 1)
    assert validate_canonical(rows, "ambient_light").valid


def test_canonical_rows_keep_source_values_and_exact_identity(tmp_path):
    write_light(
        tmp_path,
        [NOON, NOON + 1000, NOON + 2000],
        [-1, 5, "nothing"],
        xy=(0.9, 0.9),
        device=["001", "NA", ""],
    )
    adapter = adapter_of(tmp_path)
    rows = rows_of(adapter)
    assert adapter.available_streams() == ["ambient_light"]
    assert rows["lux"].tolist()[:2] == [-1, 5] and np.isnan(rows["lux"].iloc[2])
    assert rows["chromaticity_x"].tolist() == [0.9] * 3
    assert rows["sensor_placement"].tolist() == ["1"] * 3
    # No id is read as a number or as a missing word.
    assert rows["device_id"].tolist() == ["001", "NA", ""]
    # A reading without a value is a valid canonical row: it was observed.
    assert validate_canonical(rows, "ambient_light").valid
    write_light(tmp_path, [NOON], [1], device=None)
    assert "device_id" not in rows_of(adapter_of(tmp_path))


def test_files_are_read_in_numeric_order_and_order_facts_are_exact(tmp_path):
    for number in (10, 2, 1):
        write_light(tmp_path, [NOON + number], [1], number=number)
    names = adapter_of(tmp_path).source_records("U1")["filename"].tolist()
    assert names == [f"ambient_light_U1_{i}.csv" for i in (1, 2, 10)]
    write_light(tmp_path, [NOON, NOON + 5000, "x", NOON + 1000], [1] * 4, number=1)
    record = adapter_of(tmp_path).source_records("U1").iloc[0]
    assert record["max_backstep_ms"] == 4000
    assert (record["n_rows"], record["n_valid_timestamps"]) == (4, 3)


def test_the_inventory_is_reused_and_a_change_is_noticed(tmp_path):
    path = write_light(tmp_path, [NOON], [1])
    first = build_light_manifest([path])
    access = RawAccess()
    again = build_light_manifest([path], existing=first, access=access)
    pd.testing.assert_frame_equal(first, again)
    assert access.n_scans == 0 and stale_sources([path], ["U1"], first) == {}
    write_light(tmp_path, [NOON, NOON + 1], [1, 2])
    assert set(stale_sources([path], ["U1"], first)) == {"U1"}
    adapter = AmbientLightExportAdapter(study_id="S", records=first)
    with pytest.raises(InventoryError):
        rows_of(adapter)
    forged = first.assign(stream="accelerometer")
    with pytest.raises(InventoryError):
        rows_of(AmbientLightExportAdapter(study_id="S", records=forged))


def test_reading_can_be_switched_off(tmp_path):
    write_light(tmp_path, [NOON], [1])
    files = sorted((tmp_path / "ambient_light").glob("*.csv"))
    closed = RawAccess(allow_reads=False)
    adapter = AmbientLightExportAdapter(
        study_id="S", records=build_light_manifest(files), access=closed
    )
    with pytest.raises(RawReadNotAllowed):
        rows_of(adapter)
    assert adapter.n_files_opened == 0


# Whole runs -----------------------------------------------------------------------


def run(root, result_root=None, *, lo=NOON - 3_600_000, hi=NOON + 3_600_000, **changes):
    unreadable = changes.pop("unreadable", "fail")
    config = settings(context=..., ingestion__unreadable_files=unreadable, **changes)
    reader = episode_reader(root, lo, hi, unreadable=unreadable)
    return run_episode(reader, "E1", config, (result_root or root) / "store")


def make_files(root, kind):
    """Creates the raw folder for one source situation."""
    folder = root / "ambient_light"
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "empty":
        write_light(root, [], [])
        (folder / "ambient_light_U1_2.csv").write_text("")
    elif kind == "unreadable":
        (folder / "ambient_light_U1_1.csv").write_bytes(b'timestamp,lux\n1,"\xff\xfe\n')
    elif kind == "elsewhere":
        write_light(root, [NOON + 40 * DAY], [5])
    elif kind == "invalid":
        write_light(root, [NOON, NOON + 1000], [-1, "nothing"])
    elif kind == "zero":
        write_light(root, [NOON], [0])


@pytest.mark.parametrize(
    "kind, source_state, state, n_valid, category",
    [
        ("missing", "no_source_file", "no_source_file", None, "no_source"),
        ("unreadable", "source_unreadable", "source_unreadable", None, "failed_read"),
        ("empty", "source_empty", "source_empty", 0, "no_observation"),
        (
            "elsewhere",
            "no_observation_in_episode",
            "no_observation",
            0,
            "no_observation",
        ),
        (
            "invalid",
            "only_unusable_observations",
            "only_unusable_observations",
            0,
            "invalid_observation",
        ),
        ("zero", "observed", "observed", 1, "included"),
    ],
)
def test_each_kind_of_absence_stays_distinct(
    tmp_path, kind, source_state, state, n_valid, category
):
    make_files(tmp_path, kind)
    tables = run(
        tmp_path, unreadable="skip_and_report", eligibility__min_hour_readings=1
    ).tables
    row = tables["quality_episode"].iloc[0]
    assert tables["integrity"]["source_state"][0] == source_state
    assert row["observation_state"] == state
    if n_valid is None:
        assert row["device_id"] == "none" and tables["devices"].empty
        for name in ("n_valid", "zero_n", "n_occupancy_bins", "gap_ms"):
            assert pd.isna(row[name])
    else:
        assert row["n_valid"] == n_valid and row["zero_n"] == n_valid
    # A zero is a value only where it was read; both fractions need a reading.
    assert pd.isna(row["zero_fraction"]) == (kind != "zero")
    assert pd.isna(row["color_valid_fraction"]) == (kind != "zero")
    common = tables["common_window"].query("resolution == 'episode'").iloc[0]
    assert (common["sensor_state"], common["category"]) == (state, category)
    assert pd.isna(common["supported_ms"]) and pd.isna(common["estimated_ms"])
    judged = tables["eligibility_day"].iloc[0]
    expected = (
        ("failed", "insufficient_usable_hours_daytime")
        if kind == "zero"
        else ("unavailable", state)
    )
    assert (judged["rule_result"], judged["reasons"]) == expected
    assert not judged["is_eligible"]


def test_unreadable_files_fail_unless_skipping_was_chosen(tmp_path):
    make_files(tmp_path, "unreadable")
    write_light(tmp_path, [NOON], [5], number=2)
    with pytest.raises(OSError, match="skip_and_report"):
        run(tmp_path)
    row = run(tmp_path, unreadable="skip_and_report").tables["integrity"].iloc[0]
    assert (row["n_files_source"], row["n_files_unreadable"]) == (2, 1)
    # The reader must treat files as the settings say.
    reader = episode_reader(tmp_path, NOON, NOON + 1000, unreadable="fail")
    config = settings(context=..., ingestion__unreadable_files="skip_and_report")
    with pytest.raises(ValueError, match="differ in ingestion"):
        run_episode(reader, "E1", config, tmp_path / "other")


def test_a_late_read_failure_leaves_nothing_to_reuse(tmp_path, monkeypatch):
    write_light(tmp_path, NOON + np.arange(50) * SECOND, np.ones(50))
    real = AmbientLightExportAdapter._chunks

    def broken(self, record, chunksize):
        for i, chunk in enumerate(real(self, record, chunksize)):
            if i == 2:
                raise OSError("the drive went away")
            yield chunk

    for policy in ("fail", "skip_and_report"):
        with monkeypatch.context() as patch:
            patch.setattr(AmbientLightExportAdapter, "_chunks", broken)
            # Rows were handed on, so no policy can take the file back.
            with pytest.raises(SourceReadError):
                run(tmp_path, computation__chunk_rows=10, unreadable=policy)
        assert not list((tmp_path / "store").rglob("*.parquet"))
    result = run(tmp_path, computation__chunk_rows=10)
    assert result.status["stage_readings"] == "computed"
    assert result.tables["devices"]["n_valid"][0] == 50


def test_rows_are_all_accounted_for(tmp_path):
    good, impossible, dark = "{'x': 0.3, 'y': 0.4}", "{'x': 0.5, 'y': 0.5}", ""
    at = [NOON, NOON, NOON + SECOND, NOON + SECOND, NOON + 2 * SECOND]
    write_light(
        tmp_path,
        [*at, NOON + 3 * SECOND, "x", NOON - 90 * DAY],
        [5, 5, 5, 6, -1, 0, 1, 1],
        xy=[good, good, good, good, good, impossible, good, good],
    )
    # A second file repeats one row and conflicts with none.
    write_light(tmp_path, [NOON, NOON + 4 * SECOND], [5, 3], xy=[good, dark], number=2)
    tables = run(tmp_path).tables
    facts, row = tables["integrity"].iloc[0], tables["devices"].iloc[0]
    assert (facts["rows_read"], facts["rows_without_time"]) == (10, 1)
    assert (facts["rows_outside_episode"], facts["rows_delivered"]) == (1, 8)
    assert row["n_repeats"] == 2  # one inside a file, one across files
    assert (row["n_conflicts"], row["n_times_conflict"]) == (2, 1)
    assert row["n_invalid"] == row["lux_negative"] == row["n_times_invalid"] == 1
    assert row["n_valid"] == 3
    assert row["rows_color_invalid"] == row["rows_color_missing"] == 1
    account = tables["common_accounting"]
    for _, part in account.groupby("population", observed=True):
        for _, group in part.groupby(
            ["device_id", "resolution", "rule"], observed=True, dropna=False
        ):
            assert group["n"].sum() == group["n_population"].iloc[0]


def test_devices_are_never_mixed(tmp_path):
    # Two phones at the same times with different values: no conflict.
    times = NOON + np.arange(4) * SECOND
    write_light(tmp_path, times, [1, 1, 1, 1], device="a", number=1)
    write_light(tmp_path, times, [2, 0, 2, 2], device="A", number=2)
    tables = run(tmp_path).tables
    row = tables["devices"].set_index("device_id")
    assert row["n_valid"].to_dict() == {"A": 4, "a": 4}
    assert row["n_conflicts"].sum() == row["n_repeats"].sum() == 0
    whole = tables["quality_episode"].set_index("device_id")
    assert whole["zero_fraction"].to_dict() == {"A": 0.25, "a": 0}
    # One id is one phone in every file.
    write_light(tmp_path, times, [2, 0, 2, 2], device="a", number=2)
    row = run(tmp_path).tables["devices"].iloc[0]
    assert (row["n_valid"], row["n_conflicts"]) == (0, 8)


def test_files_without_an_id_are_apart_unless_the_study_says_otherwise(tmp_path):
    times = NOON + np.arange(4) * SECOND
    for number in (1, 2):
        write_light(tmp_path, times, [1] * 4, device=None, number=number)
    apart = run(tmp_path).tables["devices"]
    assert apart["device_id"].tolist() == ["<unidentified>-1", "<unidentified>-2"]
    assert apart["device_state"].tolist() == ["unknown_isolated"] * 2
    assert apart["n_repeats"].tolist() == [0, 0]
    one = run(tmp_path, ingestion__unidentified_files="one_device").tables["devices"]
    assert one["device_id"].tolist() == ["unknown"]
    assert one["device_state"].tolist() == ["stated_one_device"]
    assert (one["n_valid"][0], one["n_repeats"][0]) == (4, 4)
    write_light(tmp_path, times, [1] * 4, device="<unidentified>-1", number=3)
    with pytest.raises(ValueError, match="reserved"):
        run(tmp_path)


def test_a_study_with_unlisted_columns_fails_only_its_own_episode(tmp_path):
    people = [(f"P{i}", f"U{i}", "2024-01-10", "2024-01-10") for i in (1, 2)]
    path = study(tmp_path, profile(context=...), people=people)
    write_light(tmp_path / "raw", [NOON], [1], uid="U1")
    bad = tmp_path / "raw" / "ambient_light" / "ambient_light_U2_1.csv"
    bad.write_text(f"timestamp,brightness\n{NOON},5\n")
    result = run_ambient_light_study(path)
    assert (result["complete"], result["failed"]) == (1, 1)
    assert not result["published"]
    status = tables_of(result)["status"].set_index("participant_id")
    assert status["processing_state"].to_dict() == {"P1": "complete", "P2": "failed"}
    assert status["error_type"]["P2"] == "OSError"
    bad.unlink()
    write_light(tmp_path / "raw", [NOON], [1], uid="U2")
    result = run_ambient_light_study(path)
    assert (result["complete"], result["failed"]) == (2, 0)
    assert result["stages"]["readings"] == {"computed": 1, "reused": 1}
    assert result["published"]
