"""Study inputs of the accelerometer workflow, end to end. Synthetic data only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cortex2_engine.accelerometer.study import (
    AccelerometerExportAdapter,
    AccStudyProfile,
    build_accelerometer_manifest,
    load_accelerometer_study,
    read_epoch_table,
    read_study_table,
    run_accelerometer_study,
    run_episode,
    study_episodes,
)
from cortex2_engine.accelerometer.study import study as study_module
from cortex2_engine.accelerometer.study.study import AccStudyRun
from cortex2_engine.accelerometer.study.windows import (
    load_supplied_windows,
    supplied_for,
)
from cortex2_engine.canonical.episodes import build_episodes_from_windows
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.io.study_tables import StudyInputError, StudyInputWarning

HOUR = 3_600_000
DAY = 24 * HOUR
NY = "America/New_York"
S = int(pd.Timestamp("2025-03-08 04:00", tz=NY).value // 1_000_000)
RESOLUTIONS = ["hour", "study", "window"]
PEOPLE = [
    ("001", "U1", "2025-03-08", "2025-03-08"),
    ("1", "U2", "2025-03-08", "2025-03-08"),
]
pytestmark = pytest.mark.filterwarnings(
    "ignore::cortex2_engine.io.study_tables.StudyInputWarning"
)


def recording(start, seed=0, seconds=600):
    rng = np.random.default_rng(seed)
    t = start + 100 + 200 * np.arange(seconds * 5)
    a = np.where(t < start + seconds * 500, 0.001, 0.2)
    x, y, z = (a * rng.normal(0, 1, len(t)) for _ in range(3))
    return pd.DataFrame(
        {"timestamp": t, "x": x, "y": y, "z": 1 + z, "unit": "g", "device_id": "d"}
    )


def study(root, *, people=PEOPLE, zone=NY, extra=None, columns=None, **section):
    """A study with one short recording per source; returns its file."""
    (root / "raw").mkdir(parents=True, exist_ok=True)
    for i, source in enumerate(dict.fromkeys(p[1] for p in people)):
        path = root / "raw" / f"acc_{source}_1.csv"
        if not path.exists():
            recording(S + 2 * HOUR, i).to_csv(path, index=False)
    names = ["participant_id", "mindlamp_uid", "clinical_start", "clinical_end"]
    pd.DataFrame(people, columns=names).assign(**(columns or {})).to_csv(
        root / "windows.csv", index=False
    )
    section.setdefault("time", {}).setdefault("resolutions", RESOLUTIONS)
    config = root / "study.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "name": "s",
                "timezone": zone,
                "output_dir": "out",
                "windows": {"path": "windows.csv"},
                "streams": {
                    "accelerometer": {"path": "raw", "filename_pattern": "acc_*.csv"}
                },
                "accelerometer": section,
                **(extra or {}),
            }
        )
    )
    return config


def episodes_of(config):
    loaded = load_accelerometer_study(config)
    return study_episodes(pd.read_csv(loaded.study.windows.path, dtype=str), loaded)


def save(frame, root, name, form):
    path = root / f"{name}.{form}"
    frame.to_csv(path, index=False) if form == "csv" else frame.to_parquet(path)
    return path.name


def tables_of(out):
    folder = Path(out["root"]) / "tables"
    tables = {
        p.stem: read_study_table(p)[0]
        for p in folder.glob("*.parquet")
        if p.stem not in ("products", "status")
    }
    for name in ("quality_epoch", "features_epoch", "eligibility_epoch"):
        tables[name] = read_epoch_table(out["root"], name)
    return tables


def links_of(out):
    folder = Path(out["root"]) / "links"
    return {
        n: pd.read_parquet(folder / f"{n}.parquet") for n in ("episodes", "windows")
    }


def same(a, b):
    assert set(a) == set(b)
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name], check_exact=True)


def intervals_for(episodes):
    """One override, one shared row and rows that must not apply."""
    first, second = episodes["episode_id"]
    return pd.DataFrame(
        {
            "study_id": "s",
            "participant_id": ["001", "001", "001", "1"],
            "episode_id": [first, first, first, second],
            "source_participant_id": ["U1", "U1", "U1", "U2"],
            "source_platform": "mindlamp",
            "stream": ["gps", None, "accelerometer", None],
            "source_start_ms": pd.array([S, S, S + HOUR, None], dtype="Int64"),
            "source_end_ms": pd.array([S + 1, S + 2, None, S + 5 * HOUR], "Int64"),
            "end_inclusive": False,
            "boundary_source": "export_log",
            "provenance_file": "log.json",
        }
    )


def windows_for():
    return pd.DataFrame(
        {
            "participant_id": ["001", "001", "001", "001", "1"],
            "window_id": ["edge", "clipped", "quiet", "outside", "edge"],
            "start_ms": [S + 2 * HOUR + 5_000, S - HOUR, S + 8 * HOUR, S - 9 * HOUR, S],
            "end_ms": [
                S + 2 * HOUR + 65_000,
                S + 3 * HOUR,
                S + 9 * HOUR,
                S - 8 * HOUR,
                S + 3 * HOUR,
            ],
            "min_eligible_days": [None, 2.0, None, None, None],
            "comment": ["kept", None, None, None, None],
        }
    )


def close_files(monkeypatch):
    """From here, any look at a sensor file fails the test."""

    def opened(*args, **kwargs):
        raise AssertionError("A sensor file or its inventory was reached.")

    for name in ("_export_files", "build_accelerometer_manifest", "ScreenSource"):
        monkeypatch.setattr(study_module, name, opened)
    monkeypatch.setattr(AccelerometerExportAdapter, "iter_canonical", opened)
    monkeypatch.setattr(AccelerometerExportAdapter, "source_records", opened)


@pytest.fixture
def closed(monkeypatch):
    close_files(monkeypatch)


def standalone(root, episodes):
    adapter = AccelerometerExportAdapter(
        study_id="s", records=build_accelerometer_manifest(sorted(root.glob("raw/*")))
    )
    return EpisodeReader(adapter, episodes)


def local_profile():
    return AccStudyProfile.model_validate(
        {"time": {"timezone": NY, "resolutions": RESOLUTIONS}}
    )


# 1 and 6: formats ---------------------------------------------------------------


def test_every_format_gives_the_same_tables(tmp_path):
    extra = {}
    config = study(tmp_path)
    episodes = episodes_of(config)
    tables = {
        "source_intervals": intervals_for(episodes),
        "analysis_windows": windows_for(),
    }
    results = {}
    for form in ("csv", "parquet"):
        extra = {k: save(v, tmp_path, k, form) for k, v in tables.items()}
        out = run_accelerometer_study(study(tmp_path, extra=extra))
        assert out["published"]
        results[form] = tables_of(out), links_of(out)
    same(results["csv"][0], results["parquet"][0])
    same(results["csv"][1], results["parquet"][1])
    # The same frames, given to one episode at a time.
    reader = standalone(tmp_path, episodes)
    for episode_id in episodes["episode_id"]:
        got = run_episode(
            reader,
            episode_id,
            local_profile(),
            tmp_path / "direct",
            source_intervals=tables["source_intervals"],
            supplied_windows=tables["analysis_windows"],
        )
        for name, table in got.tables.items():
            want = results["csv"][0][name]
            want = want[want["episode_id"] == episode_id].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                table.astype(object), want.astype(object), check_exact=True
            )
    # Stream record, then shared record; one-sided bounds; the other half unknown.
    study_row = results["csv"][0]["quality_study"].set_index("episode_id")
    assert study_row["source_available_ms"].tolist() == [22 * HOUR, 5 * HOUR]
    hours = results["csv"][0]["quality_hour"]
    first = hours[hours["episode_id"] == episodes["episode_id"][0]]
    assert first["observation_state"].iloc[0] == "outside_declared_source"
    bounds = results["csv"][1]["episodes"]
    assert bounds["boundary_stream"].fillna("").tolist() == ["accelerometer", ""]
    assert bounds["boundary_provenance"].tolist() == ["log.json"] * 2
    assert bounds["participant_id"].tolist() == ["001", "1"]


def test_supplied_windows_keep_their_request_and_metadata(tmp_path):
    plain = windows_for().drop(columns=["min_eligible_days", "comment"])
    outs = {}
    for name, frame in {"plain": plain, "full": windows_for()}.items():
        extra = {"analysis_windows": save(frame, tmp_path, name, "csv")}
        config = study(tmp_path, extra=extra)
        if name == "full":
            with pytest.warns(StudyInputWarning, match="min_eligible_days"):
                outs[name] = run_accelerometer_study(config)
        else:
            outs[name] = run_accelerometer_study(config)
        outs[name + "_tables"] = tables_of(outs[name])
    # A field without an effect changes no table and recomputes no stage.
    same(outs["plain_tables"], outs["full_tables"])
    assert set(outs["full"]["stages"]["windows"]) == {"reused"}
    notes = outs["full"]["study_inputs"]["analysis_windows"]
    assert notes["kept_but_not_applied"] == ["min_eligible_days"]
    assert (notes["matched"], notes["partial"], notes["outside_episode"]) == (5, 1, 1)
    assert not any(
        "eligible_days" in c or "comment" in c
        for t in outs["full_tables"].values()
        for c in t
    )
    links = links_of(outs["full"])["windows"].set_index(["participant_id", "window_id"])
    assert links.loc[("001", "clipped"), "min_eligible_days"] == 2
    assert links.loc[("001", "edge"), "metadata"] == '{"comment": "kept"}'
    quality = outs["full_tables"]["quality_window"]
    quality = quality.astype({"participant_id": str, "window_id": str})
    quality = quality.set_index(["participant_id", "window_id"])
    assert len(quality) == 5
    for key, row in links.iterrows():
        q = quality.loc[key]
        assert (row["requested_start_ms"], row["requested_end_ms"]) == (
            q["nominal_start_ms"],
            q["nominal_end_ms"],
        )
        assert (row["effective_start_ms"], row["effective_end_ms"]) == (
            q["start_ms"],
            q["end_ms"],
        )
    edge = quality.loc[("001", "edge")]
    assert (edge["n_epochs_inside"], edge["n_epochs_straddling"]) == (5, 2)
    assert quality.loc[("001", "quiet"), "observation_state"] == "no_observation"
    assert quality.loc[("001", "outside"), "observation_state"] == "outside_episode"
    assert links.loc[("001", "clipped"), "is_partial"]
    assert not links.loc[("001", "quiet"), ["is_partial", "is_outside_episode"]].any()


# 2 and 4: identity and clocks ------------------------------------------------------


def test_a_clock_change_keeps_the_enrollment_and_changes_the_episode(tmp_path):
    links = {}
    for mode in ("local_days", "utc", "utc_dates"):
        time = {"study_dates": mode}
        out = run_accelerometer_study(study(tmp_path / mode, time=time))
        links[mode] = links_of(out)["episodes"]
        clock = out["study_inputs"]["clock"]
        links[mode, "clock"] = clock["date_mode"], clock["timezone"], clock["day_start"]
    local, utc = links["local_days"], links["utc"]
    assert local["enrollment_id"].tolist() == utc["enrollment_id"].tolist()
    assert not set(local["episode_id"]) & set(utc["episode_id"])
    assert ((local["end_ms"] - local["start_ms"]) == 23 * HOUR).all()
    assert ((utc["end_ms"] - utc["start_ms"]) == DAY).all()
    assert local["study_start_given"].tolist() == ["2025-03-08"] * 2
    assert links["local_days", "clock"] == ("local_days", NY, "04:00")
    assert (
        links["utc", "clock"] == ("utc", "UTC", "00:00") == links["utc_dates", "clock"]
    )
    pd.testing.assert_frame_equal(utc, links["utc_dates"])


def test_repeat_enrollments_are_never_mixed(tmp_path):
    people = [PEOPLE[0], ("001", "U1", "2025-03-20", "2025-03-20")]
    window = pd.DataFrame(
        {
            "participant_id": ["001"],
            "window_id": ["w"],
            "start_ms": [S],
            "end_ms": [S + DAY],
        }
    )
    extra = {"analysis_windows": save(window, tmp_path, "w", "csv")}
    with pytest.raises(StudyInputError, match="fits several episodes"):
        run_accelerometer_study(study(tmp_path, people=people, extra=extra))
    # Named, the window belongs to one of them.
    save(window.assign(enrollment_id="first"), tmp_path, "w", "csv")
    config = study(
        tmp_path,
        people=people,
        extra=extra,
        columns={"enrollment_id": ["first", "second"]},
    )
    out = run_accelerometer_study(config)
    links = links_of(out)
    assert links["episodes"]["enrollment_id"].tolist() == ["first", "second"]
    assert links["windows"]["episode_id"].tolist() == [
        links["episodes"]["episode_id"][0]
    ]
    assert len(tables_of(out)["quality_window"]) == 1


# 5: ownership, before any sensor file ---------------------------------------------


def utc_inventory(tmp_path):
    """Intervals as the UTC-day inventory writes them, for the same people."""
    windows = pd.read_csv(tmp_path / "windows.csv", dtype=str)
    inventory = build_episodes_from_windows(
        windows,
        study_id="s",
        participant_id_column="participant_id",
        source_participant_id_column="mindlamp_uid",
        start_column="clinical_start",
        end_column="clinical_end",
    )
    rows = inventory[
        ["study_id", "participant_id", "episode_id", "source_participant_id"]
    ]
    return inventory, rows.assign(
        stream=None, source_end_ms=S + 4 * HOUR, boundary_source="metadata"
    )


def test_a_utc_inventory_is_refused_until_it_is_linked(tmp_path, monkeypatch):
    config = study(tmp_path)
    episodes = episodes_of(config)
    inventory, rows = utc_inventory(tmp_path)
    assert not set(inventory["episode_id"]) & set(episodes["episode_id"])
    extra = {"source_intervals": save(rows, tmp_path, "inventory", "parquet")}
    config = study(tmp_path, extra=extra)
    reader = standalone(tmp_path, episodes)
    first = episodes["episode_id"][0]
    with monkeypatch.context() as patch:
        close_files(patch)
        with pytest.raises(StudyInputError, match="inventory of UTC days"):
            run_accelerometer_study(config)
        with pytest.raises(StudyInputError, match="inventory of UTC days"):
            run_episode(
                reader, first, local_profile(), tmp_path / "d", source_intervals=rows
            )
    assert not (tmp_path / "out/accelerometer_observed/four_measure/inventory").exists()
    pairs = pd.DataFrame(
        {
            "episode_id": episodes["episode_id"],
            "linked_episode_id": inventory["episode_id"],
            "linked_start_ms": inventory["start_ms"],
            "linked_end_ms": inventory["end_ms"],
            "evidence": "same rows of the study window file",
        }
    )
    extra["episode_links"] = save(pairs, tmp_path, "pairs", "csv")
    out = run_accelerometer_study(study(tmp_path, extra=extra))
    direct = run_episode(
        reader,
        first,
        local_profile(),
        tmp_path / "d",
        source_intervals=rows,
        episode_links=pairs,
    )
    # An absolute time is linked; the episode keeps its own bounds.
    table = tables_of(out)["quality_study"]
    assert table["source_available_ms"].tolist() == [4 * HOUR] * 2
    assert table["window_ms"].tolist() == [23 * HOUR] * 2
    assert direct.tables["quality_study"]["source_available_ms"].tolist() == [4 * HOUR]
    links = links_of(out)["episodes"]
    assert links["boundary_linked_by"].tolist() == ["episode_link"] * 2
    assert (
        links["boundary_given_episode_id"].tolist() == inventory["episode_id"].tolist()
    )
    # The other remedy: the same evidence written for the episodes of this run.
    made = rows.assign(episode_id=episodes["episode_id"])
    extra = {"source_intervals": save(made, tmp_path, "made", "csv")}
    again = tables_of(run_accelerometer_study(study(tmp_path, extra=extra)))
    same(tables_of(out), again)


def bad_tables(episodes):
    first, second = episodes["episode_id"]
    ok = {"episode_id": [first], "source_end_ms": [S + DAY]}
    window = {"participant_id": ["001"], "window_id": ["w"], "start_ms": [S]}
    return [
        ("source_intervals", {**ok, "participant_id": ["1"]}, "contradicts"),
        ("source_intervals", {**ok, "source_platform": ["other"]}, "contradicts"),
        ("source_intervals", {**ok, "source_end_ms": [1.5]}, "whole number"),
        ("source_intervals", {**ok, "source_start_ms": [S + DAY]}, "does not end"),
        ("source_intervals", {**ok, "episode_id": ["nobody"]}, "No row"),
        (
            "source_intervals",
            {"episode_id": [first, None], "participant_id": ["001", "001"]}
            | {"source_end_ms": [S, S]},
            "more than once",
        ),
        ("analysis_windows", {**window, "end_ms": [S]}, "does not end"),
        ("analysis_windows", {**window, "end_utc": ["2025-03-09"]}, "no offset"),
        (
            "analysis_windows",
            {**window, "end_ms": [S + 1], "episode_id": [second]},
            "contradicts",
        ),
    ]


@pytest.mark.parametrize("i", range(9))
def test_an_invalid_table_stops_both_routes_before_any_file(tmp_path, i, monkeypatch):
    config = study(tmp_path)
    episodes = episodes_of(config)
    reader = standalone(tmp_path, episodes)
    name, columns, text = bad_tables(episodes)[i]
    frame = pd.DataFrame(columns)
    config = study(tmp_path, extra={name: save(frame, tmp_path, "bad", "csv")})
    close_files(monkeypatch)
    with pytest.raises(StudyInputError, match=text) as error:
        run_accelerometer_study(config)
    assert not any(v in str(error.value) for v in (*episodes["episode_id"], "U1"))
    attempt = next(
        (tmp_path / "out/accelerometer_observed/four_measure/attempts").glob("*.json")
    )
    record = json.loads(attempt.read_text())
    assert record["raw_access"]["total"] == 0 and record["error"] == str(error.value)
    keyword = {"analysis_windows": "supplied_windows"}.get(name, name)
    with pytest.raises(StudyInputError, match=text):
        run_episode(
            reader,
            episodes["episode_id"][0],
            local_profile(),
            tmp_path / "direct",
            **{keyword: frame},
        )
    assert not (tmp_path / "direct").exists()


@pytest.mark.parametrize(
    "people, columns, text",
    [
        ([("001", "U1", "2025-03-08", "2025-03-07")], None, "does not end"),
        ([(None, "U1", "2025-03-08", "2025-03-08")], None, "missing in row 1"),
        ([("001", "U1", "2025-03-08T05:00Z", "2025-03-08")], None, "plain dates"),
        ([PEOPLE[0], PEOPLE[0]], None, "same episode_id|listed twice"),
        ([PEOPLE[0], ("1", *PEOPLE[0][1:])], None, "two participants"),
        (PEOPLE, {"study_id": "other"}, "not the one of this run"),
        (PEOPLE, {"enrollment_id": "x"}, "two participants"),
    ],
)
def test_invalid_study_periods_stop_before_any_file(
    tmp_path, closed, people, columns, text
):
    with pytest.raises(StudyInputError, match=text):
        run_accelerometer_study(study(tmp_path, people=people, columns=columns))


def test_partial_and_unrelated_tables_leave_boundaries_unknown(tmp_path):
    config = study(tmp_path)
    episodes = episodes_of(config)
    table = intervals_for(episodes)
    for name, rows, state, counts in (
        ("partial", table.iloc[2:3], "linked", (1, 0, 1)),
        ("gps", table.iloc[:1], "other_streams_only", (0, 1, 2)),
        ("empty", table.iloc[:0], "empty", (0, 0, 2)),
    ):
        extra = {"source_intervals": save(rows, tmp_path, name, "parquet")}
        out = run_accelerometer_study(study(tmp_path, extra=extra))
        notes = out["study_inputs"]["source_intervals"]
        assert notes["state"] == state
        assert counts == tuple(
            notes[k] for k in ("matched", "other_streams", "episodes_without_rows")
        )
        last = tables_of(out)["quality_study"].iloc[-1]
        assert last["boundary_status"] == "boundary_unknown"
        assert pd.isna(last["source_available_ms"])
        assert last["observation_state"] == "observed"
        assert "001" not in json.dumps(out["study_inputs"])
    # One reader with a part of the study: rows of other people are no error.
    reader = standalone(tmp_path, episodes.iloc[:1])
    one = run_episode(
        reader,
        episodes["episode_id"][0],
        local_profile(),
        tmp_path / "part",
        source_intervals=table.iloc[3:],
    )
    assert one.tables["integrity"]["boundary_known"].tolist() == [False]


# Reuse ----------------------------------------------------------------------------


def test_changed_inputs_refresh_what_rests_on_them_without_a_raw_read(tmp_path):
    episodes = episodes_of(study(tmp_path))
    base = {
        "source_intervals": intervals_for(episodes),
        "analysis_windows": windows_for(),
    }

    def go(only=True, **change):
        tables = {**base, **change}
        extra = {k: save(v, tmp_path, k, "csv") for k, v in tables.items()}
        out = run_accelerometer_study(
            study(tmp_path, extra=extra), eligibility_only=only
        )
        assert out["published"]
        return out

    first = go(only=False)
    assert first["n_raw_reads"] == 2
    warm = go()
    assert warm["raw_access"]["total"] == 0
    assert all(set(v) <= {"reused", "not_requested"} for v in warm["stages"].values())
    moved = base["source_intervals"].copy()
    moved.loc[2, "source_start_ms"] = S + 2 * HOUR
    sourced = base["source_intervals"].copy()
    sourced.loc[2, "boundary_source"] = "corrected_log"
    window = base["analysis_windows"].copy()
    window.loc[0, "end_ms"] += 60_000
    for change in (
        {"source_intervals": moved},
        {"source_intervals": sourced},
        {"analysis_windows": window},
    ):
        out = go(**change)
        assert out["raw_access"]["total"] == 0
        # The other person's results are kept.
        for stage in ("windows", "eligibility"):
            assert out["stages"][stage] == {"computed": 1, "reused": 1}, change
        for stage in ("ingest", "quality", "features"):
            assert out["stages"][stage] == {"reused": 2}
    assert tables_of(go(source_intervals=moved))["quality_study"][
        "source_available_ms"
    ].tolist() == [21 * HOUR, 5 * HOUR]
    # Another owner of the same source and time is another identity: read again.
    people = [("other", *PEOPLE[0][1:]), PEOPLE[1]]
    out = run_accelerometer_study(study(tmp_path, people=people))
    assert out["n_raw_reads"] == 1


def test_workers_use_the_tables_that_were_checked(tmp_path):
    episodes = episodes_of(study(tmp_path))
    extra = {"source_intervals": save(intervals_for(episodes), tmp_path, "i", "csv")}
    one = run_accelerometer_study(study(tmp_path, extra=extra))
    config = study(tmp_path, extra=extra)
    run = AccStudyRun(load_accelerometer_study(config))
    (tmp_path / "i.csv").unlink()
    (tmp_path / "windows.csv").unlink()
    again = AccStudyRun(
        load_accelerometer_study(config), manifest=run.manifest, planned=run.planned
    )
    assert again.episodes is run.episodes and again.inputs is run.inputs
    save(intervals_for(episodes), tmp_path, "i", "csv")
    config = study(tmp_path, extra=extra, computation={"workers": 2})
    two = run_accelerometer_study(config)
    assert two["memory"]["workers"] == 2
    same(tables_of(one), tables_of(two))


def test_the_older_entry_points_still_work(tmp_path):
    path = tmp_path / save(windows_for(), tmp_path, "w", "csv")
    table = load_supplied_windows(path)
    own = supplied_for(table, "001")
    assert own["window_id"].tolist() == ["edge", "clipped", "quiet", "outside"]
    assert supplied_for(table, "nobody") is None and supplied_for(None, "001") is None
    table["episode_id"] = ["a", "b", "a", "a", "c"]
    with pytest.raises(StudyInputError, match="several episodes"):
        supplied_for(table, "001")
    assert supplied_for(table, episode_id="b")["window_id"].tolist() == ["clipped"]
