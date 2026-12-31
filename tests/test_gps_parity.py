"""Both GPS workflows give what the builders before them gave.

``reference/gps_reference.json`` was made by the scripts of commit 555bce2 themselves
(``freeze_gps_reference.py``), never by the code under test. Every cell is
compared: keys, order, dtypes, words, counts and nulls exactly.

Numbers are compared exactly too. The one tolerance was set beforehand for
:data:`AVERAGED`: a mean may differ in its last digits between pandas versions, and
in one version with the other groups of the table. It is not used with the version
of the reference.
"""

import json
import math
import runpy
import sys
from pathlib import Path

import gps_synthetic as made
import numpy as np
import pandas as pd
import pytest
from freeze_gps_reference import WATCHED, digest_of, noted, table_of

from cortex2_engine.features import gps_windows
from cortex2_engine.quality.gps_study import (
    DAILY_FILES,
    WEEKLY_FILES,
    gps_root,
    run_gps_study,
)
from cortex2_engine.quality.gps_tables import read_table

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "gps_reference.json").read_text()
)
WORKFLOWS = Path(__file__).parent.parent / "workflows"
SAME_PANDAS = pd.__version__ == REFERENCE["provenance"]["pandas"]
#: Ratio between two means of the same at most seven values: rounding only.
AVERAGED = 1e-15
OLDER = {"weekly": WEEKLY_FILES, "daily": DAILY_FILES}


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return made.prepare(tmp_path_factory.mktemp("gps"))


def both_nan(a, b) -> bool:
    return all(isinstance(x, float) and math.isnan(x) for x in (a, b))


def assert_as_before(table: pd.DataFrame, name: str, where=None) -> None:
    """Every cell of a table against the frozen one, with all differences."""
    before, now = REFERENCE["tables"][name], table_of(table)
    rows = before["rows"]
    if where is not None:
        rows = [r for r in rows if where(dict(zip(before["columns"], r, strict=True)))]
    assert now["columns"] == before["columns"]
    assert len(now["rows"]) == len(rows)
    if where is None and SAME_PANDAS:
        kinds = zip(now["columns"], now["dtypes"], before["dtypes"], strict=True)
        assert [k for k in kinds if k[1] != k[2]] == []
    wrong = []
    for i, (new, old) in enumerate(zip(now["rows"], rows, strict=True)):
        for column, a, b in zip(now["columns"], new, old, strict=True):
            if a == b or both_nan(a, b):
                continue
            # A null among words is None in one pandas version and nan in another.
            if not SAME_PANDAS and pd.isna(a) and pd.isna(b):
                continue
            close = "_mean" in column or column.startswith("mean_")
            if close and not SAME_PANDAS and abs(a - b) <= AVERAGED * abs(b):
                continue
            wrong.append((i, column, a, b))
    assert not wrong


def older(folder, workflow: str) -> dict[str, pd.DataFrame]:
    folder = Path(folder) / "older"
    names = OLDER[workflow]
    if workflow == "daily":
        return {"daily": pd.read_parquet(folder / names[1])}
    return {
        "window_days": pd.read_parquet(folder / names[0]),
        "weekly": pd.read_parquet(folder / names[1]),
        "weekly_summary": pd.read_csv(folder / names[2]),
    }


def test_the_reference_is_what_it_says():
    """The made-up study holds the cases that the reference is meant to settle."""
    tables = {n: pd.DataFrame(t["rows"], columns=t["columns"])
              for n, t in REFERENCE["tables"].items()}  # fmt: skip
    assert REFERENCE["provenance"]["commit"] == "555bce2"
    assert len(REFERENCE["provenance"]["sha256"]) == 7
    days, daily = tables["window_days"], tables["daily"]
    assert (days["trip_count_obs"] == 0).any() and days["trip_count_obs"].isna().any()
    assert days["cross_midnight_trip"].any()
    assert days.loc[days["trip_count_obs"] > 0, "trip_path_length_obs_m"].max() > 0
    assert days.duplicated(["participant_id", "date"]).any()
    assert set(daily["gps_feature_status"]) == {
        "ok", "no_raw_gps", "no_intervals", "no_supported_intervals",
    }  # fmt: skip
    assert tables["weekly"]["depression_score"].notna().any()


def test_the_requests_are_as_before(base):
    days = pd.read_parquet(base / "days.parquet")
    assert_as_before(days, "weekly_requested_days")
    assert_as_before(pd.read_csv(base / "assessments.csv"), "weekly_assessments")


def test_the_references_are_as_before(base):
    for person, before in REFERENCE["references"].items():
        folder = base / "references" / person
        metadata = json.loads((folder / "metadata.json").read_text())
        assert set(metadata.pop("sha256")) == {"assignments.parquet", "places.parquet"}
        assert metadata == before["metadata"]
        for name in ("assignments", "places"):
            table = pd.read_parquet(folder / f"{name}.parquet")
            assert digest_of(table) == before[name]


def as_carried(stays: pd.DataFrame, workflow: str, call: int) -> pd.DataFrame:
    """Stays with the columns of no effect that the builders before carried.

    The weekly one wrote the owner before the date; the daily one had no date.
    """
    if workflow == "daily":
        return stays.drop(columns="date")
    owner = ["syn-a", "syn-a", "syn-b", "syn-c", "syn-e"][call]
    stays, at = stays.copy(), list(stays.columns).index("date")
    stays.insert(at, "participant_id", owner)
    stays.insert(at + 1, "mindlamp_uid", made.PEOPLE[owner])
    return stays


@pytest.mark.parametrize("workflow", ["weekly", "daily"])
def test_every_step_and_table_is_as_before(base, tmp_path, monkeypatch, workflow):
    """Fixes, pairs, stays, places and trips, then the final tables."""
    seen: dict[str, list] = {}
    for names in WATCHED.values():
        for name in names:
            real = getattr(gps_windows, name, None)
            if real is None:
                continue

            def call(*args, real=real, name=name, **kwargs):
                out = real(*args, **kwargs)
                shown = out
                if name == "build_place_candidates":
                    shown = (
                        as_carried(out[0], workflow, len(seen.get(name, []))),
                        out[1],
                    )
                seen.setdefault(name, []).append(noted(name, args, kwargs, shown))
                return out

            monkeypatch.setattr(gps_windows, name, call)
    study = made.study_of(base, workflow, output_dir=tmp_path)
    out = run_gps_study(study, made.profile_of(workflow), fail_fast=True)
    assert out["published"]
    for name, table in older(out["root"], workflow).items():
        assert_as_before(table, name)
    script = {
        "weekly": "build_gps_clinical_weekly_features.py",
        "daily": "build_daily_ema_gps_features.py",
    }[workflow]
    before = REFERENCE["calls"][script]
    for name in ("build_gps_intervals", "build_anchor_compatible_location_episodes"):
        new, old = ({v[0] for v in calls[name]} for calls in (seen, before))
        # The builders before made nothing of a day whose every fix was refused.
        assert old - {"0:5dff5765c0b7d0bf"} == new - {"0:5dff5765c0b7d0bf"}
    assert seen["build_place_candidates"] == before["build_place_candidates"]
    if workflow == "weekly":
        new, old = seen["allocate_trips_to_days"], before["allocate_trips_to_days"]
        assert len(new) == len(old)
        for a, b in zip(new, old, strict=True):
            # The zone was a default that nobody saw. It is stated now.
            assert (a.pop("given"), b.pop("given")) == (["timezone"], [])
            assert repr(a).replace("'object'", "'str'") == repr(b)


def study_tables(root) -> dict[str, pd.DataFrame]:
    out = {p.stem: read_table(p)[0] for p in (Path(root) / "tables").iterdir()}
    # What was reused and opened is about the run, not the result.
    out["status"] = out["status"][["episode_id", "processing_state", "run_id"]]
    return out


@pytest.mark.parametrize("workflow", ["weekly", "daily"])
def test_no_way_of_running_changes_a_value(base, tmp_path, workflow):
    study = made.study_of(base, workflow, output_dir=tmp_path / "whole")
    first = run_gps_study(study, made.profile_of(workflow))
    expected = study_tables(first["root"])
    files = {
        n: (Path(first["root"]) / "older" / n).read_bytes() for n in OLDER[workflow]
    }
    ways = {
        "small chunks": {"chunk_rows": 7},
        "one row": {"chunk_rows": 1000},
        "workers": {"workers": 2, "chunk_rows": 333},
    }
    for i, computation in enumerate(ways.values()):
        study = made.study_of(base, workflow, output_dir=tmp_path / str(i))
        out = run_gps_study(study, made.profile_of(workflow, computation=computation))
        assert out["published"] and out["stages"]["evidence"] == {
            "computed": out["n_episodes"]
        }
        now = study_tables(out["root"])
        assert set(now) == set(expected)
        for name, table in expected.items():
            pd.testing.assert_frame_equal(now[name], table, obj=name)
        for name, content in files.items():
            assert (Path(out["root"]) / "older" / name).read_bytes() == content
    again = run_gps_study(study, made.profile_of(workflow))
    assert again["stages"]["evidence"] == {"reused": again["n_episodes"]}
    for name, table in expected.items():
        pd.testing.assert_frame_equal(study_tables(again["root"])[name], table)


def command(monkeypatch, script: str, *argv) -> int:
    """Runs a workflow script as the shell does."""
    monkeypatch.setattr(sys, "argv", [script, *map(str, argv)])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(WORKFLOWS / script), run_name="__main__")
    return int(stop.value.code or 0)


def test_the_commands_give_the_tables_as_before(base, tmp_path, monkeypatch, capsys):
    """From the questionnaire to both feature files, by the scripts alone."""
    monkeypatch.delenv("CORTEX2_PARTICIPANT_ID", raising=False)
    out = tmp_path / "out"
    listed = ["--inventory", base / "inventory.parquet", "--output-dir", out]
    made_from = ["--participant-map", base / "map.csv"]
    windows = ["--survey", base / "survey.csv", *made_from, *listed]
    script = "build_gps_clinical_weekly_windows.py"
    assert command(monkeypatch, script, *windows) == 0
    kept = pd.read_parquet(out / "gps_clinical_weekly_requested_days.parquet")
    assert_as_before(kept, "weekly_requested_days")

    refs = ["--references", base / "references"]
    # A file of the builders before stands where the link will be.
    (out / WEEKLY_FILES[1]).write_bytes(b"an earlier result")
    for script in (
        "build_gps_clinical_weekly_features.py",
        "run_gps_clinical_weekly_features_checkpointed.py",
    ):
        assert command(monkeypatch, script, *listed, *refs) == 0
        for name, table in zip(
            ("window_days", "weekly"), WEEKLY_FILES[:2], strict=True
        ):
            assert_as_before(pd.read_parquet(out / table), name)
        assert_as_before(pd.read_csv(out / WEEKLY_FILES[2]), "weekly_summary")
    (aside,) = (out / "before_gps_observed").glob("*/*")
    assert aside.name == WEEKLY_FILES[1]
    assert aside.read_bytes() == b"an earlier result"
    assert "'evidence': {'reused': 5}" in capsys.readouterr().out
    assert command(monkeypatch, script, *listed, *refs, "--check") == 0

    daily = [*listed, *refs, *made_from, "--ema", base / "ema.csv"]
    script = "build_daily_ema_gps_features.py"
    assert command(monkeypatch, script, *daily) == 0
    assert_as_before(pd.read_parquet(out / DAILY_FILES[1]), "daily")
    text = pd.read_csv(out / DAILY_FILES[0])
    frozen = REFERENCE["tables"]["daily"]
    assert list(text.columns) == frozen["columns"]
    spoken = capsys.readouterr().out
    assert not any(person in spoken for person in made.PEOPLE)


@pytest.mark.parametrize("by", ["option", "variable"])
def test_one_person_gets_files_of_its_own(base, tmp_path, monkeypatch, by):
    argv = ["--output-dir", tmp_path, "--inventory", base / "inventory.parquet"]
    argv += ["--references", base / "references"]
    argv += ["--requested-days", base / "days.parquet"]
    argv += ["--assessments", base / "assessments.csv"]
    monkeypatch.delenv("CORTEX2_PARTICIPANT_ID", raising=False)
    if by == "option":
        argv += ["--participant", "syn-a"]
    else:
        monkeypatch.setenv("CORTEX2_PARTICIPANT_ID", "syn-a")
    assert command(monkeypatch, "build_gps_clinical_weekly_features.py", *argv) == 0
    names = [f"{Path(n).stem}_syn-a{Path(n).suffix}" for n in WEEKLY_FILES]
    days, weekly = (pd.read_parquet(tmp_path / n) for n in names[:2])
    own = lambda row: row["participant_id"] == "syn-a"
    assert_as_before(days, "window_days", own)
    assert_as_before(weekly, "weekly", own)
    assert (tmp_path / names[2]).is_file()
    root = gps_root(made.study_of(base, output_dir=tmp_path), made.profile_of())
    assert not (root / "run.json").exists()
    assert not (tmp_path / WEEKLY_FILES[0]).exists()


def test_cached_points_give_the_same_tables(base, tmp_path):
    """The cache that the research scripts still use can stand for the exports."""
    parts = []
    for person, source in made.PEOPLE.items():
        table = pd.concat(made.recordings()[source])
        table = table[table["timestamp"].notna()].astype({"timestamp": np.int64})
        days = [made.ms(d) for d in made.requested_dates(person, "weekly")]
        day = table["timestamp"] // made.DAY_MS * made.DAY_MS
        # A cache holds the requested days one after the other.
        own = [table[day == d] for d in days]
        parts.append(pd.concat(own).assign(mindlamp_uid=source, participant_id=person))
    path = tmp_path / "points.parquet"
    pd.concat(parts, ignore_index=True).to_parquet(path, index=False)
    study = made.study_of(base, inventory=None, raw_points=path, output_dir=tmp_path)
    out = run_gps_study(study, made.profile_of(), fail_fast=True)
    assert out["source_kind"] == "cached_points"
    for name, table in older(out["root"], "weekly").items():
        assert_as_before(table, name)


def test_weekly_values_follow_from_the_days_by_the_older_rules(base, tmp_path):
    """The weekly figures, computed here again from the daily rows."""
    study = made.study_of(base, output_dir=tmp_path)
    out = run_gps_study(study, made.profile_of())
    tables = study_tables(out["root"])
    days, weekly = tables["window_days"], tables["windows"]
    for row in weekly.to_dict("records"):
        own = days[days["clinical_window_id"] == row["clinical_window_id"]]
        assert row["requested_days"] == len(own) == 7
        assert row["days_with_raw"] == int((own["n_raw_rows"] > 0).sum())
        # Every date counts, also one without data: its fraction is zero.
        fractions = own["supported_fraction_of_day"].to_numpy()
        assert row["mean_supported_fraction"] == pytest.approx(
            fractions.sum() / 7, rel=1e-14
        )
        for name, column in (
            ("location_entropy_mean", "location_entropy_nats"),
            ("displacement_distance_mean_m", "supported_displacement_distance_m"),
        ):
            values = own[column].dropna().to_numpy(float)
            if len(values):  # One day, one vote.
                mean = values.sum() / len(values)
                assert row[name] == pytest.approx(mean, rel=1e-14)
            else:
                assert np.isnan(row[name])
        for name, column in (
            ("trip_count_obs_weekly", "trip_count_obs"),
            ("trip_path_length_obs_weekly_m", "trip_path_length_obs_m"),
        ):
            values = own[column].dropna().to_numpy(float)
            if len(values):
                assert row[name] == pytest.approx(values.sum(), rel=1e-14)
            else:
                assert pd.isna(row[name])
