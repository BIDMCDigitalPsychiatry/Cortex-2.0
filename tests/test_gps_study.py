"""The GPS study: owners, reuse, references, memory and publication.

Synthetic data only (``gps_synthetic.py``).
"""

import json
import os
import shutil
from pathlib import Path

import gps_synthetic as made
import numpy as np
import pandas as pd
import pytest
from test_accelerometer_shared_adoption import spy
from test_accelerometer_study import watched

from cortex2_engine.execution import memory as memory_module
from cortex2_engine.execution.memory import MemoryBreachError, MemoryGuard
from cortex2_engine.features.gps_shared_place_reference import (
    PlaceReferenceError,
    load_checked_reference,
    reference_files,
)
from cortex2_engine.io import publication
from cortex2_engine.io.study_tables import StudyInputError
from cortex2_engine.quality import gps_study as study_module
from cortex2_engine.quality.gps_quality import DAY_STATES, FIX_CATEGORIES
from cortex2_engine.quality.gps_requests import (
    SCORES,
    ema_requests,
    resolve_aliases,
    weekly_requests,
)
from cortex2_engine.quality.gps_study import check_study, run_gps_study
from cortex2_engine.quality.gps_tables import TABLES, read_table

BOTH = pytest.mark.parametrize("workflow", ["weekly", "daily"])


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    return made.prepare(tmp_path_factory.mktemp("gps"))


@pytest.fixture
def root(shared, tmp_path):
    """A copy that a test may change. The inventory names its own files."""
    to = tmp_path / "study"
    shutil.copytree(shared, to)
    listed = pd.read_parquet(to / "inventory.parquet")
    listed["source_file"] = [
        str(to / "raw" / Path(name).name) for name in listed["source_file"]
    ]
    listed.to_parquet(to / "inventory.parquet", index=False)
    return to


def table(out, name) -> pd.DataFrame:
    return read_table(Path(out["root"]) / "tables" / f"{name}.parquet")[0]


def stages(out) -> dict[str, dict]:
    status = table(out, "status").set_index("participant_id")
    names = ("evidence", "shared", "features")
    return {
        str(p): tuple(str(row[f"stage_{n}"]) for n in names)
        for p, row in status.iterrows()
    }


REUSED = ("reused",) * 3


# Shared code --------------------------------------------------------------------------

SHARED = {
    "io.study_inputs": ("plan_episodes", "link_inputs", "clock_policy"),
    "io.source_files": (
        "build_source_manifest",
        "check_listed",
        "read_source_rows",
        "owned_chunks",
        "can_hold_rows",
        "input_files",
        "reconcile",
    ),
    "windows.pooling": ("whole_bins", "range_sums"),
    "quality.common_fields": (
        "common_windows",
        "declared_availability",
        "account",
        "account_words",
        "count_words",
    ),
    "io.checkpoints": ("stage_code_digest",),
    "io.publication": ("check_files", "file_facts"),
}


@BOTH
def test_both_workflows_run_on_the_shared_functions(root, monkeypatch, workflow):
    from cortex2_engine.execution.workers import run_in_workers
    from cortex2_engine.io.checkpoints import CheckedProductStore, StageKeys
    from cortex2_engine.quality.gps_pipeline import stage_code
    from cortex2_engine.windows.intervals import IntervalTally

    stage_code.cache_clear()
    seen = spy(monkeypatch, SHARED)
    used = set()
    for owner, name in (
        (IntervalTally, "add"),
        (CheckedProductStore, "save"),
        (CheckedProductStore, "load"),
        (StageKeys, "record"),
        (publication.Attempt, "publish"),
        (MemoryGuard, "require"),
        (MemoryGuard, "deciding"),
    ):
        real = getattr(owner, name)

        def call(self, *args, real=real, name=name, **kwargs):
            used.add(name)
            return real(self, *args, **kwargs)

        monkeypatch.setattr(owner, name, call)
    run_gps_study(made.study_of(root, workflow), made.profile_of(workflow))
    unused = {name for name, n in seen.items() if n == 0}
    if workflow == "daily":  # A day is one bin: nothing is pooled over days.
        unused -= {"windows.pooling.whole_bins", "windows.pooling.range_sums"}
    assert not unused
    assert used == {"add", "save", "load", "record", "publish", "require", "deciding"}

    started = []

    def workers(tasks, **options):
        started.append(len(tasks))
        return run_in_workers(tasks, **options)

    monkeypatch.setattr(study_module, "run_in_workers", workers)
    settings = made.profile_of(workflow, computation={"workers": 2})
    out = run_gps_study(made.study_of(root, workflow), settings)
    assert started == [out["n_episodes"]]
    assert set(stages(out).values()) == {REUSED}


# Reading ------------------------------------------------------------------------------


def test_a_source_is_read_once_for_overlapping_windows(root):
    """Both windows of syn-a hold four of the same days. Its files open once."""
    study = made.study_of(root)
    with watched(root) as opened:
        out = run_gps_study(study, made.profile_of())
    names = [Path(p).name for p in opened]
    assert out["raw_access"]["inventory_scans"] == 8
    # One scan and one read of each file that can hold a day, whatever the windows.
    assert {n: names.count(n) for n in set(names) if n.startswith("gps_s1")} == {
        f"gps_s1_{k}.csv": 2 for k in (1, 2, 3)
    }
    # syn-d's only file ends weeks before the window: listed and never read.
    assert names.count("gps_s4_1.csv") == 1
    days = table(out, "source_days")
    own = days[days["participant_id"] == "syn-a"]
    assert len(own) == 10 and own["n_windows"].sum() == 14
    accounts = table(out, "common_accounting")
    rows = accounts[
        (accounts["participant_id"] == "syn-a")
        & (accounts["population"] == "gps_fixes")
    ]
    # A fix counts once for the person, not once for a window.
    assert rows["n_population"].iloc[0] == own["n_rows"].sum() == rows["n"].sum()


@BOTH
def test_a_second_run_opens_nothing_and_a_run_may_be_told_to(root, workflow):
    study, settings = made.study_of(root, workflow), made.profile_of(workflow)
    with watched(root) as opened:
        out = run_gps_study(study, settings, reuse_only=True)
    assert not opened and out["errors"] == {"InventoryError": out["n_episodes"]}
    first = run_gps_study(study, settings)
    assert first["published"]
    for reuse_only in (False, True):
        with watched(root) as opened:
            out = run_gps_study(study, settings, reuse_only=reuse_only)
        assert not opened and out["raw_access"]["total"] == 0 and out["published"]
        assert set(stages(out).values()) == {REUSED}
        assert out["older"] == first["older"]
    # Another rule for support needs rows, and this run may not read.
    other = made.profile_of(workflow, support={"max_gap_ms": 30_000})
    with watched(root) as opened:
        out = run_gps_study(study, other, reuse_only=True)
    errors = out["errors"]
    assert not opened and not out["published"]
    # syn-d has no file that could hold a row, so it needs none.
    assert errors == {"RawReadNotAllowed": out["n_episodes"] - 1, "None": 1}


def replace_keeping_facts(path: Path, old: str, new: str) -> None:
    """Another file of the same size and modification time in its place."""
    before = path.stat()
    text = path.read_text()
    assert len(old) == len(new) and old in text
    other = path.with_name("other")
    other.write_text(text.replace(old, new))
    os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(other, path)
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


@BOTH
def test_a_replaced_file_with_the_same_size_and_time_is_noticed(root, workflow):
    study, settings = made.study_of(root, workflow), made.profile_of(workflow)
    run_gps_study(study, settings)
    path = root / "raw" / "gps_s3_1.csv"
    first = path.read_text().splitlines()[1].split(",")[0]
    replace_keeping_facts(path, first, str(int(first) + 1))
    # The saved result is of the file before: refused without a read.
    refused = run_gps_study(study, settings, reuse_only=True)
    assert refused["errors"] == {"None": refused["n_episodes"] - 1, "InventoryError": 1}
    assert not refused["published"]
    out = run_gps_study(study, settings)
    assert out["published"]
    assert {p for p, s in stages(out).items() if s != REUSED} == {"syn-c"}


def test_a_file_that_changes_while_it_is_read_gives_no_result(root, monkeypatch):
    study = made.study_of(root)
    real = study_module.GPSExportAdapter._canonical
    path = root / "raw" / "gps_s5_1.csv"

    def change(self, chunk, source, *args):
        if source == "s5":
            text = path.read_text()
            replace_keeping_facts(path, text[-20:], text[-20:-2] + "9\n")
        return real(self, chunk, source, *args)

    monkeypatch.setattr(study_module.GPSExportAdapter, "_canonical", change)
    out = run_gps_study(study, made.profile_of())
    assert out["errors"] == {"None": 4, "SourceReadError": 1}
    monkeypatch.undo()
    out = run_gps_study(study, made.profile_of())
    assert out["published"] and stages(out)["syn-e"] == ("computed",) * 3


def test_missing_unreadable_and_empty_files_are_told_apart(root):
    raw = root / "raw"
    (raw / "gps_s5_1.csv").unlink()
    (raw / "gps_s3_1.csv").write_bytes(b"\xff\xfe\x00 no table")
    (raw / "gps_s2_2.csv").write_text("timestamp,latitude,longitude,accuracy\n")
    # Weekly: a person with a lost file has no result.
    weekly = run_gps_study(made.study_of(root), made.profile_of())
    status = table(weekly, "status").set_index("participant_id")["processing_state"]
    assert status.astype(str).to_dict() == {
        "syn-a": "complete",
        "syn-b": "complete",
        "syn-c": "failed",
        "syn-d": "complete",
        "syn-e": "failed",
    }
    # With the other policy each is counted, and no day of theirs is called empty.
    skip = made.profile_of(ingestion={"unreadable_files": "skip_and_report"})
    out = run_gps_study(made.study_of(root), skip)
    assert out["published"]
    facts = table(out, "integrity").set_index("participant_id")
    names = [f"n_files_{n}" for n in ("readable", "empty", "unreadable", "missing")]
    assert facts.loc[["syn-b", "syn-c", "syn-e"], names].to_numpy().tolist() == [
        [1, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]
    common = table(out, "common_window")
    lost = common[common["participant_id"].isin(["syn-c", "syn-e"])]
    assert set(lost["category"]) == {"failed_read"}
    for name in ("assessed_ms", "n_observed", "supported_ms"):
        assert lost[name].isna().all()
    # Every window asked for is there all the same.
    assert len(table(out, "windows")) == 6 and len(table(out, "window_days")) == 42


def test_part_of_a_source_that_cannot_be_read_makes_no_empty_days(root):
    (root / "raw" / "gps_s1_3.csv").write_bytes(b"\xff\xfe\x00 no table")
    skip = made.profile_of("daily")
    assert skip.ingestion.unreadable_files == "skip_and_report"
    out = run_gps_study(made.study_of(root, "daily"), skip)
    days = table(out, "source_days")
    own = days[days["participant_id"] == "syn-a"].set_index("date")["day_state"]
    assert own["2025-03-04"] == "supported"
    assert own["2025-03-09"] == "no_fix_in_readable_files"
    assert table(out, "integrity")["n_files_unreadable"].sum() == 1


# Owners and requests ------------------------------------------------------------------


def refused_before_reading(root, match, workflow="weekly", **changes):
    study = made.study_of(root, workflow, **changes)
    with watched(root) as opened, pytest.raises(StudyInputError, match=match):
        run_gps_study(study, made.profile_of(workflow))
    assert not opened


def test_a_source_of_two_names_needs_a_verified_alias(root):
    people = made.participant_map()
    more = pd.DataFrame({"participant_id": ["syn-a2"], "source_participant_id": ["s1"]})
    both = pd.concat([people, more], ignore_index=True)
    with pytest.raises(StudyInputError, match="two names"):
        resolve_aliases(both)
    refused_before_reading(root, "two names", "daily", participants=both)
    alias = pd.DataFrame(
        {"participant_id": ["syn-a2"], "alias_of": ["syn-a"], "evidence": ["checked"]}
    )
    assert resolve_aliases(both, alias) == {"syn-a2": "syn-a"}
    with pytest.raises(StudyInputError, match="evidence"):
        resolve_aliases(both, alias.assign(evidence=None))
    study = made.study_of(root, "daily", participants=both, aliases=alias)
    assert run_gps_study(study, made.profile_of("daily"))["published"]
    # The windows of the weekly workflow are those of one name, not of both.
    from cortex2_engine.quality.gps_requests import clinical_windows

    sources = set(made.PEOPLE.values())
    with pytest.raises(StudyInputError, match="two names"):
        clinical_windows(made.survey(), both, sources)
    one, _ = clinical_windows(made.survey(), both, sources, alias)
    plain, _ = clinical_windows(made.survey(), people, sources)
    pd.testing.assert_frame_equal(one, plain)


def test_an_owner_that_is_not_clear_stops_the_run_before_any_file(root):
    days = pd.read_parquet(root / "days.parquet")
    # Scores that name no owner: the requests alone are in question here.
    scores = pd.read_csv(root / "assessments.csv")
    own = {"assessments": scores[["clinical_window_id", *SCORES]]}
    shared = days.replace({"mindlamp_uid": {"s2": "s1"}})
    refused_before_reading(root, "belongs to two persons", requests=shared, **own)
    first = days["clinical_window_id"] == "syn-a__20250310"
    two = days.copy()
    two.loc[first, "mindlamp_uid"] = "s2x"
    refused_before_reading(root, "two sources", requests=two, **own)
    listed = pd.read_parquet(root / "inventory.parquet")
    wrong = listed.replace({"source_participant_id": {"s2": "s1"}})
    refused_before_reading(root, "another source", inventory=wrong)


def test_requests_that_contradict_themselves_are_refused(root):
    days = pd.read_parquet(root / "days.parquet")
    scores = pd.read_csv(root / "assessments.csv")
    shifted = days.assign(start_ms=days["start_ms"] + 3_600_000)
    for table_, match in (
        (shifted, "UTC midnights"),
        (days.assign(window_day=days["window_day"] - 1), "window_day"),
        (pd.concat([days, days.tail(1)]), "twice"),
    ):
        with pytest.raises(StudyInputError, match=match):
            weekly_requests(table_, scores)
    with pytest.raises(StudyInputError, match="no assessment"):
        weekly_requests(days, scores.iloc[1:])
    with pytest.raises(StudyInputError, match="offset"):
        ema = made.ema()
        ema_requests(ema.assign(date=pd.to_datetime(ema["date"], utc=True)))


def periods(root, *rows) -> Path:
    names = ["participant_id", "mindlamp_uid", "enrollment_id"]
    path = root / "periods.csv"
    columns = [*names, "period_start", "period_end"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


OTHERS = [
    ("syn-b", "s2", "b1", "2025-10-01", "2025-11-30"),
    ("syn-c", "s3", "c1", "2025-10-01", "2025-11-30"),
    ("syn-d", "s4", "d1", "2025-04-01", "2025-06-30"),
    ("syn-e", "s5", "e1", "2025-07-01", "2025-07-31"),
]


def test_a_person_enrolled_twice_keeps_both_periods_apart(root):
    """The two windows of syn-a share dates. Each belongs to its enrollment."""
    path = periods(
        root,
        ("syn-a", "s1", "a1", "2025-03-01", "2025-03-13"),
        ("syn-a", "s1", "a2", "2025-03-01", "2025-03-31"),
        *OTHERS,
    )
    refused_before_reading(root, "ambiguous|several|more than one", periods=path)
    days = pd.read_parquet(root / "days.parquet")
    own = {p: rows[2] for rows in OTHERS for p in rows[:1]}
    late = days["clinical_window_id"].str.endswith("20250313")
    days["enrollment_id"] = days["participant_id"].map(own)
    days.loc[days["participant_id"] == "syn-a", "enrollment_id"] = "a1"
    days.loc[late, "enrollment_id"] = "a2"
    study = made.study_of(root, requests=days, periods=path)
    out = run_gps_study(study, made.profile_of())
    assert out["published"] and out["n_episodes"] == 6
    windows = table(out, "windows").set_index("clinical_window_id")
    ids = windows["episode_id"].astype(str)
    assert ids["syn-a__20250310"] != ids["syn-a__20250313"]
    # The values are those of one enrollment: the window decides, not the period.
    plain = run_gps_study(
        made.study_of(root, output_dir=root / "plain"), made.profile_of()
    )
    assert plain["older"] == out["older"]


def test_a_partial_window_keeps_exactly_its_own_dates(root):
    """One window lacks a date that the other has. The sums must not take it."""
    days = pd.read_parquet(root / "days.parquet")
    first = days["clinical_window_id"] == "syn-a__20250310"
    gone = first & (days["date"].astype(str).str[:10] == "2025-03-09")
    out = run_gps_study(made.study_of(root, requests=days[~gone]), made.profile_of())
    common = table(out, "common_window").set_index("window_id")
    row = common.loc["syn-a__20250310"]
    assert row["is_partial"] and row["requested_ms"] == 6 * made.DAY_MS
    asked = table(out, "window_days")
    own = asked[asked["clinical_window_id"] == "syn-a__20250310"]
    assert len(own) == 6
    assert row["supported_ms"] == own["supported_duration_ms"].sum()
    assert common.loc["2025-03-09", "supported_ms"] > 0


# Comparable fields --------------------------------------------------------------------


@BOTH
def test_every_row_fix_pair_day_and_window_is_accounted_for(root, workflow):
    out = run_gps_study(made.study_of(root, workflow), made.profile_of(workflow))
    accounts = table(out, "common_accounting")
    where = ["participant_id", "population", "resolution", "measure_id", "rule"]
    text = accounts.astype({c: object for c in where}).fillna(
        {c: "-" for c in where[2:]}
    )
    for _, rows in text.groupby(where):
        assert rows["n"].sum() == rows["n_population"].iloc[0]
        assert rows["n_population"].nunique() == 1
    days, facts = table(out, "source_days"), table(out, "integrity")
    fixes = days[[f"n_{word}" for word in FIX_CATEGORIES]].sum(axis=1)
    assert (fixes == days["n_rows"]).all()
    assert days["n_rows"].sum() == facts["rows_on_requested_days"].sum()
    timing = table(out, "day_timing")
    assert (timing["supported_ms"] == days["supported_duration_ms"]).all()
    assert timing["expected_period_ms"].isna().all()  # GPS has no cadence
    assert set(days["day_state"].astype(str)) <= set(DAY_STATES)

    common = table(out, "common_window")
    assert common["bin_ms"].isna().all() and common["n_bins_expected"].isna().all()
    assert common["estimated_ms"].isna().all()
    assert common["source_available_ms"].isna().all()  # nothing was declared
    assert (common["n_observed"] == common["n_valid"] + common["n_invalid"]).all()
    daily = common[common["resolution"] == "utc_day"]
    assert daily["supported_ms"].sum() == days["supported_duration_ms"].sum()


def test_a_declared_source_interval_is_kept_apart_from_the_recording(root):
    """The source of syn-e is declared for two of the seven dates."""
    rows = []
    for person, source in made.PEOPLE.items():
        start, end = made.ms("2025-01-01"), made.ms("2026-01-01")
        if person == "syn-e":
            start, end = made.ms("2025-07-14"), made.ms("2025-07-16")
        rows.append(
            {
                "study_id": "made-up",
                "source_participant_id": source,
                "stream": "gps",
                "source_start_ms": start,
                "source_end_ms": end,
            }
        )
    study = made.study_of(root, source_intervals=pd.DataFrame(rows))
    out = run_gps_study(study, made.profile_of())
    common = table(out, "common_window")
    own = common[common["participant_id"] == "syn-e"].set_index("window_id")
    assert own.loc["syn-e__20250715", "source_available_ms"] == 2 * made.DAY_MS
    assert own.loc["2025-07-13", "source_status"] == "outside_declared_start"
    assert own.loc["2025-07-13", "source_available_ms"] == 0
    assert own.loc["2025-07-14", "supported_ms"] > 0
    # Nothing of the calculation rests on it.
    plain = run_gps_study(
        made.study_of(root, output_dir=root / "plain"), made.profile_of()
    )
    assert plain["older"] == out["older"]


def test_no_table_holds_a_coordinate(root):
    settings = made.profile_of()
    out = run_gps_study(made.study_of(root), settings)
    folder = Path(out["study_root"])
    for path in [*folder.rglob("*.parquet")]:
        names = pd.read_parquet(path).columns
        assert not [n for n in names if "latitude" in n or "longitude" in n], path.name
    for fields in TABLES.values():
        assert not [n for n in fields if "latitude" in n or "longitude" in n]


# The place reference ------------------------------------------------------------------


def change_metadata(root, person, **changes) -> None:
    path = root / "references" / person / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata.update(changes)
    path.write_text(json.dumps({k: v for k, v in metadata.items() if v is not None}))


@pytest.mark.parametrize(
    "case,match",
    [
        ("missing", "no shared place reference"),
        ("other person", "of another person"),
        ("dates", "does not cover 1 requested dates"),
        ("scope", "another scope"),
        ("multiplier", "another compatibility multiplier"),
        ("table", "not the ones that were saved"),
        ("home", "home is no place"),
        ("schema", "another schema"),
    ],
)
def test_a_reference_that_does_not_fit_is_refused_and_never_rebuilt(root, case, match):
    study, settings = made.study_of(root), made.profile_of()
    first = run_gps_study(study, settings)
    folder = root / "references" / "syn-a"
    if case == "missing":
        shutil.rmtree(folder)
    elif case == "other person":
        shutil.rmtree(folder)
        shutil.copytree(root / "references" / "syn-b", folder)
    elif case == "dates":
        dates = json.loads((folder / "metadata.json").read_text())["dates"]
        change_metadata(root, "syn-a", dates=[d for d in dates if d != "2025-03-07"])
    elif case == "scope":
        change_metadata(root, "syn-a", scope="one_window")
    elif case == "multiplier":
        change_metadata(root, "syn-a", compatibility_multiplier=2.0)
    elif case == "table":
        path = folder / "assignments.parquet"
        stays = pd.read_parquet(path)
        stays.assign(duration_ms=stays["duration_ms"] + 1).to_parquet(path, index=False)
    elif case == "home":
        home = json.loads((folder / "metadata.json").read_text())["home"]
        change_metadata(root, "syn-a", home={**home, "home_place_candidate_id": 99})
    else:
        change_metadata(root, "syn-a", schema_version=2)
    with watched(root) as opened:
        out = run_gps_study(study, settings)
    assert not opened  # The evidence is still right; only the reference is not.
    assert not out["published"] and out["errors"] == {
        "None": 4,
        "PlaceReferenceError": 1,
    }
    status = table(out, "status")
    text = str(status.loc[status["participant_id"] == "syn-a", "error"].iloc[0])
    assert pd.Series([text]).str.contains(match).all()
    assert "syn-" not in text and str(root) not in text
    assert folder.exists() == (case != "missing")
    # The study from before is still published and whole.
    published = json.loads((Path(first["study_root"]) / "run.json").read_text())
    assert published["attempt"] == first["attempt"]


def test_another_reference_is_used_without_reading_a_fix(root):
    study, settings = made.study_of(root), made.profile_of()
    first = run_gps_study(study, settings)
    home = json.loads((root / "references/syn-a/metadata.json").read_text())["home"]
    change_metadata(root, "syn-a", home={**home, "home_place_candidate_id": 1})
    with watched(root) as opened:
        out = run_gps_study(study, settings, reuse_only=True)
    assert not opened and out["published"]
    assert stages(out)["syn-a"] == ("reused", "computed", "computed")
    assert stages(out)["syn-b"] == REUSED
    days = table(out, "window_days")
    own = days[days["participant_id"] == "syn-a"]
    assert (own["shared_home_place_candidate_id"] == 1).all()
    before = table(first, "window_days")
    # The window's own places know nothing of the reference.
    pd.testing.assert_series_equal(
        days["location_entropy_nats"], before["location_entropy_nats"]
    )


def test_a_reference_saved_before_the_digests_is_still_read(root):
    change_metadata(root, "syn-a", sha256=None)
    out = run_gps_study(made.study_of(root), made.profile_of())
    assert out["published"]
    facts = table(out, "integrity").set_index("participant_id")["reference_integrity"]
    assert facts["syn-a"] == "not_recorded" and facts["syn-b"] == "verified"
    rules = made.profile_of().reference
    files = reference_files("syn-b", root=root / "references")
    (root / "references/syn-b/places.parquet").touch()
    with pytest.raises(PlaceReferenceError, match="changed while"):
        load_checked_reference(
            "syn-b",
            required_dates=[],
            scope=rules.scope,
            compatibility_multiplier=1.0,
            root=root / "references",
            files={**files, "places.parquet": "0" * 64},
        )


# What is computed again ---------------------------------------------------------------


@pytest.mark.parametrize(
    "section,change,expected",
    [
        ("places", {"compatibility_multiplier": 1.5}, ("computed",) * 3),
        ("trips", {"allocation_timezone": "UTC"}, ("computed",) * 3),
        ("fixes", {"max_accuracy_m": 100.0}, ("computed",) * 3),
        (
            "reference",
            {"min_daily_supported_ms": 1},
            ("reused", "computed", "computed"),
        ),
        ("computation", {"chunk_rows": 5_000}, REUSED),
    ],
)
def test_a_setting_reaches_what_rests_on_it_and_no_more(
    root, section, change, expected
):
    study = made.study_of(root)
    run_gps_study(study, made.profile_of())
    out = run_gps_study(study, made.profile_of(**{section: change}))
    assert out["published"] and set(stages(out).values()) == {expected}
    if section == "trips":
        assert set(table(out, "trip_allocation")["allocation_timezone"]) == {"UTC"}


def test_a_new_score_needs_no_file_and_a_new_date_one_person(root):
    study, settings = made.study_of(root), made.profile_of()
    run_gps_study(study, settings)
    scores = pd.read_csv(root / "assessments.csv")
    scores.loc[scores["participant_id"] == "syn-e", "anxiety_score"] = 3
    with watched(root) as opened:
        out = run_gps_study(made.study_of(root, assessments=scores), settings)
    assert not opened and out["published"]
    assert stages(out)["syn-e"] == ("reused", "reused", "computed")
    assert stages(out)["syn-a"] == REUSED
    windows = table(out, "windows").set_index("participant_id")
    assert windows.loc["syn-e", "anxiety_score"] == 3
    days = pd.read_parquet(root / "days.parquet")
    fewer = days[days["clinical_window_id"] != "syn-a__20250313"]
    out = run_gps_study(made.study_of(root, requests=fewer), settings)
    assert {p for p, s in stages(out).items() if s != REUSED} == {"syn-a", "syn-e"}


# Publication --------------------------------------------------------------------------


def test_a_published_study_is_checked_by_its_manifest_not_by_its_files(root):
    study, settings = made.study_of(root), made.profile_of()
    with pytest.raises(RuntimeError, match="no published"):
        check_study(study, settings)
    # A file of the right name is no result.
    folder = root / "out" / "gps_observed" / settings.profile
    out = run_gps_study(study, settings)
    assert Path(out["root"]) == folder and check_study(study, settings)["published"]
    scores = pd.read_csv(root / "assessments.csv")
    scores.loc[0, "depression_score"] = 1
    with pytest.raises(RuntimeError, match="other requests"):
        check_study(made.study_of(root, assessments=scores), settings)
    with pytest.raises(RuntimeError, match="other settings"):
        check_study(study, made.profile_of(places={"compatibility_multiplier": 1.5}))
    older = folder / "older" / study_module.WEEKLY_FILES[1]
    content = older.read_bytes()
    older.write_bytes(content[:-1] + b"x")
    with pytest.raises(RuntimeError, match="does not read back"):
        check_study(study, settings)
    older.write_bytes(content)
    (folder / "tables" / "windows.parquet").unlink()
    with pytest.raises((RuntimeError, FileNotFoundError)):
        check_study(study, settings)


@pytest.mark.parametrize("at", ["period", "older", "switch"])
def test_an_interrupted_run_leaves_the_published_study(root, monkeypatch, at):
    study, settings = made.study_of(root), made.profile_of()
    first = run_gps_study(study, settings)
    folder = Path(first["study_root"])

    def content():
        names = ("run.json", *(f"older/{n}" for n in study_module.WEEKLY_FILES))
        return [(folder / n).read_bytes() for n in names]

    before = content()

    def stop(*_, **__):
        raise KeyboardInterrupt

    if at == "period":
        real, seen = study_module.GPSStudyRun.run_one, []

        def second(self, *args, **kwargs):
            seen.append(1)
            return stop() if len(seen) == 3 else real(self, *args, **kwargs)

        monkeypatch.setattr(study_module.GPSStudyRun, "run_one", second)
    elif at == "older":
        monkeypatch.setattr(study_module, "weekly_summary", stop)
    else:
        monkeypatch.setattr(MemoryGuard, "deciding", stop)
    other = made.profile_of(reference={"min_daily_supported_ms": 1})
    with pytest.raises(KeyboardInterrupt):
        run_gps_study(study, other)
    assert content() == before
    monkeypatch.undo()
    out = run_gps_study(study, other)
    assert out["published"] and content() != before
    if at == "period":  # Two persons were finished before, and are reused.
        assert sorted(stages(out).values()).count(REUSED) == 2


def test_one_failed_person_keeps_the_study_and_the_next_run_goes_on(root):
    study, settings = made.study_of(root), made.profile_of()
    path = root / "raw" / "gps_s2_1.csv"
    text = path.read_text()
    path.write_bytes(b"\xff\xfe\x00")
    out = run_gps_study(study, settings)
    assert (out["complete"], out["failed"], out["older"]) == (4, 1, {})
    assert not (Path(out["study_root"]) / "run.json").exists()
    path.write_text(text)
    out = run_gps_study(study, settings)
    assert out["published"]
    assert {p for p, s in stages(out).items() if s != REUSED} == {"syn-b"}


# Memory -------------------------------------------------------------------------------


def test_what_does_not_fit_is_refused_before_it_is_begun(root, monkeypatch):
    study, settings = made.study_of(root), made.profile_of()
    first = run_gps_study(study, settings)
    seen = []
    real = MemoryGuard.require

    def small(self, n_bytes, stage):
        seen.append(stage)
        if stage == "finding trips":
            return real(self, 10**15, stage)
        return real(self, n_bytes, stage)

    monkeypatch.setattr(MemoryGuard, "require", small)
    found = []
    trips = study_module.EpisodeRunner.__init__.__globals__["features"]
    monkeypatch.setattr(trips, "window_trips", lambda *a: found.append(a))
    out = run_gps_study(study, made.profile_of(support={"max_gap_ms": 50_000}))
    assert not found and out["errors"] == {"MemoryBudgetError": out["n_episodes"]}
    assert not out["published"] and check_study(study, settings)
    assert (
        first["attempt"]
        == json.loads((Path(first["study_root"]) / "run.json").read_text())["attempt"]
    )
    assert {"reading source rows", "keeping fixes", "describing a day"} <= set(seen)


def test_a_run_above_the_limit_publishes_nothing(root, monkeypatch):
    study, settings = made.study_of(root), made.profile_of()
    run_gps_study(study, settings)
    here = memory_module.tree_rss_bytes()
    monkeypatch.setattr(
        memory_module, "physical_memory_bytes", lambda: int(2 * (here - 2**20))
    )
    with pytest.raises(MemoryBreachError):
        run_gps_study(study, made.profile_of(places={"compatibility_multiplier": 1.5}))
    monkeypatch.undo()
    assert check_study(study, settings)


def test_the_estimates_hold_for_a_dense_week(tmp_path):
    """A fix every five seconds for a week with a commute: 121,000 fixes.

    The process tree stays below the budget, and below what the plan of a
    worker says plus the base of a process.
    """
    parts = []
    dates = pd.date_range("2025-06-02", periods=7).strftime("%Y-%m-%d")
    for date in dates:
        parts += [
            made.path(f"{date} 00:00", f"{date} 08:00", made.HOME, step_s=5),
            made.path(f"{date} 08:00", f"{date} 08:30", made.HOME, made.WORK, step_s=5),
            made.path(f"{date} 08:30", f"{date} 23:59", made.WORK, step_s=5),
        ]
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.concat(parts).to_csv(raw / "gps_s5_1.csv", index=False)
    days = pd.DataFrame(
        {
            "clinical_window_id": "w",
            "participant_id": "syn-e",
            "mindlamp_uid": "s5",
            "cohort": "c",
            "assessment_date": pd.Timestamp(dates[-1]),
            "date": pd.to_datetime(dates),
            "window_day": np.arange(-6, 1),
            "start_ms": [made.ms(d) for d in dates],
        }
    )
    days["end_ms"] = days["start_ms"] + made.DAY_MS
    scores = pd.DataFrame(
        {"clinical_window_id": ["w"], "depression_score": [1], "anxiety_score": [2]}
    )
    from cortex2_engine.features.gps_shared_place_reference import save_reference

    stay = {
        "date": dates[0],
        "place_candidate_id": 0,
        "duration_ms": 1.0,
        "episode_start_ms": made.ms(dates[0]),
        "episode_end_ms": made.ms(dates[0]) + 1,
    }
    places = pd.DataFrame(
        {
            "place_candidate_id": [0],
            "representative_latitude": [10.0],
            "representative_longitude": [-30.0],
        }
    )
    home = {
        "home_place_candidate_id": np.nan,
        "home_status": "insufficient_observability",
    }
    save_reference(
        "syn-e", pd.DataFrame([stay]), places, home, dates, root=tmp_path / "references"
    )
    study = made.study_of(
        tmp_path, requests=days, assessments=scores, inventory=None, source_folder=raw
    )
    settings = made.profile_of(computation={"workers": 2})
    run = study_module.GPSStudyRun(study, settings)
    (episode,) = run.episodes["episode_id"].astype(str)
    estimate = run.estimate(episode)
    guard = MemoryGuard(8 * 2**30)
    base = memory_module.tree_rss_bytes()
    with memory_module.PeakSampler(guard):
        run.runner.memory = guard
        result = run.runner.run(episode)
    used = guard.peak_bytes - base
    own = result.tables["windows"].iloc[0]
    assert own["trip_count_obs_weekly"] == 13  # there every day, back in six nights
    n_rows = int(result.tables["source_days"]["n_rows"].sum())
    assert n_rows > 120_000
    print(f"rows {n_rows}, used {used / 2**20:.0f} MiB, planned {estimate / 2**20:.0f}")
    assert used < estimate
