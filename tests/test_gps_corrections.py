"""Six corrections of the GPS workflows, each held by the case that showed it.

1. Different fixes at one time: the daily export gives what the builders before gave.
2. An assessment that names another owner than its window is refused.
3. A run for chosen persons never becomes the study.
4. The older file names change together with the study, at one moment.
5. A check of the published study sees every change of its plan.
6. Bounds of a requested day are whole numbers before they are converted.

Synthetic data only (``gps_synthetic.py``).
"""

import json
import os
import shutil
from decimal import Decimal
from pathlib import Path

import gps_synthetic as made
import numpy as np
import pandas as pd
import pytest
from freeze_gps_reference import CONFLICTS_OUT, digest_of, environment, table_of
from test_accelerometer_study import watched
from test_gps_parity import both_nan, command, study_tables
from test_shared_processing import Watch

from cortex2_engine.execution.memory import MemoryBreachError, MemoryGuard
from cortex2_engine.io import publication
from cortex2_engine.io.study_tables import StudyInputError
from cortex2_engine.quality.gps_requests import weekly_requests
from cortex2_engine.quality.gps_study import (
    DAILY_FILES,
    WEEKLY_FILES,
    check_study,
    gps_root,
    run_gps_study,
)

BOTH = pytest.mark.parametrize("workflow", ["weekly", "daily"])
OLDER = {"weekly": WEEKLY_FILES, "daily": DAILY_FILES}
SCRIPT = {
    "weekly": "build_gps_clinical_weekly_features.py",
    "daily": "build_daily_ema_gps_features.py",
}


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    return made.prepare(tmp_path_factory.mktemp("gps"))


@pytest.fixture
def root(shared, tmp_path, monkeypatch):
    """A copy that a test may change. The inventory names its own files."""
    monkeypatch.delenv("CORTEX2_PARTICIPANT_ID", raising=False)
    to = tmp_path / "study"
    shutil.copytree(shared, to)
    listed = pd.read_parquet(to / "inventory.parquet")
    listed["source_file"] = [
        str(to / "raw" / Path(name).name) for name in listed["source_file"]
    ]
    listed.to_parquet(to / "inventory.parquet", index=False)
    return to


def arguments(root, workflow="weekly", **changes) -> list:
    """What the command of a workflow is given for the made-up study."""
    given = {
        "output-dir": root / "out",
        "inventory": root / "inventory.parquet",
        "references": root / "references",
        "study-name": "made-up",
    }
    given |= (
        {
            "requested-days": root / "days.parquet",
            "assessments": root / "assessments.csv",
        }
        if workflow == "weekly"
        else {"ema": root / "ema.csv", "participant-map": root / "map.csv"}
    )
    return [x for k, v in {**given, **changes}.items() for x in (f"--{k}", v)]


def everything(folder: Path, but=()) -> dict[str, tuple]:
    """Every entry under a folder: where a link leads, or what a file holds."""
    return {
        str(p.relative_to(folder)): (os.readlink(p), None)
        if p.is_symlink()
        else (None, p.read_bytes() if p.is_file() else None)
        for p in sorted(folder.rglob("*"))
        if p.relative_to(folder).parts[0] not in but
    }


# 1. Different fixes at one time -------------------------------------------------------

CONFLICTS = json.loads(CONFLICTS_OUT.read_text()).get(environment())
needs_reference = pytest.mark.skipif(
    CONFLICTS is None,
    reason="Which fix an unstable sort puts first depends on the versions. Make the "
    "reference for this environment: python tests/freeze_gps_reference.py --conflicts",
)


@pytest.fixture(scope="module", params=list(made.CONFLICTS))
def conflicting(request, tmp_path_factory):
    """The study with conflicts, and the references that the old route had."""
    if CONFLICTS is None:
        pytest.skip("no reference")
    root = tmp_path_factory.mktemp(request.param)
    before = CONFLICTS[request.param]
    with made.conflicts(request.param):
        made.prepare(root)
        shutil.rmtree(root / "references")
        for person, held in before["references"].items():
            folder = root / "references" / person
            folder.mkdir(parents=True)
            (folder / "metadata.json").write_text(json.dumps(held["metadata"]))
            for name in ("assignments", "places"):
                table = pd.DataFrame(
                    held[name]["rows"], columns=held[name]["columns"]
                ).astype(
                    dict(zip(held[name]["columns"], held[name]["dtypes"], strict=True))
                )
                assert table_of(table) == held[name]
                table.to_parquet(folder / f"{name}.parquet", index=False)
        yield root, before


def differences(table: pd.DataFrame, before: dict) -> list:
    now = table_of(table)
    assert now["columns"] == before["columns"] and now["dtypes"] == before["dtypes"]
    assert len(now["rows"]) == len(before["rows"])
    return [
        (i, column, a, b)
        for i, rows in enumerate(zip(now["rows"], before["rows"], strict=True))
        for column, a, b in zip(now["columns"], *rows, strict=True)
        if a != b and not both_nan(a, b)
    ]


@needs_reference
def test_conflicting_fixes_give_the_daily_export_as_before(conflicting, tmp_path):
    root, before = conflicting
    study = made.study_of(root, "daily", output_dir=tmp_path)
    out = run_gps_study(study, made.profile_of("daily"), fail_fast=True)
    for name in DAILY_FILES[1:]:
        table = pd.read_parquet(Path(out["root"]) / "older" / name)
        assert differences(table, before["daily"]) == []


@needs_reference
def test_conflicting_fixes_leave_the_weekly_tables_as_they_were(conflicting, tmp_path):
    root, before = conflicting
    study = made.study_of(root, output_dir=tmp_path)
    out = run_gps_study(study, made.profile_of(), fail_fast=True)
    for name, file in zip(("window_days", "weekly"), WEEKLY_FILES[:2], strict=True):
        table = pd.read_parquet(Path(out["root"]) / "older" / file)
        assert digest_of(table) == before["weekly"][name]


@needs_reference
@pytest.mark.parametrize(
    "computation", [{"chunk_rows": 7}, {"chunk_rows": 1000}, {"workers": 2}], ids=str
)
def test_the_order_of_conflicting_fixes_rests_on_no_chunk_or_worker(
    conflicting, tmp_path, computation
):
    root, before = conflicting
    study = made.study_of(root, "daily", output_dir=tmp_path)
    settings = made.profile_of("daily", computation=computation)
    out = run_gps_study(study, settings)
    table = pd.read_parquet(Path(out["root"]) / "older" / DAILY_FILES[1])
    assert differences(table, before["daily"]) == []
    again = run_gps_study(study, made.profile_of("daily"))
    assert again["stages"]["evidence"] == {"reused": out["n_episodes"]}
    assert again["raw_access"]["total"] == 0 and again["older"] == out["older"]
    # Every row is accounted for, the exact repeats too.
    tables = study_tables(out["root"])
    held = tables["source_days"].groupby("episode_id", observed=True)["n_rows"].sum()
    read = tables["integrity"].set_index("episode_id")["rows_on_requested_days"]
    assert held.to_dict() == read.to_dict()


@needs_reference
def test_cached_points_keep_the_order_that_the_daily_cache_gave_them(
    conflicting, tmp_path
):
    """The table of the older daily cache, made here as it was made there."""
    root, before = conflicting
    parts = []
    for person, source in made.PEOPLE.items():
        dates = made.requested_dates(person, "daily")
        if not dates:
            continue
        lo, hi = made.ms(dates[0]), made.ms(dates[-1]) + made.DAY_MS
        # Read from the exports: a parser can round the last digit.
        files = sorted((root / "raw").glob(f"gps_{source}_*.csv"))
        table = pd.concat([pd.read_csv(f, low_memory=False) for f in files])
        table = table[table["timestamp"].notna()].astype({"timestamp": np.int64})
        table = table[table["timestamp"].between(lo, hi, inclusive="left")]
        columns = ["timestamp", "latitude", "longitude", "accuracy"]
        table = table.reset_index(drop=True).drop_duplicates(columns)
        table = table.sort_values("timestamp")
        stamp = pd.to_datetime(table["timestamp"], unit="ms", utc=True)
        table = table.assign(date=stamp.dt.strftime("%Y-%m-%d"), participant_id=person)
        table = table[table["date"].isin(dates)]
        parts.append(table.assign(mindlamp_uid=source))
    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values(["participant_id", "timestamp"], ignore_index=True)
    names = ["participant_id", "date", "timestamp", "latitude", "longitude", "accuracy"]
    assert digest_of(table[names]) == before["cache"]  # it is that table
    path = tmp_path / "points.parquet"

    def export(points) -> pd.DataFrame:
        points.to_parquet(path, index=False)
        given = {"inventory": None, "raw_points": path, "output_dir": tmp_path}
        out = run_gps_study(
            made.study_of(root, "daily", **given), made.profile_of("daily")
        )
        assert out["source_kind"] == "cached_points" and out["published"]
        return pd.read_parquet(Path(out["root"]) / "older" / DAILY_FILES[1])

    assert differences(export(table), before["daily"]) == []
    # A table in another order is taken as it is: whoever made it has decided.
    turned = table.iloc[::-1].reset_index(drop=True)
    assert differences(export(turned), before["daily"]) != []


@needs_reference
def test_an_enrollment_longer_than_the_requests_changes_no_order(conflicting, tmp_path):
    """The requested range is sorted, as before, not the whole enrollment."""
    root, before = conflicting
    path = tmp_path / "periods.csv"
    rows = [(p, s, "2025-01-01", "2026-01-31") for p, s in made.PEOPLE.items()]
    names = ["participant_id", "mindlamp_uid", "period_start", "period_end"]
    pd.DataFrame(rows, columns=names).to_csv(path, index=False)
    given = {"participants": None, "periods": path, "output_dir": tmp_path}
    study = made.study_of(root, "daily", **given)
    out = run_gps_study(study, made.profile_of("daily"))
    table = pd.read_parquet(Path(out["root"]) / "older" / DAILY_FILES[1])
    assert differences(table, before["daily"]) == []


def test_saved_evidence_of_another_order_is_not_used(root, monkeypatch):
    """Of another numpy the daily evidence is made again, the weekly one is not."""
    from cortex2_engine.quality import gps_pipeline

    for workflow in ("daily", "weekly"):
        study, settings = made.study_of(root, workflow), made.profile_of(workflow)
        n = run_gps_study(study, settings)["n_episodes"]
        with monkeypatch.context() as patch:
            patch.setattr(gps_pipeline.np, "__version__", "0.0")
            again = run_gps_study(study, settings)
        # A person without a file has no order.
        word = "computed" if workflow == "daily" else "reused"
        assert again["stages"]["evidence"] == {word: n}


# 2. Whose an assessment is ------------------------------------------------------------

FIRST = "syn-a__20250310"
WRONG = {
    "participant_id": "syn-c",
    "mindlamp_uid": "s3",
    "cohort": "cohort-x",
    "assessment_date": "2025-01-01",
    "enrollment_id": "enrollment-x",
    "episode_id": "episode-x",
}


def contradicting(root, *names) -> pd.DataFrame:
    scores = pd.read_csv(root / "assessments.csv").astype(object)
    row = scores.index[scores["clinical_window_id"] == FIRST]
    scores.loc[row, "depression_score"] = 26
    for name in names:
        if name not in scores:
            scores[name] = None
        scores.loc[row, name] = WRONG[name]
    return scores


@pytest.mark.parametrize("names", [*[(n,) for n in WRONG], tuple(WRONG)], ids="+".join)
def test_an_assessment_of_another_owner_is_refused(root, names):
    settings = made.profile_of()
    first = run_gps_study(made.study_of(root), settings)
    folder = Path(first["study_root"])
    before = everything(folder, but=("attempts",))
    study = made.study_of(root, assessments=contradicting(root, *names))
    with watched(root) as opened, pytest.raises(StudyInputError) as caught:
        run_gps_study(study, settings)
    assert not opened and everything(folder, but=("attempts",)) == before
    assert not any(str(WRONG[n]) in str(caught.value) for n in names)
    assert check_study(made.study_of(root), settings)["attempt"] == first["attempt"]


def test_what_an_assessment_may_say_and_leave_out(root):
    days = pd.read_parquet(root / "days.parquet")
    scores = pd.read_csv(root / "assessments.csv")
    full = weekly_requests(days, scores)
    least = scores[["clinical_window_id", "depression_score", "anxiety_score"]]
    assert least["anxiety_score"].isna().any()  # a missing score is no fault
    silent = scores.astype(object)
    silent.loc[[0, 2], ["participant_id", "mindlamp_uid", "assessment_date"]] = None
    more = pd.concat([scores, scores.tail(1).assign(
        clinical_window_id="never asked for", participant_id="nobody"
    )])  # fmt: skip
    text = scores.assign(assessment_date=pd.to_datetime(scores["assessment_date"]))
    for table in (least, silent, more, text, scores.iloc[::-1]):
        found = weekly_requests(days, table)
        pd.testing.assert_frame_equal(found.windows, full.windows)
        assert found.claims is None
    assert run_gps_study(made.study_of(root, assessments=least), made.profile_of())[
        "published"
    ]


def test_an_alias_in_the_assessments_needs_evidence(root, monkeypatch):
    scores = pd.read_csv(root / "assessments.csv")
    other = scores.replace({"participant_id": {"syn-a": "syn-old"}})
    alias = pd.DataFrame(
        {"participant_id": ["syn-old"], "alias_of": ["syn-a"], "evidence": ["checked"]}
    )
    given = {"assessments": other, "aliases": alias}
    settings = made.profile_of()
    for wrong in (
        {"assessments": other},
        {**given, "aliases": alias.assign(alias_of="syn-b")},
        {**given, "aliases": alias.assign(evidence=None)},
        # A source has no other name.
        {**given, "assessments": other.replace({"mindlamp_uid": {"s1": "s2"}})},
    ):
        with watched(root) as opened, pytest.raises(StudyInputError):
            run_gps_study(made.study_of(root, **wrong), settings)
        assert not opened
    plain = run_gps_study(made.study_of(root), settings)
    out = run_gps_study(made.study_of(root, **given), settings)
    assert out["published"] and out["older"] == plain["older"]
    other.to_csv(root / "other.csv", index=False)
    alias.to_csv(root / "alias.csv", index=False)
    script, argv = SCRIPT["weekly"], arguments(root, assessments=root / "other.csv")
    assert command(monkeypatch, script, *argv) == 1
    assert command(monkeypatch, script, *argv, "--aliases", root / "alias.csv") == 0


def test_an_assessment_may_name_the_enrollment_of_its_window(root):
    """Two enrollments of one person, with windows that share dates."""
    rows = [("syn-a", "s1", "a1", "2025-03-01", "2025-03-13")]
    rows += [("syn-a", "s1", "a2", "2025-03-01", "2025-03-31")]
    rows += [
        (p, made.PEOPLE[p], p, "2025-04-01", "2025-11-30")
        for p in made.PEOPLE
        if p != "syn-a"
    ]
    names = ["participant_id", "mindlamp_uid", "enrollment_id"]
    path = root / "periods.csv"
    pd.DataFrame(rows, columns=[*names, "period_start", "period_end"]).to_csv(
        path, index=False
    )
    of = {p: p for p in made.PEOPLE} | {FIRST: "a1", "syn-a__20250313": "a2"}

    def enrollment(table) -> list:
        return [
            of.get(w, of[p])
            for w, p in zip(
                table["clinical_window_id"], table["participant_id"], strict=True
            )
        ]

    days = pd.read_parquet(root / "days.parquet")
    scores = pd.read_csv(root / "assessments.csv")
    scores["enrollment_id"] = enrollment(scores)
    days["enrollment_id"] = enrollment(days)
    study = {"requests": days, "periods": path}
    settings = made.profile_of()
    out = run_gps_study(made.study_of(root, assessments=scores, **study), settings)
    assert out["published"] and out["n_episodes"] == 6
    windows = pd.read_parquet(Path(out["root"]) / "links" / "windows.parquet")
    scores["episode_id"] = scores["clinical_window_id"].map(
        windows.set_index("window_id")["episode_id"]
    )
    good = made.study_of(root, assessments=scores, **study)
    assert check_study(good, settings)["attempt"] == out["attempt"]
    # The other enrollment of the same person and source is another period.
    for name in ("enrollment_id", "episode_id"):
        swapped = scores.copy()
        first, second = (
            scores.index[scores["clinical_window_id"] == w][0]
            for w in (FIRST, "syn-a__20250313")
        )
        swapped.loc[first, name] = scores.loc[second, name]
        with watched(root) as opened, pytest.raises(StudyInputError, match=name):
            run_gps_study(made.study_of(root, assessments=swapped, **study), settings)
        assert not opened


# 3. Chosen persons --------------------------------------------------------------------


def only(root, workflow, person) -> dict:
    """The requests of one person alone, saved under other names."""
    out = {}
    for option, file, column in (
        ("requested-days", "days.parquet", "participant_id")
        if workflow == "weekly"
        else ("ema", "ema.csv", "cortex_participant_id"),
        *([("assessments", "assessments.csv", "participant_id")][: workflow[0] == "w"]),
    ):
        read = pd.read_parquet if file.endswith("parquet") else pd.read_csv
        table = read(root / file)
        path = root / f"one_{file}"
        table = table[table[column] == person]
        if file.endswith("parquet"):
            table.to_parquet(path, index=False)
        else:
            table.to_csv(path, index=False)
        out[option] = path
    return out


@BOTH
@pytest.mark.parametrize("by", ["python", "option", "variable"])
def test_chosen_persons_never_replace_the_study(root, monkeypatch, workflow, by):
    monkeypatch.setenv("CORTEX2_PARTICIPANT_ID", "")
    script, given = SCRIPT[workflow], arguments(root, workflow)
    assert command(monkeypatch, script, *given) == 0
    out = root / "out"
    study, settings = made.study_of(root, workflow), made.profile_of(workflow)
    folder = gps_root(study, settings)
    names = ("tables", "links", "older", "run.json", "published", "generations")

    def published():
        return (
            {n: everything(folder / n) for n in names if (folder / n).is_dir()},
            os.readlink(folder / "published"),
            (folder / "run.json").read_bytes(),
            {
                n: (os.readlink(out / n), (out / n).read_bytes())
                for n in OLDER[workflow]
            },
        )

    before = published()
    # Every period of these requests is that of the chosen person.
    less = only(root, workflow, "syn-a")
    if by == "python":
        keys = {"requested-days": "requests", "ema": "requests"}
        small = made.study_of(
            root, workflow, **{keys.get(k, k): v for k, v in less.items()}
        )
        done = run_gps_study(small, settings, participants=["syn-a"])
        assert not done["published"] and done["complete"] == 1
        assert Path(done["root"]) != folder
        assert (Path(done["root"]) / "older" / OLDER[workflow][0]).is_file()
    else:
        given = arguments(root, workflow, **less)
        if by == "option":
            given += ["--participant", "syn-a"]
        else:
            monkeypatch.setenv("CORTEX2_PARTICIPANT_ID", "syn-a")
        assert command(monkeypatch, script, *given) == 0
        for name in OLDER[workflow]:
            assert (out / f"{Path(name).stem}_syn-a{Path(name).suffix}").is_file()
    assert published() == before
    assert check_study(study, settings)["published"]


@BOTH
def test_naming_everyone_is_a_choice_and_a_study_of_one_is_none(
    root, monkeypatch, workflow
):
    settings = made.profile_of(workflow)
    study = made.study_of(root, workflow)
    folder = gps_root(study, settings)
    everyone = [p for p in made.PEOPLE if made.requested_dates(p, workflow)]
    out = run_gps_study(study, settings, participants=everyone)
    assert out["complete"] == len(everyone) and out["failed"] == 0
    assert not out["published"] and out["older_names"] == []
    assert "chosen persons" in out["not_published_because"][-1]
    with pytest.raises(StudyInputError, match="No person"):
        run_gps_study(study, settings, participants=[])
    less = only(root, workflow, "syn-a")
    script, given = SCRIPT[workflow], arguments(root, workflow, **less)
    assert command(monkeypatch, script, *given, "--participant", "syn-a") == 0
    assert command(monkeypatch, script, *given, "--participant", " ") == 1
    assert (
        not (folder / "published").is_symlink() and not (folder / "run.json").exists()
    )
    assert not any((root / "out" / n).exists() for n in OLDER[workflow])
    assert command(monkeypatch, script, *given, "--check") == 2
    # The same requests without a choice are a complete study of one person.
    assert command(monkeypatch, script, *given) == 0
    assert command(monkeypatch, script, *given, "--check") == 0
    assert json.loads((folder / "run.json").read_text())["n_episodes"] == 1


# 4. The older names -------------------------------------------------------------------


def seeded(out: Path, workflow="weekly") -> dict[str, bytes]:
    out.mkdir(exist_ok=True)
    held = {n: f"earlier {n}".encode() for n in OLDER[workflow]}
    for name, content in held.items():
        (out / name).write_bytes(content)
    return held


def reading(out: Path, workflow="weekly") -> dict[str, bytes]:
    return {n: (out / n).read_bytes() for n in OLDER[workflow]}


@BOTH
def test_an_interruption_at_the_second_name_leaves_all_of_them(
    root, monkeypatch, workflow
):
    out = root / "out"
    before = seeded(out, workflow)
    script, given = SCRIPT[workflow], arguments(root, workflow)
    second, real = out / OLDER[workflow][1], os.replace

    def stop(source, target, **kwargs):
        if Path(target) == second:
            raise KeyboardInterrupt
        return real(source, target, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", stop)
        with pytest.raises(KeyboardInterrupt):
            command(patch, script, *given)
    assert reading(out, workflow) == before
    assert command(monkeypatch, script, *given, "--check") == 2
    assert command(monkeypatch, script, *given) == 0
    assert command(monkeypatch, script, *given, "--check") == 0
    now = reading(out, workflow)
    assert all(now[n] != before[n] for n in now)


@pytest.mark.parametrize("damage", ["missing", "stale", "elsewhere", "file"])
def test_a_check_sees_an_older_name_that_does_not_lead_to_the_study(
    root, monkeypatch, damage
):
    out, given = root / "out", arguments(root)
    script = SCRIPT["weekly"]
    assert command(monkeypatch, script, *given) == 0
    assert command(monkeypatch, script, *given, "--check") == 0
    path = out / WEEKLY_FILES[1]
    content, target = path.read_bytes(), path.resolve()
    path.unlink()
    if damage == "stale":  # right today, and not after the next run
        path.symlink_to(os.path.relpath(target, out.resolve()))
    elif damage == "elsewhere":
        path.symlink_to(WEEKLY_FILES[0])
    elif damage == "file":
        path.write_bytes(content)
    assert command(monkeypatch, script, *given, "--check") == 2
    assert command(monkeypatch, script, *given) == 0
    assert command(monkeypatch, script, *given, "--check") == 0


# The switch by itself, without a study: a name can be in any of these states.
FILES = ("a.csv", "b.csv", "c.csv")


def new_attempt(out: Path, text: str, **more) -> publication.Attempt:
    root = out / "gps" / "v1"
    outside = publication.Outside({out / n: f"older/{n}" for n in FILES}, out / "aside")
    given = {"names": ("older", "run.json"), "keep": 2, "outside": outside, **more}
    attempt = publication.Attempt(root, {}, **given)
    (attempt.folder / "older").mkdir()
    for name in FILES:
        (attempt.folder / "older" / name).write_text(f"{text} {name}")
    (attempt.folder / "run.json").write_text(text)
    attempt.discard_parts()
    return attempt


def lay_out(out: Path, kind: str) -> None:
    out.mkdir(parents=True)
    if kind in ("linked", "mixed", "straight", "swapped"):
        new_attempt(out, "first").publish()
    if kind == "files":
        for name in FILES:
            (out / name).write_text(f"own {name}")
    elif kind == "links":
        (out / "elsewhere").mkdir()
        for name in FILES:
            (out / "elsewhere" / name).write_text(f"their {name}")
        (out / FILES[0]).symlink_to(f"elsewhere/{FILES[0]}")
        (out / FILES[1]).symlink_to(out / "elsewhere" / FILES[1])
        (out / FILES[2]).symlink_to("nowhere")
    elif kind == "mixed":  # a file, a right link and nothing
        (out / FILES[0]).unlink()
        (out / FILES[0]).write_text("own")
        (out / FILES[2]).unlink()
    elif kind == "straight":  # into one generation
        for name in FILES[:2]:
            place = (out / name).resolve()
            (out / name).unlink()
            (out / name).symlink_to(os.path.relpath(place, out.resolve()))
    elif kind == "swapped":
        (out / FILES[0]).unlink()
        (out / FILES[0]).symlink_to(f"gps/v1/older/{FILES[1]}")
    elif kind == "folder":
        (out / FILES[0]).mkdir()
        (out / FILES[0] / "part").write_text("own")


LAYOUTS = (
    "clean",
    "files",
    "links",
    "linked",
    "mixed",
    "straight",
    "swapped",
    "folder",
)


def shown(out: Path) -> dict[str, str | None]:
    return {
        n: None
        if not (out / n).exists()
        else (out / n / "part").read_text()
        if (out / n).is_dir()
        else (out / n).read_text()
        for n in FILES
    }


def as_laid(out: Path) -> dict:
    """Everything but the attempts, and folders that are empty."""
    held = everything(out)
    return {k: v for k, v in held.items() if "attempts" not in k and v != (None, None)}


class Steps(Watch):
    """Looks at every older name around each change; None where nothing is."""

    def look(self):
        self.seen.append(shown(self.root))


def new(text="new") -> dict[str, str]:
    return {n: f"{text} {n}" for n in FILES}


def fits(before: dict, now: dict) -> bool:
    """A name that could be read shows the same; another one may show anything."""
    return all(v is None or now[n] == v for n, v in before.items())


def assert_settled(out: Path, text="new") -> None:
    assert shown(out) == new(text)
    for name in FILES:
        assert os.readlink(out / name) == f"gps/v1/older/{name}"
    root = out / "gps" / "v1"
    current = os.readlink(root / "published")
    assert not (root / "published" / ".outside").exists()
    assert not list((root / "generations").glob(".*")) and not list(out.glob(".*"))
    assert current.startswith("generations/2")


def kept(out: Path) -> dict[str, str]:
    return {
        p.name: (p / "part" if p.is_dir() else p).read_text()
        for p in sorted((out / "aside").glob("*/*"))
        if p.exists()
    }


OWN = {
    "files": {n: f"own {n}" for n in FILES},
    "links": {n: f"their {n}" for n in FILES[:2]},
    "mixed": {FILES[0]: "own"},
    "folder": {FILES[0]: "own"},
}


@pytest.mark.parametrize("undone", [True, False], ids=["interrupted", "killed"])
@pytest.mark.parametrize("kind", LAYOUTS)
def test_stopped_anywhere_every_name_shows_what_it_did(
    tmp_path, monkeypatch, kind, undone
):
    lay_out(tmp_path / "count", kind)
    before = shown(tmp_path / "count")
    attempt = new_attempt(tmp_path / "count", "new")
    with monkeypatch.context() as patch:
        watch = Steps(tmp_path / "count", patch)
        attempt.publish()
    assert_settled(tmp_path / "count")
    assert kept(tmp_path / "count") == OWN.get(kind, {})
    # One moment: before it each name shows its own, after it all show the new.
    switched = watch.seen.index(new())
    assert all(fits(before, seen) for seen in watch.seen[:switched])
    assert all(seen == new() for seen in watch.seen[switched:])
    for step in range(1, watch.n + 1):
        out = tmp_path / str(step)
        lay_out(out, kind)
        laid = as_laid(out)
        attempt = new_attempt(out, "new")
        with monkeypatch.context() as patch:
            if not undone:  # nothing runs any more in a process that was killed
                patch.setattr(publication.Attempt, "_undo", lambda *_: None)
            stopped = Steps(out, patch)
            stopped.stop_at = step
            with pytest.raises(KeyboardInterrupt):
                attempt.publish()
        now = shown(out)
        if attempt.published:
            assert now == new()
        elif undone:
            assert as_laid(out) == laid and attempt.problems == [], step
        else:  # killed before the one moment, or just after it
            assert fits(before, now) or now == new(), (step, now)
        # The next run goes on from there, whatever it finds.
        with monkeypatch.context() as patch:
            retry = Steps(out, patch)
            new_attempt(out, "next").publish()
        at = retry.seen.index(new("next"))
        assert all(fits(now, seen) for seen in retry.seen[:at]), step
        assert_settled(out, "next")
        assert kept(out) == OWN.get(kind, {}), step


@pytest.mark.parametrize("kind", ["files", "mixed", "folder"])
def test_a_refusal_at_the_last_moment_changes_no_name(tmp_path, kind):
    lay_out(tmp_path / "out", kind)
    laid = as_laid(tmp_path / "out")

    class Deciding:
        def __enter__(self):
            raise MemoryBreachError("above the limit")

        def __exit__(self, *_):
            pass

    with pytest.raises(MemoryBreachError):
        new_attempt(tmp_path / "out", "new").publish(Deciding)
    assert as_laid(tmp_path / "out") == laid


def test_a_failed_way_back_still_shows_every_file(tmp_path, monkeypatch):
    out = tmp_path / "out"
    lay_out(out, "files")
    before, real = shown(out), os.replace
    attempt = new_attempt(out, "new", switch=refusing("published"))
    with monkeypatch.context() as patch:

        def broken(source, target, **kwargs):
            if Path(source).parent.parent.name == "aside":
                raise OSError("disk")
            return real(source, target, **kwargs)

        patch.setattr(os, "replace", broken)
        with pytest.raises(OSError, match="disk"):
            attempt.publish()
    assert attempt.problems and shown(out) == before
    new_attempt(out, "new").publish()
    assert_settled(out)
    assert kept(out) == OWN["files"]


def refusing(name):
    def switch(link, target):
        if link.name == name:
            raise OSError("disk")
        publication.point(link, target)

    return switch


def test_a_folder_that_cannot_be_exchanged_is_refused_first(tmp_path, monkeypatch):
    out = tmp_path / "out"
    lay_out(out, "folder")
    laid = as_laid(out)

    def unsupported(*_):
        raise OSError(publication.errno.ENOTSUP, "no")

    with monkeypatch.context() as patch:
        patch.setattr(publication, "exchange", unsupported)
        watch = Steps(out, patch)
        with pytest.raises(publication.UnsafeMigrationError):
            new_attempt(out, "new").publish()
        assert {repr(s) for s in watch.seen} <= {repr(shown(out))}
    assert as_laid(out) == laid and not (out / "aside").exists()


def test_names_that_cannot_be_led_are_a_mistake(tmp_path):
    root, aside = tmp_path / "gps", tmp_path / "aside"
    for links in (
        {tmp_path / "x" / "a": "older/a", tmp_path / "a": "older/a"},
        {tmp_path / "x" / "a": "older/a"},
    ):
        with pytest.raises(ValueError, match="outside the results"):
            outside = publication.Outside(links, aside)
            publication.Attempt(root, {}, names=("a",), keep=1, outside=outside)
    attempt = new_attempt(tmp_path / "out", "new")
    (attempt.folder / "older" / FILES[1]).unlink()
    with pytest.raises(RuntimeError, match="complete result"):
        attempt.publish()
    assert not (tmp_path / "out" / FILES[0]).exists()


@BOTH
@pytest.mark.parametrize("stage", ["preparing", "deciding", "switched"])
def test_a_command_stopped_on_its_way_shows_one_study(
    root, monkeypatch, workflow, stage
):
    """A published study with other settings, and one name that is a file again."""
    out, names = root / "out", OLDER[workflow]
    script, given = SCRIPT[workflow], arguments(root, workflow)
    assert command(monkeypatch, script, *given) == 0
    (out / names[0]).unlink()
    (out / names[0]).write_bytes(b"someone's own")
    before = reading(out, workflow)
    assert command(monkeypatch, script, *given, "--check") == 2
    settings = made.profile_of(workflow, reference={"min_daily_supported_ms": 1})
    study = made.study_of(root, workflow)

    def stop(*_, **__):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if stage == "preparing":
            patch.setattr(publication.Attempt, "_link_outside", stop)
        elif stage == "deciding":
            patch.setattr(MemoryGuard, "deciding", stop)
        else:
            patch.setattr(publication.Attempt, "_clean", stop)
        with pytest.raises(KeyboardInterrupt):
            run_gps_study(study, settings, older_links=True)
    if stage == "switched":
        assert check_study(study, settings)["older_names"] == list(names)
    else:
        assert reading(out, workflow) == before
    done = run_gps_study(study, settings)  # the names are known to belong to it
    assert check_study(study, settings)["attempt"] == done["attempt"]
    assert done["older_names"] == list(names)
    (own,) = (out / "before_gps_observed").glob("*/*")
    assert own.name == names[0] and own.read_bytes() == b"someone's own"


def test_a_study_made_in_python_leaves_the_older_names_alone(root, monkeypatch):
    out = root / "out"
    before = seeded(out)
    study, settings = made.study_of(root), made.profile_of()
    done = run_gps_study(study, settings)
    assert done["published"] and done["older_names"] == [] and reading(out) == before
    assert check_study(study, settings)["published"]
    script, given = SCRIPT["weekly"], arguments(root)
    assert command(monkeypatch, script, *given, "--check") == 0
    assert command(monkeypatch, script, *given) == 0
    # Once they lead to the study, a run in Python takes them along.
    other = made.profile_of(reference={"min_daily_supported_ms": 1})
    done = run_gps_study(study, other)
    assert done["older_names"] == list(WEEKLY_FILES)
    assert check_study(study, other)["attempt"] == done["attempt"]
    # A check that finds a stand-in in place says so.
    folder = Path(done["root"])
    (folder / "published").unlink()
    (folder / "published").symlink_to(
        next(
            f"generations/{p.name}"
            for p in (folder / "generations").iterdir()
            if p.name != done["attempt"]
        )
    )
    with pytest.raises(RuntimeError, match="other settings"):
        check_study(study, other)


# 5. The plan of a published study -----------------------------------------------------


def declared(start="2025-01-01", end="2026-01-01", people=made.PEOPLE) -> pd.DataFrame:
    """One interval of each source; an end that is None is not declared."""
    return pd.DataFrame(
        {
            "participant_id": list(people),
            "source_participant_id": [made.PEOPLE[p] for p in people],
            "source_start_ms": [None if start is None else made.ms(start)]
            * len(people),
            "source_end_ms": [None if end is None else made.ms(end)] * len(people),
            "boundary_source": "declared",
        }
    )


@BOTH
def test_a_check_sees_declared_sources(root, workflow):
    settings = made.profile_of(workflow)
    plain = made.study_of(root, workflow)
    first = run_gps_study(plain, settings)
    folder = Path(first["root"])
    before = everything(folder)
    values = study_tables(folder)
    study = made.study_of(root, workflow, source_intervals=declared())
    with watched(root) as opened, pytest.raises(RuntimeError, match="source"):
        check_study(study, settings)
    assert not opened and everything(folder) == before
    second = run_gps_study(study, settings)
    assert second["stages"]["evidence"] == {"reused": second["n_episodes"]}
    assert second["stages"]["shared"] == {"reused": second["n_episodes"]}
    assert second["raw_access"]["gps_files_opened"] == 0
    assert second["older"] == first["older"]  # no value of a feature changed
    assert check_study(study, settings)["attempt"] == second["attempt"]
    with pytest.raises(RuntimeError, match="source"):
        check_study(plain, settings)
    now = study_tables(second["root"])["common_window"]
    was = values["common_window"]
    known = [c for c in now if "available" in c]
    changed = (now[known].notna() & was[known].isna()).any(axis=1).sum()
    assert changed > 0


@BOTH
def test_unknown_one_sided_and_known_sources_are_three_things(root, workflow):
    settings = made.profile_of(workflow)

    def study(table):
        return made.study_of(root, workflow, source_intervals=table)

    kinds = {
        "unknown": None,
        "from": declared(end=None),
        "to": declared(start=None),
        "both": declared(),
        "some": declared(people=["syn-a", "syn-b"]),
        "evidence": declared().assign(boundary_source="another record"),
    }
    for name, table in kinds.items():
        done = run_gps_study(study(table), settings)
        for other, given in kinds.items():
            if other == name:
                assert check_study(study(given), settings)["attempt"] == done["attempt"]
            else:
                with pytest.raises(RuntimeError, match="declared sources"):
                    check_study(study(given), settings)


@BOTH
def test_the_order_and_format_of_a_table_change_nothing(root, workflow):
    settings = made.profile_of(workflow)
    first = made.study_of(root, workflow, source_intervals=declared())
    done = run_gps_study(first, settings)
    turned = declared().iloc[::-1]
    turned.to_csv(root / "sources.csv", index=False)
    turned.to_parquet(root / "sources.parquet", index=False)
    if workflow == "weekly":
        days = pd.read_parquet(root / "days.parquet").iloc[::-1]
        scores = pd.read_csv(root / "assessments.csv").iloc[::-1]
        days.to_csv(root / "turned.csv", index=False)
        scores.to_parquet(root / "turned.parquet", index=False)
        own = {
            "requests": root / "turned.csv",
            "assessments": root / "turned.parquet",
        }
    else:
        # Of two rows for a date the first counts, so these keep their order.
        ema = pd.read_csv(root / "ema.csv")
        ema.to_parquet(root / "turned.parquet", index=False)
        people = made.participant_map().iloc[::-1]
        own = {"requests": root / "turned.parquet", "participants": people}
    for kind in ("csv", "parquet"):
        other = made.study_of(
            root, workflow, source_intervals=root / f"sources.{kind}", **own
        )
        assert check_study(other, settings)["attempt"] == done["attempt"]


@BOTH
def test_a_check_sees_every_part_of_the_plan(root, workflow):
    settings = made.profile_of(workflow)
    study = made.study_of(root, workflow)
    done = run_gps_study(study, settings)
    path = root / "periods.csv"
    rows = [(p, s, "2025-01-01", "2026-01-31") for p, s in made.PEOPLE.items()]
    names = ["participant_id", "mindlamp_uid", "period_start", "period_end"]
    pd.DataFrame(rows, columns=names).to_csv(path, index=False)
    longer = {"periods": path} | ({"participants": None} if workflow == "daily" else {})
    if workflow == "weekly":
        days = pd.read_parquet(root / "days.parquet")
        fewer = {"requests": days.drop(index=3)}
    else:
        fewer = {"requests": made.ema().query("date != '2025-11-01'")}
        assert len(fewer["requests"]) < len(made.ema())
    for changes, match in (
        ({"name": "another study"}, "study"),
        (longer, "periods, links of windows"),
        (fewer, "requested days"),
    ):
        with watched(root) as opened, pytest.raises(RuntimeError, match=match):
            check_study(made.study_of(root, workflow, **changes), settings)
        assert not opened
    # A manifest without this evidence proves nothing, and can still be read.
    manifest = Path(done["root"]) / "run.json"
    whole = json.loads(manifest.read_text())
    for name in ("plan", "older_names"):
        manifest.write_text(json.dumps({k: v for k, v in whole.items() if k != name}))
        with pytest.raises(RuntimeError, match="did not record"):
            check_study(study, settings)
        assert study_tables(done["root"])["status"].shape[0] == done["n_episodes"]
    again = run_gps_study(study, settings)
    assert again["raw_access"]["total"] == 0
    assert check_study(study, settings)["attempt"] == again["attempt"]


# 6. Bounds of a requested day ---------------------------------------------------------


@pytest.mark.parametrize("name", ["start_ms", "end_ms", "window_day"])
@pytest.mark.parametrize("by", [0.5, -0.5])
@pytest.mark.parametrize("kind", ["frame", "csv", "parquet"])
def test_a_bound_with_a_fraction_is_refused(root, name, by, kind):
    days = pd.read_parquet(root / "days.parquet")
    column = days[name].astype(np.float64)
    column[3] += by
    # Truncation goes towards zero, so half of these came out as a valid number.
    study = made.study_of(
        root, requests=saved(root, days.assign(**{name: column}), kind)
    )
    with (
        watched(root) as opened,
        pytest.raises(StudyInputError, match=f"{name}.*row 4"),
    ):
        run_gps_study(study, made.profile_of())
    assert not opened


def saved(root, table, kind):
    if kind == "frame":
        return table
    path = root / f"changed.{kind}"
    if kind == "csv":
        table.to_csv(path, index=False)
    else:
        table.to_parquet(path, index=False)
    return path


def with_cell(days, name, value) -> pd.DataFrame:
    column = days[name].astype(object)
    column[3] = value
    return days.assign(**{name: column})


@pytest.mark.parametrize("name", ["start_ms", "end_ms", "window_day"])
@pytest.mark.parametrize(
    "bad",
    [
        *(True, np.bool_(False), None, np.nan, np.inf, -np.inf, 2**63, -(2**70)),
        *(10**400, 1e300, "1e999999999", "", " ", "nan", "inf", "true", "1_0"),
        *(
            "0x10",
            "12:00",
            "٣",
            Decimal("0.5"),
            Decimal("NaN"),
            "1e99999999999999999999",
        ),
        *(pd.Timestamp("2025-03-04"), b"1"),
    ],
    ids=lambda v: f"{type(v).__name__}-{str(v)[:12]}",
)
def test_what_is_no_whole_number_is_refused(root, name, bad):
    scores = pd.read_csv(root / "assessments.csv")
    days = pd.read_parquet(root / "days.parquet")
    with pytest.raises(StudyInputError, match=f"{name}.*row 4"):
        weekly_requests(with_cell(days, name, bad), scores)


@pytest.mark.parametrize("name", ["start_ms", "end_ms", "window_day"])
def test_a_fraction_that_a_double_cannot_hold_is_refused(root, name):
    scores = pd.read_csv(root / "assessments.csv")
    days = pd.read_parquet(root / "days.parquet")
    exact = str(days[name][3])
    for tail in (".0000000000000000000000001", ".5"):
        table = with_cell(days, name, exact + tail)
        for kind in ("frame", "csv"):
            given = saved(root, table, kind)
            with pytest.raises(StudyInputError, match=f"{name}.*row 4"):
                weekly_requests(given, scores)


def test_every_exact_whole_number_is_taken(root):
    scores = pd.read_csv(root / "assessments.csv")
    days = pd.read_parquet(root / "days.parquet")
    names = ["window_day", "start_ms", "end_ms"]
    plain = weekly_requests(days, scores)
    assert set(plain.days["window_day"]) == set(range(-6, 1))
    for make in (
        lambda c: c.astype(np.float64),
        lambda c: c.astype("Int64"),
        lambda c: c.astype(str),
        lambda c: c.astype(str) + ".0",
        lambda c: " " + c.astype(str) + " ",
        lambda c: c.map(lambda v: f"{Decimal(int(v)):E}"),
        lambda c: c.map(lambda v: Decimal(int(v))),
        lambda c: c.map(int).astype(object),
    ):
        table = days.assign(**{n: make(days[n]) for n in names})
        for kind in ("frame", "csv"):
            found = weekly_requests(saved(root, table, kind), scores)
            pd.testing.assert_frame_equal(found.days, plain.days)
    for kind in ("csv", "parquet"):
        table = days.assign(**{n: days[n].astype(np.float64) for n in names})
        found = weekly_requests(saved(root, table, kind), scores)
        pd.testing.assert_frame_equal(found.days, plain.days)
