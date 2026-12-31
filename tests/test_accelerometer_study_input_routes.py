"""One answer from the study runner and the standalone episode runner.

Every case goes through both public routes. Synthetic data only.
"""

import json
import re
import warnings
from datetime import date

import pandas as pd
import pytest
from test_accelerometer_study_inputs import (
    HOUR,
    PEOPLE,
    S,
    close_files,
    episodes_of,
    intervals_for,
    links_of,
    local_profile,
    recording,
    same,
    save,
    standalone,
    study,
    tables_of,
)

from cortex2_engine.accelerometer.study import (
    AccStudyProfile,
    load_accelerometer_study,
    run_accelerometer_study,
    run_episode,
    study_episodes,
)
from cortex2_engine.accelerometer.study import inputs as inputs_module
from cortex2_engine.accelerometer.study import study as study_module
from cortex2_engine.accelerometer.study.episode import AccEpisodeRunner
from cortex2_engine.accelerometer.study.tables import AccProductStore
from cortex2_engine.accelerometer.study.windows import load_supplied_windows
from cortex2_engine.canonical.episodes import make_episode_id
from cortex2_engine.io.study_links import EpisodeIndex, plan_fingerprint
from cortex2_engine.io.study_tables import StudyInputError, StudyInputWarning

pytestmark = pytest.mark.filterwarnings(
    "ignore::cortex2_engine.io.study_tables.StudyInputWarning"
)
TWICE = [
    ("001", "U1", "2025-03-08", "2025-03-08"),
    ("001", "U1", "2025-03-20", "2025-03-20"),
]
NAMED = {"enrollment_id": ["first", "second"]}
KEYWORD = {"analysis_windows": "supplied_windows"}


def window(**columns):
    base = {"window_id": ["w"], "start_ms": [S + HOUR], "end_ms": [S + 4 * HOUR]}
    return pd.DataFrame({**base, **columns})


def boundary(**columns):
    return pd.DataFrame({"source_end_ms": [S + 5 * HOUR], **columns})


class Routes:
    """One study, run whole and by episode, with the same tables."""

    def __init__(self, root, monkeypatch, **options):
        self.root, self.patch, self.options = root, monkeypatch, options
        self.episodes = episodes_of(study(root, **options))
        self.ids = self.episodes["episode_id"].tolist()
        self.n = 0

    def study(self, only=None, **tables):
        self.n += 1
        extra = {
            k: save(v, self.root, f"{k}{self.n}", "parquet") for k, v in tables.items()
        }
        return run_accelerometer_study(
            study(self.root, extra=extra, **self.options), episodes=only
        )

    def direct(self, i=0, *, part=None, all_episodes=None, **tables):
        self.n += 1
        reader = standalone(self.root, self.episodes if part is None else part)
        return run_episode(
            reader,
            self.ids[i],
            local_profile(),
            self.root / f"direct{self.n}",
            **({} if all_episodes is None else {"all_episodes": all_episodes}),
            **{KEYWORD.get(k, k): v for k, v in tables.items()},
        )

    def refused(self, text, **tables):
        """Both routes fail with the same words before a sensor file is seen."""
        said = []
        for route in (self.study, self.direct):
            with self.patch.context() as patch:
                if route == self.study:
                    close_files(patch)
                else:
                    reader = standalone(self.root, self.episodes)
                    patch.setattr(type(reader.adapter), "iter_canonical", None)
                    patch.setattr(type(reader.adapter), "source_records", None)
                with pytest.raises(StudyInputError, match=text) as error:
                    route(**tables)
            said.append(str(error.value))
        assert said[0] == said[1]
        for private in (*self.ids, "U1", "first", "second", str(self.root)):
            assert private not in said[0]

    def agree(self, out, got, i=0):
        """The same feature, quality and link tables for one episode."""
        for name, table in got.tables.items():
            want = tables_of(out)[name]
            want = want[want["episode_id"] == self.ids[i]].reset_index(drop=True)
            pd.testing.assert_frame_equal(
                table.astype(object), want.astype(object), check_exact=True
            )
        for name, table in got.links.items():
            want = links_of(out)[name]
            want = want[want["episode_id"] == self.ids[i]].reset_index(drop=True)
            a, b = (
                t.astype(object).where(t.notna(), None).to_dict("records")
                for t in (table, want)
            )
            assert a == b


@pytest.fixture
def twice(tmp_path, monkeypatch):
    return Routes(tmp_path, monkeypatch, people=TWICE, columns=NAMED)


@pytest.fixture
def two(tmp_path, monkeypatch):
    return Routes(tmp_path, monkeypatch)


# 1: enrollment --------------------------------------------------------------------


def test_an_enrollment_links_alike_on_both_routes(twice):
    claim = {"participant_id": ["001"], "enrollment_id": ["first"]}
    tables = {
        "analysis_windows": window(**claim),
        "source_intervals": boundary(**claim),
    }
    out, got = twice.study(**tables), twice.direct(**tables)
    twice.agree(out, got)
    link = got.links["windows"].iloc[0]
    assert (link["episode_id"], link["enrollment_id"]) == (twice.ids[0], "first")
    assert link["linked_by"] == "enrollment_id"
    row = got.links["episodes"].iloc[0]
    assert row["enrollment_id"] == "first" and row["study_end_given"] == "2025-03-08"
    assert row["boundary_linked_by"] == "enrollment_id"
    assert got.tables["quality_study"]["source_available_ms"].tolist() == [5 * HOUR]


@pytest.mark.parametrize("make", [window, boundary])
def test_a_false_enrollment_claim_fails_on_both_routes(twice, make):
    name = "analysis_windows" if make is window else "source_intervals"
    bad = make(episode_id=[twice.ids[0]], enrollment_id=["second"])
    twice.refused("contradicts its episode", **{name: bad})
    good = make(episode_id=[twice.ids[0]], enrollment_id=["first"])
    twice.agree(twice.study(**{name: good}), twice.direct(**{name: good}))


def test_a_claim_that_nothing_confirms_is_refused(tmp_path, monkeypatch):
    routes = Routes(tmp_path, monkeypatch, people=TWICE)  # no enrollment is known
    row = window(episode_id=[routes.ids[0]], enrollment_id=["first"])
    routes.refused("do not confirm", analysis_windows=row)
    plain = window(episode_id=[routes.ids[0]])
    assert len(routes.direct(analysis_windows=plain).links["windows"]) == 1
    # Episodes made elsewhere, without a claim: as before.
    old = routes.episodes.iloc[:, : routes.episodes.columns.get_loc("enrollment_id")]
    assert len(routes.direct(part=old, analysis_windows=plain).links["windows"]) == 1
    with pytest.raises(StudyInputError, match="do not confirm"):
        routes.direct(part=old, analysis_windows=row)


def test_a_derived_enrollment_is_the_same_on_both_routes(two):
    ids = two.episodes["enrollment_id"]
    assert ids.str.startswith("enr_").all()
    table = window(enrollment_id=[ids[0]])
    two.agree(two.study(analysis_windows=table), two.direct(analysis_windows=table))


# 2: uniqueness --------------------------------------------------------------------


@pytest.mark.parametrize("make", [window, boundary])
def test_two_partial_readers_cannot_both_take_a_row(twice, make):
    name = "analysis_windows" if make is window else "source_intervals"
    for owner in ({"participant_id": ["001"]}, {"source_participant_id": ["U1"]}):
        for i in (0, 1):
            with pytest.raises(StudyInputError, match="other episodes are not known"):
                twice.direct(i, part=twice.episodes.iloc[[i]], **{name: make(**owner)})
        twice.refused("fits several episodes", **{name: make(**owner)})
        # With the whole study, a part is as ambiguous as the study.
        with pytest.raises(StudyInputError, match="fits several episodes"):
            twice.direct(
                part=twice.episodes.iloc[[0]],
                all_episodes=twice.episodes,
                **{name: make(**owner)},
            )


def test_a_part_of_a_study_with_its_whole_context(twice, two):
    part = two.episodes.iloc[[0]]
    table = window(participant_id=["001"])
    whole = two.study(analysis_windows=table)
    two.agree(whole, two.direct(analysis_windows=table))
    got = two.direct(part=part, all_episodes=two.episodes, analysis_windows=table)
    two.agree(whole, got)
    # An explicit episode needs no context; outside windows keep their flag.
    far = window(episode_id=[two.ids[0]], start_ms=[S - 9 * HOUR], end_ms=[S - HOUR])
    link = two.direct(part=part, analysis_windows=far).links["windows"].iloc[0]
    assert link["is_outside_episode"] and link["is_partial"]
    # A part, or other episodes, cannot be passed off as the whole.
    for wrong, text in (
        (part, "part of them"),
        (twice.episodes.iloc[:0], "not the study plan"),
    ):
        with pytest.raises(StudyInputError, match=text):
            two.direct(part=part, all_episodes=wrong, analysis_windows=table)
    # A run of some episodes still knows the others.
    with pytest.raises(StudyInputError, match="fits several"):
        twice.study(only=[twice.ids[0]], analysis_windows=table)


# 3: dates, times and both forms of a bound -------------------------------------------


def periods(tmp_path, end, form, start="2025-03-09", naive="reject", mode="utc"):
    """The bounds of one study period, read from a file or a frame."""
    config = study(
        tmp_path,
        zone="UTC" if mode == "utc" else "America/New_York",
        time={"study_dates": mode, "naive_timestamps": naive},
    )
    frame = pd.DataFrame(
        {
            "participant_id": ["001"],
            "mindlamp_uid": ["U1"],
            "clinical_start": [start],
            "clinical_end": [end],
        }
    )
    source = frame if form == "frame" else tmp_path / save(frame, tmp_path, "p", form)
    row = study_episodes(source, load_accelerometer_study(config)).iloc[0]
    return row["start_utc"].isoformat(), row["end_utc"].isoformat()


@pytest.mark.parametrize("form", ["frame", "csv", "parquet"])
def test_a_date_is_extended_and_a_time_never_moves(tmp_path, form):
    begin, same_day, next_day = (
        "2025-03-08T00:00:00+00:00",
        "2025-03-09T00:00:00+00:00",
        "2025-03-10T00:00:00+00:00",
    )
    first = {"start": "2025-03-08"}
    for end in ("2025-03-09", date(2025, 3, 9)):
        start = {"start": date(2025, 3, 8)} if isinstance(end, date) else first
        assert periods(tmp_path, end, form, **start) == (begin, next_day)
    exact = ["2025-03-09T00:00:00Z", "2025-03-08T19:00:00-05:00"]
    exact.append(pd.Timestamp("2025-03-09", tz="UTC"))
    for end in exact:
        assert periods(tmp_path, end, form, **first) == (begin, same_day)
        with pytest.raises(StudyInputError, match="plain dates"):
            periods(tmp_path, end, form, mode="local_days", **first)
    naive = ["2025-03-09T00:00:00", "2025-03-09 00:00:00"]
    if form != "csv":  # pandas writes midnight to CSV as a date
        naive.append(pd.Timestamp("2025-03-09"))
    for end in naive:
        with pytest.raises(StudyInputError, match="no offset"):
            periods(tmp_path, end, form, **first)
        with pytest.warns(StudyInputWarning, match="1 times .* not as dates"):
            read = periods(tmp_path, end, form, naive="utc", **first)
        assert read == (begin, same_day)
        with pytest.raises(StudyInputError, match="plain dates"):
            periods(tmp_path, end, form, naive="utc", mode="local_days", **first)


def test_local_days_keep_their_real_length(tmp_path):
    for day, hours in (("2025-03-08", 23), ("2025-11-01", 25), ("2025-06-01", 24)):
        start, end = periods(tmp_path, day, "csv", start=day, mode="local_days")
        assert pd.Timestamp(end) - pd.Timestamp(start) == pd.Timedelta(hours=hours)


def test_episode_bounds_that_disagree_are_refused(two):
    for side in ("start", "end"):
        for shift in (-1, 1):
            wrong = two.episodes.copy()
            wrong[f"{side}_utc"] += pd.Timedelta(milliseconds=shift)
            with pytest.raises(StudyInputError, match="name different times"):
                two.direct(part=wrong)
    zone = two.episodes.copy()
    for side in ("start", "end"):
        zone[f"{side}_utc"] = zone[f"{side}_utc"].dt.tz_convert("America/New_York")
    same(two.direct(part=zone).tables, two.direct().tables)


# 4: boundaries ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows, evidence, known, status, available",
    [
        (None, "no_table", False, "boundary_unknown", None),
        ([(None, None, None)], "row_without_bounds", False, "boundary_unknown", None),
        # The stream's own empty row is used; the complete row lends nothing.
        (
            [("accelerometer", None, None), (None, S, S + 23 * HOUR)],
            "row_without_bounds",
            False,
            "boundary_unknown",
            None,
        ),
        ([(None, S + HOUR, None)], "start_only", True, None, 22 * HOUR),
        ([(None, None, S + 5 * HOUR)], "end_only", True, None, 5 * HOUR),
        (
            [(None, S + HOUR, S + 5 * HOUR)],
            "complete",
            True,
            None,
            4 * HOUR,
        ),
    ],
)
def test_a_boundary_is_known_only_with_a_bound(
    two, rows, evidence, known, status, available
):
    tables = {}
    if rows is not None:
        stream, start, end = zip(*rows, strict=True)
        tables["source_intervals"] = pd.DataFrame(
            {
                "episode_id": two.ids[0],
                "stream": pd.Series(stream, dtype=object),
                "source_start_ms": pd.array(start, "Int64"),
                "source_end_ms": pd.array(end, "Int64"),
                "boundary_source": "log",
                "provenance_file": "log.json",
            }
        )
    out, got = two.study(**tables), two.direct(**tables)
    integrity = got.tables["integrity"].iloc[0]
    assert bool(integrity["boundary_known"]) is known
    two.agree(out, got)
    config = study(
        two.root,
        extra={k: f"{k}1.parquet" for k in tables},
    )
    again = run_accelerometer_study(config, eligibility_only=True)
    assert again["raw_access"]["total"] == 0
    same(tables_of(out), tables_of(again))
    assert status in (None, integrity["boundary_status"])
    assert (integrity["boundary_status"] == "boundary_unknown") is not known
    row = got.tables["quality_study"].iloc[0]
    assert row["observation_state"] == "observed"
    if available is None:
        assert pd.isna(row["source_available_ms"])
        assert got.tables["quality_hour"]["source_available_ms"].isna().all()
    else:
        assert row["source_available_ms"] == available
    link = got.links["episodes"].iloc[0]
    assert (link["boundary_evidence"], link["boundary_known"]) == (evidence, known)
    if rows is not None:
        assert link["boundary_provenance"] == "log.json"
        notes = out["study_inputs"]["source_intervals"]
        assert notes["without_bounds"] == sum(r[1:] == (None, None) for r in rows)


# 5: one participant per enrollment ---------------------------------------------------


def test_two_participants_cannot_share_an_enrollment(tmp_path, monkeypatch):
    people = [PEOPLE[0], ("1", "U2", "2025-03-20", "2025-03-20")]
    config = study(tmp_path, people=people, columns={"enrollment_id": "x"})
    made = episodes_of(study(tmp_path / "ok", people=people))
    shared = made.drop(columns="study_plan", errors="ignore").assign(enrollment_id="x")
    reader = standalone(tmp_path, shared)
    close_files(monkeypatch)
    with pytest.raises(StudyInputError, match="two participants"):
        run_accelerometer_study(config)
    with pytest.raises(StudyInputError, match="two participants"):
        run_episode(reader, made["episode_id"][0], local_profile(), tmp_path / "d")


def test_one_enrollment_may_have_several_episodes(tmp_path, monkeypatch):
    routes = Routes(tmp_path, monkeypatch, people=TWICE, columns={"enrollment_id": "x"})
    routes.agree(routes.study(), routes.direct())
    row = window(participant_id=["001"], enrollment_id=["x"])
    routes.refused("fits several", analysis_windows=row)
    people = [(p, f"V{i}", *PEOPLE[0][2:]) for i, p in enumerate(("001", "1", "NA"))]
    ids = {"enrollment_id": ["001", "1", "NA"]}
    config = study(tmp_path / "three", people=people, columns=ids)
    three = study_episodes(
        config.parent / "windows.csv", load_accelerometer_study(config)
    )
    assert three["participant_id"].tolist() == three["enrollment_id"].tolist()


# 6: metadata --------------------------------------------------------------------------


def test_a_loaded_window_table_can_be_given_again(two):
    raw = window(
        participant_id=["001"],
        min_eligible_days=[2.0],
        note=["é 日本"],
        gap=pd.Series([None], dtype=object),
        metadata=['{"mine": 1}'],
        linked_by=["me"],
    )
    paths = [two.root / save(raw, two.root, "w", f) for f in ("csv", "parquet")]
    loaded = load_supplied_windows(raw)
    pd.testing.assert_frame_equal(load_supplied_windows(loaded), loaded)
    forms = [raw, *paths, loaded, *(load_supplied_windows(p) for p in paths)]
    expected = {
        "note": "é 日本",
        "gap": None,
        "metadata": '{"mine": 1}',
        "linked_by": "me",
    }
    first = two.direct(analysis_windows=window(participant_id=["001"]))
    for form in forms:
        with pytest.warns(StudyInputWarning, match="min_eligible_days"):
            got = two.direct(analysis_windows=form)
        link = got.links["windows"].iloc[0]
        assert json.loads(link["metadata"]) == expected
        assert link["min_eligible_days"] == 2
        assert link["requested_end_ms"] == S + 4 * HOUR
        same(got.tables, first.tables)
    # A loaded table is checked again.
    for change, text in (
        ({"end_ms": S}, "does not end after"),
        ({"episode_id": two.ids[1]}, "contradicts"),
        ({"end_utc": "2025-03-09T00:00:00Z"}, "name different times"),
    ):
        with pytest.raises(StudyInputError, match=text):
            two.direct(analysis_windows=loaded.assign(**change))


# 7: requested episodes ------------------------------------------------------------------


def reached(*args, **kwargs):
    raise AssertionError("The runner was built for a request that cannot be met.")


@pytest.mark.parametrize("only", [False, True])
@pytest.mark.parametrize("with_valid", [False, True])
def test_an_unknown_episode_stops_before_the_inventory(two, only, with_valid):
    before = two.study()
    pointer = (two.root / "out/accelerometer_observed/four_measure/published").resolve()
    asked = ["nobody", *two.ids[:1]] if with_valid else ["nobody"]
    with two.patch.context() as patch:
        close_files(patch)
        patch.setattr(study_module.AccStudyRun, "_inventory", None)
        patch.setattr(study_module.AccStudyRun, "__init__", reached)
        with pytest.raises(KeyError, match="1 requested episodes") as error:
            run_accelerometer_study(
                study(two.root), episodes=asked, eligibility_only=only
            )
    assert isinstance(error.value, StudyInputError)
    assert "nobody" not in str(error.value)
    now = (two.root / "out/accelerometer_observed/four_measure/published").resolve()
    assert now == pointer and pointer.exists() and before["published"]


def test_a_valid_subset_reads_the_study_tables_once(two):
    calls = []
    original = study_module.load_inputs

    def counted(loaded):
        calls.append(1)
        return original(loaded)

    two.patch.setattr(study_module, "load_inputs", counted)
    out = two.study(only=two.ids[:1], analysis_windows=window(participant_id=["001"]))
    assert calls == [1] and out["n_raw_reads"] == 1 and not out["published"]


# 8: scope --------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [window, boundary])
@pytest.mark.parametrize("column", ["study_id", "source_platform"])
def test_other_studies_and_platforms_are_not_a_broken_table(two, make, column):
    name = "analysis_windows" if make is window else "source_intervals"
    foreign = make(episode_id=["x"], participant_id=["001"], **{column: ["other"]})
    out, got = two.study(**{name: foreign}), two.direct(**{name: foreign})
    two.agree(out, got)
    notes = out["study_inputs"][name]
    assert notes["state"] == "out_of_scope_only"
    assert (notes["matched"], notes["other_study_or_platform"]) == (0, 1)
    assert not got.tables["integrity"]["boundary_known"].any()
    assert got.links["windows"].empty
    good = make(episode_id=[two.ids[0]], participant_id=["001"])
    out = two.study(**{name: pd.concat([foreign, good])})
    assert out["study_inputs"][name]["matched"] == 1
    broken = make(episode_id=["utc-day"], participant_id=["001"])
    two.refused("inventory of UTC days", **{name: pd.concat([foreign, broken])})
    known = foreign.assign(episode_id=two.ids[0])
    two.refused("contradicts its episode", **{name: known})


def test_rows_of_other_streams_only_are_no_error(two):
    table = intervals_for(two.episodes).iloc[:1].assign(source_platform="other")
    out, got = two.study(source_intervals=table), two.direct(source_intervals=table)
    two.agree(out, got)
    notes = out["study_inputs"]["source_intervals"]
    assert (notes["state"], notes["other_streams"]) == ("other_streams_only", 1)
    assert "001" not in json.dumps(out["study_inputs"])


def test_an_all_time_profile_still_runs_alone(two):
    """A reader without any table needs no context."""
    part = two.episodes.iloc[[0]]
    profile = AccStudyProfile.model_validate(local_profile().model_dump())
    got = run_episode(standalone(two.root, part), two.ids[0], profile, two.root / "p")
    same(got.tables, two.direct().tables)


# Completeness: what shows that a list of episodes is the whole study ---------------------


def plan(routes, rows=None, form="frame"):
    """``study_episodes`` for some rows of the configured periods."""
    loaded = load_accelerometer_study(study(routes.root, **routes.options))
    periods = pd.read_csv(routes.root / "windows.csv", dtype=str)
    periods = periods if rows is None else periods.iloc[rows]
    if form == "file":
        periods = routes.root / save(periods, routes.root, "other_periods", "csv")
    return study_episodes(periods, loaded)


def refused_unread(routes, text, episodes, **options):
    """``run_episode`` fails before the adapter lists or reads anything."""
    reader = standalone(routes.root, episodes)
    episode_id = episodes["episode_id"].iloc[0]
    with routes.patch.context() as patch:
        for name in ("iter_canonical", "source_records", "check_listed"):
            patch.setattr(type(reader.adapter), name, reached)
        with pytest.raises(StudyInputError, match=text) as error:
            run_episode(
                reader, episode_id, local_profile(), routes.root / "no", **options
            )
    assert not (routes.root / "no").exists()
    for private in (*routes.ids, "U1", "first", "second", str(routes.root)):
        assert re.search(rf"\b{re.escape(private)}\b", str(error.value)) is None


@pytest.mark.parametrize("columns", [NAMED, None])
@pytest.mark.parametrize("form", ["frame", "file"])
def test_filtering_before_planning_certifies_nothing(
    tmp_path, monkeypatch, columns, form
):
    routes = Routes(tmp_path, monkeypatch, people=TWICE, columns=columns)
    for i in (0, 1):
        one = plan(routes, [i], form)
        # The same facts as in the whole plan, and its mark.
        pd.testing.assert_frame_equal(
            one, routes.episodes.iloc[[i]].reset_index(drop=True)
        )
        assert one["enrollment_id"].tolist() == [columns and NAMED["enrollment_id"][i]]
        sliced = routes.episodes.iloc[[i]]
        for owner in ({"participant_id": ["001"]}, {"source_participant_id": ["U1"]}):
            for name, table in (
                ("supplied_windows", window(**owner)),
                ("source_intervals", boundary(**owner, source_end_ms=[S + HOUR])),
            ):
                for part in (one, sliced):
                    refused_unread(
                        routes, "other episodes are not known", part, **{name: table}
                    )
                    refused_unread(
                        routes,
                        "fits several episodes",
                        part,
                        all_episodes=routes.episodes,
                        **{name: table},
                    )


def test_no_other_plan_replaces_the_one_of_the_reader(twice):
    tables = {"supplied_windows": window(participant_id=["001"])}
    for i in (0, 1):
        part = twice.episodes.iloc[[i]]
        one = plan(twice, [i])
        bare = one.drop(columns="study_plan")
        marked = bare.assign(study_plan=plan_fingerprint(EpisodeIndex(bare).table))
        assert EpisodeIndex(marked).complete  # consistent in itself, and smaller
        for wrong, text in (
            (one, "part of them, or were changed"),
            (bare, "not the study plan"),
            (marked, "not the study plan"),
            (bare.assign(study_plan=None), "not the study plan"),
        ):
            refused_unread(twice, text, part, all_episodes=wrong, **tables)
            # Also without a table that needs it: the evidence contradicts itself.
            refused_unread(twice, text, part, all_episodes=wrong)
    mixed = pd.concat([twice.episodes.iloc[[0]], marked])
    refused_unread(twice, "different study plans", mixed)
    stale = twice.episodes.assign(enrollment_id=["first", "third"])
    refused_unread(
        twice, "part of them, or were changed", part, all_episodes=stale, **tables
    )
    # A copy of the whole plan that lost its mark is still that plan.
    whole = twice.episodes.drop(columns="study_plan")
    row = window(participant_id=["001"], enrollment_id=["second"])
    got = twice.direct(1, part=part, all_episodes=whole, analysis_windows=row)
    assert got.links["windows"]["linked_by"].tolist() == ["enrollment_id"]


def test_complete_plans_give_the_results_of_the_study(two):
    tables = {
        "analysis_windows": window(participant_id=["001"]),
        "source_intervals": boundary(source_participant_id=["U1"]),
    }
    out = two.study(**tables)
    loaded = load_accelerometer_study(study(two.root))
    plans = [
        plan(two),
        plan(two, [1, 0]),
        study_episodes(two.root / "windows.csv", loaded),
    ]
    assert (
        plans[0]["enrollment_id"].tolist() == plans[1]["enrollment_id"].tolist()[::-1]
    )
    for whole in plans:
        two.agree(out, two.direct(part=whole, **tables))
    # A part that was filtered before planning, with the whole plan beside it.
    part = plan(two, [0])
    two.agree(out, two.direct(part=part, all_episodes=plans[1], **tables))
    pd.testing.assert_frame_equal(part, two.episodes.iloc[:1])


def test_an_explicit_link_needs_no_complete_plan(twice):
    bounds = (S - 4 * HOUR, S + 20 * HOUR)
    theirs = make_episode_id("s", "001", "U1", *bounds)
    pairs = pd.DataFrame(
        {
            "episode_id": [twice.ids[0]],
            "linked_episode_id": [theirs],
            "linked_start_ms": [bounds[0]],
            "linked_end_ms": [bounds[1]],
            "evidence": ["checked by hand"],
        }
    )
    row = boundary(episode_id=[theirs], source_end_ms=[S + HOUR])
    got = twice.direct(part=plan(twice, [0]), source_intervals=row, episode_links=pairs)
    assert got.tables["quality_study"]["source_available_ms"].tolist() == [HOUR]
    assert got.study_inputs["episodes"]["whole_study"] is False


def test_without_the_configured_periods_completeness_is_unknown(tmp_path, monkeypatch):
    routes = Routes(tmp_path, monkeypatch, people=TWICE)
    loaded = load_accelerometer_study(study(tmp_path, people=TWICE))
    periods = pd.read_csv(tmp_path / "windows.csv", dtype=str)
    (tmp_path / "windows.csv").unlink()
    one = study_episodes(periods.iloc[[0]], loaded)
    assert one["episode_id"].tolist() == routes.ids[:1]  # dates are still converted
    assert one[["study_plan", "enrollment_id"]].isna().all(axis=None)
    assert one["enrollment_evidence"].tolist() == ["insufficient_evidence"]
    row = window(participant_id=["001"])
    refused_unread(routes, "other episodes are not known", one, supplied_windows=row)
    named = window(episode_id=[routes.ids[0]])
    assert len(routes.direct(part=one, analysis_windows=named).links["windows"]) == 1
    # No plan contradicts it here, so the caller may state that a list is complete.
    everyone = study_episodes(periods, loaded)
    assert len(everyone) == 2 and everyone["study_plan"].isna().all()
    refused_unread(
        routes, "fits several", one, all_episodes=everyone, supplied_windows=row
    )


def test_periods_that_contradict_the_configured_ones(twice):
    loaded = load_accelerometer_study(study(twice.root, **twice.options))
    periods = pd.read_csv(twice.root / "windows.csv", dtype=str)
    for change in ({"enrollment_id": "second"}, {"participant_id": "002"}):
        with pytest.raises(StudyInputError, match="contradicts the configured"):
            study_episodes(periods.iloc[[0]].assign(**change), loaded)
    # Another period is no part of the plan, and does not make one.
    other = periods.iloc[[0]].assign(clinical_end="2025-03-09", enrollment_id=None)
    episode = study_episodes(other, loaded)
    assert episode["enrollment_id"].tolist() == [None]
    refused_unread(
        twice,
        "other episodes are not known",
        episode,
        supplied_windows=window(participant_id=["001"]),
    )


def test_a_study_run_reads_its_periods_once(two):
    read = []
    original = inputs_module.read_input_table

    def counted(source, what):
        if not isinstance(source, pd.DataFrame):
            read.append(what)
        return original(source, what)

    two.patch.setattr(inputs_module, "read_input_table", counted)
    assert two.study(only=two.ids[:1])["n_episodes"] == 1
    assert read == ["study window"]


# Bounds: validated once, and used from then on ---------------------------------------------


def edge_rows(low, high):
    """Rows on both sides of both bounds, and a stretch with holes in between."""
    inside = recording(low + HOUR, 3).drop(index=[40, 41, 90, *range(1000, 1060)])
    edges = [recording(at - 60_000, 4, seconds=120) for at in (low, high)]
    # recording() starts 100 ms late: shift so that a row lies on each bound.
    edges = [e.assign(timestamp=e["timestamp"] - 100) for e in edges]
    return pd.concat([edges[0], inside, edges[1]])


@pytest.mark.parametrize("sides", [["start"], ["end"], ["start", "end"]])
def test_a_bound_given_only_in_utc_is_used_everywhere(two, sides):
    low, high = two.episodes.loc[0, ["start_ms", "end_ms"]]
    edge_rows(low, high).to_csv(two.root / "raw/acc_U1_1.csv", index=False)
    sparse = two.episodes.copy()
    for side in sides:
        sparse[f"{side}_ms"] = sparse[f"{side}_ms"].astype("Int64")
        sparse.loc[0, f"{side}_ms"] = pd.NA
        sparse[f"{side}_utc"] = sparse[f"{side}_utc"].dt.tz_convert("Asia/Tokyo")
    before = sparse.copy(deep=True)
    tables = {"analysis_windows": window(participant_id=["001"], start_ms=[S - HOUR])}
    reader = standalone(two.root, sparse)
    options = {"supplied_windows": tables["analysis_windows"]}
    full = two.direct(**tables)
    got = run_episode(reader, two.ids[0], local_profile(), two.root / "one", **options)
    pd.testing.assert_frame_equal(reader.episodes, before)
    pd.testing.assert_frame_equal(sparse, before)
    same(full.tables, got.tables)
    same(full.links, got.links)
    assert got.links["episodes"].loc[0, ["start_ms", "end_ms"]].tolist() == [low, high]
    # A row on the first bound is read, and none on or after the last.
    raw = pd.read_csv(two.root / "raw/acc_U1_1.csv")["timestamp"]
    assert (raw == low).any() and (raw == high).any()
    read = [
        chunk["timestamp_ms"]
        for chunk in AccEpisodeRunner(
            reader, local_profile(), AccProductStore(two.root / "none")
        ).reader.iter_stream("accelerometer", episode_id=two.ids[0])
    ]
    assert pd.concat(read).tolist() == raw[(raw >= low) & (raw < high)].tolist()
    # The same saved stages, whichever way the bounds were written.
    again = run_episode(
        standalone(two.root, two.episodes),
        two.ids[0],
        local_profile(),
        two.root / "one",
        **options,
    )
    assert not again.status["raw_read"]
    stages = {v for k, v in again.status.items() if k.startswith("stage_")}
    assert stages <= {"reused", "not_requested"}
    same(got.tables, again.tables)
    # A filtered reader stays filtered, with the whole plan for the owners.
    whole = two.direct(part=sparse.iloc[[0]], all_episodes=two.episodes, **tables)
    same(full.tables, whole.tables)


def test_unusable_bounds_are_refused_before_any_read(two):
    for side in ("start", "end"):
        sparse = two.episodes.astype({f"{side}_ms": "Int64"})
        sparse.loc[0, f"{side}_ms"] = pd.NA
        neither = sparse.copy()
        neither.loc[0, f"{side}_utc"] = pd.NaT
        refused_unread(two, f"neither {side}_ms nor {side}_utc in row 1", neither)
        moved = sparse.copy()
        moved.loc[0, f"{side}_utc"] += pd.Timedelta(milliseconds=1)
        # Alone it is another bound; the whole plan shows the contradiction.
        refused_unread(
            two,
            "another owner, enrollment or bounds",
            moved.iloc[[0]],
            all_episodes=two.episodes,
        )
        finer = sparse.copy()
        finer[f"{side}_utc"] = finer[f"{side}_utc"].astype("datetime64[ns, UTC]")
        finer.loc[0, f"{side}_utc"] += pd.Timedelta(microseconds=1)
        refused_unread(two, "millisecond", finer)
    empty = two.episodes.astype({"end_ms": "Int64"})
    empty.loc[0, "end_ms"] = pd.NA
    empty.loc[0, "end_utc"] = empty.loc[0, "start_utc"]
    refused_unread(two, "does not end after", empty)


def loose_profile():
    settings = local_profile().model_dump()
    settings["time"]["naive_timestamps"] = "utc"
    return AccStudyProfile.model_validate(settings)


def without_offset(times):
    return [t.tz_convert("UTC").tz_localize(None).isoformat() for t in times]


def told(record):
    return sorted(str(w.message) for w in record if "have no offset" in str(w.message))


def test_every_time_that_is_read_as_utc_is_counted_once(two):
    naive = two.episodes.assign(start_utc=without_offset(two.episodes["start_utc"]))
    refused_unread(two, "no offset", naive)

    def go(part, **options):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            got = run_episode(
                standalone(two.root, part),
                two.ids[0],
                loose_profile(),
                two.root / "loose",
                **options,
            )
        for text in told(record):
            assert not any(p in text for p in (*two.ids, "001", "2025", "U1"))
        return got, told(record)

    got, texts = go(naive)
    counts = got.study_inputs["episodes"]
    assert counts["times_without_offset_read_as_utc"] == 2
    assert got.study_inputs["times_without_offset_read_as_utc"] == 2
    assert len(texts) == 1 and texts[0].startswith("2 times of the episode table")
    same(got.tables, two.direct().tables)
    # Offsets everywhere: nothing to count.
    got, texts = go(two.episodes)
    assert got.study_inputs["times_without_offset_read_as_utc"] == 0 and not texts
    # The reader's one bound is also in all_episodes, and is counted once.
    got, texts = go(naive.iloc[[0]], all_episodes=naive)
    by_table = got.study_inputs["episodes"]["read_as_utc_by_table"]
    assert by_table == {"study_periods": 0, "episodes": 1, "all_episodes": 1}
    assert len(texts) == 2
    # Every other table keeps a count of its own.
    first = two.episodes.iloc[0]
    bounds = (first["start_ms"] - HOUR, first["end_ms"])
    pairs = pd.DataFrame(
        {
            "episode_id": [two.ids[0]],
            "linked_episode_id": [make_episode_id("s", "001", "U1", *bounds)],
            "linked_start_utc": without_offset(
                [pd.Timestamp(bounds[0], unit="ms", tz="UTC")]
            ),
            "linked_end_ms": [bounds[1]],
            "evidence": ["checked by hand"],
        }
    )
    end = without_offset([first["end_utc"]])
    got, texts = go(
        naive,
        episode_links=pairs,
        source_intervals=pd.DataFrame(
            {"episode_id": pairs["linked_episode_id"], "source_end_utc": end}
        ),
        supplied_windows=window(
            episode_id=[two.ids[0]], end_ms=[first["end_ms"]], end_utc=end
        ),
    )
    report = got.study_inputs
    for name in ("episode_links", "source_intervals", "analysis_windows"):
        assert report[name]["times_without_offset_read_as_utc"] == 1
    assert report["times_without_offset_read_as_utc"] == 5 and len(texts) == 4


def test_study_periods_read_as_utc_are_counted_once_on_both_routes(tmp_path):
    people = [
        ("001", "U1", "2025-03-08T09:00:00", "2025-03-09T08:00:00Z"),
        ("1", "U2", "2025-03-08T09:00:00", "2025-03-09T08:00:00"),
    ]
    time = {"study_dates": "utc", "naive_timestamps": "utc"}
    config = study(tmp_path, people=people, zone="UTC", time=time)
    loaded = load_accelerometer_study(config)
    with pytest.warns(StudyInputWarning) as record:
        out = run_accelerometer_study(config)
    assert len(told(record)) == 1 and told(record)[0].startswith("3 times")
    with pytest.warns(StudyInputWarning) as record:
        episodes = episodes_of(config)
    assert len(told(record)) == 1 and told(record)[0].startswith("3 times")
    got = run_episode(
        standalone(tmp_path, episodes),
        episodes["episode_id"][0],
        loaded.profile,
        tmp_path / "d",
    )
    for report in (out["study_inputs"], got.study_inputs):
        assert report["times_without_offset_read_as_utc"] == 3
        assert report["episodes"]["read_as_utc_by_table"]["study_periods"] == 3
