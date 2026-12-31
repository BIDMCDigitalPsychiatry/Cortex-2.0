"""Shared study inputs, without any sensor. Synthetic values only."""

import warnings

import numpy as np
import pandas as pd
import pytest

from cortex2_engine.canonical.episodes import (
    build_episodes_from_windows,
    make_episode_id,
)
from cortex2_engine.io.source_intervals import load_source_intervals
from cortex2_engine.io.study_links import (
    PLAN_COLUMN,
    EpisodeIndex,
    plan_fingerprint,
)
from cortex2_engine.io.study_tables import (
    StudyInputError,
    identity,
    read_input_table,
)
from cortex2_engine.quality.source_availability import resolve_source_boundary
from cortex2_engine.windows.analysis_windows import (
    load_analysis_windows,
    window_metadata,
)
from cortex2_engine.windows.bounds import moment
from cortex2_engine.windows.identity import enrollment_keys
from cortex2_engine.windows.study_dates import ClockPolicy, study_bounds

HOUR = 3_600_000
DAY = 24 * HOUR
T0 = 1735689600000  # 2025-01-01T00:00:00Z
IDS = ["001", "1", "NA", "nan", "aB", "Ab", "90071992547409931234", "1.0", " 1"]


def saved(frame, folder, form):
    """The same table as a frame, a CSV file or a Parquet file."""
    if form == "frame":
        return frame
    path = folder / f"table.{form}"
    if form == "csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path, index=False)
    return path


def utc(text):
    return int(pd.Timestamp(text).tz_convert("UTC").value // 1_000_000)


# Reading -----------------------------------------------------------------------


@pytest.mark.parametrize("form", ["frame", "csv", "parquet"])
def test_ids_are_the_same_text_in_every_format(tmp_path, form):
    frame = pd.DataFrame({"id": IDS + [None], "n": range(len(IDS) + 1)})
    table = read_input_table(saved(frame, tmp_path, form), "test")
    assert identity(table, "id", "test") == [*IDS, None]


def test_an_id_without_one_text_is_refused(tmp_path):
    for values in ([1.0, 2.0], [1.0, None], [True, False], ["001", 1], [b"1", b"2"]):
        table = read_input_table(pd.DataFrame({"id": values}, dtype=object), "test")
        with pytest.raises(StudyInputError, match="Write this column as text"):
            identity(table, "id", "test")
    # Whole numbers have one text, also beside a missing value in Parquet.
    whole = pd.DataFrame({"id": pd.array([2**53 + 1, None], dtype="Int64")})
    for form in ("frame", "parquet"):
        table = read_input_table(saved(whole, tmp_path, form), "test")
        assert identity(table, "id", "test") == [str(2**53 + 1), None]
    with pytest.raises(StudyInputError, match="missing in row 2"):
        identity(table, "id", "test", required=True)


def test_files_are_read_by_their_extension_only(tmp_path):
    frame = pd.DataFrame({"a": [1]})
    frame.to_parquet(tmp_path / "really_parquet.csv", index=False)
    frame.to_csv(tmp_path / "really_csv.parquet", index=False)
    (tmp_path / "short.csv").write_text("a,b\n1,2\n3\n")
    (tmp_path / "quote.csv").write_text('a,b\n1,"2\n')
    (tmp_path / "twice.csv").write_text("a,a\n1,2\n")
    (tmp_path / "nothing.csv").write_text("")
    (tmp_path / "table.xlsx").write_text("")
    (tmp_path / "folder.csv").mkdir()
    for name, text in {
        "really_parquet.csv": "not valid CSV",
        "really_csv.parquet": "cannot be read as Parquet",
        "short.csv": "header in row 2",
        "quote.csv": "not valid CSV",
        "twice.csv": "repeats a column",
        "nothing.csv": "no header",
        "table.xlsx": "Supported are .csv and .parquet",
        "folder.csv": "does not exist",
        "absent.csv": "does not exist",
    }.items():
        with pytest.raises(StudyInputError, match=text) as error:
            read_input_table(tmp_path / name, "test")
        assert str(tmp_path) not in str(error.value)  # no path in the text


# Times -------------------------------------------------------------------------


def test_moments_are_exact():
    want = T0 + 5 * HOUR + 123
    for value in (
        "2025-01-01T05:00:00.123Z",
        "2025-01-01 00:00:00.123-05:00",
        "2025-01-01T10:30:00.123000+0530",
        pd.Timestamp("2025-01-01 00:00:00.123", tz="America/New_York"),
    ):
        assert moment(value) == ("instant", want)
    assert moment("2025-01-01") == ("date", T0)
    assert moment(pd.Timestamp("2025-01-01").date()) == ("date", T0)
    assert moment("2025-01-01T00:00") == ("naive", T0)
    for bad in (
        "2025-02-30",
        "03/04/2025",
        "2025-01-01T25:00Z",
        "2025-01-01T00:00:60Z",
        "2025-01-01T00:00:00.1234Z",
        "2025-01-01T00:00+99:00",
        "1500-01-01",
        "soon",
        20250101,
        pd.Timestamp("2025-01-01 00:00:00.0001", tz="UTC"),
    ):
        with pytest.raises(ValueError):
            moment(bad)


def intervals(**columns):
    n = max(len(v) for v in columns.values())
    return pd.DataFrame({"episode_id": [f"E{i}" for i in range(n)], **columns})


@pytest.mark.parametrize("form", ["frame", "csv", "parquet"])
def test_missing_and_one_sided_bounds_stay_unknown(tmp_path, form):
    frame = intervals(
        source_start_ms=pd.array([None, T0, None, T0], dtype="Int64"),
        source_end_ms=pd.array([T0 + 5, None, None, T0 + 1], dtype="Int64"),
        source_end_utc=[None, "2025-01-02T00:00:00Z", None, None],
    )
    table, _ = load_source_intervals(saved(frame, tmp_path, form))
    lists = table[["source_start_ms", "source_end_ms"]].astype(object)
    assert lists.where(lists.notna(), None).to_numpy().tolist() == [
        [None, T0 + 5],
        [T0, T0 + DAY],
        [None, None],
        [T0, T0 + 1],
    ]
    # Optional fields that the table does not have stay unknown too.
    assert table[["stream", "boundary_source", "source_platform"]].isna().all().all()
    found = resolve_source_boundary(table, episode_id="E0", stream="anything")
    assert (found["source_start_ms"], found["source_end_ms"]) == (None, T0 + 5)


def test_bounds_that_cannot_be_kept_are_refused():
    ok = {"source_start_ms": [T0], "source_end_ms": [T0 + DAY]}
    for change, text in (
        ({"source_end_ms": [T0]}, "does not end after"),
        ({"source_end_ms": [T0 - 1]}, "does not end after"),
        ({"source_start_ms": [T0 + 0.5]}, "not a whole number"),
        ({"source_start_ms": ["1735689600000.5"]}, "not a whole number"),
        ({"source_start_ms": ["1.73569E+12"]}, "not a whole number"),
        ({"source_start_ms": [np.inf]}, "not a whole number"),
        ({"source_start_ms": [10**15]}, "outside the years"),
        ({"source_start_ms": ["soon"], "source_end_ms": [None]}, "not a whole"),
        ({"source_end_utc": ["2025-01-02T00:00:00.001Z"]}, "different times"),
        ({"source_end_utc": ["2025-01-02T00:00:00"]}, "no offset"),
        ({"source_end_utc": ["2025-01-02T00:00:00.0001Z"]}, "finer than"),
        ({"end_inclusive": [True]}, "Only half-open"),
        ({"start_inclusive": ["false"]}, "Only half-open"),
        ({"end_inclusive": ["maybe"]}, "neither true nor false"),
    ):
        with pytest.raises(StudyInputError, match=text):
            load_source_intervals(intervals(**{**ok, **change}))
    # Both forms of the same time, and flags that say half-open.
    same = {"source_end_utc": ["2025-01-01T19:00:00-05:00"], "end_inclusive": [False]}
    table, n_naive = load_source_intervals(intervals(**ok, **same))
    assert table["source_end_ms"].tolist() == [T0 + DAY] and n_naive == 0
    # The compatibility policy reads UTC, whatever this computer's zone, and counts.
    loose = intervals(source_end_utc=["2025-01-02 00:00:00"])
    table, n_naive = load_source_intervals(loose, naive="utc")
    assert table["source_end_ms"].tolist() == [T0 + DAY] and n_naive == 1


def test_a_repeated_interval_is_refused():
    for stream in (["gps", "gps"], [None, None], [None, ""]):
        table = intervals(source_end_ms=[T0, T0 + 1], stream=stream)
        with pytest.raises(StudyInputError, match="more than once"):
            load_source_intervals(table.assign(episode_id="E"))
    table = intervals(source_end_ms=[T0, T0 + 1], stream=["gps", None])
    assert len(load_source_intervals(table.assign(episode_id="E"))[0]) == 2
    with pytest.raises(StudyInputError, match="whose interval"):
        load_source_intervals(pd.DataFrame({"source_end_ms": [T0]}))


# Study dates and clocks -----------------------------------------------------------


def policy(mode="local_days", zone="America/New_York", start="04:00", **more):
    return ClockPolicy(mode, zone, start, **more)


def bounds(first, last, rule):
    table = pd.DataFrame({"a": [first], "b": [last]}, dtype=object)
    row = study_bounds(table, "a", "b", rule, "test").iloc[0]
    return int(row["start_ms"]), int(row["end_ms"])


def test_local_days_have_23_24_or_25_hours_and_utc_days_24():
    for day, hours, offsets in (
        ("2025-03-08", 23, ("-05:00", "-04:00")),
        ("2025-06-02", 24, ("-04:00", "-04:00")),
        ("2025-11-01", 25, ("-04:00", "-05:00")),
    ):
        nxt = str((pd.Timestamp(day) + pd.Timedelta(days=1)).date())
        start, end = bounds(day, day, policy())
        assert start == utc(f"{day}T04:00:00{offsets[0]}")
        assert end == utc(f"{nxt}T04:00:00{offsets[1]}")
        assert end - start == hours * HOUR
        for name in ("utc", "utc_dates"):
            assert bounds(day, day, policy(name)) == (
                utc(f"{day}T00:00:00Z"),
                utc(f"{nxt}T00:00:00Z"),
            )


def test_one_week_in_two_clocks_is_two_intervals():
    local = bounds("2025-03-03", "2025-03-09", policy())
    whole = bounds("2025-03-03", "2025-03-09", policy("utc"))
    assert local == (utc("2025-03-03T09:00:00Z"), utc("2025-03-10T08:00:00Z"))
    assert whole == (utc("2025-03-03T00:00:00Z"), utc("2025-03-10T00:00:00Z"))
    assert (local[1] - local[0], whole[1] - whole[0]) == (167 * HOUR, 168 * HOUR)
    assert min(local[1], whole[1]) - max(local[0], whole[0]) == 159 * HOUR


def test_an_end_date_is_extended_once_and_an_instant_never():
    open_end = policy("utc", end_date_inclusive=False)
    assert bounds("2025-01-01", "2025-01-02", open_end) == (T0, T0 + DAY)
    assert bounds("2025-01-01", "2025-01-02", policy("utc")) == (T0, T0 + 2 * DAY)
    exact = ("2025-01-01T03:00:00+01:00", "2025-01-02T00:00:00Z")
    for rule in (open_end, policy("utc")):
        assert bounds(*exact, rule) == (T0 + 2 * HOUR, T0 + DAY)
    # A date type is a date. Midnight is a time, and is never made a date.
    day = pd.Timestamp("2025-01-02").date()
    assert bounds("2025-01-01", day, policy("utc")) == (T0, T0 + 2 * DAY)
    assert bounds(day, day, policy()) == bounds("2025-01-02", "2025-01-02", policy())
    for midnight in ("2025-01-02 00:00:00", pd.Timestamp("2025-01-02")):
        with pytest.raises(StudyInputError, match="no offset"):
            bounds("2025-01-01", midnight, policy("utc"))
        with pytest.raises(StudyInputError, match="plain dates"):
            bounds(midnight, "2025-01-02", policy(naive="utc"))
        read = bounds("2025-01-01", midnight, policy("utc", naive="utc"))
        assert read == (T0, T0 + DAY)
    for first, last, rule, text in (
        ("2025-01-02", "2025-01-01", policy("utc"), "does not end after"),
        ("2025-01-01", "2025-01-01", open_end, "does not end after"),
        ("2025-01-01T09:15:00Z", "2025-01-02", policy(), "plain dates"),
        ("2025-01-01 09:15", "2025-01-02", policy(), "plain dates"),
        ("2025-01-01 09:15", "2025-01-02", policy("utc"), "no offset"),
        (None, "2025-01-02", policy("utc"), "missing in row 1"),
    ):
        with pytest.raises(StudyInputError, match=text):
            bounds(first, last, rule)
    naive = policy("utc", naive="utc")
    assert bounds("2025-01-01 09:15", "2025-01-01 10:15", naive)[0] == T0 + 33_300_000


def test_a_day_start_that_is_skipped_or_repeated_has_one_answer():
    # 02:30 does not exist on 9 March: the first moment after the skip is 03:00.
    start, _ = bounds("2025-03-09", "2025-03-09", policy(start="02:30"))
    assert start == utc("2025-03-09T03:00:00-04:00")
    # 01:30 comes twice on 2 November: the first one counts.
    start, _ = bounds("2025-11-02", "2025-11-02", policy(start="01:30"))
    assert start == utc("2025-11-02T01:30:00-04:00")
    for wrong in ({"zone": "Mars/Base"}, {"start": "25:00"}, {"mode": "today"}):
        with pytest.raises(StudyInputError):
            policy(**wrong)


# Identity ------------------------------------------------------------------------


def enroll(rows, explicit=None):
    people, sources, starts = zip(*rows, strict=True)
    return enrollment_keys(
        study_id="s",
        source_platform="p",
        participants=list(people),
        sources=list(sources),
        starts=list(starts),
        explicit=explicit or [None] * len(rows),
        what="test",
    )


def test_enrollment_ids_do_not_depend_on_rows_or_clocks():
    rows = [("P1", "U1", "2025-01-01"), ("P2", "U1", "2025-02-01")]
    ids = enroll(rows)["enrollment_id"].tolist()
    assert enroll(rows[::-1])["enrollment_id"].tolist() == ids[::-1]
    assert len(set(ids)) == 2 and enroll(rows[:1])["enrollment_id"].tolist() == ids[:1]
    # A repeat enrollment is never guessed, and stays distinct when named.
    again = [*rows, ("P1", "U1", "2025-06-01")]
    found = enroll(again)
    assert found["enrollment_id"].tolist() == [None, ids[1], None]
    assert found["enrollment_evidence"].tolist()[0] == "insufficient_evidence"
    named = enroll(again, ["001", None, "1"])
    assert named["enrollment_id"].tolist() == ["001", ids[1], "1"]
    with pytest.raises(StudyInputError, match="two participants"):
        enroll(rows, ["X", "X"])


EPISODES = pd.DataFrame(
    [
        ("E1", "P1", "U1", "N1", T0, T0 + DAY),
        ("E2", "P2", "U2", "N2", T0, T0 + DAY),
        ("E3", "P2", "U2", "N3", T0 + 9 * DAY, T0 + 10 * DAY),  # enrolled again
        ("E4", "P4", "U1", None, T0 + 9 * DAY, T0 + 10 * DAY),  # U1 passed on
    ],
    columns=[
        "episode_id",
        "participant_id",
        "source_participant_id",
        "enrollment_id",
        "start_ms",
        "end_ms",
    ],
).assign(study_id="s", source_platform="mindlamp")
KEYS = [*EPISODES.columns[:4], "study_id", "source_platform"]


def link(*rows, complete=True, index=None):
    index = index or EpisodeIndex(EPISODES, complete=complete)
    table = pd.DataFrame([{**dict.fromkeys(KEYS), **r} for r in rows], columns=KEYS)
    return index.link(table.astype(object), "test")


def test_rows_are_linked_by_their_own_evidence_only():
    for row, episode, how in (
        ({"episode_id": "E3"}, 2, "episode_id"),
        ({"episode_id": "E4", "participant_id": "P4"}, 3, "episode_id"),
        ({"participant_id": "P1"}, 0, "unique_participant"),
        ({"participant_id": "P4", "source_participant_id": "U1"}, 3, None),
        ({"participant_id": "P2", "enrollment_id": "N3"}, 2, "enrollment_id"),
        ({"enrollment_id": "N2", "study_id": "s"}, 1, "enrollment_id"),
    ):
        found = link(row)
        assert found.episode == [episode] and how in (None, found.how[0])
    for row, text in (
        ({"participant_id": "P2"}, "fits several"),
        ({"source_participant_id": "U1"}, "fits several"),
        ({"participant_id": "P4", "enrollment_id": "N9"}, "do not confirm"),
        ({"episode_id": "E4", "enrollment_id": "N9"}, "do not confirm"),
        ({"episode_id": "E1", "participant_id": "P2"}, "contradicts"),
        ({"episode_id": "E1", "source_participant_id": "U2"}, "contradicts"),
        ({"episode_id": "E1", "enrollment_id": "N2"}, "contradicts"),
        ({"episode_id": "E1", "study_id": "other"}, "contradicts"),
        ({"episode_id": "E1", "source_platform": "other"}, "contradicts"),
        ({"participant_id": "P1", "source_participant_id": "U9"}, "contradicts"),
        ({"participant_id": "P9", "enrollment_id": "N1"}, "contradicts"),
    ):
        with pytest.raises(StudyInputError, match=text) as error:
            link({"episode_id": "E1"}, row)  # one good row does not excuse it
        assert "row 2" in str(error.value)
        assert not any(v in str(error.value) for v in ("P1", "U1", "N1", "E1"))


def test_counts_of_partial_and_broken_tables():
    counts = link(
        {"episode_id": "E1"},
        {"episode_id": "other", "participant_id": "P9"},
        {"episode_id": "utc-day", "participant_id": "P1"},
        {"episode_id": "other", "study_id": "elsewhere"},
        {"participant_id": "P9", "source_participant_id": "U1"},
        {"participant_id": "P1", "enrollment_id": "N7"},
    ).counts
    assert counts["matched"] == 1 and counts["unmatched"] == 4
    assert counts["unmatched_same_owner"] == 2 and counts["out_of_scope"] == 1
    # Nothing fits: an error, unless only part of the study is here.
    other = {"episode_id": "X", "participant_id": "P9"}
    with pytest.raises(StudyInputError, match="No row of the test table"):
        link(other)
    assert link(other, complete=False).counts["matched"] == 0
    for row in (
        {"episode_id": "X"},
        {"episode_id": "X", "participant_id": "P1"},
    ):
        with pytest.raises(StudyInputError, match="No row of the test table"):
            link(row, complete=False)


def test_foreign_rows_neither_fail_nor_excuse_a_table():
    foreign = {"episode_id": "X", "study_id": "elsewhere"}
    other = {"participant_id": "P1", "source_platform": "watch"}
    for complete in (True, False):
        found = link(foreign, other, complete=complete)
        assert found.episode == [None, None]
        assert found.counts["other_study_or_platform"] == 2
        assert link(foreign, {"episode_id": "E1"}, complete=complete).episode[1] == 0
        with pytest.raises(StudyInputError, match="No row of the test table"):
            link(foreign, {"episode_id": "X"}, complete=complete)
        with pytest.raises(StudyInputError, match="contradicts"):
            link(foreign, {"episode_id": "E1", "study_id": "elsewhere"})


def test_one_candidate_among_some_episodes_proves_nothing():
    owner = {"participant_id": "P2"}
    for part in (EPISODES.iloc[[1]], EPISODES.iloc[[2]]):
        index = EpisodeIndex(part)
        assert not index.complete
        named = {**owner, "enrollment_id": part["enrollment_id"].iloc[0]}
        for row in (owner, {"source_participant_id": "U2"}, named):
            with pytest.raises(StudyInputError, match="other episodes are not known"):
                link(row, index=index)
        assert link({**named, "episode_id": part["episode_id"].iloc[0]}, index=index)
    # An enrollment elsewhere is no error here, and is not used.
    found = link({**owner, "enrollment_id": "N2"}, index=EpisodeIndex(part))
    assert found.episode == [None]


def test_a_plan_is_complete_only_as_it_was_made():
    mark = plan_fingerprint(EpisodeIndex(EPISODES).table)
    plan = EPISODES.assign(**{PLAN_COLUMN: mark})
    assert EpisodeIndex(plan).complete and EpisodeIndex(plan.iloc[::-1]).complete
    changed = plan.assign(end_ms=plan["end_ms"] + 1)
    for part in (plan.iloc[:3], plan.iloc[:1], changed):
        assert not EpisodeIndex(part).complete
        with pytest.raises(StudyInputError, match="part of them, or were changed"):
            EpisodeIndex(part, complete=True)
    assert not EpisodeIndex(EPISODES.iloc[:1]).complete  # one row says nothing


def test_an_enrollment_has_one_participant_in_a_study():
    rows = EPISODES.iloc[:2].assign(enrollment_id="N")
    rows["start_ms"] = [T0, T0 + 5 * DAY]
    rows["end_ms"] = rows["start_ms"] + DAY
    with pytest.raises(StudyInputError, match="two participants"):
        EpisodeIndex(rows)
    EpisodeIndex(rows.assign(study_id=["a", "b"]))
    EpisodeIndex(rows.assign(participant_id="P"))
    ids = ["001", "1", "NA"]
    three = EPISODES.iloc[[0, 1, 3]].assign(participant_id=ids, enrollment_id=ids)
    index = EpisodeIndex(three, complete=True)
    assert [link({"enrollment_id": i}, index=index).episode[0] for i in ids] == [
        0,
        1,
        2,
    ]


def test_both_forms_of_an_episode_bound_must_agree():
    def frame(**change):
        out = EPISODES.copy()
        for side in ("start", "end"):
            ms = out[f"{side}_ms"] + change.get(side, 0)
            out[f"{side}_utc"] = pd.to_datetime(ms, unit="ms", utc=True)
        return out

    same = frame()
    assert EpisodeIndex(same).table["end_ms"].tolist() == EPISODES["end_ms"].tolist()
    local = same.assign(end_utc=same["end_utc"].dt.tz_convert("America/New_York"))
    assert EpisodeIndex(local).rows == EpisodeIndex(same).rows
    for change in ({"start": 1}, {"start": -1}, {"end": 1}, {"end": -1}):
        with pytest.raises(StudyInputError, match="name different times"):
            EpisodeIndex(frame(**change))


def test_episodes_that_cannot_be_told_apart_are_refused():
    for change, text in (
        ({"episode_id": "E"}, "same episode_id"),
        ({"source_participant_id": "U1", "start_ms": T0}, "two participants"),
        ({"end_ms": T0}, "does not end after"),
        ({"participant_id": 1.0}, "original id"),
    ):
        with pytest.raises(StudyInputError, match=text):
            EpisodeIndex(EPISODES.assign(**change), complete=True)


def pair(**change):
    theirs = make_episode_id("s", "P1", "U1", T0 + 5 * HOUR, T0 + 29 * HOUR)
    row = {
        "episode_id": "E1",
        "linked_episode_id": theirs,
        "linked_start_utc": "2025-01-01T05:00:00Z",
        "linked_end_ms": T0 + 29 * HOUR,
        "evidence": "checked against the enrollment log",
    }
    return pd.DataFrame([{**row, **change}])


def test_an_episode_link_must_prove_its_owner():
    index = EpisodeIndex(EPISODES, complete=True)
    counts = {"rows": 1, "used": 1, "not_in_this_run": 0}
    assert index.add_links(pair()) == counts | {"times_without_offset_read_as_utc": 0}
    row = {"episode_id": pair()["linked_episode_id"][0], "participant_id": "P1"}
    found = link(row, index=index)
    assert found.episode == [0] and found.how == ["episode_link"]
    with pytest.raises(StudyInputError, match="contradicts"):
        link({**row, "participant_id": "P2"}, index=index)
    far = (T0 + 40 * DAY, T0 + 41 * DAY)
    for change, text in (
        ({"episode_id": "E2"}, "do not give"),
        ({"linked_end_ms": T0 + 28 * HOUR}, "do not give"),
        ({"linked_episode_id": "E2"}, "itself an episode"),
        ({"evidence": None}, "needs evidence"),
        ({"linked_end_ms": None}, "lacks linked_end"),
        (
            {
                "linked_episode_id": make_episode_id("s", "P1", "U1", *far),
                "linked_start_utc": "2025-02-10T00:00:00Z",
                "linked_end_ms": far[1],
            },
            "share no time",
        ),
    ):
        index = EpisodeIndex(EPISODES, complete=True)
        with pytest.raises(StudyInputError, match=text):
            index.add_links(pair(**change))
        assert not index.links


# Analysis windows ------------------------------------------------------------------


@pytest.mark.parametrize("form", ["frame", "csv", "parquet"])
def test_windows_keep_ids_bounds_and_other_fields(tmp_path, form):
    frame = pd.DataFrame(
        {
            "participant_id": ["001", "1", "001"],
            "window_id": ["001", "001", "NA"],
            "start_utc": ["2025-01-01T00:00:00.001Z", "2025-01-01T00:00Z", None],
            "start_ms": pd.array([None, T0, T0 + 1], dtype="Int64"),
            "end_ms": [T0 + 7, T0 + 1, T0 + 7],
            "min_eligible_days": [None, 0.0, 3.5],
            "note": ["a", None, "b"],
        }
    )
    table = load_analysis_windows(saved(frame, tmp_path, form))[0]
    assert table["participant_id"].tolist() == ["001", "1", "001"]
    assert table["window_id"].tolist() == ["001", "001", "NA"]
    assert table["start_ms"].tolist() == [T0 + 1, T0, T0 + 1]
    assert table["min_eligible_days"].fillna(-1).tolist() == [-1, 0, 3.5]
    texts = ['{"note": "a"}', '{"note": null}', '{"note": "b"}']
    assert window_metadata(table).tolist() == texts
    again = load_analysis_windows(table)[0]
    pd.testing.assert_frame_equal(again, table)


def test_unusable_windows_are_refused():
    base = {"participant_id": ["P", "P"], "window_id": ["a", "b"]}
    base |= {"start_ms": [T0, T0 + 5], "end_ms": [T0 + 5, T0 + 9]}
    assert len(load_analysis_windows(pd.DataFrame(base))[0]) == 2  # adjacent
    for change, text in (
        ({"window_id": ["a", "a"]}, "repeated for one owner"),
        ({"window_id": ["a", None]}, "window_id .* missing in row 2"),
        ({"participant_id": ["P", None]}, "whose window it is in row 2"),
        ({"end_ms": [T0, T0 + 9]}, "does not end after"),
        ({"end_ms": [T0 + 5, None]}, "no end_ms or end_utc in row 2"),
        ({"end_inclusive": [None, True]}, "Only half-open"),
        ({"min_eligible_days": [1, -1]}, "min_eligible_days"),
        ({"min_eligible_days": ["x", 1]}, "min_eligible_days"),
    ):
        with pytest.raises(StudyInputError, match=text):
            load_analysis_windows(pd.DataFrame({**base, **change}, dtype=object))
    del base["end_ms"]
    with pytest.raises(StudyInputError, match="no end_ms or end_utc"):
        load_analysis_windows(pd.DataFrame(base))


def test_helpers_agree_with_the_canonical_episode_builder():
    table = pd.DataFrame(
        {"p": ["1"], "u": ["2"], "a": ["2025-03-08"], "b": ["2025-03-09"]}
    )
    built = build_episodes_from_windows(
        table,
        study_id="s",
        participant_id_column="p",
        source_participant_id_column="u",
        start_column="a",
        end_column="b",
    ).iloc[0]
    assert (built["start_ms"], built["end_ms"]) == bounds(
        "2025-03-08", "2025-03-09", policy("utc")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_source_intervals(intervals(source_end_ms=[T0]))
