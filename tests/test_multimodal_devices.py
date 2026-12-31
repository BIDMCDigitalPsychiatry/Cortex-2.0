"""One device at a time, with windows that overlap. Synthetic data only.

Phone A records motion in the first minute after 09:00 and phone B in the second.
With ``devices: single`` a window over both has no combined result. That says nothing
of the windows in which one of them recorded alone.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest
from multimodal_synthetic import (
    HOUR,
    MINUTE,
    every,
    light,
    ms,
    one_person,
    run,
    study,
    supplied,
    write_acc,
    write_gps,
)
from pandas.testing import assert_frame_equal
from test_multimodal_corrections import ACC, ALL, GPS, LIGHT, PAIR, T, asked, hours
from test_multimodal_study import acc_profile, same_tables

from cortex2_engine.multimodal import (
    check_multimodal_study,
    joint,
    read_table,
    tables,
)
from cortex2_engine.windows.interval_sets import EMPTY, interval_set

FIRST, SECOND = ("first", 0, MINUTE), ("second", MINUTE, 2 * MINUTE)
WIDE = ("wide", 0, 2 * MINUTE)
RULE = {"main": {ACC: {"measure": "original_jerk", "rules": "covered"}}}
TIMES = ["requested_ms", "supported_ms", "unknown_ms"]


def phones(root, a=(0, MINUTE), b=(MINUTE, 2 * MINUTE)) -> None:
    """Two phones of one source at 5 Hz, in ms after 09:00."""
    write_acc(root, T + every(*a, 200), number=1, device="a", hz=5)
    write_acc(root, T + every(*b, 200), number=2, device="b", hz=5)


def fixes(root) -> None:
    write_gps(root, T + every(0, 120_001, 10_000))


def made(root, *windows, sensors=None, links=None, **changes):
    """A study of these windows with one device at a time and a window rule."""
    links = {GPS: None, LIGHT: None} if links is None else links
    own = {s: None for s in links if links[s] is None}
    own |= {ACC: {"profile": acc_profile()}} | (sensors or {})
    given = {"devices": "single", "eligibility": RULE, **changes}
    given.setdefault("tables", one_person("2025-06-02", **links))
    return asked(root, *windows, sensors=own, **given)


def profile(found, combination=ACC, population="requested") -> dict:
    """Time and hours of the whole enrollment, in every dimension the same."""
    out = {}
    for dimension in ("all", "study_day", "local_hour", "weekday"):
        row = found.one("time_profile", dimension=dimension, population=population,
                        combination=combination)  # fmt: skip
        out[dimension] = (row[TIMES].tolist(), hours(row))
    assert len({str(v) for v in out.values()}) == 1
    return out["all"]


def fractions(found, measure, combination=ACC, population="requested") -> tuple:
    row = found.one("cohort_summary", grouping="all", population=population,
                    combination=combination, measure=measure)  # fmt: skip
    names = ["numerator", "denominator", "unknown"]
    return row[names].tolist(), row["pooled_fraction"], row["participant_mean"]


# The reported failure -------------------------------------------------------------------


@pytest.mark.parametrize("with_gps", [False, True], ids=["motion", "with GPS"])
@pytest.mark.parametrize("wide", [False, True], ids=["minutes", "and both"])
def test_a_wider_window_with_two_phones_takes_nothing_away(tmp_path, wide, with_gps):
    phones(tmp_path)
    if with_gps:
        fixes(tmp_path)
    links = {LIGHT: None} if with_gps else None
    windows = [FIRST, SECOND, *([WIDE] if wide else [])]
    found = run(made(tmp_path, *windows, links=links))
    assert found.summary["published"]
    # Every window has its own answer.
    own = found.rows("sensor_windows", stream=ACC, scope="combined")
    own = own.set_index("window_id")
    decided = found.rows("joint_eligibility", combination=ACC)
    decided = decided.set_index("window_id")["decision"]
    for name in ("first", "second"):
        assert own.loc[name, "supported_ms"] == 59_800
        assert decided[name] == "eligible"
    if wide:
        assert own.loc["wide", ["evidence_state", "reason"]].tolist() == [
            "insufficient_evidence",
            "several_devices",
        ]
        assert pd.isna(own.loc["wide", "supported_ms"])
        assert decided["wide"] == "unavailable"
        # No measure joins the two phones: each has its own row.
        jerk = found.rows("sensor_features", window_id="wide",
                          measure_id="original_jerk")  # fmt: skip
        assert sorted(jerk["device_id"]) == ["a", "b"]
    counted = found.rows("cohort_accounting", unit="windows",
                         scope=f"evidence:{ACC}")  # fmt: skip
    assert set(counted["n_total"]) == {len(windows)}
    refused = counted[counted["reason"].astype(object) == "several_devices"]
    assert refused["n"].sum() == int(wide)
    # The enrollment asks for the same time with and without it.
    for population in ("requested", "eligible:main"):
        times, count = profile(found, ACC, population)
        assert times == [120_000, 119_600, 0]
        assert count == [1, 1, 0]
        seen = fractions(found, "supported_time", ACC, population)
        assert seen == ([119_600, 120_000, 0], 119_600 / 120_000, 119_600 / 120_000)
        seen = fractions(found, "occupied_hours", ACC, population)
        assert seen == ([1, 1, 0], 1.0, 1.0)
    if with_gps:
        assert profile(found, GPS) == ([120_000, 120_000, 0], [1, 1, 0])
        assert profile(found, PAIR) == ([120_000, 119_600, 0], [1, 1, 0])
        # The set has no rule for GPS, so no window is eligible with it.
        names = set(found.rows("time_profile", population="eligible:main")[
            "combination"])  # fmt: skip
        assert names == {ACC}


# Time that only refused windows cover ---------------------------------------------------


def test_time_of_refused_windows_alone_stays_unknown(tmp_path):
    phones(tmp_path)
    found = run(made(tmp_path, WIDE))
    assert profile(found) == ([120_000, 0, 120_000], [1, 0, 1])
    assert not len(found.rows("time_profile", population="eligible:main"))
    row = found.one("cohort_summary", grouping="all", combination=ACC,
                    measure="supported_time")  # fmt: skip
    assert pd.isna(row["pooled_fraction"]) and pd.isna(row["participant_mean"])


@pytest.mark.parametrize("minute", [FIRST, SECOND], ids=["first", "second"])
def test_one_minute_leaves_the_other_unknown(tmp_path, minute):
    phones(tmp_path)
    found = run(made(tmp_path, WIDE, minute))
    # 59,800 ms are supported, 200 ms known not to be, and 60,000 ms unknown.
    assert profile(found) == ([120_000, 59_800, 60_000], [1, 1, 0])
    assert profile(found, ACC, "eligible:main") == ([60_000, 59_800, 0], [1, 1, 0])
    seen = fractions(found, "supported_time")
    assert seen == ([59_800, 120_000, 60_000], 59_800 / 60_000, 59_800 / 60_000)


def test_copies_and_the_order_of_windows_change_nothing(tmp_path):
    phones(tmp_path)
    windows = [WIDE, ("wide too", *WIDE[1:]), SECOND, FIRST, ("again", *FIRST[1:])]
    found = run(made(tmp_path, *windows))
    for population in ("requested", "eligible:main"):
        assert profile(found, ACC, population) == ([120_000, 119_600, 0], [1, 1, 0])
    turned = run(made(tmp_path, *reversed(windows)))
    for name in ("time_profile", "cohort_summary"):
        assert_frame_equal(found.tables[name], turned.tables[name])


def test_phones_that_record_at_once_are_not_told_apart(tmp_path):
    """Phone B records in both minutes. The first is refused in every window."""
    phones(tmp_path, b=(0, 2 * MINUTE))
    windows = [FIRST, SECOND, WIDE, ("part", 20_000, 40_000)]
    found = run(made(tmp_path, *windows))
    assert profile(found) == ([120_000, 59_800, 60_000], [1, 1, 0])
    assert profile(found, ACC, "eligible:main") == ([60_000, 59_800, 0], [1, 1, 0])


def test_windows_in_parts_keep_their_exact_time(tmp_path):
    """The refused window asks for [0, 30) and [90, 120) s, not for what is between."""
    phones(tmp_path)
    parts = [(n, a, b) for n, a, b in (FIRST, ("split", 0, 30_000),
                                       ("split", 90_000, 120_000))]  # fmt: skip
    found = run(made(tmp_path, FIRST, ("split", *WIDE[1:]), parts=parts))
    assert found.one("windows", window_id="split")["member_ms"] == 60_000
    assert profile(found) == ([90_000, 59_800, 30_000], [1, 1, 0])


def test_no_other_gap_in_the_evidence_is_filled(tmp_path):
    """An end of the link, and a file that cannot be read, stay unknown."""
    phones(tmp_path)
    tables = one_person("2025-06-02", gps=None, ambient_light=None)
    tables["source_links"][0]["effective_end_utc"] = "2025-06-02T09:01:30Z"
    found = run(made(tmp_path, FIRST, SECOND, WIDE, tables=tables))
    assert profile(found) == ([120_000, 59_800 + 29_800, 30_000], [1, 1, 0])
    # With a part of the files unread, no time is known to be without support.
    (tmp_path / "raw" / "acc" / "acc_A1_3.csv").write_text("no,table\n1,2\n")
    found = run(made(tmp_path, FIRST, SECOND, WIDE))
    assert profile(found) == ([120_000, 119_600, 400], [1, 1, 0])


def test_a_sensor_without_a_file_changes_nothing_for_the_others(tmp_path):
    phones(tmp_path)
    fixes(tmp_path)
    found = run(made(tmp_path, FIRST, SECOND, WIDE, links={LIGHT: "L1"}))
    assert profile(found, PAIR) == ([120_000, 119_600, 0], [1, 1, 0])
    assert profile(found, ACC) == ([120_000, 119_600, 0], [1, 1, 0])
    for combination in (LIGHT, ALL):
        times, count = profile(found, combination)
        assert times[0] == 120_000 and count == [1, 0, 1]
        assert pd.isna(times[1]) and pd.isna(times[2])


def test_joined_devices_are_not_restricted(tmp_path):
    phones(tmp_path)
    found = run(made(tmp_path, FIRST, SECOND, WIDE, devices="union"))
    wide = found.one("sensor_windows", window_id="wide", stream=ACC, scope="combined")
    # Nothing is supported from the last reading of A to the first of B.
    assert (wide["evidence_state"], wide["supported_ms"]) == ("observed", 119_600)
    assert profile(found) == ([120_000, 119_600, 0], [1, 1, 0])


@pytest.mark.parametrize(
    ("windows", "expected"),
    [((WIDE,), [1, 0, 1]), ((WIDE, FIRST), [1, 1, 0]),
     ((WIDE, FIRST, SECOND), [1, 1, 0])],
    ids=["both", "and the first", "and each"],
)  # fmt: skip
def test_two_light_sensors_follow_the_same_rule(tmp_path, windows, expected):
    phones(tmp_path, a=(0, 2 * MINUTE), b=(3 * MINUTE, 4 * MINUTE))
    fixes(tmp_path)
    light(tmp_path, T + every(0, MINUTE, 5000), device="a", number=1)
    light(tmp_path, T + every(MINUTE, 2 * MINUTE, 10_000), device="b", number=2)
    found = run(made(tmp_path, *windows, links={LIGHT: "L1"}))
    for combination in (LIGHT, f"{GPS}+{LIGHT}", ALL):
        times, count = profile(found, combination)
        assert count == expected and times[0] == 120_000
        assert pd.isna(times[1]) and pd.isna(times[2])
        seen = fractions(found, "supported_time", combination)
        assert all(map(pd.isna, (seen[0][0], seen[0][2], *seen[1:])))
    # Readings are counted for each phone, and joined for the windows with one.
    n = found.rows("sensor_windows", stream=LIGHT, scope="device", window_id="wide")
    assert n["n_observations"].tolist() == [12, 6]
    counted = found.tables["light_in_support"].set_index("window_id")
    assert pd.isna(counted.loc["wide", "n_light_in_support"])
    for (name, *_), n in zip(windows[1:], (12, 6), strict=False):
        assert counted.loc[name, "n_light_in_support"] == n
    # Motion of one phone and GPS are as they were.
    assert profile(found, PAIR) == ([120_000, 119_800, 0], [1, 1, 0])


def test_both_hours_of_an_autumn_night_are_judged_apart(tmp_path):
    """01:00 comes twice, with one phone each time."""
    zone = "America/New_York"
    one = ms("2025-11-02", zone) + HOUR
    for n, device in enumerate("ab"):
        start = one + n * HOUR
        write_acc(tmp_path, every(start, start + MINUTE, 200), number=n + 1,
                  device=device, hz=5)  # fmt: skip
    tables = one_person("2025-11-02", gps=None, ambient_light=None)
    windows = [("a", one, one + HOUR), ("b", one + HOUR, one + 2 * HOUR),
               ("wide", one, one + 2 * HOUR)]  # fmt: skip
    expected = {3: [2, 2, 0], 1: [2, 0, 2], 2: [2, 1, 1]}
    for chosen in (windows, windows[2:], windows[1:]):
        tables["table"] = supplied(*chosen)
        found = run(
            study(
                tmp_path,
                tables,
                windows={"kind": "supplied", "timezone": zone},
                sensors={GPS: None, LIGHT: None},
                devices="single",
            )
        )
        row = found.one("time_profile", dimension="local_hour", combination=ACC)
        assert row["level"] == "01"
        assert hours(row) == expected[len(chosen)]


# Any windows, and each population on its own ---------------------------------------------


def test_random_windows_equal_a_count_of_every_millisecond(tmp_path):
    """Two phones that take turns and overlap, against masks made from the times."""
    rng, end = np.random.default_rng(11), 240_000
    turns = {"a": [(0, 50_000), (90_000, 130_000), (200_000, 230_000)],
             "b": [(60_000, 100_000), (150_000, 190_000)]}  # fmt: skip
    at, has = {}, {}
    for n, (device, spans) in enumerate(turns.items(), 1):
        times = np.concatenate([every(*s, 200) for s in spans])
        times = times[rng.random(len(times)) > 0.01]
        write_acc(tmp_path, T + times, number=n, device=device, hz=5)
        at[device], has[device] = times, np.zeros(end, dtype=bool)
        for x, y in itertools.pairwise(times):
            if y - x <= 250:
                has[device][x:y] = True
    write_gps(tmp_path, T + every(0, 170_001, 10_000))
    gps = np.arange(end) < 170_000
    windows = []
    for n in range(24):
        a = int(rng.integers(0, end - 30_000))
        b = int(min(end, a + rng.choice([15_000, 30_000, 70_000])))
        windows.append((f"w{n:02d}", a, b))
    found = run(made(tmp_path, *windows, links={LIGHT: None}))
    decided = found.rows("joint_eligibility", combination=ACC)
    decided = decided.set_index("window_id")["decision"]
    refused, valid, good = (np.zeros(end, dtype=bool) for _ in range(3))
    for name, a, b in windows:
        seen = [
            d for d in at
            if ((at[d] >= a) & (at[d] < b)).any() or has[d][a:b].any()
        ]  # fmt: skip
        own = found.one("sensor_windows", window_id=name, stream=ACC, scope="combined")
        assert (own["reason"] == "several_devices") == (len(seen) > 1)
        (refused if len(seen) > 1 else valid)[a:b] = True
        if decided[name] == "eligible":
            assert len(seen) == 1
            good[a:b] = True
    asked_for, motion = refused | valid, has["a"] | has["b"]
    blind = refused & ~valid
    assert blind.any() and (refused & valid).any() and good.any()
    expected = {
        (ACC, "requested"): (asked_for, motion & valid, blind),
        (PAIR, "requested"): (asked_for, motion & valid & gps, blind & gps),
        (GPS, "requested"): (asked_for, gps & asked_for, blind & False),
        (ACC, "eligible:main"): (good, motion & good, blind & False),
    }
    for (combination, population), masks in expected.items():
        times, _ = profile(found, combination, population)
        assert times == [int(m.sum()) for m in masks], (combination, population)


def test_a_restriction_holds_in_its_own_population_and_sensor_only():
    """What is refused in one choice of windows is not refused in another."""
    a, b = interval_set([0], [10]), interval_set([10], [20])
    both = interval_set([0], [20])
    every_window = [(a, {GPS}), (both, {ACC}), (b, set())]
    found = joint.population(every_window)
    assert found.time.tolist() == [[0, 20]]
    assert not len(found.blocked[GPS])  # the wide window has a valid GPS
    assert not len(found.blocked[ACC]) and not len(found.blocked[LIGHT])
    found = joint.population(every_window[:2])
    assert not len(found.blocked[GPS])
    assert found.blocked[ACC].tolist() == [[10, 20]]  # without the third window
    found = joint.population([(both, {ACC}), (a, set())])
    assert found.blocked[ACC].tolist() == [[10, 20]]
    found = joint.population([(both, {ACC})])
    assert found.blocked[ACC].tolist() == [[0, 20]]
    empty = joint.population([])
    assert not len(empty.time) and all(b is EMPTY for b in empty.blocked.values())


# Saved results --------------------------------------------------------------------------


def test_results_are_made_again_from_saved_evidence(tmp_path):
    root = tmp_path / "one"
    for folder in (root, tmp_path / "two"):
        phones(folder)
        fixes(folder)
    links = {LIGHT: None}
    first = run(made(root, FIRST, SECOND, WIDE, links=links))
    again = run(made(root, FIRST, SECOND, WIDE, links=links), reuse_only=True)
    same_tables(first, again)
    same_tables(first, run(made(tmp_path / "two", FIRST, SECOND, WIDE, links=links)))
    # Another rule or another policy opens no file and lists none.
    strict = {ACC: {"profile": acc_profile(1.0)}}
    for changes in ({"sensors": strict}, {"eligibility": {}}, {"devices": "union"}):
        found = run(
            made(root, FIRST, SECOND, WIDE, links=links, **changes), reuse_only=True
        )
        assert found.summary["published"]
        assert found.summary["raw_access"]["total"] == 0
        assert profile(found, PAIR)[0] == [120_000, 119_600, 0]


def test_the_uncorrected_version_is_not_confirmed(tmp_path, monkeypatch):
    phones(tmp_path)
    own = made(tmp_path, FIRST, SECOND, WIDE)
    run(own)
    assert check_multimodal_study(own)["published"]
    path = (own.root / "run.json").resolve()
    summary = json.loads(path.read_text())
    summary["code"]["joint"] = "2.0"
    path.write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match="another version"):
        check_multimodal_study(own)
    # Nor is a table of it read, when it holds the figures that were wrong.
    for name in ("time_profile", "cohort_summary", "joint_support"):
        table, footer = read_table(own.root / "tables" / f"{name}.parquet")
        old = tmp_path / f"{name}.parquet"
        with monkeypatch.context() as m:
            m.setattr(tables, "LATER_VERSIONS", {})
            tables.write_parts([table], old, name, footer)
        if name == "joint_support":
            assert_frame_equal(read_table(old)[0], table)
        else:
            with pytest.raises(ValueError, match="Run the study again"):
                read_table(old)
    # A rerun replaces the study, from the evidence of this version.
    assert run(own, reuse_only=True).summary["raw_access"]["total"] == 0
    assert check_multimodal_study(own)["published"]
