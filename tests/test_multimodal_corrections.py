"""Support between observations, co-observation and clock hours. Synthetic data only."""

from __future__ import annotations

import itertools
import json
from types import SimpleNamespace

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
from test_multimodal_study import acc_profile, same_tables, stage_words

from cortex2_engine.multimodal import check_multimodal_study, joint
from cortex2_engine.multimodal.evidence import Evidence
from cortex2_engine.quality.gps_quality import interval_policy
from cortex2_engine.windows.interval_sets import EMPTY, SupportRuns, interval_set

T = ms("2025-06-02") + 9 * HOUR
GPS, ACC, LIGHT = "gps", "accelerometer", "ambient_light"
PAIR, ALL = f"{GPS}+{ACC}", f"{GPS}+{ACC}+{LIGHT}"
WITH_LIGHT = (LIGHT, f"{GPS}+{LIGHT}", f"{ACC}+{LIGHT}", ALL)
OUTER, MIDDLE, SMALL = ("outer", 0, 11_000), ("mid", 2000, 8000), ("small", 4050, 4150)


def recordings(root, lux, *, gps=(0, 10_000), acc=None):
    """Two fixes 10 s apart, motion at 5 Hz until 11.8 s and given light readings."""
    acc = every(0, 11_801, 200) if acc is None else np.asarray(acc)
    write_gps(root, [T + t for t in gps])
    write_acc(root, T + acc, hz=5)
    light(root, [T + t for t in lux])


def asked(root, *windows, parts=None, tables=None, **changes):
    """A study of these windows, given in ms after 09:00."""
    tables = tables or one_person("2025-06-02")
    tables["table"] = supplied(*[(n, T + a, T + b) for n, a, b in windows])
    if parts:
        tables["parts"] = supplied(*[(n, T + a, T + b) for n, a, b in parts])
    return study(root, tables, windows={"kind": "supplied"}, **changes)


def whole(found, combination, population="requested"):
    """The one row of the profile over all time."""
    return found.one(
        "time_profile", dimension="all", population=population, combination=combination
    )


# 1. Support in a window without an observation -----------------------------------------

#: Window -> observations of GPS and motion, supported ms of GPS, motion and both.
BY_HAND = {
    "outer": (2, 55, 10_000, 11_000, 10_000),
    "mid": (0, 30, 6000, 6000, 6000),
    "small": (0, 0, 100, 100, 100),
}


@pytest.mark.parametrize(
    ("windows", "union_ms", "requested_ms"),
    [
        ([OUTER], 10_000, 11_000),
        ([MIDDLE], 6000, 6000),
        ([SMALL], 100, 100),
        ([OUTER, MIDDLE, SMALL], 10_000, 11_000),
        ([MIDDLE, SMALL], 6000, 6000),
    ],
    ids=["outer", "middle", "small", "all", "inner two"],
)
def test_support_needs_no_observation_in_the_window(
    tmp_path, windows, union_ms, requested_ms
):
    recordings(tmp_path, [4080])
    rule = {"main": {ACC: {"measure": "original_jerk", "rules": "covered"}}}
    found = run(
        asked(
            tmp_path,
            *windows,
            eligibility=rule,
            sensors={ACC: {"profile": acc_profile()}},
        )
    )
    assert found.summary["published"]
    for name, start, end in windows:
        n_gps, n_acc, gps_ms, acc_ms, both_ms = BY_HAND[name]
        own = found.rows("sensor_windows", window_id=name, scope="combined")
        own = own.set_index("stream")
        assert own["n_observations"].tolist() == [n_gps, n_acc, 1]
        assert own["supported_ms"].tolist()[:2] == [gps_ms, acc_ms]
        assert own["n_devices"].tolist() == [1, 1, 1]
        states = ["observed" if n else "supported_only" for n in (n_gps, n_acc)]
        assert own["evidence_state"].tolist() == [*states, "observed"]
        # The device rows say the same as the combined ones.
        parts = found.rows("sensor_windows", window_id=name, scope="device")
        for column in ("n_observations", "supported_ms", "evidence_state"):
            assert parts[column].tolist()[:2] == own[column].tolist()[:2]
        pair = found.one("joint_support", window_id=name, combination=PAIR)
        assert (pair["supported_ms"], pair["unknown_ms"]) == (both_ms, 0)
        assert pair["supported_fraction"] == both_ms / (end - start)
        lit = found.one("light_in_support", window_id=name)
        assert lit["gps_accelerometer_supported_ms"] == both_ms
        assert (lit["n_light_observations"], lit["n_light_in_support"]) == (1, 1)
        together = found.one("co_observation", window_id=name, combination=ALL)
        assert together["state"] == "observed_together"
        assert together["n_observed"] == 1 + (n_gps > 0) + (n_acc > 0)
        assert together["n_supported_only"] == (n_gps == 0) + (n_acc == 0)
        # No bin is occupied by support alone, and none is whole here.
        bins = found.rows("joint_occupancy", window_id=name)
        assert (bins["n_occupied"] == 0).all() and (bins["n_bins"] == 0).all()
    # The profile holds the union of the windows, each moment once.
    assert whole(found, PAIR)["supported_ms"] == union_ms
    assert whole(found, PAIR)["requested_ms"] == requested_ms
    n_joint = found.rows("joint_support", combination=PAIR)["supported_ms"].max()
    assert whole(found, PAIR)["supported_ms"] == n_joint
    # Support makes no measure eligible: 100 ms hold no epoch and no reading.
    small = found.rows("joint_eligibility", window_id="small", combination=ACC)
    assert set(small["decision"]) <= {"unavailable"}


def test_a_refused_gap_and_an_end_support_nothing(tmp_path):
    """No support between two fixes 60,001 ms apart, nor over missing motion."""
    acc = np.r_[every(0, 4001, 200), every(5000, 11_801, 200)]
    recordings(tmp_path, [4500, 8000], gps=(0, 60_001), acc=acc)
    windows = [("fixes", 2000, 8000), ("motion", 4200, 4800)]
    found = run(asked(tmp_path, *windows))
    for name in ("fixes", "motion"):
        gps = found.one("sensor_windows", window_id=name, stream=GPS, scope="combined")
        assert (gps["evidence_state"], gps["supported_ms"]) == ("absent", 0)
        assert found.one("light_in_support", window_id=name)["n_light_in_support"] == 0
        # The reading at 8,000 ms is at the end of the window and not in it.
        lit = found.one("sensor_windows", window_id=name, stream=LIGHT,
                        scope="combined")  # fmt: skip
        assert lit["n_observations"] == 1
    motion = found.one(
        "sensor_windows", window_id="motion", stream=ACC, scope="combined"
    )
    assert (motion["evidence_state"], motion["supported_ms"]) == ("absent", 0)
    own = found.one("sensor_windows", window_id="fixes", stream=ACC, scope="combined")
    assert own["supported_ms"] == 5000  # [2000, 4000) and [5000, 8000)
    assert whole(found, PAIR)["supported_ms"] == 0


def test_support_ends_with_a_part_a_link_and_a_device(tmp_path):
    """Only the time asked for, of the time the source is linked for, by its device."""
    recordings(tmp_path, [1000, 5000, 6500])
    cut = "2025-06-02T09:00:06.900Z"
    tables = one_person("2025-06-02")
    tables["source_links"][1] |= {"effective_end_utc": cut}
    made = asked(
        tmp_path,
        ("parts", 1000, 7000),
        ("late", 6850, 7100),
        parts=[("parts", 1000, 3000), ("parts", 6000, 7000), ("late", 6850, 7100)],
        tables=tables,
    )
    found = run(made)
    # Motion is linked until 6,900 ms: its last pair ends at 6,800.
    pair = found.one("joint_support", window_id="parts", combination=PAIR)
    assert pair[["supported_ms", "unknown_ms"]].tolist() == [2000 + 800, 100]
    assert found.one("light_in_support", window_id="parts")["n_light_in_support"] == 2
    late = found.rows("sensor_windows", window_id="late", scope="combined")
    late = late.set_index("stream")
    assert late["evidence_state"].tolist()[:2] == [
        "supported_only",
        "insufficient_evidence",
    ]
    assert late["supported_ms"].tolist()[:2] == [250, 0]


@pytest.mark.parametrize("policy", ["union", "single"])
def test_a_device_with_support_alone_counts_as_a_device(tmp_path, policy):
    """Between the readings of two phones, both record; neither has a reading."""
    recordings(tmp_path, [4080])
    write_acc(tmp_path, T + every(0, 11_801, 200), number=1, device="a", hz=5)
    write_acc(tmp_path, T + every(4000, 8001, 200), number=2, device="b", hz=5)
    windows = (SMALL, ("one", 2050, 2150))
    found = run(asked(tmp_path, *windows, devices=policy))
    own = found.one("sensor_windows", window_id="small", stream=ACC, scope="combined")
    parts = found.rows("sensor_windows", window_id="small", stream=ACC, scope="device")
    assert parts["device_id"].tolist() == ["a", "b"]
    assert parts["n_observations"].tolist() == [0, 0]
    assert parts["supported_ms"].tolist() == [100, 100]
    pair = found.one("joint_support", window_id="small", combination=PAIR)
    counted = found.one("light_in_support", window_id="small")
    state = found.one("co_observation", window_id="small", combination=ALL)["state"]
    if policy == "union":
        # What both cover counts once, and nobody has a reading.
        assert (own["n_observations"], own["supported_ms"]) == (0, 100)
        assert (pair["supported_ms"], counted["n_light_in_support"]) == (100, 1)
        assert state == "observed_together"
    else:
        assert (own["evidence_state"], own["reason"]) == (
            "insufficient_evidence",
            "several_devices",
        )
        assert (pair["supported_ms"], pair["unknown_ms"]) == (0, 100)
        assert pd.isna(counted["n_light_in_support"])
        assert state == "insufficient_evidence"
    # The other phone does not record here, so one is left.
    one = found.one("joint_support", window_id="one", combination=PAIR)
    assert one["supported_ms"] == 100


def test_any_window_equals_a_count_of_every_millisecond(tmp_path):
    """Random recordings and windows against masks made from the times alone."""
    rng, end = np.random.default_rng(6), 200_000
    fixes = np.sort(rng.choice(np.arange(0, end, 500), 9, replace=False))
    kept = every(0, end, 200)[rng.random(end // 200) > 0.03]
    kept = kept[(kept < 40_000) | (kept > 95_000)]
    lux = np.sort(rng.choice(end, 60, replace=False))
    recordings(tmp_path, lux, gps=fixes, acc=kept)

    def support(times, longest):
        mask = np.zeros(end, dtype=bool)
        for a, b in itertools.pairwise(times):
            if b - a <= longest:
                mask[a:b] = True
        return mask

    has = {GPS: support(fixes, 60_000), ACC: support(kept, 250)}
    at = {GPS: fixes, ACC: kept, LIGHT: lux}
    windows, inside = [], {}
    for n in range(40):
        a = int(rng.integers(0, end - 100))
        b = int(min(end, a + rng.choice([90, 700, 5000, 40_000])))
        windows.append((f"w{n:02d}", a, b))
        inside[f"w{n:02d}"] = slice(a, b)
    found = run(asked(tmp_path, *windows, bins={"widths_ms": [1000]}))
    everywhere = np.zeros(end, dtype=bool)
    words = set()
    for name, part in inside.items():
        everywhere[part] = True
        both = (has[GPS] & has[ACC])[part]
        row = found.one("joint_support", window_id=name, combination=PAIR)
        assert row["supported_ms"] == both.sum(), name
        own = found.rows("sensor_windows", window_id=name, scope="combined")
        own = own.set_index("stream")
        for stream in (GPS, ACC):
            assert own.loc[stream, "supported_ms"] == has[stream][part].sum()
        for stream, times in at.items():
            n = ((times >= part.start) & (times < part.stop)).sum()
            assert own.loc[stream, "n_observations"] == n
        own_lux = lux[(lux >= part.start) & (lux < part.stop)]
        counted = found.one("light_in_support", window_id=name)
        assert counted["n_light_in_support"] == (has[GPS] & has[ACC])[own_lux].sum()
        # Whether sensors met is true of the recordings wherever it is said.
        recorded = {GPS: has[GPS].copy(), ACC: has[ACC].copy()}
        recorded[LIGHT] = np.zeros(end, dtype=bool)
        for stream, times in at.items():
            recorded[stream][times] = True
        for row in found.rows("co_observation", window_id=name).itertuples():
            names = row.combination.split("+")
            met = np.logical_and.reduce([recorded[s][part] for s in names]).any()
            if len(names) > 1 and row.state == "observed_together":
                assert met, (name, row)
            if row.state == "different_times":
                assert not met, (name, row)
            words.add(row.state)
    assert whole(found, PAIR)["supported_ms"] == (
        (has[GPS] & has[ACC] & everywhere).sum()
    )
    assert whole(found, PAIR)["requested_ms"] == everywhere.sum()
    assert {"observed_together", "different_times"} <= words


@pytest.mark.parametrize("size", [1, 2, 3, 50])
def test_observations_without_a_supported_pair_are_found_in_any_chunks(size):
    """Pairs up to 1,000 ms, and a boundary between 30,000 and 30,100 ms."""
    policy, runs, alone = interval_policy(1000), SupportRuns(), []
    for block in (
        [0, 500, 5000, 9000, 9400, 20_000, 30_000],
        [30_100, 40_000, 40_001],
    ):
        runs.restart()  # as the GPS evidence begins every UTC day
        for n in range(0, len(block), size):
            part = np.array(block[n : n + size])
            alone.extend(runs.add(part, np.ones(len(part)), policy).tolist())
    alone.extend(runs.finish().tolist())
    assert alone == [5000, 20_000, 30_000, 30_100]
    assert runs.runs().tolist() == [[0, 500], [9000, 9400], [40_000, 40_001]]
    # The last one waits for the next, which may still support it.
    assert runs.add(np.array([90_000]), np.ones(1), policy).tolist() == []
    assert runs.finish().tolist() == [90_000] and not len(runs.finish())


# 2. What the word on several sensors rests on -------------------------------------------


def words_of(found, window=None) -> dict[str, tuple]:
    own = found.tables["co_observation"]
    own = own if window is None else found.rows("co_observation", window_id=window)
    own = own[own["n_sensors"] > 1]
    return {
        r.combination: (r.state, None if pd.isna(r.basis) else r.basis)
        for r in own.itertuples()
    }


def test_simultaneous_readings_without_a_whole_bin(tmp_path):
    recordings(tmp_path, [0])
    found = run(asked(tmp_path, ("w", 0, 6000)))
    assert (found.tables["joint_occupancy"]["n_bins"] == 0).all()
    assert set(found.tables["joint_occupancy"]["reason"]) == {"no_bin_in_window"}
    assert words_of(found) == {
        PAIR: ("observed_together", "shared_support"),
        f"{GPS}+{LIGHT}": ("observed_together", "light_in_support"),
        f"{ACC}+{LIGHT}": ("observed_together", "light_in_support"),
        ALL: ("observed_together", "light_in_support"),
    }
    own = found.tables["co_observation"].set_index("combination")
    assert own.loc[PAIR, "shared_supported_ms"] == 6000
    assert own["shared_supported_ms"].isna()[list(WITH_LIGHT)].all()
    assert own.loc[list(WITH_LIGHT[1:]), "n_light_in_support"].tolist() == [1, 1, 1]
    assert own["n_light_in_support"].isna()[[GPS, ACC, LIGHT, PAIR]].all()
    assert own["narrowest_shared_bin_ms"].isna().all()
    # Light gives no duration and no fraction of time, whatever it is joined with.
    support = found.tables["joint_support"].set_index("combination")
    own = support.loc[list(WITH_LIGHT)].filter(regex="_ms$|fraction")
    assert own.drop(columns="member_ms").isna().all(axis=None)
    assert whole(found, ALL)[["supported_ms", "unknown_ms"]].isna().all()


def test_without_a_bin_or_decisive_times_nothing_is_decided(tmp_path):
    """One fix supports nothing. That motion went on around it is not seen by it."""
    recordings(tmp_path, [5000], gps=(3000,))
    found = run(asked(tmp_path, ("w", 0, 6000)))
    words = words_of(found)
    for combination in (PAIR, f"{GPS}+{LIGHT}", ALL):
        assert words[combination] == ("insufficient_evidence", "no_decisive_evidence")
    assert words[f"{ACC}+{LIGHT}"] == ("observed_together", "light_in_support")
    # Bins that hold both do not decide it. Bins that hold one of them do.
    found = run(asked(tmp_path, ("w", 0, 6000), bins={"widths_ms": [6000, 1000]}))
    words = words_of(found)
    assert words[PAIR] == ("insufficient_evidence", "shared_bins_only")
    assert words[f"{GPS}+{LIGHT}"] == ("different_times", "separate_times")
    assert words[ALL] == ("different_times", "separate_times")
    own = found.tables["co_observation"].set_index("combination")
    assert own.loc[f"{GPS}+{LIGHT}", "narrowest_shared_bin_ms"] == 6000
    assert own.loc[PAIR, "narrowest_shared_bin_ms"] == 1000


@pytest.mark.parametrize("widths", [[HOUR, 20 * MINUTE], [HOUR]])
@pytest.mark.parametrize("unread", [False, True], ids=["all read", "a file unread"])
def test_an_hour_shared_by_recordings_that_never_met(tmp_path, widths, unread):
    write_gps(tmp_path, T + every(0, 20 * MINUTE, 30_000))
    write_acc(tmp_path, T + every(20 * MINUTE, 40 * MINUTE, 200))
    light(tmp_path, T + every(40 * MINUTE, HOUR, 10_000))
    if unread:
        path = tmp_path / "raw" / "acc" / "acc_A1_2.csv"
        path.write_text("no,table\n1,2\n")
    found = run(asked(tmp_path, ("hour", 0, HOUR), bins={"widths_ms": widths}))
    bins = found.rows("joint_occupancy", combination=ALL).set_index("bin_ms")
    assert bins.loc[HOUR, ["n_bins", "n_occupied"]].tolist() == [1, 1]
    if len(widths) > 1:
        assert bins.loc[20 * MINUTE, ["n_bins", "n_occupied"]].tolist() == [3, 0]
    pair = found.one("joint_support", combination=PAIR)
    assert pair["supported_ms"] == 0
    words = words_of(found)
    if not unread:
        assert set(words.values()) == {("different_times", "separate_times")}
    else:
        # The unread file may hold motion of any time. GPS and light never met.
        assert words[PAIR] == ("insufficient_evidence", "shared_bins_only")
        assert words[f"{ACC}+{LIGHT}"][0] == "insufficient_evidence"
        for combination in (f"{GPS}+{LIGHT}", ALL):
            assert words[combination] == ("different_times", "separate_times")
    own = found.tables["co_observation"].set_index("combination")
    assert (own["narrowest_shared_bin_ms"] == HOUR).all() or len(widths) > 1


def test_light_that_is_not_counted_decides_nothing_by_itself(tmp_path):
    recordings(tmp_path, [0])
    found = run(asked(tmp_path, ("w", 0, 6000), light_in_support=False))
    words = words_of(found)
    assert words[PAIR] == ("observed_together", "shared_support")
    assert words[ALL] == ("insufficient_evidence", "no_decisive_evidence")
    assert found.tables["co_observation"]["n_light_in_support"].isna().all()


def test_a_reading_at_the_end_of_support_is_not_called_separate(tmp_path):
    recordings(tmp_path, [10_000])
    found = run(asked(tmp_path, OUTER))
    assert found.one("light_in_support")["n_light_in_support"] == 0
    words = words_of(found)
    assert words[f"{GPS}+{LIGHT}"][0] == "insufficient_evidence"
    # One millisecond later the last fix is over.
    recordings(tmp_path, [10_001])
    words = words_of(run(asked(tmp_path, OUTER)))
    assert words[f"{GPS}+{LIGHT}"] == ("different_times", "separate_times")
    assert words[f"{ACC}+{LIGHT}"] == ("observed_together", "light_in_support")


def test_absence_failure_and_unknown_keep_their_words(tmp_path):
    recordings(tmp_path, [7000])
    (tmp_path / "raw" / "acc" / "acc_A1_1.csv").unlink()
    found = run(asked(tmp_path, ("w", 0, 6000)))
    words = words_of(found)
    assert words[PAIR] == words[ALL] == ("source_unavailable", None)
    assert words[f"{GPS}+{LIGHT}"] == ("some_absent", None)
    own = found.tables["co_observation"]
    names = ["n_observed", "n_supported_only", "n_absent", "n_unknown"]
    assert (own[names].sum(axis=1) == own["n_sensors"]).all()


# 3. Clock hours -------------------------------------------------------------------------


def hours(row) -> list[int]:
    return row[["n_hours", "n_hours_occupied", "n_hours_unknown"]].tolist()


@pytest.mark.parametrize(
    "more",
    [
        [],
        [("in", 2000, 4000)],
        [("same", 0, 6000)],
        [("in", 2000, 4000), ("over", 1000, 5000), ("same", 0, 6000)],
    ],
    ids=["alone", "inner", "duplicate", "several"],
)
def test_more_windows_do_not_add_hours(tmp_path, more):
    recordings(tmp_path, [0])
    found = run(asked(tmp_path, ("w", 0, 6000), *more))
    assert len(found.tables["windows"]) == 1 + len(more)
    for combination in (GPS, ACC, LIGHT, PAIR, ALL):
        row = whole(found, combination)
        assert (row["requested_ms"], hours(row)) == (6000, [1, 1, 0])
        for grouping in ("all", "participant", "study_day", "local_hour", "weekday"):
            total = found.one(
                "cohort_summary",
                population="requested",
                grouping=grouping,
                combination=combination,
                measure="occupied_hours",
            )
            names = ["numerator", "denominator", "unknown"]
            assert total[names].tolist() == [1, 1, 0]
            assert total["pooled_fraction"] == total["participant_mean"] == 1
    assert whole(found, PAIR)["supported_ms"] == 6000


def test_sensors_seen_in_separate_windows_of_an_hour_share_it(tmp_path):
    """Disjoint windows; GPS and light in the first, motion in the second."""
    recordings(tmp_path, [100], gps=(0, 1000), acc=every(3_000_000, 3_010_000, 200))
    windows = [("a", 0, 10_000), ("b", 2_995_000, 3_015_000), ("c", HOUR, HOUR + 5)]
    found = run(asked(tmp_path, *windows))
    row = whole(found, ALL)
    assert hours(row) == [2, 1, 0]
    assert row["requested_ms"] == 10_000 + 20_000 + 5
    # In no window did they record together.
    assert set(found.rows("co_observation", combination=ALL)["state"]) <= {
        "some_absent",
        "all_absent",
    }


def test_an_unknown_piece_does_not_hide_an_observation(tmp_path):
    """Motion is declared from 09:30 on; two windows cut the hour in three."""
    write_gps(tmp_path, T + every(0, 2 * HOUR, 30_000))
    write_acc(tmp_path, T + every(40 * MINUTE, 45 * MINUTE, 200))
    tables = one_person("2025-06-02", ambient_light=None)
    owner = {"participant_id": "P1", "enrollment_id": "E1", "stream": ACC}
    tables["source_intervals"] = [
        {
            **owner,
            "source_start_ms": T + 30 * MINUTE,
            "source_end_ms": T + 70 * MINUTE,
        }
    ]
    windows = [("a", 0, 2 * HOUR), ("b", 10 * MINUTE, 35 * MINUTE)]
    made = asked(tmp_path, *windows, tables=tables, sensors={LIGHT: None})
    row = whole(run(made), PAIR)
    # 09:00 is shared although half of it is unknown; 10:00 may be.
    assert hours(row) == [2, 1, 1]
    # GPS supports the time until its last fix, 30 s before the end.
    assert row["unknown_ms"] == 30 * MINUTE + 50 * MINUTE - 30_000
    assert row["supported_ms"] == 5 * MINUTE - 200


def test_requested_and_eligible_hours_are_counted_each_on_its_own():
    """GPS and motion share the hour, and not in the part that is eligible."""
    link = SimpleNamespace(start_ms=T, end_ms=T + HOUR)
    settings = SimpleNamespace(
        windows=SimpleNamespace(timezone="UTC", day_start="00:00")
    )
    third = 20 * MINUTE
    good = interval_set([T], [T + third])
    own = joint.clock_hours(settings, link, [interval_set([T], [T + HOUR]), good])
    assert len(own.bounds) == 2 and len(set(own.clock)) == 1

    def source(*places):
        rows = {"kind": "hour", "number": [T + p for p in places], "n": 1}
        return [Evidence(link, "readable", counts=pd.DataFrame(rows))]

    rows = joint.profile_rows(
        {GPS: source(0), ACC: source(third), LIGHT: []},
        own,
        joint.population([(interval_set([T], [T + HOUR]), ())]),
        dict.fromkeys([("main", PAIR), ("main", GPS)], joint.population([(good, ())])),
    )
    rows = pd.DataFrame(rows).query("dimension == 'all'")
    rows = rows.set_index(["population", "combination"])
    assert hours(rows.loc[("requested", PAIR)]) == [1, 1, 0]
    assert hours(rows.loc[("eligible:main", PAIR)]) == [1, 0, 0]
    assert hours(rows.loc[("eligible:main", GPS)]) == [1, 1, 0]
    assert rows.loc[("eligible:main", PAIR), "requested_ms"] == third
    assert hours(rows.loc[("requested", LIGHT)]) == [1, 0, 1]  # without a link


@pytest.mark.parametrize(
    ("date", "n_hours", "twice", "never"),
    [("2025-11-02", 25, "01", None), ("2025-03-09", 23, None, "02")],
    ids=["autumn", "spring"],
)
def test_hours_when_the_clocks_change(tmp_path, date, n_hours, twice, never):
    zone = "America/New_York"
    start = ms(date, zone)
    end = ms(str((pd.Timestamp(date) + pd.Timedelta(days=1)).date()), zone)
    # Cuts inside of hours, among them both of the hours named 01 in autumn.
    windows = [("day", start, end)]
    windows += [(f"x{n}", start + n * HOUR + 600_000, start + n * HOUR + 1_200_000)
                for n in range(4)]  # fmt: skip
    one_oclock = start + HOUR + 60_000
    write_gps(tmp_path, [one_oclock])
    tables = one_person(date, accelerometer=None, ambient_light=None)
    tables["table"] = supplied(*windows)
    made = study(
        tmp_path,
        tables,
        windows={"kind": "supplied", "timezone": zone},
        sensors={ACC: None, LIGHT: None},
    )
    found = run(made)
    row = whole(found, GPS)
    assert hours(row) == [n_hours, 1, 0]
    assert row["requested_ms"] == end - start == n_hours * HOUR
    own = found.rows("time_profile", dimension="local_hour", combination=GPS)
    own = own.set_index("level")
    expected = {f"{h:02d}": 1 + (f"{h:02d}" == twice) for h in range(24)}
    expected.pop(never, None)
    assert own["n_hours"].to_dict() == expected
    assert hours(own.loc["01"]) == [expected["01"], 1, 0]


def test_a_study_day_that_starts_within_an_hour(tmp_path):
    """04:00 belongs to two study days that begin at 04:30, and is one hour."""
    four = ms("2025-06-03 04:00")
    write_gps(tmp_path, [four + 60_000])
    tables = one_person("2025-06-02", "2025-06-03", accelerometer=None,
                        ambient_light=None)  # fmt: skip
    tables["table"] = supplied(("w", four, four + HOUR))
    made = study(
        tmp_path,
        tables,
        windows={"kind": "supplied", "day_start": "04:30"},
        sensors={ACC: None, LIGHT: None},
    )
    found = run(made)
    assert hours(whole(found, GPS)) == [1, 1, 0]
    days = found.rows("time_profile", dimension="study_day", combination=GPS)
    assert days["n_hours_occupied"].tolist() == [1, 0]
    assert days["n_hours"].tolist() == [1, 1]
    assert days["requested_ms"].tolist() == [30 * MINUTE] * 2


def test_persons_with_unequal_windows_weigh_as_they_should(tmp_path):
    """One person has one hour cut in many pieces, the other three whole hours."""
    names = ("participant_id", "enrollment_id", "source_participant_id")
    links = [("P1", "E1", "G1"), ("P2", "E2", "G2")]
    links = [
        {**dict(zip(names, x, strict=True)), "stream": GPS, "evidence": "made up"}
        for x in links
    ]
    write_gps(tmp_path, [T, T + 1000], source="G1")
    write_gps(tmp_path, [T, T + 1000], source="G2")
    pieces = [(f"p{n}", T + n * 1000, T + 60_000 + n * 1000) for n in range(6)]
    tables = {
        "enrollments": [
            ("P1", "E1", "2025-06-02", "2025-06-02"),
            ("P2", "E2", "2025-06-02", "2025-06-02"),
        ],
        "source_links": links,
        "table": supplied(*pieces)
        + supplied(("w", T, T + 3 * HOUR), person="P2", enrollment="E2"),
    }
    made = study(tmp_path, tables, windows={"kind": "supplied"},
                 sensors={ACC: None, LIGHT: None})  # fmt: skip
    row = run(made).one("cohort_summary", grouping="all", combination=GPS,
                        measure="occupied_hours")  # fmt: skip
    assert (row["numerator"], row["denominator"]) == (2, 4)
    assert row["pooled_fraction"] == 2 / 4
    assert row["participant_mean"] == pytest.approx((1 + 1 / 3) / 2)


# Saved evidence -------------------------------------------------------------------------


def test_light_counts_of_wrong_support_are_not_used_again(tmp_path, monkeypatch):
    """What an uncorrected run saved is replaced, and what is right is kept."""
    recordings(tmp_path, [4080])
    made = asked(tmp_path, OUTER, MIDDLE, SMALL)
    real = joint.times_for_light

    def without_points(sensors):
        # As before the correction: no reading in the window, no support.
        if any(sensors[s].state == "supported_only" for s in (GPS, ACC)):
            return dict.fromkeys(real(sensors), EMPTY)
        return real(sensors)

    monkeypatch.setattr(joint, "times_for_light", without_points)
    before = run(made)
    assert before.tables["light_in_support"]["n_light_in_support"].tolist() == [1, 0, 0]
    monkeypatch.undo()
    after = run(made)
    assert after.tables["light_in_support"]["n_light_in_support"].tolist() == [1, 1, 1]
    made_again = {k for k, v in stage_words(after).items() if "computed" in v}
    assert made_again == {"ambient_light.in_support"}
    assert after.summary["raw_access"]["files_opened"] == 1
    # Then nothing is read, also when only eligibility changes.
    rule = {"main": {GPS: {"measure": "location_entropy_nats"}}}
    for again in (made, asked(tmp_path, OUTER, MIDDLE, SMALL, eligibility=rule)):
        found = run(again, reuse_only=True)
        assert found.summary["raw_access"]["total"] == 0
        for name in ("joint_support", "co_observation", "light_in_support"):
            assert_frame_equal(after.tables[name], found.tables[name])
    fresh = tmp_path / "fresh"
    recordings(fresh, [4080])
    same_tables(after, run(asked(fresh, OUTER, MIDDLE, SMALL)))


def test_a_study_of_an_earlier_version_is_not_confirmed(tmp_path):
    recordings(tmp_path, [0])
    made = asked(tmp_path, ("w", 0, 6000))
    run(made)
    assert check_multimodal_study(made)["published"]
    path = made.root / "run.json"
    summary = json.loads(path.read_text())
    summary["code"]["joint"] = "1.0"
    path.resolve().write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match="another version"):
        check_multimodal_study(made)
