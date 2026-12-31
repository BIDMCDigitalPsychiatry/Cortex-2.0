"""Joint figures against answers worked out by hand. Synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml
from multimodal_synthetic import (
    CONFIGS,
    DAY,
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

from cortex2_engine.multimodal import joint
from cortex2_engine.multimodal.config import Requirement
from cortex2_engine.quality.gps_quality import interval_policy
from cortex2_engine.windows.interval_sets import (
    EMPTY,
    BinRule,
    Known,
    SupportRuns,
    contains,
    intersect,
    interval_set,
    length,
    shared,
    subtract,
    unite,
)

ALL = "gps+accelerometer+ambient_light"
PAIR = "gps+accelerometer"
NINE = ms("2025-06-02") + 9 * HOUR


def spans(*rows) -> np.ndarray:
    return interval_set(np.array(rows, dtype=np.int64).reshape(-1, 2))


# Interval arithmetic ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "both"),
    [
        ([(0, 10_000), (20_000, 30_000)], [(5_000, 25_000)], 10_000),
        ([(0, 10)], [(10, 20)], 0),  # touching ends share nothing
        ([(0, 100)], [(10, 20), (30, 40)], 20),  # nested
        ([(0, 10), (0, 10)], [(0, 10)], 10),  # the same interval twice
        ([(0, 10), (5, 15)], [(8, 12)], 4),  # overlap inside one sensor
        ([(0, 10)], [], 0),
    ],
)
def test_shared_time_by_hand(a, b, both):
    one, other = spans(*a), spans(*b)
    assert length(intersect(one, other)) == both
    assert length(intersect(other, one)) == both
    assert both <= min(length(one), length(other))
    known = [Known(one, EMPTY), Known(other, EMPTY)]
    found = shared(spans((0, 40_000)), known)
    assert (found.requested, found.shared, found.unknown) == (40_000, both, 0)


def test_unknown_time_is_neither_shared_nor_absent():
    # One sensor supports [0, 10) and is unknown in [20, 30); the other has [5, 25).
    one, other = Known(spans((0, 10)), spans((20, 30))), Known(spans((5, 25)), EMPTY)
    found = shared(spans((0, 40)), [one, other])
    assert (found.shared, found.unknown, found.not_shared) == (5, 5, 30)
    # Where one sensor is known to be without, the other's gap does not matter.
    nothing = Known(EMPTY, EMPTY)
    assert shared(spans((0, 40)), [one, nothing]).unknown == 0


def test_the_arithmetic_equals_a_count_of_every_millisecond():
    rng = np.random.default_rng(5)

    def draw():
        rows = np.sort(rng.integers(0, 60, (rng.integers(0, 6), 2)), axis=1)
        rows = rows[rows[:, 0] < rows[:, 1]]
        mask = np.zeros(60, dtype=bool)
        for a, b in rows:
            mask[a:b] = True
        return spans(*rows.tolist()), mask

    for _ in range(400):
        (a, in_a), (b, in_b), (c, in_c) = draw(), draw(), draw()
        points = np.arange(60)
        for found, expected in (
            (intersect(a, b), in_a & in_b),
            (subtract(a, b), in_a & ~in_b),
            (unite([a, b, c]), in_a | in_b | in_c),
        ):
            assert length(found) == expected.sum()
            assert np.array_equal(contains(found, points), expected)
        result = shared(c, [Known(a, subtract(b, a)), Known(b, EMPTY)])
        assert result.shared == (in_a & in_b & in_c).sum()
        assert result.unknown == (~in_a & in_b & in_c).sum()


def test_points_at_a_boundary_belong_to_what_starts_there():
    rule = BinRule(1000, 0, False)
    assert rule.number(np.array([999, 1000, 1999, 2000])).tolist() == [0, 1, 1, 2]
    assert contains(
        spans((1000, 2000)), np.array([999, 1000, 1999, 2000])
    ).tolist() == [
        False,
        True,
        True,
        False,
    ]


def test_partial_bins_follow_the_stated_rule():
    time = spans((500, 2500), (3000, 4000))
    assert length(BinRule(1000, 0, True).requested(time)) == 2  # [1, 2) and [3, 4)
    assert length(BinRule(1000, 0, False).requested(time)) == 4


def test_support_does_not_cross_a_gap_a_cut_or_another_key():
    policy = interval_policy(1000)
    runs = SupportRuns()
    runs.add(np.array([0, 500, 1500]), np.array([1, 1, 1]), policy)
    runs.add(np.array([2501, 3000]), np.array([1, 1]), policy)  # 1,001 ms later
    runs.cut()
    assert runs.runs().tolist() == [[0, 1500], [2501, 3000]]
    assert runs.n_observations == 5


# Three sensors ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def one_hour(tmp_path_factory):
    """GPS from 09:00 to 09:20, motion to 09:40, light to 10:00. No shared reading."""
    root = tmp_path_factory.mktemp("hour")
    write_gps(root, every(NINE, NINE + 20 * MINUTE, 30_000))
    write_acc(root, every(NINE + 20 * MINUTE, NINE + 40 * MINUTE, 200))
    light(root, every(NINE + 40 * MINUTE, NINE + HOUR, 10_000))
    tables = one_person("2025-06-02")
    tables["table"] = supplied(("hour", NINE, NINE + HOUR))
    made = study(
        root,
        tables,
        windows={"kind": "supplied"},
        bins={"widths_ms": [HOUR, 20 * MINUTE]},
    )
    return run(made)


def test_a_shared_hour_is_not_shared_time(one_hour):
    bins = one_hour.rows("joint_occupancy", combination=ALL).set_index("bin_ms")
    assert bins.loc[HOUR, ["n_bins", "n_occupied", "n_unknown"]].tolist() == [1, 1, 0]
    assert bins.loc[20 * MINUTE, ["n_bins", "n_occupied"]].tolist() == [3, 0]
    pair = one_hour.one("joint_support", combination=PAIR)
    assert (pair["supported_ms"], pair["unknown_ms"]) == (0, 0)
    assert pair["not_supported_ms"] == HOUR
    # 40 fixes give 39 pairs of 30 s, and 6,000 readings 5,999 pairs of 200 ms.
    assert one_hour.one("joint_support", combination="gps")["supported_ms"] == 1_170_000
    alone = one_hour.one("joint_support", combination="accelerometer")
    assert alone["supported_ms"] == 1_199_800
    assert pair["union_ms"] == 1_170_000 + 1_199_800
    state = one_hour.one("co_observation", combination=ALL)
    assert (state["state"], state["n_observed"]) == ("different_times", 3)


def test_light_never_gives_a_duration(one_hour):
    own = one_hour.tables["joint_support"]
    own = own[own["combination"].astype(str).str.contains("light")]
    assert len(own) == 4 and set(own["reason"]) == {"light_readings_are_points"}
    values = own.filter(regex="supported|unknown|union|shared")
    assert values.isna().all().all()
    assert one_hour.rows("sensor_windows", stream="ambient_light")[
        ["supported_ms", "support_unknown_ms", "supported_fraction"]
    ].isna().all().all()  # fmt: skip
    counted = one_hour.one("light_in_support")
    assert (counted["n_light_observations"], counted["n_light_in_support"]) == (120, 0)


def test_overlap_and_light_at_the_edges_of_it(tmp_path):
    """GPS supports [0, 10) and [20, 30) s and motion [5, 25): 10 s are shared."""
    settings = {"support": {"max_gap_ms": 5000}}
    t = NINE
    write_gps(tmp_path, [t, t + 5000, t + 10_000, t + 20_000, t + 25_000, t + 30_000])
    write_acc(tmp_path, every(t + 5000, t + 25_001, 200), hz=5)
    # Shared: [5, 10) and [20, 25). A reading at an end is outside, at a start inside.
    seconds = [4.999, 5, 9.999, 10, 15, 20, 24.999, 25]
    light(tmp_path, [int(t + s * 1000) for s in seconds])
    tables = one_person("2025-06-02")
    tables["table"] = supplied(("w", t, t + MINUTE))
    raw = yaml.safe_load((CONFIGS / "gps" / "daily_ema_v1.yaml").read_text())
    raw = raw.get("gps", raw)
    raw["support"] = {**raw["support"], **settings["support"]}
    made = study(
        tmp_path,
        tables,
        windows={"kind": "supplied"},
        bins={"widths_ms": [1000]},
        sensors={"gps": {"profile": raw}},
    )
    found = run(made)
    pair = found.one("joint_support", combination=PAIR)
    assert pair["supported_ms"] == 10_000
    assert pair["union_ms"] == 30_000
    assert pair["supported_fraction"] == pytest.approx(10 / 60)
    counted = found.one("light_in_support")
    assert counted["gps_accelerometer_supported_ms"] == 10_000
    assert (counted["n_light_observations"], counted["n_light_in_support"]) == (8, 4)


def test_accelerometer_slots_pairs_and_support_by_hand(tmp_path):
    """0, 200, 400, 600, 1000 and 1200 ms in 1,400 ms."""
    offsets = np.array([0, 200, 400, 600, 1000, 1200])
    write_acc(tmp_path, NINE + offsets, hz=5)
    tables = one_person("2025-06-02", gps=None, ambient_light=None)
    tables["table"] = supplied(("w", NINE, NINE + 1400))
    made = study(
        tmp_path,
        tables,
        windows={"kind": "supplied"},
        bins={"widths_ms": [1000]},
        sensors={"gps": None, "ambient_light": None},
    )
    found = run(made)
    # Four pairs of 200 ms count. The pair over the 400 ms gap supports nothing.
    own = found.one("sensor_windows", stream="accelerometer", scope="combined")
    assert own["n_observations"] == 6
    assert own["supported_ms"] == 800
    assert own["supported_fraction"] == pytest.approx(800 / 1400)


def test_light_fractions_by_hand(tmp_path):
    """0, 10, 20, 30 lux at 0, 1, 2 and 60 s, two of them with a color."""
    times = [NINE, NINE + 1000, NINE + 2000, NINE + 60_000]
    colors = [(0.33, 0.35), (0.33, 0.35), (0.0, 0.0), (0.0, 0.0)]
    light(tmp_path, times, [0, 10, 20, 30], xy=colors)
    tables = one_person("2025-06-02", gps=None, accelerometer=None)
    tables["table"] = supplied(
        ("all", NINE, NINE + 120_000), ("quiet", NINE + 3000, NINE + 60_000)
    )
    made = study(
        tmp_path,
        tables,
        windows={"kind": "supplied"},
        bins={"widths_ms": [1000]},
        sensors={"gps": None, "accelerometer": None},
    )
    found = run(made)

    def value(window, measure):
        return found.one("sensor_features", window_id=window, measure_id=measure)

    assert value("all", "zero_fraction")["value"] == 1 / 4
    assert value("all", "color_valid_fraction")["value"] == 1 / 2
    quiet = found.one("sensor_windows", window_id="quiet", stream="ambient_light")
    assert (quiet["n_observations"], quiet["evidence_state"]) == (0, "absent")
    assert value("quiet", "n_valid")["value"] == 0
    assert value("quiet", "zero_fraction")["feature_status"] == "unavailable"


def test_a_window_in_parts_adds_counts_and_never_summaries(tmp_path):
    """Motion differs between the parts: the mean is over epochs, not over parts."""
    n = 60 * 5
    still = np.tile([0.0, 0.0, 1.0], (3 * n, 1))
    tilted = np.tile([0.0, 0.0, 1.2], (n, 1))
    first, second = NINE, NINE + 10 * MINUTE
    write_acc(
        tmp_path,
        np.concatenate(
            [every(first, first + 3 * MINUTE, 200), every(second, second + MINUTE, 200)]
        ),
        xyz=np.concatenate([still, tilted]),
    )
    light(tmp_path, [first, first + 1000, second], [0, 5, 5])
    tables = one_person("2025-06-02", gps=None)
    tables["table"] = supplied(("w", first, second + MINUTE))
    tables["parts"] = supplied(
        ("w", first, first + 3 * MINUTE), ("w", second, second + MINUTE)
    )
    made = study(
        tmp_path, tables, windows={"kind": "supplied"}, sensors={"gps": None},
        bins={"widths_ms": [MINUTE]},
    )  # fmt: skip
    found = run(made)
    window = found.one("windows")
    assert (window["member_ms"], window["nominal_ms"]) == (4 * MINUTE, 11 * MINUTE)
    row = found.one("sensor_features", measure_id="vector_magnitude_native_5hz")
    # 18 epochs of 1.0 g and 6 of 1.2 g. A mean of the two parts would be 1.1.
    assert row["n_base"] == 24
    assert row["value"] == pytest.approx((18 * 1.0 + 6 * 1.2) / 24, abs=1e-12)
    zero = found.one("sensor_features", measure_id="zero_fraction")
    assert (zero["value"], zero["n_parts_joined"]) == (1 / 3, 2)
    joint = found.one("joint_occupancy", combination="accelerometer+ambient_light")
    assert (joint["n_bins"], joint["n_occupied"]) == (4, 2)
    assert found.one("joint_support", combination="accelerometer")["supported_ms"] == (
        3 * MINUTE - 200 + MINUTE - 200
    )


def test_every_moment_counts_once_in_the_profile(tmp_path):
    """Overlapping windows and two devices do not add weight to anybody."""
    write_acc(tmp_path, every(NINE, NINE + 2 * HOUR, 200), device="a")
    write_acc(tmp_path, every(NINE, NINE + 2 * HOUR, 200), number=2, device="b")
    write_gps(tmp_path, every(NINE, NINE + HOUR, 30_000))
    tables = one_person("2025-06-02", ambient_light=None)
    tables["table"] = supplied(
        ("one", NINE, NINE + 2 * HOUR),
        ("two", NINE + HOUR // 2, NINE + 2 * HOUR),
        ("three", NINE, NINE + 3 * HOUR),
    )
    made = study(
        tmp_path, tables, windows={"kind": "supplied"}, sensors={"ambient_light": None}
    )
    found = run(made)
    whole = found.rows("time_profile", dimension="all").set_index("combination")
    assert (whole["requested_ms"] == 3 * HOUR).all()
    assert whole.loc["accelerometer", "supported_ms"] == 2 * HOUR - 200
    assert whole.loc[PAIR, "supported_ms"] == HOUR - 30_000
    # A window starts at 09:30 and cuts that hour. It is still one of three hours.
    assert whole.loc["accelerometer", ["n_hours", "n_hours_occupied"]].tolist() == [
        3,
        2,
    ]
    summary = found.one(
        "cohort_summary", grouping="all", combination=PAIR, measure="supported_time"
    )
    assert summary["pooled_fraction"] == (HOUR - 30_000) / (3 * HOUR)
    # Both devices are kept beside the combined row, and the union counts once.
    devices = found.rows("sensor_windows", stream="accelerometer", window_id="one")
    assert devices["scope"].tolist() == ["combined", "device", "device"]
    assert devices["supported_ms"].tolist() == [2 * HOUR - 200] * 3
    assert set(found.tables["cohort_accounting"]["n_total"]) >= {1, 3}


def test_one_device_policy_prefers_neither(tmp_path):
    write_acc(tmp_path, every(NINE, NINE + HOUR, 200), device="a")
    write_acc(tmp_path, every(NINE, NINE + HOUR, 200), number=2, device="b")
    write_gps(tmp_path, every(NINE, NINE + HOUR, 30_000))
    tables = one_person("2025-06-02", ambient_light=None)
    tables["table"] = supplied(("w", NINE, NINE + HOUR))
    made = study(
        tmp_path, tables, windows={"kind": "supplied"}, devices="single",
        sensors={"ambient_light": None},
        eligibility={"main": {"accelerometer": {"measure": "original_jerk",
                                               "rules": "per_feature_v2"}}},
    )  # fmt: skip
    found = run(made)
    own = found.one("sensor_windows", stream="accelerometer", scope="combined")
    assert (own["evidence_state"], own["reason"]) == (
        "insufficient_evidence",
        "several_devices",
    )
    pair = found.one("joint_support", combination=PAIR)
    assert (pair["supported_ms"], pair["unknown_ms"]) == (0, HOUR - 30_000)
    assert pd.isna(pair["supported_fraction"])
    assert (
        len(found.rows("sensor_windows", stream="accelerometer", scope="device")) == 2
    )
    decided = found.one("joint_eligibility", combination="accelerometer")
    assert decided["decision"] == "unavailable"


def test_day_weights_of_persons_and_of_time_are_both_shown(tmp_path):
    """One person has two days and full shared time, the other one day and none."""
    d1, d2 = ms("2025-06-02"), ms("2025-06-03")
    for n, day in enumerate((d1, d2), 1):
        write_gps(tmp_path, every(day, day + DAY, 60_000), number=n)
    write_gps(tmp_path, every(d1, d1 + DAY, 60_000), source="G2")
    names = ("participant_id", "enrollment_id", "stream", "source_participant_id")
    links = [("P1", "E1", "gps", "G1"), ("P2", "E2", "gps", "G2")]
    links = [{**dict(zip(names, x, strict=True)), "evidence": "made up"} for x in links]
    links.append({**links[1], "stream": "accelerometer", "source_participant_id": "A2"})
    links.append({**links[0], "stream": "accelerometer", "source_participant_id": "A1"})
    write_acc(tmp_path, every(d1, d1 + 2 * DAY, 1000), source="A1")
    write_acc(tmp_path, every(d1, d1 + 1000, 200), source="A2", hz=5)
    tables = {
        "enrollments": [
            ("P1", "E1", "2025-06-02", "2025-06-03"),
            ("P2", "E2", "2025-06-02", "2025-06-02"),
        ],
        "source_links": links,
    }
    made = study(tmp_path, tables, sensors={"ambient_light": None})
    found = run(made)
    row = found.one(
        "cohort_summary", grouping="all", combination=PAIR, measure="occupied_hours"
    )
    assert (row["n_participants"], row["denominator"]) == (2, 72)
    assert row["numerator"] == 49  # 48 hours of one person and one of the other
    assert row["pooled_fraction"] == pytest.approx(49 / 72)
    assert row["participant_mean"] == pytest.approx((1 + 1 / 24) / 2)


@pytest.mark.parametrize(
    ("devices", "reason", "decision"),
    [
        # Only a device that is known to have nothing here is left aside.
        (("a",), None, ("eligible", "rule_passed")),
        (("a",), "source_unreadable", ("unassessed", "several_devices")),
        (("a",), "partly_readable", ("unassessed", "several_devices")),
        (("a", "b"), None, ("unassessed", "several_devices")),
        ((), None, ("unavailable", "no_observation")),
    ],
)
def test_a_rule_judges_one_recording(devices, reason, decision):
    rows = [{"scope": "device", "source_participant_id": "A1", "device_id": d}
            for d in devices]  # fmt: skip
    sensor = joint.SensorWindow("observed", reason, None, spans(), {}, rows)
    rules = [
        {
            "source_participant_id": "A1",
            "device_id": device,
            "measure_id": "original_jerk",
            "rule_set": "main",
            "decision": "eligible" if device in devices else "unavailable",
            "reason": "rule_passed" if device in devices else "no_observation",
        }
        for device in ("a", "b")
    ]
    asked = Requirement(measure="original_jerk", rules="main")
    assert joint._decide(sensor, asked, rules) == decision
