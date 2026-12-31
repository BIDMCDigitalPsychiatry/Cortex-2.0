"""The experiments keep every sensor's own rules, on hand-made and frozen answers.

Every study here is run by its own workflow first. The validation run then reads the
recordings again without any loss and must give each published table once more, or with
rows left out, whose answer is worked out in the test. The GPS values are held against
the references frozen from commit 555bce2, which no code under test made.
"""

from __future__ import annotations

import gps_synthetic as made_gps
import numpy as np
import pandas as pd
import pytest
import yaml
from multimodal_synthetic import (
    CONFIGS,
    HOUR,
    MINUTE,
    Result,
    every,
    light,
    one_person,
    run,
    study,
    supplied,
    write_acc,
    write_gps,
)
from test_accelerometer_observed_only import T0, G, signal
from test_accelerometer_study import reader_for
from test_gps_corrections import conflicting  # noqa: F401 - a fixture
from test_gps_parity import REFERENCE, base  # noqa: F401 - base is a fixture
from test_multimodal_corrections import ACC, ALL, GPS, LIGHT, PAIR, T, asked, recordings
from test_multimodal_corrections import whole as whole_time
from test_multimodal_devices import FIRST, SECOND, WIDE, phones, profile
from test_multimodal_devices import made as phone_study
from test_multimodal_parity import compare, gps_study
from test_multimodal_study import acc_profile

from cortex2_engine.accelerometer import inactive_duration, preprocess
from cortex2_engine.accelerometer.study import AccStudyProfile, run_episode
from cortex2_engine.accelerometer.study.memory import MemoryGuard
from cortex2_engine.multimodal.config import STREAMS
from cortex2_engine.multimodal.tables import table_of
from cortex2_engine.validation import ValidationStudy, read_table, run_validation
from cortex2_engine.validation.masks import Mask
from cortex2_engine.validation.references import load_studies, open_references
from cortex2_engine.validation.variants import (
    LossRun,
    _between,
    check_control,
    with_candidates,
)
from cortex2_engine.windows.interval_sets import EMPTY, interval_set

ROOM = 4 << 30
CRITERIA = {GPS: {}, ACC: {}, LIGHT: {}}


def validation(root, **changes) -> ValidationStudy:
    given = {"analyses": ["reliability"], "loss": {"retained": [0.5]}, **changes}
    return ValidationStudy(
        name="again", output_dir=root / "val", studies={"own": root / "study.yaml"},
        reference_windows=CRITERIA, is_synthetic=True, **given,
    )  # fmt: skip


class Again(Result):
    """A published study once more, without the rows of some times.

    Args:
        removed: Sensor -> pairs of times in ms after 09:00.
    """

    def __init__(self, root, removed=None):
        study = validation(root)
        opened = load_studies(study)
        found, refused, _ = open_references(study, opened, opened.guard())
        assert not refused
        self.reference, guard = found["own"], MemoryGuard(ROOM)
        base_run = self.reference.saved_run(guard)
        masks = {s: Mask(EMPTY) for s in STREAMS}
        for stream, spans in (removed or {}).items():
            low, high = np.array(spans, dtype=np.int64).T + T
            masks[stream] = Mask(interval_set(low, high))
        parts = {}
        for i, enrollment in enumerate(self.reference.enrollments):
            loss = LossRun(
                self.reference, with_candidates(self.reference, {}),
                base_run.sensors.inventories(), root / f"loss-{i}", guard, masks,
            )  # fmt: skip
            tables = loss.compute(enrollment)[0]
            if not removed:
                check_control(self.reference, enrollment, tables)
            for name, rows in tables.items():
                parts.setdefault(name, []).append(table_of(rows, name))
        self.tables = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}


# GPS ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("workflow", "windows"), [("weekly", 6), ("daily", 16)])
def test_gps_without_loss_is_the_frozen_reference(base, tmp_path, workflow, windows):  # noqa: F811
    assert run(gps_study(base, tmp_path, workflow)).summary["published"]
    found = Again(tmp_path)
    own = found.rows("sensor_windows", scope="combined", stream=GPS)
    assert len(own) == windows
    assert compare(found, REFERENCE["tables"][workflow], workflow) > 100
    if workflow == "weekly":
        days = REFERENCE["tables"]["window_days"]
        assert len(days["rows"]) == 42
        table = pd.DataFrame(days["rows"], columns=days["columns"])
        name = "supported_duration_ms"
        name = name if name in table else f"gps_{name}"
        sums = table.groupby("clinical_window_id")[name].sum()
        assert (
            own.set_index("window_id")["supported_ms"].loc[sums.index] == sums
        ).all()


@pytest.mark.parametrize("workflow", ["weekly", "daily"])
def test_gps_without_loss_is_the_frozen_conflicts(conflicting, tmp_path, workflow):  # noqa: F811
    """The weekly table was frozen as a hash; its values are compared elsewhere."""
    root, before = conflicting
    published = run(gps_study(root, tmp_path, workflow))
    found = Again(tmp_path)
    if workflow == "daily":
        assert compare(found, before[workflow], workflow) > 100
    names = ["participant_id", "window_id", "measure_id"]
    one = found.tables["sensor_features"].set_index(names)["value"]
    other = published.tables["sensor_features"].set_index(names)["value"]
    assert len(one) and np.array_equal(one, other.loc[one.index], equal_nan=True)


def test_the_whole_run_over_the_gps_reference(base, tmp_path):  # noqa: F811
    """Through the command's own route, and the frozen inputs stay as they were."""
    before = {p: p.read_bytes() for p in base.rglob("*") if p.is_file()}
    assert run(gps_study(base, tmp_path, "daily")).summary["published"]
    out = run_validation(
        validation(tmp_path, loss={"retained": [0.5], "replicates": 1})
    )
    assert out["published"], out["error_texts"]
    folder = tmp_path / "val" / "validation" / "again" / "published" / "tables"
    status = read_table(folder / "status.parquet")[0]
    assert set(status["control"]) == {"same"} and len(status) == len(made_gps.PEOPLE)
    assert {p: p.read_bytes() for p in base.rglob("*") if p.is_file()} == before


# Accelerometer --------------------------------------------------------------------------

SIX = np.array([0, 200, 400, 600, 1000, 1200])
FOUR = (
    "original_jerk",
    "vector_magnitude_native_5hz",
    "enmo_native_5hz",
    "mad_native_5hz",
)


@pytest.mark.parametrize("name", ["four_measure_v2", "digital_clinic_historical_v2"])
@pytest.mark.parametrize("in_g", [True, False], ids=["g", "m/s2"])
def test_the_1400_ms_case_after_a_loss(tmp_path, name, in_g):
    """The experiment takes the reading at 800 ms, and its slot stays empty.

    The experiment's filter stands before the sensor's own reader. The ten minutes
    before the case say what the unit and the rate are, and end 800 ms before it.
    """
    case = T0 + 600_000
    frame = signal(np.r_[T0 + 200 * np.arange(2997), case + 200 * np.arange(7)])
    xyz = frame[["x", "y", "z"]].to_numpy()[2997:]
    if not in_g:
        frame[["x", "y", "z"]] *= G
    raw = yaml.safe_load((CONFIGS / "accelerometer" / f"{name}.yaml").read_text())
    raw = raw["accelerometer"]
    raw["time"] |= {"timezone": "UTC", "resolutions": ["study"]}
    raw["context"] = None
    settings = AccStudyProfile.model_validate(raw)
    text = frame.to_csv(index=False, float_format="%.17g")
    reader = reader_for(tmp_path / "raw", {"acc_A1_1.csv": text},
                        [("E1", "P1", "A1", T0, case + 1400)],
                        settings=settings.ingestion)  # fmt: skip
    mask, seen = Mask(interval_set([case + 800], [case + 1000])), [0, 0]
    reader.adapter._chunks = _between(reader.adapter._chunks, mask, seen)
    result = run_episode(reader, "E1", settings, tmp_path / "store")
    assert seen[0] - seen[1] in (1, 2)  # One reading, in every pass over the file.
    last = result.tables["quality_epoch"].iloc[-1]
    # The historical profile ends a recording 1 ms after its last reading, and the
    # slot from 1,200 ms is then no whole slot. The six readings are used all the same.
    ends, slots = (1400, (6, 7)) if name == "four_measure_v2" else (1201, (5, 6))
    assert (last["epoch_start_ms"], last["window_ms"]) == (case, ends)
    assert (last["n_slots_occupied"], last["n_slots_expected"]) == slots
    assert (last["n_supported_pairs"], last["supported_pair_ms"]) == (4, 800)
    # By hand from the six readings, in g; one of the five pairs is 400 ms long.
    xyz = xyz[SIX // 200]
    size = np.linalg.norm(xyz, axis=1)
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / (np.diff(SIX) / 1000)
    by_hand = {
        "original_jerk": (5, steps.mean()),
        "vector_magnitude_native_5hz": (6, size.mean()),
        "enmo_native_5hz": (6, np.maximum(size - 1, 0).mean()),
        "mad_native_5hz": (6, np.abs(size - size.mean()).mean()),
    }
    rows = result.tables["features_epoch"]
    rows = rows[rows["epoch_start_ms"] == case].set_index("measure_id")
    for measure, (n_used, value) in by_hand.items():
        assert rows.loc[measure, "n_used"] == n_used
        scales = {"mg": 1000, "m/s3": G, "m/s^3": G}
        scale = scales.get(str(rows.loc[measure, "unit"]), 1)
        assert rows.loc[measure, "value"] == pytest.approx(scale * value, rel=1e-6)


def test_the_1400_ms_case_beside_the_other_sensors(tmp_path):
    write_acc(tmp_path, T + 200 * np.arange(7), hz=5)
    tables = one_person("2025-06-02", gps=None, ambient_light=None)
    tables["table"] = supplied(("w", T, T + 1400))
    made = study(tmp_path, tables, windows={"kind": "supplied"},
                 sensors={GPS: None, LIGHT: None})  # fmt: skip
    before = run(made).one("sensor_windows", stream=ACC, scope="combined")
    assert (before["n_observations"], before["supported_ms"]) == (7, 1200)
    found = Again(tmp_path, {ACC: [(800, 1000)]})
    after = found.one("sensor_windows", stream=ACC, scope="combined")
    assert (after["n_observations"], after["supported_ms"]) == (6, 4 * 200)
    # No whole epoch of ten seconds lies in the window, before or after.
    assert found.rows("sensor_features", stream=ACC)["value"].isna().all()


def test_stillness_is_a_value_and_a_loss_is_not_stillness(tmp_path):
    write_acc(tmp_path, T + every(0, 4 * MINUTE, 200), hz=5)
    tables = one_person("2025-06-02", gps=None, ambient_light=None)
    windows = [("still", 0, 2 * MINUTE), ("lost", 2 * MINUTE, 4 * MINUTE)]
    tables["table"] = supplied(*[(n, T + a, T + b) for n, a, b in windows])
    sensors = {GPS: None, LIGHT: None, ACC: {"measures": [*FOUR, "no_measure"]}}
    assert run(study(tmp_path, tables, windows={"kind": "supplied"},
                     sensors=sensors)).summary["published"]  # fmt: skip
    found = Again(tmp_path, {ACC: [(2 * MINUTE, 4 * MINUTE)]})
    rows = found.rows("sensor_features", stream=ACC)
    still = rows[rows["window_id"] == "still"].set_index("measure_id")["value"]
    assert (still[["original_jerk", "enmo_native_5hz", "mad_native_5hz"]] == 0).all()
    assert np.isnan(still["no_measure"])  # Asked for, and no reason to fail.
    lost = rows[rows["window_id"] == "lost"]
    assert len(lost) == 5 and lost["value"].isna().all()
    state = found.one("sensor_windows", window_id="lost", stream=ACC, scope="combined")
    assert (state["n_observations"], state["evidence_state"]) == (0, "absent")


def test_a_loss_ends_a_bout_and_is_no_inactivity():
    """Ten minutes at rest, of which the experiment takes the fourth and fifth."""
    times = T + every(0, 10 * MINUTE, 200)
    mask = Mask(interval_set([T + 3 * MINUTE], [T + 5 * MINUTE]))

    def bout(times):
        table = pd.DataFrame({"timestamp_ms": times, "x": 0.0, "y": 0.0, "z": 1.0})
        found = inactive_duration(preprocess(table.assign(unit="g")), tz_name="UTC")
        return found.days.iloc[0]

    whole, less = bout(times), bout(times[mask.keep(times)])
    assert whole["inactive_duration_ms"] == whole["observed_ms"] == 10 * MINUTE - 200
    assert less["observed_ms"] == 8 * MINUTE - 400
    assert less["inactive_duration_ms"] == 5 * MINUTE - 200


# Light ----------------------------------------------------------------------------------


def test_light_fractions_before_and_after_a_reading_is_lost(tmp_path):
    """0, 10, 20 and 30 lux at 0, 1, 2 and 60 s, the first two with a color."""
    colors = [(0.33, 0.35), (0.33, 0.35), (0.0, 0.0), (0.0, 0.0)]
    light(tmp_path, T + np.array([0, 1000, 2000, 60_000]), [0, 10, 20, 30], xy=colors)
    tables = one_person("2025-06-02", gps=None, accelerometer=None)
    windows = [("all", 0, 120_000), ("quiet", 3000, 60_000)]
    tables["table"] = supplied(*[(n, T + a, T + b) for n, a, b in windows])
    made = study(tmp_path, tables, windows={"kind": "supplied"},
                 bins={"widths_ms": [1000]}, sensors={GPS: None, ACC: None})  # fmt: skip
    assert run(made).summary["published"]

    def value(found, window, measure):
        return found.one("sensor_features", window_id=window, measure_id=measure)[
            "value"
        ]

    whole = Again(tmp_path)
    assert value(whole, "all", "zero_fraction") == 1 / 4
    assert value(whole, "all", "color_valid_fraction") == 1 / 2
    quiet = whole.one("sensor_windows", window_id="quiet", stream=LIGHT)
    assert (quiet["n_observations"], quiet["evidence_state"]) == (0, "absent")
    assert whole.rows("sensor_windows")["supported_ms"].isna().all()
    # Without the reading of 20 lux at 2 s nothing stands in its place.
    less = Again(tmp_path, {LIGHT: [(2000, 3000)]})
    assert value(less, "all", "n_valid") == 3
    assert value(less, "all", "zero_fraction") == 1 / 3
    assert value(less, "all", "color_valid_fraction") == 2 / 3
    bins = less.one("joint_occupancy", window_id="all", combination=LIGHT)
    assert (bins["n_bins"], bins["n_occupied"]) == (120, 3)


# Sensors together -----------------------------------------------------------------------


def test_support_between_fixes_and_what_a_lost_fix_takes(tmp_path):
    recordings(tmp_path, [4080])
    windows = ("outer", 0, 11_000), ("mid", 2000, 8000)
    assert run(asked(tmp_path, *windows)).summary["published"]
    found = Again(tmp_path)
    own = found.one("sensor_windows", window_id="mid", stream=GPS, scope="combined")
    assert (own["n_observations"], own["supported_ms"]) == (0, 6000)
    assert found.one("joint_support", window_id="mid", combination=PAIR)[
        "supported_ms"] == 6000  # fmt: skip
    # The fix at 10 s is outside the window, and with it goes the support inside.
    lost = Again(tmp_path, {GPS: [(9000, 11_000)]})
    own = lost.one("sensor_windows", window_id="mid", stream=GPS, scope="combined")
    assert (own["supported_ms"], own["evidence_state"]) == (0, "absent")
    pair = lost.one("joint_support", window_id="mid", combination=PAIR)
    assert (pair["supported_ms"], pair["unknown_ms"]) == (0, 0)


def test_readings_at_once_without_a_whole_bin(tmp_path):
    recordings(tmp_path, [0])
    assert run(asked(tmp_path, ("w", 0, 6000))).summary["published"]
    found = Again(tmp_path)
    assert (found.tables["joint_occupancy"]["n_bins"] == 0).all()
    row = found.one("co_observation", combination=ALL)
    assert (row["state"], row["n_light_in_support"]) == ("observed_together", 1)


def test_an_hour_shared_by_sensors_that_a_loss_kept_apart(tmp_path):
    """All three record all the hour; what is left of them never meets."""
    write_gps(tmp_path, T + every(0, HOUR, 30_000))
    write_acc(tmp_path, T + every(0, HOUR, 200))
    light(tmp_path, T + every(0, HOUR, 10_000))
    made = asked(tmp_path, ("hour", 0, HOUR), bins={"widths_ms": [HOUR, 20 * MINUTE]})
    assert run(made).summary["published"]
    third = 20 * MINUTE
    found = Again(tmp_path, {
        GPS: [(third, HOUR)],
        ACC: [(0, third), (2 * third, HOUR)],
        LIGHT: [(0, 2 * third)],
    })  # fmt: skip
    bins = found.rows("joint_occupancy", combination=ALL).set_index("bin_ms")
    assert bins.loc[HOUR, ["n_bins", "n_occupied"]].tolist() == [1, 1]
    assert bins.loc[third, ["n_bins", "n_occupied"]].tolist() == [3, 0]
    assert found.one("joint_support", combination=PAIR)["supported_ms"] == 0
    row = found.one("co_observation", combination=ALL)
    assert (row["state"], row["basis"]) == ("different_times", "separate_times")


def test_two_phones_keep_the_time_of_the_minutes(tmp_path):
    phones(tmp_path)
    assert run(phone_study(tmp_path, FIRST, SECOND, WIDE)).summary["published"]
    found = Again(tmp_path)
    for population in ("requested", "eligible:main"):
        assert profile(found, ACC, population) == ([120_000, 119_600, 0], [1, 1, 0])


def test_one_minute_and_the_refused_window(tmp_path):
    phones(tmp_path)
    assert run(phone_study(tmp_path, WIDE, FIRST)).summary["published"]
    assert profile(Again(tmp_path)) == ([120_000, 59_800, 60_000], [1, 1, 0])
    # Without phone B in the second minute, the window has one phone and is known.
    alone = Again(tmp_path, {ACC: [(MINUTE, 2 * MINUTE)]})
    assert profile(alone) == ([120_000, 59_800, 0], [1, 1, 0])


def test_the_hour_that_clocks_repeat(tmp_path):
    """02:00 to 03:00 in Berlin on 26 October 2025 comes twice: two hours."""
    start = int(pd.Timestamp("2025-10-26 00:00", tz="UTC").timestamp() * 1000)
    write_acc(tmp_path, every(start, start + 2 * HOUR, 200), hz=5)
    tables = one_person("2025-10-26", gps=None, ambient_light=None)
    tables["table"] = supplied(("both", start, start + 2 * HOUR))
    made = study(
        tmp_path, tables,
        windows={"kind": "supplied", "timezone": "Europe/Berlin"},
        sensors={GPS: None, LIGHT: None, ACC: {"profile": acc_profile()}},
    )  # fmt: skip
    assert run(made).summary["published"]
    offset = start - T
    found = Again(tmp_path, {ACC: [(offset, offset + HOUR)]})
    row = found.one("time_profile", dimension="local_hour", level="02",
                    population="requested", combination=ACC)  # fmt: skip
    # The first of the two is lost, and they are not taken for one.
    assert row["requested_ms"] == 2 * HOUR
    assert (row["n_hours"], row["n_hours_occupied"]) == (2, 1)
    assert whole_time(found, ACC)["requested_ms"] == 2 * HOUR
