"""The multimodal route gives what the workflows of the single sensors give.

GPS is held against the references frozen from commit 555bce2, which the code under
test never made. The accelerometer and light are held against their own runs over the
same windows.
"""

from __future__ import annotations

from pathlib import Path

import gps_synthetic as made
import numpy as np
import pandas as pd
import pytest
import yaml
from ambient_light_synthetic import profile as light_profile
from ambient_light_synthetic import study as light_study
from ambient_light_synthetic import tables_of
from freeze_gps_reference import digest_of, table_of
from multimodal_synthetic import (
    CONFIGS,
    HOUR,
    every,
    light,
    ms,
    one_person,
    run,
    study,
    supplied,
    write_acc,
)
from test_accelerometer_study import reader_for, rows
from test_gps_corrections import conflicting  # noqa: F401 - a fixture
from test_gps_parity import (
    AVERAGED,
    REFERENCE,
    SAME_PANDAS,
    base,  # noqa: F401 - a fixture
    both_nan,
)

from cortex2_engine.accelerometer.study import AccStudyProfile, run_episode
from cortex2_engine.accelerometer.study.profile import load_profile
from cortex2_engine.multimodal.sensors import gps_fields
from cortex2_engine.quality.ambient_light_study import run_ambient_light_study
from cortex2_engine.quality.gps_study import WEEKLY_FILES, run_gps_study
from cortex2_engine.windows.local_time import DAY_MS

NINE = ms("2025-06-02") + 9 * HOUR
#: The two GPS workflows by their short names here.
NAMES = {"weekly": "clinical_weekly", "daily": "daily_ema"}


def gps_study(root, to, workflow: str):
    """The made-up GPS study as a multimodal one, over the same exact days."""
    people = list(made.PEOPLE)
    tables = {
        "enrollments": [(p, f"E-{p}", "2025-01-01", "2025-12-31") for p in people],
        "source_links": [
            {
                "participant_id": p,
                "enrollment_id": f"E-{p}",
                "stream": "gps",
                "source_participant_id": s,
                "evidence": "made up",
            }
            for p, s in made.PEOPLE.items()
        ],
    }
    profile = "clinical_weekly_v1" if workflow == "weekly" else "daily_ema_v1"
    if workflow == "weekly":
        own = pd.read_csv(root / "assessments.csv")
        tables["assessments"] = [
            {
                "window_id": w,
                "enrollment_id": f"E-{p}",
                "assessment_date": str(d)[:10],
            }
            for w, p, d in zip(
                own["clinical_window_id"],
                own["participant_id"],
                own["assessment_date"],
                strict=True,
            )
        ]
        windows = {"kind": "weekly"}
    else:
        tables["table"] = [
            row
            for p in people
            for d in made.EMA_DATES[p]
            for row in supplied((d, ms(d), ms(d) + DAY_MS), person=p,
                                enrollment=f"E-{p}")
        ]  # fmt: skip
        windows = {"kind": "supplied"}
    source = {
        "profile": str(CONFIGS / "gps" / f"{profile}.yaml"),
        "path": str(root / "raw"),
        "references": str(root / "references"),
        "measures": list(gps_fields(NAMES[workflow])),
    }
    return study(
        to,
        tables,
        windows=windows,
        sensors={"gps": source, "accelerometer": None, "ambient_light": None},
    )


def compare(found, before: dict, workflow: str) -> int:
    """Every numeric GPS measure of every window against the frozen table."""
    table = pd.DataFrame(before["rows"], columns=before["columns"])
    name = "clinical_window_id" if workflow == "weekly" else "date"
    person = "participant_id" if "participant_id" in table else "cortex_participant_id"
    rows = found.tables["sensor_features"].astype({"window_id": str})
    rows = rows.set_index(["participant_id", "window_id", "measure_id"])["value"]
    measures = [m for m in gps_fields(NAMES[workflow]) if m in table]
    assert len(measures) > 10
    n = 0
    for old in table.to_dict("records"):
        for measure in measures:
            new = rows.loc[(str(old[person]), str(old[name])[:36], measure)]
            was = old[measure]
            n += 1
            if pd.isna(was):
                assert pd.isna(new), measure
            elif "mean" in measure and not SAME_PANDAS:
                assert abs(new - was) <= AVERAGED * abs(was), measure
            else:
                assert new == was, measure
    return n


@pytest.mark.parametrize(("workflow", "windows"), [("weekly", 6), ("daily", 16)])
def test_gps_equals_the_frozen_reference(base, tmp_path, workflow, windows):  # noqa: F811
    found = run(gps_study(base, tmp_path, workflow))
    assert found.summary["published"], found.summary["errors"]
    assert len(found.tables["windows"]) == windows
    assert compare(found, REFERENCE["tables"][workflow], workflow) > 100
    days = REFERENCE["tables"]["window_days"]
    if workflow == "weekly":
        assert len(days["rows"]) == 42
        # The evidence of a week is the sum over its frozen days.
        table = pd.DataFrame(days["rows"], columns=days["columns"])
        column = next(
            c for c in ("supported_duration_ms", "gps_supported_duration_ms")
            if c in table
        )  # fmt: skip
        sums = table.groupby("clinical_window_id")[column].sum()
        own = found.rows("sensor_windows", scope="combined", stream="gps")
        own = own.set_index("window_id")
        for name, total in sums.items():
            assert own.loc[name, "supported_ms"] == total


@pytest.mark.parametrize("workflow", ["weekly", "daily"])
def test_gps_equals_the_frozen_conflicts(conflicting, tmp_path, workflow):  # noqa: F811
    """Different fixes at one time. Weekly tables were frozen as a hash only."""
    root, before = conflicting
    frozen = before[workflow]
    if workflow == "weekly":
        out = run_gps_study(
            made.study_of(root, output_dir=tmp_path / "own"), made.profile_of()
        )
        table = pd.read_parquet(Path(out["root"]) / "older" / WEEKLY_FILES[1])
        assert digest_of(table) == frozen["weekly"]
        frozen = table_of(table)
    found = run(gps_study(root, tmp_path / "joint", workflow))
    assert found.summary["published"], found.summary["errors"]
    assert compare(found, frozen, workflow) > 100


# Accelerometer ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["four_measure_v2", "digital_clinic_historical_v2"])
def test_accelerometer_equals_its_own_run(tmp_path, name):
    """Both profiles, across a UTC midnight, with a gap, repeats and a window cut."""
    start = ms("2025-06-02 22:00")
    frame = rows(start, 4 * 3600, scale=9.80665)  # in m/s2: converted once
    keep = np.ones(len(frame), dtype=bool)
    keep[9000:9600] = False  # two minutes
    keep[::37] = False
    times = frame["timestamp"].to_numpy()[keep]
    xyz = frame[["x", "y", "z"]].to_numpy()[keep]
    write_acc(tmp_path, times, xyz=xyz)
    again = slice(2000, 2500)
    write_acc(tmp_path, times[again], xyz=xyz[again], number=2)
    windows = [
        ("evening", start, start + 2 * HOUR),
        ("cut", start + 1_234_567, start + 9_876_543),
        ("all", start, start + 4 * HOUR),
    ]
    tables = one_person("2025-06-02", "2025-06-03", gps=None, ambient_light=None)
    tables["table"] = supplied(*windows)
    measures = [
        "original_jerk",
        "vector_magnitude_native_5hz",
        "enmo_native_5hz",
        "mad_native_5hz",
    ]
    found = run(
        study(
            tmp_path,
            tables,
            windows={"kind": "supplied"},
            sensors={
                "gps": None,
                "ambient_light": None,
                "accelerometer": {
                    "profile": str(CONFIGS / "accelerometer" / f"{name}.yaml"),
                    "measures": measures,
                },
            },
        )
    )
    assert found.summary["published"], found.summary["errors"]
    raw = load_profile(CONFIGS / "accelerometer" / f"{name}.yaml")
    raw = AccStudyProfile.model_validate(raw).model_dump()
    raw["time"] |= {"timezone": "UTC", "resolutions": ["window"]}
    raw["context"] = None
    prof = AccStudyProfile.model_validate(raw)
    own = tmp_path / "raw" / "acc"
    files = {p.name: p.read_text() for p in sorted(own.glob("*.csv"))}
    lo, hi = ms("2025-06-02"), ms("2025-06-04")
    reader = reader_for(
        tmp_path / "direct", files, [("X", "P1", "A1", lo, hi)],
        settings=prof.ingestion,
    )  # fmt: skip
    asked = pd.DataFrame(windows, columns=["window_id", "start_ms", "end_ms"])
    asked["episode_id"] = "X"
    direct = run_episode(
        reader, "X", prof, tmp_path / "store", measures=measures, supplied_windows=asked
    )
    expected = direct.tables["features_window"]
    expected = expected.astype({"window_id": str, "measure_id": str, "device_id": str})
    expected = expected.set_index(["window_id", "device_id", "measure_id"])
    ours = found.rows("sensor_features", stream="accelerometer")
    assert len(ours) == len(expected) >= 12
    for row in ours.itertuples():
        theirs = expected.loc[(row.window_id, row.device_id, row.measure_id)]
        # The second file is a device of its own and has nothing in the cut window.
        assert row.value == theirs["value"] or both_nan(row.value, theirs["value"])
        assert row.n_base == theirs["n_epochs_available"]
    assert (ours["value"] > 0).sum() >= 12
    quality = direct.tables["quality_window"]
    seen = found.rows("sensor_windows", scope="device")
    assert len(seen) == (quality["n_native_valid"] > 0).sum()
    quality = quality.astype({"window_id": str, "device_id": str})
    quality = quality.set_index(["window_id", "device_id"])["supported_pair_ms"]
    for row in seen[seen["window_id"] != "cut"].itertuples():
        # Epoch sums divide a pair at an epoch edge: windows on whole epochs agree.
        assert row.supported_ms == quality.loc[(row.window_id, row.device_id)]


# Light --------------------------------------------------------------------------------


def test_light_equals_its_own_run_and_the_day_rule_judges_days(tmp_path):
    """Local days with a decided hour rule: usable hours decide, not days."""
    zone = "America/New_York"
    first, second = ms("2025-06-02 04:00", zone), ms("2025-06-03 04:00", zone)
    rng = np.random.default_rng(1)
    many = every(first + 4 * HOUR, first + 10 * HOUR, 20_000)
    many = many + rng.integers(0, 9000, len(many))
    few = every(second + 4 * HOUR, second + 5 * HOUR, 20_000)
    light(tmp_path, many, rng.integers(0, 3, len(many)).astype(float))
    light(tmp_path, few, number=2)
    raw = light_profile(
        "digital_clinic_v2",
        eligibility__min_hour_readings=30,
        time__resolutions=["day"],
        context=...,
    )
    (tmp_path / "light.yaml").write_text(yaml.safe_dump({"ambient_light": raw}))
    tables = one_person("2025-06-02", "2025-06-03", gps=None, accelerometer=None)
    windows = {"kind": "daily", "timezone": zone, "day_start": "04:00"}
    found = run(
        study(
            tmp_path / "joint",
            tables,
            windows=windows,
            sensors={
                "gps": None,
                "accelerometer": None,
                "ambient_light": {
                    "profile": raw,
                    "path": str(tmp_path / "raw" / "ambient_light"),
                },
            },
            eligibility={"main": {"ambient_light": {"measure": "zero_fraction"}}},
        )
    )
    own = light_study(tmp_path, raw, people=[("P1", "L1", "2025-06-02", "2025-06-03")])
    theirs = tables_of(run_ambient_light_study(own))
    day = theirs["quality_day"].sort_values("start_ms").reset_index(drop=True)
    ours = found.rows("sensor_features", measure_id="zero_fraction")
    assert ours["value"].tolist() == day["zero_fraction"].tolist()
    assert ours["n_base"].tolist() == day["n_valid"].tolist()
    ruled = theirs["eligibility_day"].sort_values("start_ms")["rule_result"]
    assert ruled.tolist() == ["passed", "failed"]
    decided = found.rows("joint_eligibility", combination="ambient_light")
    assert decided["decision"].tolist() == ["eligible", "ineligible"]
    assert set(found.tables["sensor_eligibility"]["rule_set"]) == {"day"}
    eligible = found.one(
        "time_profile",
        population="eligible:main",
        dimension="all",
        combination="ambient_light",
    )
    assert (eligible["requested_ms"], eligible["n_hours_occupied"]) == (24 * HOUR, 6)
