"""Observed-only rules of the accelerometer workflow, on hand-checkable cases.

One section per rule: occupancy and supported time, computation apart from
eligibility, provenance under deletion, sources without a device id, and
versioned products. Synthetic data only.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cortex2_engine import accelerometer
from cortex2_engine.accelerometer import (
    acc_intensity_features,
    preprocess,
    quality_tables,
)
from cortex2_engine.accelerometer.study import (
    AccelerometerExportAdapter,
    AccStudyProfile,
    build_accelerometer_manifest,
    load_profile,
    read_epoch_table,
    read_measure_evidence,
    read_study_table,
    run_accelerometer_study,
    run_episode,
)
from cortex2_engine.accelerometer.study.blocks import other_rate_epochs
from cortex2_engine.accelerometer.study.eligibility import measure_evidence
from cortex2_engine.accelerometer.tables import METADATA_KEY
from cortex2_engine.canonical.reader import EpisodeReader

REPO = Path(__file__).resolve().parents[1]
T0 = 1_735_689_600_000  # 2025-01-01T00:00:00Z
HOUR = 3_600_000
G = 9.80665
MAD = "mad_native_5hz"
FOUR = ["original_jerk", "vector_magnitude_native_5hz", "enmo_native_5hz", MAD]


def signal(t, seed=0):
    """Smooth movement around gravity at the times ``t``: a function of time."""
    s = (np.asarray(t) - T0) / 1000.0
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, 6, 3)
    return pd.DataFrame(
        {
            "timestamp": np.asarray(t, dtype=np.int64),
            "x": 0.05 * np.sin(1.3 * s + p[0]),
            "y": 0.05 * np.sin(0.9 * s + p[1]),
            "z": 1 + 0.02 * np.sin(1.7 * s + p[2]),
        }
    )


def regular(start, seconds):
    """Times 200 ms apart, 100 ms into the occupancy bins."""
    return start + 100 + 200 * np.arange(int(seconds * 5))


def profile(**section):
    section.setdefault("time", {"timezone": "UTC", "resolutions": ["hour", "study"]})
    return AccStudyProfile.model_validate(section)


def reader_for(folder, files, start, end, *, allow_reads=True):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, frame in enumerate(files):
        paths.append(folder / f"acc_U1_{i + 1}.csv")
        data = frame.to_csv(index=False, float_format="%.17g")
        if not paths[-1].exists() or paths[-1].read_text() != data:
            paths[-1].write_text(data)  # an equal file keeps its scan
    adapter = AccelerometerExportAdapter(
        study_id="s",
        records=build_accelerometer_manifest(paths),
        allow_reads=allow_reads,
    )
    episodes = pd.DataFrame(
        [("s", "E1", "P1", "U1", start, end)],
        columns=["study_id", "episode_id", "participant_id"]
        + ["source_participant_id", "start_ms", "end_ms"],
    )
    return EpisodeReader(adapter, episodes)


def run(tmp_path, files, start=T0, end=T0 + HOUR, prof=None, **kwargs):
    reader = reader_for(tmp_path / "raw", files, start, end)
    return run_episode(reader, "E1", prof or profile(), tmp_path / "store", **kwargs)


def values(result, measure, column="value"):
    table = result.tables["features_epoch"]
    part = table[table["measure_id"] == measure]
    return part.sort_values(["device_id", "epoch_start_ms"])[column].to_numpy(
        dtype=float, na_value=np.nan
    )


# Occupancy and supported time --------------------------------------------------


def test_the_1400_ms_window_of_an_established_5_hz_recording(tmp_path):
    # 0-600, 1000, 1200 ms, at the end of 10 min at 5 Hz that establish the
    # rate; the last three are missing, so 800 ms lie before the case. Bins
    # start at 0; the interval of 400 ms is no supported pair but is
    # a pair of the original jerk.
    a = T0 + 600_000
    case = a + np.array([0, 200, 400, 600, 1000, 1200])
    frame = signal(np.r_[T0 + 200 * np.arange(2997), case])
    result = run(tmp_path, [frame], end=a + 1_400)
    last = result.tables["quality_epoch"].iloc[-1]
    assert last["epoch_start_ms"] == a and last["window_ms"] == 1_400
    assert (last["n_slots_occupied"], last["n_slots_expected"]) == (6, 7)
    assert last["n_supported_pairs"] == 4 and last["supported_pair_ms"] == 800
    assert last["n_native_eligible"] == 6  # no reading is added at a boundary
    assert (
        len(preprocess(frame.rename(columns={"timestamp": "timestamp_ms"})).segments)
        == 1
    )
    # The original jerk uses all five pairs, the 400 ms one included.
    assert values(result, "original_jerk", "n_used")[-1] == 5
    alone = run(tmp_path / "alone", [signal(case).assign(unit="g")], a, a + 1_400)
    assert values(alone, "original_jerk", "n_used").tolist() == [5]
    # A partial epoch keeps its value and fails the full-epoch rule.
    rules = result.tables["eligibility_epoch"]
    rules = rules[rules["epoch_start_ms"] == a]
    assert rules["is_computable"].all()
    assert set(rules["reason"].astype(str)) == {"partial_epoch"}


def test_other_rate_follows_segment_bounds():
    segments = pd.DataFrame(
        {
            "nominal_hz": [5.0, 10.0, np.nan],
            "start_ms": [0, 20_000, 49_999],
            "end_ms": [19_800, 29_999, 50_000],
        }
    )
    got = other_rate_epochs(segments, 0, 7)
    assert got.tolist() == [False, False, True, False, True, True, False]
    # A segment that starts at an epoch's end does not touch that epoch, and
    # segments outside the asked epochs change nothing.
    assert other_rate_epochs(segments, 3, 1).tolist() == [False]
    assert other_rate_epochs(segments, 100, 2).tolist() == [False, False]


# Computation and eligibility ---------------------------------------------------


def test_mad_exists_whatever_its_candidate_rule_says(tmp_path):
    t = regular(T0, 600)
    thin = (t >= T0 + 300_000) & (np.arange(t.size) % 5 == 0)  # 40 of 50 left
    result = run(tmp_path, [signal(t[~thin])], end=T0 + 600_000)
    quality = result.tables["quality_epoch"]
    assert set(quality["n_slots_occupied"]) == {50, 40}
    evidence = measure_evidence(
        quality,
        result.tables["features_epoch"].query("measure_id == @MAD"),
        result.tables["eligibility_epoch"].query("target == @MAD"),
    )
    assert len(evidence) == 60 and evidence["is_computable"].all()
    assert (evidence["n_used"] == evidence["n_slots_occupied"]).all()
    failed = evidence[evidence["n_slots_occupied"] == 40]
    assert set(failed["rule_result"]) == {"failed"} and failed["value"].notna().all()
    assert set(failed["reason"]) == {"low_occupancy"}
    assert set(evidence["rule_status"]) == {"candidate"}
    assert evidence["is_eligible"].isna().all()
    # Without a rule set for the measure, the rule is unassessed, not failed.
    bare = measure_evidence(
        quality, result.tables["features_epoch"].query("measure_id == @MAD"), None
    )
    assert set(bare["rule_result"]) == {"unassessed"}
    assert bare["is_eligible"].isna().all()


def test_zero_unavailable_failed_and_unassessed_are_distinct(tmp_path):
    # 10 min constant at (0, 0, 1) g, 5 min silent.
    t = regular(T0, 600)
    still = pd.DataFrame({"timestamp": t, "x": 0.0, "y": 0.0, "z": 1.0, "unit": "g"})
    result = run(tmp_path, [still], end=T0 + 900_000)
    table = result.tables["eligibility_epoch"]
    own = table[table["target"] == "enmo_native_5hz"].reset_index(drop=True)
    enmo = values(result, "enmo_native_5hz")
    assert (enmo[:60] == 0).all() and np.isnan(enmo[60:]).all()
    assert list(own["rule_result"][:59]) == ["passed"] * 59  # an observed zero
    assert own["is_computable"][:60].all() and own["is_eligible"][:59].all()
    assert set(own["rule_result"][60:]) == {"unavailable"}
    assert not own["is_eligible"][60:].any()


def test_changing_the_candidate_rule_needs_no_raw_read(tmp_path):
    frame = signal(np.delete(regular(T0, 600), np.arange(1500, 3000, 5)))
    first = run(tmp_path, [frame], end=T0 + 600_000)
    closed = reader_for(tmp_path / "raw", [frame], T0, T0 + 600_000, allow_reads=False)
    section = load_profile(REPO / "configs/accelerometer/four_measure_v2.yaml")
    section["time"] = {"timezone": "UTC", "resolutions": ["hour", "study"]}
    section.pop("context")
    rules = section["eligibility"]["mad_candidate_v1"]
    rules["min_occupied_slots"] = rules["min_n_used"] = {MAD: 40}
    second = run_episode(closed, "E1", profile(**section), tmp_path / "store")
    assert not second.status["raw_read"] and closed.adapter.n_files_opened == 0
    n = []
    for result in (first, second):
        table = result.tables["eligibility_epoch"]
        own = table[table["profile"] == "mad_candidate_v1"]
        n.append(int((own["rule_result"] == "passed").sum()))
    assert 0 < n[0] < n[1]
    assert np.array_equal(values(first, MAD), values(second, MAD))


def test_a_mask_named_for_four_measures_holds_four():
    three = {"kind": "common", "measures": FOUR[:3]}
    with pytest.raises(ValueError, match="four reporting measures"):
        profile(eligibility={"four_measure_common_v3": three})
    with pytest.raises(ValueError, match="rule_status: candidate"):
        profile(eligibility={"mine": {"kind": "common", "measures": FOUR}})
    profile(eligibility={"three_measure_mine": three})


# Provenance ---------------------------------------------------------------------


def native_view(frame):
    raw = frame.rename(columns={"timestamp": "timestamp_ms"}).assign(unit="g")
    pre = preprocess(raw, window=(T0, T0 + 600_000))
    q = quality_tables(pre)
    f = acc_intensity_features(pre, q.report).epochs
    return pre, q.epochs, f


def assert_delivered(pre, frame):
    """Every eligible reading is one delivered row, value and time."""
    nat = pre.native[pre.native["segment_id"] >= 0]
    keys = ["timestamp_ms", "x_g", "y_g", "z_g"]
    rows = set(map(tuple, frame[["timestamp", "x", "y", "z"]].to_numpy()))
    assert set(map(tuple, nat[keys].to_numpy(dtype=float))) <= rows
    return nat


def test_deleting_a_row_never_creates_one():
    frame = signal(regular(T0, 600))
    k = 1_510  # inside epoch 30
    copy = frame.iloc[[k]]
    other = copy.assign(x=copy["x"] + 0.5)
    epoch = 30
    base, q0, f0 = native_view(frame)
    n0 = len(assert_delivered(base, frame))

    def mad_n(f):
        return int(f[f["feature"] == MAD]["n_used"].iloc[epoch])

    # A unique accepted reading: one input and one bin fewer, two pairs fewer.
    cut = frame.drop(index=k)
    pre, q, f = native_view(cut)
    assert len(assert_delivered(pre, cut)) == n0 - 1
    assert mad_n(f) == mad_n(f0) - 1 == 49
    assert q["n_slots_occupied"][epoch] == q0["n_slots_occupied"][epoch] - 1
    assert q["supported_pair_ms"].sum() == q0["supported_pair_ms"].sum() - 400
    changed = f["value"].to_numpy() != f0["value"].to_numpy()
    assert set(f["epoch_start_ms"][changed]) == {T0 + epoch * 10_000}
    # An exact duplicate: with or without it, the same readings and values.
    twice = pd.concat([frame, copy], ignore_index=True)
    pre, q, f = native_view(twice)
    assert len(assert_delivered(pre, twice)) == n0
    pd.testing.assert_series_equal(f["value"], f0["value"])
    # A conflicting row: neither value is used. Removing it, whichever of the
    # two goes, makes the one that stays eligible.
    clash = pd.concat([frame, other], ignore_index=True)
    pre, q, f = native_view(clash)
    assert len(assert_delivered(pre, clash)) == n0 - 1 and mad_n(f) == 49
    for keep in (copy, other):
        left = pd.concat([cut, keep], ignore_index=True)
        pre, _, f = native_view(left)
        nat = assert_delivered(pre, left)
        assert len(nat) == n0 and mad_n(f) == 50
        got = nat.loc[nat["timestamp_ms"] == frame["timestamp"][k], "x_g"]
        assert got.tolist() == keep["x"].tolist()


# Sources without a device id ----------------------------------------------------


def unknown_facts(result):
    row = result.tables["integrity"].iloc[0]
    return tuple(
        int(row[c])
        for c in ("n_unknown_sources", "n_unknown_overlaps", "n_joins_withheld")
    )


def test_a_split_of_one_device_equals_the_unsplit_recording(tmp_path):
    frame = signal(regular(T0, 1200)).assign(device_id="phone")
    whole = run(tmp_path / "a", [frame])
    parts = [frame.iloc[a:b] for a, b in itertools.pairwise([0, 1111, 4007, 6000])]
    split = run(tmp_path / "b", parts)
    assert unknown_facts(split) == (0, 0, 0)
    audit = split.tables["sampling"].iloc[0]
    assert audit["device_id"] == "phone" and audit["device_evidence"] == "declared"
    for name in ("quality_epoch", "features_epoch"):
        pd.testing.assert_frame_equal(whole.tables[name], split.tables[name])
    # Without the id, the same perfectly timed files stay three sources.
    bare = run(tmp_path / "c", [p.drop(columns="device_id") for p in parts])
    assert unknown_facts(bare) == (3, 0, 2)
    pairs = [
        np.nansum(values(r, "original_jerk", "n_used")) for r in (whole, split, bare)
    ]
    assert pairs == [5_999, 5_999, 5_997]


def test_a_repeated_export_of_one_device_is_one_recording(tmp_path):
    # One device id: the 2000 repeated readings count once.
    frame = signal(regular(T0, 1200)).assign(device_id="phone")
    result = run(tmp_path / "a", [frame.iloc[:4000], frame.iloc[2000:]])
    assert unknown_facts(result) == (0, 0, 0)
    assert result.tables["sampling"]["n_exact_replay_rows"].tolist() == [2_000]
    clean = run(tmp_path / "b", [frame])
    for name in FOUR:
        assert np.array_equal(values(result, name), values(clean, name), True)


def test_overlapping_files_that_disagree_are_never_joined(tmp_path):
    # The same times, other values: an export conflict or two devices. Neither
    # can be shown, so each keeps its own rows, pairs and values.
    t = regular(T0, 1200)
    a, b = signal(t, 1), signal(t, 2)
    both = run(tmp_path / "ab", [a, b])
    assert unknown_facts(both) == (2, 1, 0)
    audit = both.tables["sampling"]
    assert set(audit["device_state"]) == {"unknown_isolated"}
    assert list(audit["n_same_ms_conflict"]) == [0, 0]
    alone = [run(tmp_path / str(i), [f]) for i, f in enumerate((a, b))]
    for name in FOUR:
        want = np.concatenate([values(r, name) for r in alone])
        assert np.array_equal(values(both, name), want, True)


def test_no_pair_or_bout_crosses_unrelated_files(tmp_path):
    # The second file starts 300 ms after the first ends, off its phase: near
    # enough for an original jerk pair, but not shown to be the same device.
    a = regular(T0, 600)
    b = a[-1] + 300 + 200 * np.arange(3000)
    files = [signal(a), signal(b)]
    result = run(tmp_path / "ab", files, prof=profile(context={"streams": []}))
    assert unknown_facts(result) == (2, 0, 1)  # one join withheld
    joined = run(tmp_path / "whole", [pd.concat(files)])
    pairs = [np.nansum(values(r, "original_jerk", "n_used")) for r in (result, joined)]
    assert pairs[0] == pairs[1] - 1 == 5_998  # the loss, one pair
    assert result.tables["quality_epoch"]["supported_pair_ms"].sum() == 2 * 599_800


def test_a_unit_is_not_carried_to_another_source(tmp_path):
    # Still gravity in m/s2 resolves the unit of its own file. The other file,
    # hours later, only moves: its unit stays unknown instead of borrowed.
    still = signal(regular(T0, 600))
    still[["x", "y", "z"]] *= G
    t = regular(T0 + 3 * HOUR, 600)
    s = t / 1000
    moving = pd.DataFrame(
        {
            "timestamp": t,
            "x": 9 * np.sin(5 * s),
            "y": 9 * np.sin(7 * s),
            "z": 9 * np.sin(11 * s),
        }
    )
    apart = run(tmp_path / "a", [still, moving], end=T0 + 4 * HOUR)
    units = apart.tables["sampling"].set_index("device_id")["units_resolved"]
    assert units.astype(str).to_dict() == {
        "<unidentified>-1": "m_s2",
        "<unidentified>-2": "unknown",
    }
    # A verified device id establishes the identity and allows it.
    known = [f.assign(device_id="phone") for f in (still, moving)]
    one = run(tmp_path / "b", known, end=T0 + 4 * HOUR)
    assert one.tables["sampling"]["units_resolved"].astype(str).tolist() == ["m_s2"]


def test_blank_ids_are_no_identity(tmp_path):
    t = regular(T0, 1200)
    named = signal(t, 1).assign(device_id="phone")
    for i, blank in enumerate(["", "NaN", None, " unknown "]):
        other = signal(t + 60, 2).assign(device_id=blank)
        result = run(tmp_path / str(i), [named, other])
        audit = result.tables["sampling"].set_index("device_id")
        assert audit["device_state"].astype(str).to_dict() == {
            "phone": "declared",
            "unknown": "unknown_isolated",
        }
        assert audit["n_multi_source_tests_flagged"].sum() == 0
        assert (audit["n_ms"] == 6_000).all()


# Versions and stored products ---------------------------------------------------


def test_retired_names_are_gone_from_the_package():
    for name in ("grid_5hz", "feature_tables", "gap_carry"):
        assert not hasattr(accelerometer, name)


@pytest.mark.parametrize(
    "section, message",
    [
        ({"measures": ["mad_uniform_5hz"]}, "mad_uniform_5hz"),
        ({"signal": {"include_gap_filled": True}}, "include_gap_filled"),
        ({"signal": {"gap_carry": "midpoint"}}, "gap_carry"),
        ({"profile": "four_measure", "profile_version": "1"}, "version 1 is retired"),
        (
            {
                "eligibility": {
                    "m": {
                        "kind": "common",
                        "measures": FOUR[:3],
                        "min_slot_coverage": 0.9,
                    }
                }
            },
            "min_slot_coverage",
        ),
    ],
)
def test_retired_requests_are_refused(section, message):
    with pytest.raises(ValueError, match=message):
        profile(**section)


def study(tmp_path):
    (tmp_path / "raw").mkdir()
    signal(regular(T0 + HOUR, 600)).to_csv(tmp_path / "raw/acc_U1_1.csv", index=False)
    pd.DataFrame(
        [("P1", "U1", "2025-01-01", "2025-01-01")],
        columns=["participant_id", "mindlamp_uid", "clinical_start", "clinical_end"],
    ).to_csv(tmp_path / "windows.csv", index=False)
    config = tmp_path / "study.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "name": "s",
                "timezone": "UTC",
                "output_dir": "out",
                "windows": {"path": "windows.csv"},
                "streams": {
                    "accelerometer": {
                        "path": "raw",
                        "filename_pattern": "acc_*.csv",
                    }
                },
                "accelerometer": {"time": {"study_dates": "utc"}},
            }
        )
    )
    return config


def rewrite_footer(path, **changes):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    footer = {**json.loads(table.schema.metadata[METADATA_KEY]), **changes}
    meta = {**table.schema.metadata, METADATA_KEY: json.dumps(footer).encode()}
    pq.write_table(table.replace_schema_metadata(meta), path)


def test_old_outputs_are_neither_read_nor_replaced(tmp_path):
    config = study(tmp_path)
    old = tmp_path / "out" / "accelerometer" / "four_measure"
    (old / "tables").mkdir(parents=True)
    (old / "tables" / "features_day.parquet").write_bytes(b"an earlier output")
    (old / "products").mkdir()
    before = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in old.rglob("*")
        if p.is_file()
    }
    out = run_accelerometer_study(config)
    root = Path(out["root"])
    assert root.parts[-2:] == ("accelerometer_observed", "four_measure")
    assert out["n_raw_reads"] == 1 and out["published"]
    after = {
        p: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in old.rglob("*")
        if p.is_file()
    }
    assert after == before
    # One measure with its evidence, from the stored study.
    evidence = read_measure_evidence(root, MAD)
    assert set(evidence["rule_result"]) == {"passed", "failed", "unavailable"} or set(
        evidence["rule_result"]
    ) == {"passed", "unavailable"}
    table = read_epoch_table(root, "features_epoch", member=MAD)
    assert len(evidence) == len(table)
    # A study table of the earlier schema version is refused on reading.
    path = root / "tables" / "features_day.parquet"
    copy = tmp_path / "copy.parquet"
    copy.write_bytes(path.read_bytes())
    rewrite_footer(copy, schema_version="1.0")
    with pytest.raises(ValueError, match="version"):
        read_study_table(copy)


def test_a_stored_stage_of_another_code_version_is_recomputed(tmp_path, monkeypatch):
    from cortex2_engine.accelerometer.study import tables as study_tables

    frame = signal(regular(T0, 600))
    first = run(tmp_path, [frame], end=T0 + 600_000)
    assert run(tmp_path, [frame], end=T0 + 600_000).status["raw_read"] is False
    for module in ("episode", "study"):
        target = f"cortex2_engine.accelerometer.study.{module}.STUDY_CODE_VERSION"
        monkeypatch.setattr(target, "accs-other", raising=False)
    monkeypatch.setattr(study_tables, "STUDY_CODE_VERSION", "accs-other")
    again = run(tmp_path, [frame], end=T0 + 600_000)
    assert again.status["raw_read"]
    pd.testing.assert_frame_equal(
        first.tables["features_epoch"], again.tables["features_epoch"]
    )
