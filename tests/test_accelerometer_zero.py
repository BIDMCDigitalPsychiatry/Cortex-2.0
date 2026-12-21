"""Exact zeros: validity, feature eligibility and configuration.

The zero rule on small synthetic records (seconds long). An exact
(0, 0, 0) is valid and flagged ``is_ambiguous_zero``; ``segment_id >= 0`` is
the one feature-eligibility test; ``exclude_ambiguous_zero`` (default True)
is the only switch. Zero duration is not evaluated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cortex2_engine.accelerometer import (
    AccPreprocessConfig,
    grid_5hz,
    preprocess,
    quality_tables,
)
from cortex2_engine.accelerometer.sampling import INVALID_REASONS

T0 = 1_700_000_400_000  # a multiple of 10 s
AXES = ["x_g", "y_g", "z_g"]
INCLUDE = AccPreprocessConfig(exclude_ambiguous_zero=False)


def record(rate, seconds, xyz=(0.0, 0.0, 1.0)) -> pd.DataFrame:
    """A record declared in g at a regular rate, constant ``xyz`` by default."""
    n = round(rate * seconds)
    t = T0 + np.round(np.arange(n) * 1000 / rate).astype(np.int64)
    v = np.tile(np.asarray(xyz, dtype=float), (n, 1))
    return pd.DataFrame(
        {"timestamp_ms": t, "x": v[:, 0], "y": v[:, 1], "z": v[:, 2], "unit": "g"}
    )


def motion(rate, seconds) -> pd.DataFrame:
    """1 Hz movement with gravity on z (evidence.md, Exact zeros)."""
    df = record(rate, seconds)
    w = 2 * np.pi * (df["timestamp_ms"].to_numpy() - T0) / 1000
    df["x"], df["y"] = 0.3 * np.sin(w), 0.2 * np.cos(w)
    df["z"] = 1 + 0.3 * np.sin(w + 0.5)
    return df


def run(df, config=None, seconds=20):
    res = preprocess(df, config, window=(T0, T0 + seconds * 1000))
    return res, grid_5hz(res.native, res.segments)


def eligible(res) -> np.ndarray:
    return (res.native["segment_id"] >= 0).to_numpy()


# --------------------------------------------------------------- native rows
def test_confirmed_invalid_ambiguous_zero_and_low_magnitude_are_distinct():
    df = record(5, 20)
    df.loc[10, ["x", "y", "z"]] = 0.0  # ambiguous zero
    df.loc[11, ["x", "y", "z"]] = -0.0  # -0.0 is an exact zero too
    df.loc[20, "x"] = 40.0  # confirmed invalid: out of range
    df.loc[30, "x"] = np.nan  # confirmed invalid: non-finite
    df.loc[40, ["x", "y", "z"]] = (0.0, 0.0, 0.001)  # low magnitudes
    df.loc[41, ["x", "y", "z"]] = (0.0, 0.0, 1e-12)
    df.loc[42, ["x", "y", "z"]] = (0.0, 0.5, 0.0)  # a partial zero
    assert not any("zero" in r for r in INVALID_REASONS)
    for config, zero_eligible in ((None, False), (INCLUDE, True)):
        res, _ = run(df, config)
        nat = res.native
        words = nat["invalid_reason"].astype(object).tolist()
        assert words[20] == "out_of_range" and words[30] == "non_finite"
        assert nat["is_valid"].sum() == len(df) - 2
        assert nat.index[nat["is_ambiguous_zero"]].tolist() == [10, 11]
        assert (nat.loc[[10, 11], AXES].to_numpy() == 0).all()  # values kept
        assert eligible(res)[[10, 11]].tolist() == [zero_eligible] * 2
        assert eligible(res)[[40, 41, 42]].all()  # low magnitude: eligible
        assert not eligible(res)[[20, 30]].any()


def test_exact_copies_of_a_zero_are_one_flagged_row():
    df = record(5, 20)
    df.loc[10, ["x", "y", "z"]] = 0.0
    copies = df.loc[[10, 10]].copy()
    copies.loc[:, ["x", "y", "z"]] = -0.0
    res, _ = run(pd.concat([df, copies], ignore_index=True))
    row = res.native.iloc[10]
    assert row["n_merged"] == 1 and row["value_source"] == "observed"
    assert row["is_ambiguous_zero"] and row["is_valid"]
    assert res.report["zero"]["n_ms"] == 1


def test_a_conflict_with_zero_mean_is_not_flagged():
    # Two distinct values whose mean is exactly (0, 0, 0): never averaged,
    # so unresolved (NaN, source_ambiguous) and never an ambiguous zero.
    df = record(5, 20)
    other = df.loc[[10]].copy()
    other[["x", "y", "z"]] = (-0.0, -0.0, -1.0)
    for config in (None, INCLUDE):
        res, _ = run(pd.concat([df, other], ignore_index=True), config)
        row = res.native.iloc[10]
        assert row["value_source"] == "unresolved" and row["n_merged"] == 2
        assert row["invalid_reason"] == "source_ambiguous"
        assert np.isnan(row[AXES].to_numpy(float)).all()
        assert not row["is_ambiguous_zero"] and not eligible(res)[10]


@pytest.mark.parametrize("exclude_batch", [True, False])
def test_zero_in_a_batch_run(exclude_batch):
    df = record(5, 20)
    tb = int(df["timestamp_ms"].iloc[50]) + 50
    burst = record(5, 1).iloc[:3].assign(timestamp_ms=[tb, tb + 1, tb + 2])
    burst.loc[1, ["x", "y", "z"]] = 0.0
    config = AccPreprocessConfig(exclude_batch=exclude_batch)
    res, grid = run(pd.concat([df, burst], ignore_index=True), config)
    row = res.native.set_index("timestamp_ms").loc[tb + 1]
    assert row["is_batch"] and row["is_ambiguous_zero"]
    assert row["is_valid"] != exclude_batch  # batch_timing or valid
    assert row["segment_id"] == -1  # not eligible either way
    assert res.report["batch"]["n_ms_value_ok"] == 3  # a zero passes the checks
    # Quality counts valid zeros only: an invalid zero is not in the count.
    q = quality_tables(res, grid)
    assert q.epochs["n_native_ambiguous_zero"].sum() == (not exclude_batch)


@pytest.mark.parametrize("n_zero", [1, 5, 50, 300])
def test_no_duration_rule(n_zero):
    # 0.2 s to 60 s of zeros in a 120 s record: each row is judged alone.
    df = record(5, 120)
    df.loc[100 : 99 + n_zero, ["x", "y", "z"]] = 0.0
    zero = np.zeros(len(df), dtype=bool)
    zero[100 : 100 + n_zero] = True
    for config in (None, INCLUDE):
        res, _ = run(df, config, seconds=120)
        assert res.native["is_valid"].all()
        assert np.array_equal(res.native["is_ambiguous_zero"].to_numpy(), zero)
        assert np.array_equal(eligible(res), ~zero if config is None else ~zero | zero)
        assert res.report["zero"]["n_valid"] == n_zero


def test_constant_acceleration_is_eligible():
    for xyz in ((0.3, -0.2, 0.95), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)):
        res, grid = run(record(5, 120, xyz), seconds=120)
        assert eligible(res).all() and not res.native["is_ambiguous_zero"].any()
        assert len(grid) == 600 and grid["is_valid"].all()


# --------------------------------------------------------- inclusion effects
def test_inclusion_and_exclusion_on_the_slot_path():
    # 0.4 s of zeros at 5 s in a still 5 Hz record. Excluded, the two slots
    # are gap-filled from the neighbours (never zero); included, they hold
    # the zeros. Native rows and validity do not depend on the switch.
    df = record(5, 20)
    df.loc[25:26, ["x", "y", "z"]] = 0.0
    tau = df["timestamp_ms"].iloc[25:27].to_numpy()
    out, g_out = run(df)
    inc, g_inc = run(df, INCLUDE)
    for col in ("x_g", "y_g", "z_g", "is_valid", "invalid_reason", "is_ambiguous_zero"):
        pd.testing.assert_series_equal(out.native[col], inc.native[col])
    a, b = (g.set_index("timestamp_ms").loc[tau] for g in (g_out, g_inc))
    assert (a["value_source"] == "interpolated").all() and a["is_gap_filled"].all()
    np.testing.assert_array_equal(a[AXES].to_numpy(), [[0.0, 0.0, 1.0]] * 2)
    assert (b["value_source"] == "native_sample").all()
    assert (b[AXES].to_numpy() == 0).all()
    n_valid = out.report["native"]["n_valid"]
    assert out.report["native"]["n_feature_eligible"] == n_valid - 2
    assert inc.report["native"]["n_feature_eligible"] == n_valid


def test_default_grid_ignores_the_zero_rows():
    # By default the grid is the grid of the record without its zero rows,
    # as before zeros became valid.
    df = motion(5, 20)
    df.loc[[25, 60, 61, 62], ["x", "y", "z"]] = 0.0
    _, grid = run(df)
    zero = (df[["x", "y", "z"]] == 0).all(axis=1)
    _, without = run(df[~zero].reset_index(drop=True))
    pd.testing.assert_frame_equal(grid, without, check_exact=True)


def test_inclusion_on_the_anti_alias_path_is_local():
    # One zero at 10 s in 50 Hz movement: including it changes only slots
    # within edge_ms of it.
    df = motion(50, 20)
    df.loc[500, ["x", "y", "z"]] = 0.0
    t_zero = int(df["timestamp_ms"].iloc[500])
    out, g_out = run(df)
    _, g_inc = run(df, INCLUDE)
    assert g_out["timestamp_ms"].equals(g_inc["timestamp_ms"])
    cols = [*AXES, "is_gap_filled", "filter_gap_weight"]
    differs = ~(g_out[cols] == g_inc[cols]).all(axis=1).to_numpy()
    edge = out.segments["edge_ms"].iloc[0]
    near = np.abs(g_out["timestamp_ms"].to_numpy() - t_zero) <= edge
    assert differs.any() and not (differs & ~near).any()


def test_magnitude_features_follow_the_rule():
    # The first 10 s of a still record with one zero at 5 s (5 Hz), read
    # from the eligible native rows: excluded, VM 1 g and MAD 0; included,
    # VM 0.98 g and MAD 39.2 mg (docs/accelerometer/evidence.md, Exact zeros).
    df = record(5, 20)
    df.loc[25, ["x", "y", "z"]] = 0.0
    for config, vm_mean, mad_mg in ((None, 1.0, 0.0), (INCLUDE, 0.98, 39.2)):
        res, _ = run(df, config)
        nat = res.native[(res.native["segment_id"] >= 0).to_numpy()]
        nat = nat[nat["timestamp_ms"] < T0 + 10_000]
        vm = np.sqrt((nat[AXES].to_numpy() ** 2).sum(axis=1))
        assert vm.mean() == pytest.approx(vm_mean, abs=1e-12)
        assert 1000 * np.abs(vm - vm.mean()).mean() == pytest.approx(mad_mg, abs=1e-9)
        assert np.maximum(vm - 1, 0).mean() == 0  # ENMO 0 either way


# ------------------------------------------------------------------ quality
def test_all_zero_epoch():
    # 10-20 s all zeros: delivered (measure 1 is 1), not eligible (its
    # eligible variant is 0), and no supported slot (coverage 0); included,
    # all three are 1. Xm = 10 s x 5 Hz = 50 (rate-known completeness).
    df = record(5, 30)
    df.loc[50:99, ["x", "y", "z"]] = 0.0
    for config, eligible_share, cov in ((None, 0, 0), (INCLUDE, 1, 50)):
        res, grid = run(df, config, seconds=30)
        e = quality_tables(res, grid).epochs.iloc[1]
        xm = e["native_expected_measured"]
        assert xm == 50
        assert e["n_native_valid_binned"] / xm == 1
        assert e["n_native_eligible_binned"] / xm == eligible_share
        assert e["n_native_ambiguous_zero"] == 50
        supported = e[["n_grid_slot_assigned", "n_grid_interp_supported"]].sum()
        assert supported == cov and e["n_grid_expected"] == 50


def test_shortfall_parts_with_ambiguous_zeros():
    # sample_shortfall_eligible = sample_shortfall + (Vb - Eb), and Vb - Eb
    # is the excluded zeros (all in run_binned time here).
    df = record(5, 30)
    df.loc[[10, 70, 71], ["x", "y", "z"]] = 0.0
    df.loc[40, "x"] = 40.0  # out of range: in the invalid part, not the zero part
    for config, part in ((None, 3), (INCLUDE, 0)):
        res, grid = run(df, config, seconds=30)
        q = quality_tables(res, grid)
        ep = q.epochs.sum()
        # Xm: run support [0, 29.9 s) at the observed 5 Hz.
        xm = ep["native_expected_measured"]
        assert xm == 149.5
        shortfall = xm - ep["n_native_valid_binned"]  # 149.5 - 149
        assert shortfall == 0.5
        assert xm - ep["n_native_eligible_binned"] == 0.5 + part
        assert ep["n_native_ambiguous_zero"] == 3
        # The invalid part is the out-of-range row only.
        assert ep["n_native_rows_run_binned"] - ep["n_native_valid_binned"] == 1
        assert q.report["exclude_ambiguous_zero"] is (config is None)


def test_quality_intervals_and_calibration_use_eligible_rows():
    # Intervals, their histogram, the longest stretch and the calibration
    # blocks follow segment_id >= 0: by default they equal those of the
    # record without its zero rows; inclusion changes them. Six zeros in the
    # 5-10 s block leave 19 eligible of 25 expected (< 80 %: not full).
    df = motion(5, 30)
    zero_rows = [26, 28, 30, 32, 34, 36, 60, 61, 62]
    df.loc[zero_rows, ["x", "y", "z"]] = 0.0
    keep = ~df.index.isin(zero_rows)

    def quality(d, config=None):
        res, grid = run(d, config, seconds=30)
        return quality_tables(res, grid, tz_name="UTC")

    out, inc = quality(df), quality(df, INCLUDE)
    without = quality(df[keep].reset_index(drop=True))
    cols = [
        "n_valid_intervals",
        "n_intervals_bridging_missing",
        "ms_intervals_bridging_missing",
    ]
    rec = ["longest_no_valid_ms", "n_segment_gaps", "cal_n_full_blocks"]
    pd.testing.assert_frame_equal(out.epochs[cols], without.epochs[cols])
    pd.testing.assert_frame_equal(out.histograms, without.histograms)
    pd.testing.assert_frame_equal(out.record[rec], without.record[rec])
    assert inc.epochs["n_valid_intervals"].sum() > out.epochs["n_valid_intervals"].sum()
    assert (
        inc.record["cal_n_full_blocks"].iloc[0]
        > out.record["cal_n_full_blocks"].iloc[0]
    )


def test_eligible_zeros_in_uncertain_time():
    # Zeros inside an irregular (uncertain) run: valid in both settings,
    # eligible only when included.
    steps = np.random.default_rng(3).integers(100, 401, 80)
    t = T0 + np.r_[0, np.cumsum(steps)][:80]
    df = pd.DataFrame({"timestamp_ms": t, "x": 0.0, "y": 0.2, "z": 1.0, "unit": "g"})
    df.loc[[20, 21, 40], ["x", "y", "z"]] = 0.0
    for config, n_left_out in ((None, 3), (INCLUDE, 0)):
        res, grid = run(df, config)
        assert res.runs["rate_fit"].astype(str).tolist() == ["irregular"]
        ep = quality_tables(res, grid).epochs.sum()
        assert ep["n_native_valid_uncertain"] == 80
        assert ep["n_native_eligible_uncertain"] == 80 - n_left_out
        assert ep["n_native_ambiguous_zero"] == 3


def test_quality_refuses_a_report_with_other_zero_counts():
    # The zero counts are not part of the run identity, so the count check
    # catches an edited report.
    df = record(5, 20)
    df.loc[10, ["x", "y", "z"]] = 0.0
    res, grid = run(df)
    res.report["zero"]["n_valid"] += 1
    with pytest.raises(ValueError, match="do not match the preprocess report"):
        quality_tables(res, grid)
