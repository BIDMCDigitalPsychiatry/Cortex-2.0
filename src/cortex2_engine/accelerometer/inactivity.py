"""Daily continuous phone stillness from native 5 Hz pairs and optional screen events."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.pipeline import (
    SLOT_MS,
    AccPreprocessResult,
    run_identity,
)
from cortex2_engine.accelerometer.quality import day_starts_utc_ms
from cortex2_engine.accelerometer.tables import (
    RUN_ID_ATTR,
    check_same_stamp,
    config_hash,
    input_sha256,
    is_int,
    is_real,
)
from cortex2_engine.accelerometer.timing import JITTER_TOL_REL


@dataclass(frozen=True, eq=False)
class AccInactivityResult:
    """Daily maxima, individual half-open bouts, and settings for one device."""

    days: pd.DataFrame
    bouts: pd.DataFrame
    report: dict[str, Any]


def _off_intervals(screen, start, end, cap):
    """Return bounded screen-off intervals. Never infer off from a lock alone."""
    if screen is None or screen.empty:
        return np.empty((0, 2), dtype=np.int64)
    for key in ("participant_id", "source_participant_id", "device_id"):
        if key in screen and screen[key].nunique() > 1:
            raise ValueError(f"Pass screen events for one {key}")
    t = screen["timestamp_ms"]
    if not pd.api.types.is_integer_dtype(t) or t.isna().any():
        raise ValueError("Screen timestamp_ms must be integer UTC milliseconds")
    events = screen.loc[
        (t >= start) & (t < end), ["timestamp_ms", "event"]
    ].drop_duplicates()
    events = events.sort_values("timestamp_ms")
    conflict = events.timestamp_ms.duplicated(keep=False)
    opened = None
    off = []
    for ts, event, bad in zip(events.timestamp_ms, events.event, conflict, strict=True):
        if bad or pd.isna(event) or event == "unknown":
            opened = None
        elif event == "screen_off":
            opened = ts
        elif event in ("screen_on", "unlock"):
            if opened is not None and (cap is None or ts - opened <= cap):
                off.append((opened, ts))
            opened = None
        elif event != "lock":
            raise ValueError(
                "Use canonical screen events: screen_off, screen_on, lock, unlock, unknown"
            )
    return np.asarray(off, dtype=np.int64).reshape(-1, 2)


def _runs(t, mask, lo, hi):
    """Each true entry covers [t[i],t[i+1]). False always breaks a run."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return np.clip(t[edges], lo, hi)


def _intersection(runs, off):
    """All positive intersections of two sorted, disjoint interval lists."""
    if not len(runs) or not len(off):
        return runs[:0]
    # Count the screen intervals overlapping each run, then expand only those.
    first = np.searchsorted(off[:, 1], runs[:, 0], side="right")
    count = np.searchsorted(off[:, 0], runs[:, 1], side="left") - first
    i = np.repeat(np.arange(len(runs)), count)
    j = first[i] + np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count)
    return np.column_stack(
        (np.maximum(runs[i, 0], off[j, 0]), np.minimum(runs[i, 1], off[j, 1]))
    )


def inactive_duration(
    pre: AccPreprocessResult,
    *,
    tz_name: str,
    screen: pd.DataFrame | None = None,
    day_boundary_local: str = "04:00",
    threshold_g_s: float = 0.5,
    max_screen_gap_ms: int | None = None,
) -> AccInactivityResult:
    """Find each local day's longest uninterrupted low-motion bout.

    Use a single device's preprocess result. Each adjacent pair must be
    eligible, in one nominal 5 Hz segment, 150–250 ms apart and at or below
    threshold_g_s. Supply matching canonical screen events (timestamp_ms,
    event) for the separate screen_off_inactive_duration_ms. An optional
    cap rejects entire off intervals longer than max_screen_gap_ms.

    Durations are milliseconds. Zero means observed but no qualifying low
    pair. Missing means no support. See docs/accelerometer/inactivity.md.
    """
    if (
        not is_real(threshold_g_s)
        or not np.isfinite(threshold_g_s)
        or threshold_g_s < 0
    ):
        raise ValueError("threshold_g_s must be finite and nonnegative")
    if max_screen_gap_ms is not None and (
        not is_int(max_screen_gap_ms) or max_screen_gap_ms <= 0
    ):
        raise ValueError("max_screen_gap_ms must be a positive integer")
    native = pre.native
    meta = pre.report
    if not meta.get("run_id") or run_identity(meta) != meta["run_id"]:
        raise ValueError("Inconsistent preprocess run identity")
    check_same_stamp({"native": native, "segments": pre.segments}, meta["run_id"])
    t = native.timestamp_ms.to_numpy()
    if len(t) != meta["native"]["n_ms"] or np.any(t[1:] <= t[:-1]):
        raise ValueError("Use the complete ordered native table from preprocess")
    start, end = int(meta["window_start_ms"]), int(meta["window_end_ms"])
    edges = day_starts_utc_ms(start, end - 1, tz_name, day_boundary_local)
    off = _off_intervals(screen, start, end, max_screen_gap_ms)
    seg = native.segment_id.to_numpy()
    hz = pre.segments.nominal_hz.to_numpy(dtype=float)
    if len(hz) != meta["segments"]["n_segments"] or not np.array_equal(
        pre.segments.segment_id.to_numpy(), np.arange(len(hz))
    ):
        raise ValueError("Pass the ordered segments from this preprocess run")
    if np.any(np.isfinite(hz) & (hz != 1000 / SLOT_MS)):
        raise ValueError("inactive_duration requires nominal 5 Hz data")
    axes = [native[c].to_numpy() for c in ("x_g", "y_g", "z_g")]
    days = []
    batches = []
    for day, next_day in itertools.pairwise(edges):
        lo, hi = max(start, day), min(end, next_day)
        # Include one neighbor on either side so the day boundary clips a measured pair.
        a = max(0, np.searchsorted(t, lo, side="right") - 1)
        b = np.searchsorted(t, hi, side="left") + 1
        stamps = t[a:b]
        ids = seg[a:b]
        dt = np.diff(stamps)
        good = (
            (ids[1:] >= 0)
            & (ids[1:] == ids[:-1])
            & (np.abs(dt - SLOT_MS) <= SLOT_MS * JITTER_TOL_REL)
        )
        good[good] = np.isfinite(hz[ids[1:][good]])
        step = np.sqrt(sum(np.diff(x[a:b]) ** 2 for x in axes))
        good &= np.isfinite(step)
        low = good & (step <= threshold_g_s * dt / 1000)
        support = _runs(stamps, good, lo, hi)
        motion = _runs(stamps, low, lo, hi)
        windows = off[
            np.searchsorted(off[:, 1], lo, "right") : np.searchsorted(off[:, 0], hi)
        ]
        row = {"day_start_ms": day, "window_ms": hi - lo}
        for prefix, observed, bouts in [
            ("", support, motion),
            (
                "screen_off_",
                _intersection(support, windows),
                _intersection(motion, windows),
            ),
        ]:
            durations = bouts[:, 1] - bouts[:, 0]
            observed_ms = (observed[:, 1] - observed[:, 0]).sum()
            row[prefix + "observed_ms"] = observed_ms
            row[prefix + "inactive_duration_ms"] = (
                durations.max(initial=0) if observed_ms else pd.NA
            )
            row[prefix + "total_low_ms"] = durations.sum() if observed_ms else pd.NA
            row[prefix + "bout_count"] = len(bouts)
            if len(bouts):
                batches.append(
                    pd.DataFrame(
                        {
                            "day_start_ms": day,
                            "kind": "screen_off" if prefix else "motion",
                            "start_ms": bouts[:, 0],
                            "end_ms": bouts[:, 1],
                            "duration_ms": durations,
                        }
                    )
                )
        days.append(row)
    daily = pd.DataFrame(days)
    for c in daily:
        if c.endswith(("duration_ms", "total_low_ms")):
            daily[c] = daily[c].astype("Int64")
    all_bouts = (
        pd.concat(batches, ignore_index=True)
        if batches
        else pd.DataFrame(
            {
                k: pd.Series(dtype="str" if k == "kind" else "int64")
                for k in ["day_start_ms", "kind", "start_ms", "end_ms", "duration_ms"]
            }
        )
    )
    report = {
        "run_id": meta["run_id"],
        "version": "inactive-1.0",
        "tz_name": tz_name,
        "day_boundary_local": day_boundary_local,
        "threshold_g_s": float(threshold_g_s),
        "screen_supplied": screen is not None,
        "max_screen_gap_ms": int(max_screen_gap_ms)
        if max_screen_gap_ms is not None
        else None,
        "screen_input_sha256": input_sha256(screen, ("timestamp_ms",), ("event",))
        if screen is not None
        else None,
        "n_screen_intervals": len(off),
        "nominal_hz": 5,
        "jitter_tol_rel": JITTER_TOL_REL,
    }
    report["inactivity_hash"] = config_hash(report)
    for table in (daily, all_bouts):
        table.attrs["inactivity_hash"] = report["inactivity_hash"]
        table.attrs[RUN_ID_ATTR] = meta["run_id"]
    return AccInactivityResult(daily, all_bouts, report)
