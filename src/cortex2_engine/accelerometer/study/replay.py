"""Historical LAMP jerk replay on delivered rows (the study's ``original``).

This is the Digital Clinic intensity study's replay of LAMP-cortex
``acc_jerk``, restated here so production code never imports a study script.
It runs on the delivered rows of one processed block, not on the processed
native table, so it differs from ``jerk_lamp_native_5hz`` wherever
preprocessing excludes a row, resolves a same-time conflict or splits a
segment.

Rule, in order:

1. Keep the first row of each timestamp in delivered order (stable).
2. Scale each row to g with the factor preprocessing resolved for its UTC day.
3. Form adjacent pairs. Keep a pair when the step is finite, both rows have
   the same scale and ``0 < dt < 500 ms``.
4. A pair's value is ``1000 * step / dt`` in g/s. It belongs to the epoch of
   its later timestamp.
5. The epoch value is the plain mean of its pairs: every pair weighs the same.

Pairs with ``dt < 150 ms`` are counted, never removed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.canonical.episodes import DAY_MS

#: Upper interval limit of a pair, exclusive (LAMP-cortex ``acc_jerk``).
REPLAY_MAX_DT_MS = 500
#: Pairs closer than this are counted as short.
REPLAY_SHORT_DT_MS = 150
REPLAY_VERSION = "replay-1.0"
_AXES = ("x", "y", "z")


def unit_scales(unit_days: Sequence[Mapping[str, Any]]) -> dict[int, float]:
    """UTC day -> factor to g, from ``pre.report["units"]["days"]``.

    A day without a resolved unit has no factor (NaN), so its pairs drop out.
    """
    return {
        int(day["unit_window_id"]): (
            np.nan if day["scale_to_g"] is None else float(day["scale_to_g"])
        )
        for day in unit_days
    }


def original_jerk_replay(
    raw: pd.DataFrame,
    unit_days: Sequence[Mapping[str, Any]],
    *,
    window: tuple[int, int],
    epoch_ms: int = 10_000,
) -> pd.DataFrame:
    """Replays the historical jerk on the delivered rows of one block.

    Args:
        raw: Delivered rows of one device with integer ``timestamp_ms`` and
            raw ``x``, ``y``, ``z``, in delivered order. Never modified.
        unit_days: ``pre.report["units"]["days"]`` of the same block, so the
            scale factors are the pipeline's own.
        window: Half-open ``(start_ms, end_ms)`` of the block: the report's
            ``window_start_ms`` and ``window_end_ms``. Rows outside it are
            left out.
        epoch_ms: UTC epoch length.

    Returns:
        One row per UTC epoch overlapping the window: ``epoch_start_ms``,
        ``value`` (g/s, NaN without a pair), ``n_pairs``, ``n_short_pairs``
        and ``pair_ms`` (summed interval of the pairs).
    """
    ws, we = int(window[0]), int(window[1])
    first = ws // epoch_ms
    n_epochs = -(-we // epoch_ms) - first
    t_all = raw["timestamp_ms"].to_numpy(dtype=np.int64)
    inside = np.flatnonzero((t_all >= ws) & (t_all < we))
    # Stable sort, then the first row of each timestamp: keep-first in
    # delivered order.
    order = inside[np.argsort(t_all[inside], kind="stable")]
    t = t_all[order]
    keep_first = np.r_[True, t[1:] != t[:-1]] if t.size else np.zeros(0, bool)
    order, t = order[keep_first], t[keep_first]
    scales = unit_scales(unit_days)
    scale = (
        pd.Series(t // DAY_MS).map(scales).to_numpy(dtype=float)
        if t.size
        else np.zeros(0)
    )
    dt = np.diff(t)
    step = np.sqrt(
        sum(
            np.diff(raw[c].to_numpy(dtype=np.float64)[order] * scale) ** 2
            for c in _AXES
        )
    )
    if t.size < 2:
        step = np.zeros(0)
    keep = (
        (dt > 0)
        & (dt < REPLAY_MAX_DT_MS)
        & np.isfinite(step)
        & (scale[1:] == scale[:-1])
    )
    k = t[1:][keep] // epoch_ms - first
    value = 1000 * step[keep] / dt[keep]

    def sums(weights: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(k, weights=weights, minlength=n_epochs)

    n = sums()
    return pd.DataFrame(
        {
            "epoch_start_ms": (first + np.arange(n_epochs, dtype=np.int64)) * epoch_ms,
            "value": np.divide(
                sums(value), n, out=np.full(n_epochs, np.nan), where=n > 0
            ),
            "n_pairs": n.astype(np.int32),
            "n_short_pairs": sums(
                (dt[keep] < REPLAY_SHORT_DT_MS).astype(np.float64)
            ).astype(np.int32),
            "pair_ms": sums(dt[keep].astype(np.float64)).astype(np.int64),
        }
    )
