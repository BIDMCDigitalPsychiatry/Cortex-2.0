"""Signal processing of one device's rows, block by block.

Each block goes through the existing functions in their supported order:
``preprocess`` -> ``grid_5hz`` -> ``quality_tables`` -> ``acc_missingness`` ->
``intensity_feature_names`` -> ``acc_intensity_features``. Nothing in the
signal path is redefined here. The historical replay runs on the same block.

A block is never a file or a read chunk. The block policy decides it:

* ``episode``: one call over the episode window. Exact; no internal edges.
* ``utc_day``: one call per UTC day inside the episode, each with an explicit
  window. Missingness is formed once over all epochs in order, so a block
  edge is never read as an interruption. Pairs, interpolation and filter
  state do not cross a UTC day edge (``docs/accelerometer/study_pipeline.md``).
* ``historical_utc_day``: the study's policy, for reproducibility. Per UTC
  day: exact replays dropped, rows stably sorted, sub-day blocks of whole
  hours above the row limit, a window inferred from each block, units unknown,
  blocks with fewer than two distinct timestamps skipped, and missingness
  formed per block.

Raw rows and native or grid arrays exist only inside :func:`process_block`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.features import (
    acc_intensity_features,
    intensity_feature_names,
)
from cortex2_engine.accelerometer.pipeline import (
    SLOT_MS,
    AccPreprocessResult,
    grid_5hz,
    preprocess,
)
from cortex2_engine.accelerometer.quality import acc_missingness, quality_tables
from cortex2_engine.accelerometer.sampling import INVALID_REASONS
from cortex2_engine.accelerometer.study.ingest import (
    DevicePartition,
    block_frame,
)
from cortex2_engine.accelerometer.study.measures import MEASURES, ORIGINAL_JERK
from cortex2_engine.accelerometer.study.memory import (
    BYTES_PER_TABLE_ROW,
    BlockTooLargeError,
    MemoryBudgetError,
    MemoryGuard,
    block_bytes,
    guard_for,
)
from cortex2_engine.accelerometer.study.profile import (
    EPOCH_MS,
    ComputationSettings,
    SignalSettings,
)
from cortex2_engine.accelerometer.study.replay import original_jerk_replay
from cortex2_engine.accelerometer.tables import config_hash
from cortex2_engine.canonical.episodes import DAY_MS

__all__ = [
    "BlockOutput",
    "BlockTooLargeError",
    "MemoryBudgetError",
    "PartitionOutput",
    "check_block",
    "other_rate_epochs",
    "process_block",
    "process_partition",
]

HOUR_MS = 3_600_000
_NATIVE_ANCHOR = "vector_magnitude_native_5hz"
_TIME_STATE_MS = (
    "ms_multi_source",
    "ms_run_binned",
    "ms_run_uncertain",
    "ms_run_rate_unknown",
    "ms_gap_carried",
    "ms_gap_carried_uncertain",
    "ms_gap_rate_unknown",
)


def check_block(
    memory: MemoryGuard,
    computation: ComputationSettings,
    n_rows: int,
    span_ms: int,
    n_measures: int,
    *,
    limit_rows: bool = True,
) -> None:
    """Stops before a block is expanded unless it is allowed and fits."""
    if limit_rows and n_rows > computation.max_rows_per_block:
        memory.stop_reason = "max_rows_per_block"
        raise BlockTooLargeError(
            f"A block holds {n_rows} rows or more, above max_rows_per_block "
            f"({computation.max_rows_per_block}). Use block_policy utc_day."
        )
    memory.require(block_bytes(n_rows, span_ms, n_measures), "processing a block")


def other_rate_epochs(
    segments: pd.DataFrame, first_epoch: int, n_epochs: int
) -> np.ndarray:
    """Epochs touched by a segment whose nominal rate is not 5 Hz.

    The study's rule: a segment without a known rate counts as another rate.
    The span runs from the earlier of the segment start and its first grid
    slot to the later of the segment end and its last grid slot.
    """
    rate = segments["nominal_hz"].to_numpy(dtype=np.float64)
    other = ~(rate == 5)
    if not other.any():
        return np.zeros(n_epochs, dtype=bool)
    seg = segments[other]
    start = seg["start_ms"].to_numpy(dtype=np.int64)
    end = seg["end_ms"].to_numpy(dtype=np.int64)
    rows = seg["n_grid_rows"].to_numpy(dtype=np.int64)
    grid_start = seg["grid_start_ms"].to_numpy(dtype=np.float64, na_value=np.nan)
    has = rows > 0
    first_slot = np.where(has, grid_start, start).astype(np.int64)
    last_slot = np.where(has, first_slot + SLOT_MS * (rows - 1), end)
    left = np.minimum(start, first_slot) // EPOCH_MS - first_epoch
    right = 1 + np.maximum(end, last_slot) // EPOCH_MS - first_epoch
    lo = np.clip(left, 0, n_epochs)
    hi = np.clip(right, 0, n_epochs)
    keep = hi > lo
    change = np.zeros(n_epochs + 1, dtype=np.int64)
    np.add.at(change, lo[keep], 1)
    np.add.at(change, hi[keep], -1)
    return np.cumsum(change[:-1]) > 0


@dataclass
class BlockOutput:
    """Derived tables and facts of one processed block. No raw rows."""

    index: int
    state: str
    n_rows: int
    facts: dict[str, Any] = field(default_factory=dict)
    quality: pd.DataFrame | None = None
    features: dict[str, pd.DataFrame] = field(default_factory=dict)
    extra: Any = None


def _feature_frame(measure: str, label: str, table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "epoch_start_ms": table["epoch_start_ms"].to_numpy(),
            "measure_id": measure,
            "feature_label": label,
            "unit": MEASURES[measure].unit,
            "value": table["value"].to_numpy(),
            "availability": table["availability"].astype(object).to_numpy(),
            "reason": table["reason"].astype(object).to_numpy(),
            "n_used": table["n_used"].to_numpy(),
            "n_gap_filled": table["n_gap_filled"].array,
            "pair_ms": table["pair_ms"].array,
            "n_short_pairs": pd.array([pd.NA] * len(table), dtype="Int32"),
        }
    )


def _replay_frame(replay: pd.DataFrame) -> pd.DataFrame:
    none = replay["n_pairs"].to_numpy() == 0
    return pd.DataFrame(
        {
            "epoch_start_ms": replay["epoch_start_ms"].to_numpy(),
            "measure_id": ORIGINAL_JERK,
            "feature_label": ORIGINAL_JERK,
            "unit": MEASURES[ORIGINAL_JERK].unit,
            "value": replay["value"].to_numpy(),
            "availability": np.where(none, "unavailable", "available"),
            "reason": np.where(none, "no_delivered_pairs", None),
            "n_used": replay["n_pairs"].to_numpy(),
            "n_gap_filled": pd.array([pd.NA] * len(replay), dtype="Int32"),
            "pair_ms": pd.array(replay["pair_ms"].to_numpy(), dtype="Int64"),
            "n_short_pairs": pd.array(
                replay["n_short_pairs"].to_numpy(), dtype="Int32"
            ),
        }
    )


def process_block(
    frame: pd.DataFrame,
    *,
    index: int,
    window: tuple[int, int] | None,
    signal: SignalSettings,
    measures: tuple[str, ...],
    on_pre: Callable[[AccPreprocessResult], Any] | None = None,
) -> BlockOutput:
    """Runs the existing signal functions on one block.

    Args:
        frame: Input rows of ``preprocess`` for one device, in delivered
            order (or the historical order). Never modified.
        index: Position of the block within its device.
        window: Explicit half-open window, or None to infer it from the rows.
        signal: Signal settings.
        measures: Measure ids to compute; may be empty.
        on_pre: Called with the preprocess result while it exists, for
            context that needs native pairs. Its return value is kept.

    Returns:
        The block's quality epochs (package columns plus ``window_ms`` and
        ``other_rate``), one feature table per measure, and report facts.
    """
    pre = preprocess(
        frame,
        signal.preprocess_config(),
        window=window,
        device_metadata=signal.device_metadata,
    )
    grid = grid_5hz(pre.native, pre.segments)
    q = quality_tables(pre, grid, epoch_ms=EPOCH_MS, gap_carry=signal.gap_carry)
    labels = intensity_feature_names(pre)
    report = pre.report
    ws, we = int(report["window_start_ms"]), int(report["window_end_ms"])
    features: dict[str, pd.DataFrame] = {}
    package = [m for m in measures if m != ORIGINAL_JERK]
    if package:
        # A selection of grid measures alone has no native row counts, and the
        # package then labels some unavailable epochs ``no_rows`` where the
        # full call says ``no_grid_rows``. One native selector is always in
        # the call, so a measure's rows never depend on what else was asked.
        result = acc_intensity_features(
            pre,
            grid,
            q.report,
            features=[labels[m] for m in dict.fromkeys([*package, _NATIVE_ANCHOR])],
            include_gap_filled=signal.include_gap_filled,
        )
        names = result.epochs["feature"].astype(object).to_numpy()
        for measure in package:
            features[measure] = _feature_frame(
                measure, labels[measure], result.epochs[names == labels[measure]]
            )
    if ORIGINAL_JERK in measures:
        features[ORIGINAL_JERK] = _replay_frame(
            original_jerk_replay(
                frame, report["units"]["days"], window=(ws, we), epoch_ms=EPOCH_MS
            )
        )
    quality = q.epochs.copy()
    slots = quality["epoch_start_ms"].to_numpy()
    quality.insert(
        1, "window_ms", quality[list(_TIME_STATE_MS)].sum(axis=1).astype(np.int32)
    )
    quality.insert(
        2,
        "other_rate",
        other_rate_epochs(pre.segments, int(slots[0]) // EPOCH_MS, len(slots)),
    )
    quality.attrs = {}
    for measure, table in features.items():
        if not np.array_equal(table["epoch_start_ms"].to_numpy(), slots):
            raise RuntimeError(f"{measure}: epochs differ from the quality epochs.")
    rates = pre.segments["nominal_hz"].dropna().unique()
    days = report["units"]["days"]
    native = report["native"]
    facts = {
        "window_start_ms": ws,
        "window_end_ms": we,
        "window_source": report["window_source"],
        "run_id": report["run_id"],
        "input_sha256": report["input_sha256"],
        "config_hash": report["config_hash"],
        "code_version": report["code_version"],
        "quality_config_hash": q.report["quality_config_hash"],
        "rate_label": labels["jerk_native_5hz"].removeprefix("jerk_native_"),
        "n_input": report["rows"]["n_input"],
        "n_rows_out_of_window": report["rows"]["n_out_of_window"],
        "n_rows_invalid_timestamp": report["rows"]["n_invalid_timestamp"],
        "n_rows_in_window": report["rows"]["n_in_window"],
        "n_ms": native["n_ms"],
        "n_native_valid": native["n_valid"],
        "n_native_feature_eligible": native["n_feature_eligible"],
        "n_multi_row_ms": native["n_multi_row_ms"],
        "n_same_ms_conflict": int(native["value_source"].get("unresolved", 0)),
        **{f"n_invalid_{r}": int(native["invalid_reason"][r]) for r in INVALID_REASONS},
        "n_ambiguous_zero": report["zero"]["n_ms"],
        "n_batch_ms": report["batch"]["n_ms"],
        "units": sorted({d["unit_resolved"] for d in days}),
        "unit_sources": sorted({d["unit_source"] for d in days}),
        "n_unit_days": len(days),
        "n_unit_days_unknown": sum(d["scale_to_g"] is None for d in days),
        "rates": sorted(float(r) for r in rates),
        "n_runs": report["rates"]["n_runs"],
        "n_segments": len(pre.segments),
        "n_segments_other_rate": int((~(pre.segments["nominal_hz"] == 5)).sum()),
        "n_multi_source_tests_flagged": report["multi_source"]["n_tests_flagged"],
        "n_clock_backsteps": sum(
            e["event_type"] == "clock_backstep" for e in report["events"]
        ),
    }
    extra = on_pre(pre) if on_pre is not None else None
    return BlockOutput(index, "processed", len(frame), facts, quality, features, extra)


@dataclass
class PartitionOutput:
    """All blocks of one device: derived tables only."""

    device_id: str
    device_state: str
    blocks: list[BlockOutput]
    quality: pd.DataFrame
    features: dict[str, pd.DataFrame]
    counts: dict[str, int]
    unit_run_id: str
    extra: Any = None


def _duplicate_counts(rows: np.ndarray) -> tuple[int, int]:
    """Exact replays and rows sharing a timestamp, beyond the first of each."""
    if not len(rows):
        return 0, 0
    four = pd.DataFrame(rows[:, :4])
    return int(four.duplicated().sum()), int(four[0].duplicated().sum())


def _with_missingness(quality: pd.DataFrame) -> pd.DataFrame:
    missing = acc_missingness(quality).drop(columns="epoch_start_ms")
    missing["state"] = missing["state"].astype(object)
    return pd.concat([quality, missing], axis=1)


def process_partition(
    part: DevicePartition | None,
    units: list[str],
    *,
    episode: tuple[int, int],
    signal: SignalSettings,
    declared: bool,
    measures: tuple[str, ...],
    computation: ComputationSettings,
    on_pre: Callable[[AccPreprocessResult], Any] | None = None,
    memory: MemoryGuard | None = None,
) -> PartitionOutput:
    """Processes one device partition under the profile's block policy.

    Args:
        part: The device's delivered rows, or None for a readable source that
            delivered nothing in the episode (a known empty episode).
        units: Unit words of the read, for declared unit codes.
        episode: Half-open episode bounds.
        signal: Signal settings, with the block policy.
        declared: Whether declared unit and rate columns are passed on.
        measures: Measure ids to compute.
        computation: Row and memory bounds.
        on_pre: Context hook; used only under the ``episode`` policy.
        memory: Guard of the run; one for this process alone by default.

    Raises:
        BlockTooLargeError, MemoryBudgetError: The bounds would be passed.
            Raised before the block's rows are expanded.
        RuntimeError: Delivered, dropped, skipped and processed rows do not
            add up.
    """
    ws, we = episode
    policy = signal.block_policy
    memory = memory or guard_for(computation)
    blocks: list[BlockOutput] = []
    counts = {
        "n_rows_exact_replay_dropped": 0,
        "n_rows_isolated_skipped": 0,
        "n_exact_replay_rows": 0,
        "n_duplicate_time_rows": 0,
    }
    empty = np.empty((0, 7), dtype=np.float64)
    keys = part.keys() if part is not None else []
    extra = None

    def run(frame: pd.DataFrame, window, hook=None) -> None:
        blocks.append(
            process_block(
                frame,
                index=len(blocks),
                window=window,
                signal=signal,
                measures=measures,
                on_pre=hook,
            )
        )

    if policy == "historical_utc_day":
        for day in keys:
            # The whole day is expanded, sorted and cut before its blocks run.
            check_block(
                memory,
                computation,
                part.rows_of(day),
                DAY_MS,
                len(measures),
                limit_rows=False,
            )
            rows = part.take(day)
            exact, shared = _duplicate_counts(rows)
            counts["n_exact_replay_rows"] += exact
            counts["n_duplicate_time_rows"] += shared
            raw = pd.DataFrame(rows[:, :4], columns=["timestamp_ms", "x", "y", "z"])
            raw["timestamp_ms"] = raw["timestamp_ms"].astype("int64")
            del rows
            n_before = len(raw)
            # Stable delivered-order priority. Drop exact replays across files.
            raw = raw.drop_duplicates().sort_values(
                "timestamp_ms", kind="stable", ignore_index=True
            )
            counts["n_rows_exact_replay_dropped"] += n_before - len(raw)
            raw["unit"] = "unknown"
            hours = max(
                1, 24 // int(np.ceil(len(raw) / signal.historical_max_block_rows))
            )
            groups = raw["timestamp_ms"] // (HOUR_MS * hours)
            for _, piece in raw.groupby(groups, sort=False):
                if len(piece) < 2 or piece["timestamp_ms"].nunique() < 2:
                    counts["n_rows_isolated_skipped"] += len(piece)
                    blocks.append(
                        BlockOutput(len(blocks), "isolated_skipped", len(piece))
                    )
                    continue
                check_block(memory, computation, len(piece), DAY_MS, len(measures))
                run(piece.reset_index(drop=True), None)
    else:
        if policy == "episode":
            plan = [(0, (ws, we))]
        else:
            plan = [
                (day, (max(ws, day * DAY_MS), min(we, (day + 1) * DAY_MS)))
                for day in range(ws // DAY_MS, (we - 1) // DAY_MS + 1)
            ]
        for key, window in plan:
            n_rows = part.rows_of(key) if key in keys else 0
            check_block(
                memory, computation, n_rows, window[1] - window[0], len(measures)
            )
            rows = part.take(key) if key in keys else empty
            exact, shared = _duplicate_counts(rows)
            counts["n_exact_replay_rows"] += exact
            counts["n_duplicate_time_rows"] += shared
            frame = block_frame(rows, units, declared=declared)
            del rows
            run(frame, window, on_pre if policy == "episode" else None)
        if policy == "episode":
            extra = blocks[0].extra

    done = [b for b in blocks if b.state == "processed"]
    n_delivered = part.n_rows if part is not None else 0
    n_processed = sum(b.facts["n_input"] for b in done)
    if n_delivered != (
        n_processed
        + counts["n_rows_exact_replay_dropped"]
        + counts["n_rows_isolated_skipped"]
    ):
        raise RuntimeError("Delivered and processed rows do not add up.")
    # Joining holds every block's tables twice for a moment.
    held = sum(len(b.quality) + sum(len(t) for t in b.features.values()) for b in done)
    memory.require(held * BYTES_PER_TABLE_ROW, "joining blocks")
    for block in done:
        block.quality.insert(0, "block_index", np.int32(block.index))
    if not done:
        quality = pd.DataFrame()
    elif policy == "historical_utc_day":
        quality = pd.concat(
            [_with_missingness(b.quality) for b in done], ignore_index=True
        ).sort_values("epoch_start_ms", ignore_index=True)
        if not quality["epoch_start_ms"].is_unique:
            raise RuntimeError("Two blocks hold the same epoch.")
    else:
        quality = _with_missingness(
            pd.concat([b.quality for b in done], ignore_index=True)
        )
    features = {}
    for measure in measures:
        parts = [
            b.features[measure].assign(block_index=np.int32(b.index)) for b in done
        ]
        if parts:
            features[measure] = pd.concat(parts, ignore_index=True).sort_values(
                "epoch_start_ms", ignore_index=True
            )
    run_ids = [b.facts["run_id"] for b in done]
    unit_run_id = run_ids[0] if len(run_ids) == 1 else config_hash({"blocks": run_ids})
    counts["n_rows_delivered"] = n_delivered
    counts["n_rows_processed"] = n_processed
    for block in done:
        block.quality = None
        block.features = {}
    return PartitionOutput(
        device_id=part.device_id if part is not None else "unknown",
        device_state=part.device_state if part is not None else "unknown",
        blocks=blocks,
        quality=quality,
        features=features,
        counts=counts,
        unit_run_id=unit_run_id,
        extra=extra,
    )
