"""What accelerometer work costs in memory, and the guard of its runs.

The limit itself, the process tree's memory, breaches and sampling are in
``cortex2_engine.execution.memory``. This module holds what only the
accelerometer workflow knows: how many bytes its rows, epochs and tables take,
and how large a block may be. No block is split to fit.

The per-row and per-epoch figures are upper estimates measured on synthetic
blocks (``docs/accelerometer/study_pipeline.md``, Memory). Time without rows
costs memory too: every ten-second epoch of a block has a row in the epoch
tables, so a long sparse block is counted by its span as well as its rows.
"""

from __future__ import annotations

from collections.abc import Callable

from cortex2_engine.execution import memory as shared
from cortex2_engine.execution.memory import (
    MIB,
    MemoryBreach,
    MemoryBreachError,
    MemoryBudgetError,
    MemoryMeasurementError,
    PeakSampler,
    memory_limit_bytes,
    peak_rss_bytes,
    physical_memory_bytes,
    tree_rss_bytes,
)
from cortex2_engine.windows.pooling import scratch_bytes

__all__ = [
    "BLOCK_BASE_BYTES",
    "BYTES_PER_CHUNK_ROW",
    "BYTES_PER_COUNTED_ROW",
    "BYTES_PER_EPOCH",
    "BYTES_PER_EPOCH_MEASURE",
    "BYTES_PER_EPOCH_ROW",
    "BYTES_PER_HELD_ROW",
    "BYTES_PER_KEPT_EPOCH",
    "BYTES_PER_ROW",
    "BYTES_PER_TABLE_ROW",
    "MIB",
    "MIN_CHUNK_ROWS",
    "WORKER_BASE_BYTES",
    "BlockTooLargeError",
    "MemoryBreach",
    "MemoryBreachError",
    "MemoryBudgetError",
    "MemoryGuard",
    "MemoryMeasurementError",
    "PeakSampler",
    "block_bytes",
    "episode_bytes",
    "guard_for",
    "peak_rss_bytes",
    "physical_memory_bytes",
    "tree_rss_bytes",
    "window_bytes",
]

#: Working bytes per delivered row of a block: input frame, ``preprocess``,
#: quality, replay and the duplicate audit. Measured with the retired 5 Hz
#: grid: 260-840; kept as the upper estimate.
BYTES_PER_ROW = 850
#: Working bytes per ten-second epoch of a block, without and per measure.
#: Measured: 1,150-2,000 for four measures, 1,800-4,100 for twelve.
BYTES_PER_EPOCH = 1_300
BYTES_PER_EPOCH_MEASURE = 250
#: Bytes per row of a read chunk: parser, canonical frame, its copy, row matrix
#: and one uncompressed piece.
BYTES_PER_CHUNK_ROW = 600
#: Bytes per held row before compression; compressed pieces are smaller.
BYTES_PER_HELD_ROW = 56
#: Bytes per row while a derived table is joined, checked, written or read.
BYTES_PER_TABLE_ROW = 600
#: Bytes per row of a finished epoch table while its outcomes are counted.
BYTES_PER_COUNTED_ROW = 120
#: Bytes per row of an epoch table while the tables of an episode are joined,
#: judged and stacked. Measured on whole episodes: 160-230.
BYTES_PER_EPOCH_ROW = 300
#: Bytes per epoch of the finished quality and feature tables that stay loaded.
BYTES_PER_KEPT_EPOCH = 400
#: Fixed allowance of a block, for pools and small tables.
BLOCK_BASE_BYTES = 32 * MIB
#: A worker process before it holds any data. Measured: about 170 MiB.
WORKER_BASE_BYTES = 256 * MIB
#: Smallest read chunk that is still worth reading.
MIN_CHUNK_ROWS = 10_000


class BlockTooLargeError(RuntimeError):
    """A block holds more rows than the computation settings allow."""


def block_bytes(n_rows: int, span_ms: int, n_measures: int) -> int:
    """Estimated extra memory of processing one block."""
    epochs = max(int(span_ms), 0) // 10_000 + 2
    return int(
        BLOCK_BASE_BYTES
        + n_rows * BYTES_PER_ROW
        + epochs * (BYTES_PER_EPOCH + BYTES_PER_EPOCH_MEASURE * n_measures)
    )


def episode_bytes(n_rows: int, span_ms: int, n_measures: int) -> int:
    """Estimated memory of a worker that runs one episode of at most n_rows."""
    epochs = max(int(span_ms), 0) // 10_000 + 2
    joined = epochs * (n_measures + 2) * BYTES_PER_TABLE_ROW
    return int(
        WORKER_BASE_BYTES
        + n_rows * BYTES_PER_HELD_ROW
        + max(block_bytes(n_rows, span_ms, n_measures), joined)
    )


def window_bytes(
    n_windows: int,
    n_epochs: int,
    n_devices: int,
    *,
    n_measures: int,
    n_rule_rows: int,
    n_targets: int,
) -> int:
    """Estimated memory of all window and eligibility work of one episode.

    It holds the tables that stay until the end, the pieces they are joined
    from and the working arrays. Every device has every window.

    Args:
        n_windows: Windows of all resolutions together, overlapping or not.
        n_epochs: Ten-second epochs of one device.
        n_devices: Devices, or one for a missing source.
        n_measures: Measures asked for.
        n_rule_rows: Rows a window gets from all rule sets together.
        n_targets: Epoch tables of all rule sets together.
    """
    window_rows = n_windows * (2 + n_measures + n_rule_rows)  # + quality, common
    joined_rows = n_epochs * (1 + n_measures)  # quality and one per measure
    epoch_rows = joined_rows + n_epochs * n_targets
    work = n_devices * (
        window_rows * BYTES_PER_TABLE_ROW + epoch_rows * BYTES_PER_EPOCH_ROW
    ) + scratch_bytes(n_epochs, n_windows)
    # Never less than the later step of joining asks for on its own.
    return int(max(work, n_devices * joined_rows * BYTES_PER_TABLE_ROW))


class MemoryGuard(shared.MemoryGuard):
    """The shared guard, sizing read chunks for accelerometer rows.

    The process tree is measured with this module's :func:`tree_rss_bytes`.
    """

    def __init__(self, limit_bytes: int, measure: Callable[[], int] | None = None):
        super().__init__(limit_bytes, measure or tree_rss_bytes)

    def chunk_rows(self, wanted: int) -> int:
        """Rows of the next read chunk: a quarter of the room at most."""
        return self.rows_that_fit(
            wanted,
            bytes_per_row=BYTES_PER_CHUNK_ROW,
            at_least=MIN_CHUNK_ROWS,
            stage="reading source rows",
        )


def guard_for(computation) -> MemoryGuard:
    """The guard of a run on its own, from its computation settings."""
    return MemoryGuard(
        memory_limit_bytes(computation.memory_fraction, physical_memory_bytes())
    )
