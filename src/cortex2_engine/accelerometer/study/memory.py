"""The memory limit of a run, checked before each expansion.

The limit covers the process tree: the parent, its workers and any streaming
child such as a remote reader. :class:`MemoryGuard` measures the tree's
resident memory, adds what the next step is estimated to need and refuses the
step when the sum passes the limit. Nothing is spilled to disk and no block
is split to fit.

A reading above the limit is a *breach*. :class:`PeakSampler` reads the tree
between the steps as well. The guard keeps the first breach whatever is read
later, and every further check raises :class:`MemoryBreachError`. A step that
was refused before it started is no breach.

The per-row and per-epoch figures are upper estimates measured on synthetic
blocks (``docs/accelerometer/study_pipeline.md``, Memory). Time without rows
costs memory too: every ten-second epoch of a block has a row in the epoch
tables, so a long sparse block is counted by its span as well as its rows.
"""

from __future__ import annotations

import ctypes
import os
import resource
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

MIB = 2**20
#: Working bytes per delivered row of a block: input frame, ``preprocess``,
#: grid, replay and the duplicate audit. Measured: 260-840.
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
#: Fixed allowance of a block, for pools and small tables.
BLOCK_BASE_BYTES = 32 * MIB
#: A worker process before it holds any data. Measured: about 170 MiB.
WORKER_BASE_BYTES = 256 * MIB
#: Smallest read chunk that is still worth reading.
MIN_CHUNK_ROWS = 10_000


class BlockTooLargeError(RuntimeError):
    """A block holds more rows than the computation settings allow."""


class MemoryBudgetError(RuntimeError):
    """The next step would pass the run's share of physical memory."""


class MemoryBreachError(MemoryBudgetError):
    """The processes were measured above the limit: the run is over."""


def physical_memory_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def peak_rss_bytes() -> int:
    """Largest resident memory this process ever had."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak) if sys.platform == "darwin" else int(peak) * 1024


# Resident memory of a process tree -------------------------------------------------


class _TaskInfo(ctypes.Structure):
    """``struct proc_taskinfo`` of macOS; only the resident size is read."""

    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("times", ctypes.c_uint64 * 4),
        ("counts", ctypes.c_int32 * 12),
    ]


def _tree_rss_darwin(root: int) -> int:
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    total, waiting = 0, [root]
    while waiting:
        pid = waiting.pop()
        info = _TaskInfo()
        size = ctypes.sizeof(info)
        if lib.proc_pidinfo(pid, 4, ctypes.c_uint64(0), ctypes.byref(info), size) == (
            size
        ):
            total += int(info.resident_size)
        elif pid == root:
            raise OSError("The process memory cannot be read.")
        children = (ctypes.c_int32 * 512)()
        n = lib.proc_listchildpids(pid, children, ctypes.sizeof(children))
        waiting.extend(int(c) for c in children[: max(n, 0)] if c > 0)
    return total


def _tree_rss_ps(root: int) -> int:
    text = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,rss="],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rss, children = {}, {}
    for line in text.splitlines():
        pid, parent, size = (int(word) for word in line.split())
        rss[pid] = size * 1024
        children.setdefault(parent, []).append(pid)
    total, waiting = 0, [root]
    while waiting:
        pid = waiting.pop()
        total += rss.get(pid, 0)
        waiting.extend(children.get(pid, []))
    return total


def tree_rss_bytes(pid: int | None = None) -> int:
    """Resident memory of a process and everything it started, now.

    Shared pages are counted once per process, so the sum is not too low.
    """
    root = os.getpid() if pid is None else int(pid)
    if sys.platform == "darwin":
        try:
            return _tree_rss_darwin(root)
        except (OSError, AttributeError):
            pass
    try:
        return _tree_rss_ps(root)
    except (OSError, ValueError, subprocess.SubprocessError):
        return peak_rss_bytes()


# Estimates ------------------------------------------------------------------------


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


# The guard ------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryBreach:
    """The first reading above a limit, and the step it was found in."""

    measured_bytes: int
    limit_bytes: int
    stage: str


class MemoryGuard:
    """Refuses a step before it would pass the limit, and keeps a breach.

    One guard serves one attempt. It may be read from several threads.

    Args:
        limit_bytes: Most resident memory of this process and its children.
        measure: Returns the resident memory now; the process tree by default.
    """

    def __init__(self, limit_bytes: int, measure: Callable[[], int] | None = None):
        self.limit_bytes = int(limit_bytes)
        self._measure = measure or tree_rss_bytes
        self.peak_bytes = 0
        self.largest_request_bytes = 0
        self.breach: MemoryBreach | None = None
        self._stage = "starting"
        self._refused: str | None = None
        self._decided = False
        #: Samplers inside their context, in the order they came; the first runs.
        self._samplers: list[PeakSampler] = []
        # Held while a reading is taken and recorded, and while a decision is
        # carried out: no reading can be under way across a decision.
        self._lock = threading.RLock()

    @property
    def stop_reason(self) -> str | None:
        """Why the run stopped. A breach is never replaced by a later reason."""
        if self.breach is not None:
            return f"memory limit passed: {self.breach.stage}"
        return self._refused

    @stop_reason.setter
    def stop_reason(self, reason: str | None) -> None:
        self._refused = reason

    def sample(self) -> int:
        """Reads the memory now and records it. Never raises for a breach."""
        with self._lock:
            now = int(self._measure())
            self.record(now)
            return now

    def record(
        self, measured: int, *, limit_bytes: int | None = None, stage: str | None = None
    ) -> None:
        """Records a reading, also one of a worker against its own limit."""
        with self._lock:
            if self._decided:
                return  # The attempt is over; this belongs to no step of it.
            self.peak_bytes = max(self.peak_bytes, int(measured))
            limit = self.limit_bytes if limit_bytes is None else int(limit_bytes)
            if measured > limit and self.breach is None:
                self.breach = MemoryBreach(int(measured), limit, stage or self._stage)

    def check(self, stage: str) -> int:
        """Reads the memory and stops before ``stage`` after any breach."""
        with self._lock:
            now = self.sample()
            self.record(now)
            if self.breach is not None:
                raise MemoryBreachError(
                    "The run was stopped: its processes together passed the memory "
                    f"limit of {self.breach.limit_bytes / MIB:.0f} MiB "
                    f"({self.breach.measured_bytes / MIB:.0f} MiB measured; last "
                    f"step begun: {self.breach.stage})."
                )
            self._stage = stage
            return now

    @contextmanager
    def deciding(self, stage: str) -> Iterator[None]:
        """Carries out the last step of an attempt after one last check.

        A reading of another thread is recorded before the check, and then
        stops the step, or it is taken after the step and belongs to no part
        of the attempt.
        """
        with self._lock:
            self.check(stage)
            yield
            self._decided = True

    def room(self) -> int:
        return self.limit_bytes - self.sample()

    def require(self, extra_bytes: int, stage: str) -> None:
        """Stops before ``stage`` unless ``extra_bytes`` more fit now."""
        now = self.check(stage)
        extra = int(extra_bytes)
        self.largest_request_bytes = max(self.largest_request_bytes, extra)
        if now + extra > self.limit_bytes:
            self.stop_reason = stage
            raise MemoryBudgetError(
                f"Stopped before {stage}: {now / MIB:.0f} MiB in use and about "
                f"{extra / MIB:.0f} MiB more needed, above the limit of "
                f"{self.limit_bytes / MIB:.0f} MiB."
            )

    def chunk_rows(self, wanted: int) -> int:
        """Rows of the next read chunk: a quarter of the room at most."""
        fits = max(self.room(), 0) // (4 * BYTES_PER_CHUNK_ROW)
        rows = min(int(wanted), max(fits, min(int(wanted), MIN_CHUNK_ROWS)))
        self.require(rows * BYTES_PER_CHUNK_ROW, "reading source rows")
        return int(rows)


def guard_for(computation) -> MemoryGuard:
    """The guard of a run on its own, from its computation settings."""
    return MemoryGuard(int(computation.memory_fraction * physical_memory_bytes()))


class PeakSampler:
    """Samples a guard's process tree while a run is going on.

    A guard has one sampling thread at most. A sampler that is entered while
    another one of the same guard is active starts none and waits its turn: it
    takes over if the active one leaves first. Each sampler stops and joins its
    own thread only.
    """

    INTERVAL_S = 0.1

    def __init__(self, guard: MemoryGuard):
        self.guard = guard
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="cortex2-memory-sampler", daemon=True
        )

    def _loop(self) -> None:
        while not self._stop.wait(self.INTERVAL_S):
            self.guard.sample()

    def __enter__(self):
        self.guard.sample()
        try:
            with self.guard._lock:
                self.guard._samplers.append(self)
                if self.guard._samplers[0] is self:
                    self._thread.start()
        except BaseException:
            self._leave()
            raise
        return self

    def __exit__(self, *_) -> None:
        self._leave()
        self.guard.sample()

    def _leave(self) -> None:
        with self.guard._lock:
            waiting = self.guard._samplers
            was_first = bool(waiting) and waiting[0] is self
            if self in waiting:
                waiting.remove(self)
            if was_first and waiting:
                waiting[0]._thread.start()
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join()
