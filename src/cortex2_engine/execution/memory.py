"""One memory limit for a process and everything it starts.

The limit covers the process tree: the parent, its workers and any streaming
child such as a remote reader. :class:`MemoryGuard` measures the tree's
resident memory, adds what the next step is estimated to need and refuses the
step when the sum passes the limit. Nothing is spilled to disk.

A reading above the limit is a *breach*. :class:`PeakSampler` reads the tree
between the steps as well. The guard keeps the first breach whatever is read
later, and every further check raises :class:`MemoryBreachError`. A step that
was refused before it started is no breach.

A tree that cannot be measured is neither: :class:`MemoryMeasurementError`. No
other figure stands in for it, neither the parent alone nor an earlier reading.
The guard keeps the first failed measurement as it keeps a breach, so a run that
was blind for a moment does not go on or publish.

How much a step needs is the caller's estimate: this module knows no sensor and
no kind of work.
"""

from __future__ import annotations

import ctypes
import errno
import os
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass

MIB = 2**20
#: Largest share of physical memory any run may be given.
MAX_MEMORY_FRACTION = 0.5


class MemoryBudgetError(RuntimeError):
    """The next step would pass the run's share of physical memory."""


class MemoryBreachError(MemoryBudgetError):
    """The processes were measured above the limit: the run is over."""


class MemoryMeasurementError(RuntimeError):
    """The memory of the processes could not be measured: the run is over.

    It says nothing about how much was used, so it is no refusal and no breach.
    """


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


def _children_darwin(lib, pid: int) -> list[int]:
    """Every child of a process. OSError: the list cannot be had in full."""
    room = 512
    while True:
        found = (ctypes.c_int32 * room)()
        ctypes.set_errno(0)
        n = lib.proc_listchildpids(pid, found, ctypes.sizeof(found))
        code = ctypes.get_errno()
        if n < 0 or (n == 0 and code not in (0, errno.ESRCH)):
            raise OSError(code, "The child processes cannot be listed.")
        if n < room:
            return [int(c) for c in found[:n] if c > 0]
        room *= 4  # A full list may be a cut one.


def _tree_rss_darwin(root: int) -> int:
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    total, waiting, seen = 0, [root], set()
    while waiting:
        pid = waiting.pop()
        if pid in seen:
            continue
        seen.add(pid)
        info = _TaskInfo()
        size = ctypes.sizeof(info)
        ctypes.set_errno(0)
        got = lib.proc_pidinfo(pid, 4, ctypes.c_uint64(0), ctypes.byref(info), size)
        code = ctypes.get_errno()
        if got == size and info.resident_size > 0:
            total += int(info.resident_size)
        elif pid == root or got > 0 or code != errno.ESRCH:
            # Only "no such process" shows that a child has ended and holds no
            # memory. Anything else, such as denied access, leaves it unknown.
            raise OSError(code, "The memory of a process cannot be read.")
        waiting.extend(_children_darwin(lib, pid))
    return total


def _tree_rss_ps(root: int) -> int:
    # A process about to end can hold nothing for an instant. One that does so
    # every time is one whose memory this user is not shown.
    for _ in range(5):
        text = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid=,rss=,stat="],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
        rss, ended, children = {}, set(), {}
        for line in text.splitlines():
            pid, parent, size, *state = line.split()
            rss[int(pid)] = int(size) * 1024
            word = state[0] if state else ""
            if word[:1] in ("Z", "X") or (int(size) == 0 and "E" in word):
                ended.add(int(pid))  # dead or exiting
            children.setdefault(int(parent), []).append(int(pid))
        if root not in rss or root in ended:
            raise OSError("The process is not in the list of processes.")
        total, waiting, unknown = 0, [root], False
        while waiting:
            pid = waiting.pop()
            total += rss[pid]
            unknown |= rss[pid] <= 0 and pid not in ended
            waiting.extend(children.pop(pid, []))
        if not unknown:
            return total
    raise OSError("The memory of a process is not shown.")


def tree_rss_bytes(pid: int | None = None) -> int:
    """Resident memory of a process and everything it started, now.

    Shared pages are counted once per process, so the sum is not too low. Where
    the system's own counters fail, ``ps`` is asked for the whole tree instead.

    Raises:
        MemoryMeasurementError: No way gave the whole tree: the process itself
            is not there, or the memory of one of its children is not shown.
    """
    root = os.getpid() if pid is None else int(pid)
    # A child that is just starting or ending has no figure for an instant. That
    # is no reading; the whole tree is asked for again.
    ways = [_tree_rss_darwin] * 5 if sys.platform == "darwin" else []
    failed = None
    for way in (*ways, _tree_rss_ps):
        if failed is not None:
            time.sleep(0.002)
        try:
            return way(root)
        except (
            OSError,
            ValueError,
            AttributeError,
            subprocess.SubprocessError,
        ) as error:
            failed = error
    raise MemoryMeasurementError(
        "The memory of the process tree cannot be measured "
        f"({type(failed).__name__}). Nothing goes on without it."
    ) from failed


# The guard ------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryBreach:
    """The first reading above a limit, and the step it was found in."""

    measured_bytes: int
    limit_bytes: int
    stage: str


@dataclass(frozen=True)
class MemoryFailure:
    """The first measurement that failed: the last step begun, and why."""

    stage: str
    error_type: str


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
        self.failure: MemoryFailure | None = None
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
        """Why the run stopped. Neither a breach nor a failed measurement is
        replaced by a later reason; of the two, the breach is named."""
        if self.breach is not None:
            return f"memory limit passed: {self.breach.stage}"
        if self.failure is not None:
            return f"memory could not be measured: {self.failure.stage}"
        return self._refused

    @stop_reason.setter
    def stop_reason(self, reason: str | None) -> None:
        self._refused = reason

    def sample(self) -> int:
        """Reads the memory now and records it. Never raises for a breach.

        Raises:
            MemoryMeasurementError: This reading failed. The guard keeps that.
        """
        with self._lock:
            try:
                now = int(self._measure())
            except Exception as error:
                self.record_failure(type(error).__name__)
                if isinstance(error, MemoryMeasurementError):
                    raise
                raise MemoryMeasurementError(
                    f"The memory cannot be measured ({type(error).__name__})."
                ) from error
            self.record(now)
            return now

    def record_failure(self, error_type: str, *, stage: str | None = None) -> None:
        """Records a failed measurement, also one of a worker. The first is kept."""
        with self._lock:
            if self.failure is None and not self._decided:
                self.failure = MemoryFailure(stage or self._stage, error_type)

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
        """Reads the memory and stops before ``stage`` after any breach.

        Raises:
            MemoryBreachError: Any reading so far was above the limit.
            MemoryMeasurementError: Any measurement so far failed, whatever was
                read since.
        """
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
            if self.failure is not None:
                raise MemoryMeasurementError(
                    "The run was stopped: the memory of its processes could not be "
                    f"measured ({self.failure.error_type}; last step begun: "
                    f"{self.failure.stage})."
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

    def rows_that_fit(
        self, wanted: int, *, bytes_per_row: int, at_least: int, stage: str
    ) -> int:
        """Rows of the next read chunk: a quarter of the room at most.

        Args:
            wanted: Most rows the caller asks for.
            bytes_per_row: What the caller's rows cost while they are read.
            at_least: Smallest chunk still worth reading.
            stage: Name of the step.
        """
        fits = max(self.room(), 0) // (4 * int(bytes_per_row))
        rows = min(int(wanted), max(fits, min(int(wanted), int(at_least))))
        self.require(rows * int(bytes_per_row), stage)
        return int(rows)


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
            self._sample()

    def _sample(self) -> None:
        """One reading. The guard keeps a failed one and stops the next step."""
        with suppress(MemoryMeasurementError):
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
        self._sample()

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


def memory_limit_bytes(fraction: float, physical_bytes: int | None = None) -> int:
    """The limit of a run: a share of physical memory, one half at most.

    Raises:
        ValueError: The share is not above 0 and at most one half.
    """
    if not 0 < fraction <= MAX_MEMORY_FRACTION:
        raise ValueError(
            f"A run may use at most {MAX_MEMORY_FRACTION:.0%} of memory; got {fraction}."
        )
    physical = physical_memory_bytes() if physical_bytes is None else physical_bytes
    return int(fraction * physical)
