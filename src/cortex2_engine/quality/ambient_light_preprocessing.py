"""Turns canonical ambient light rows into valid, distinct readings.

Rules, in order:

1. A row needs a finite lux of zero or more. Zero is a reading.
2. A color point that is missing or impossible is set aside; lux is kept.
3. Exact repeats (same time, lux and color) count once.
4. If readings share a time but differ, none is used, because nothing says
   which is right.

A reading keeps the time and value of the source. It is one point: nothing here
says how long the light stayed as it was, and no reading is ever created.

Files may overlap and rows may be out of order. Rows wait in memory until no
later row can precede them, so the result does not depend on how the rows are
divided into chunks or files. One :class:`LightPreprocessor` takes the rows of one
device; readings of two devices are never compared.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cortex2_engine.adapters.mindlamp_ambient_light import (
    DECODING_STATES,
    MALFORMED,
    MISSING,
    NON_FINITE,
    OTHER_UNIT,
)

COLOR_VALID, COLOR_MISSING, COLOR_MALFORMED, COLOR_INVALID = range(4)
COLOR_STATES = ["valid", "missing", "malformed", "invalid"]
#: Why a row has no usable lux. Each invalid row has one reason.
INVALID_REASONS = [MISSING, MALFORMED, NON_FINITE, OTHER_UNIT, "negative"]
_NO_COLOR = -1.0
# Columns of the in-memory row matrix. A row without usable lux waits as well, so
# that a time with nothing else can be told from one with a valid reading.
_T, _LUX, _X, _Y, _COLOR, _BAD = range(6)
#: Bytes per waiting row, with the copies made while rows are sorted: 182 measured.
BYTES_PER_WAITING_ROW = 200


@dataclass
class Readings:
    """
    One batch of valid, distinct readings in time order.

    next_ms and next_lux describe the following reading, prev_ms and prev_lux
    the one before. A time of -1 means that there is none.
    """

    times: np.ndarray
    lux: np.ndarray
    color: np.ndarray
    next_ms: np.ndarray
    next_lux: np.ndarray
    prev_ms: np.ndarray
    prev_lux: np.ndarray

    def __len__(self) -> int:
        return len(self.times)


@dataclass
class Rejected:
    """
    What was not used, so that it can be counted.

    The first three hold one time per row. The last two hold each time once:
    times whose readings differ, and times without any valid reading.
    """

    invalid_ms: np.ndarray
    repeat_ms: np.ndarray
    conflict_ms: np.ndarray
    conflict_time_ms: np.ndarray
    invalid_time_ms: np.ndarray


@dataclass
class FileBounds:
    """
    What the source manifest says about the files, in reading order.

    Without bounds, all rows wait until the last one has been read.
    """

    min_ms: list[int] = field(default_factory=list)
    max_backstep_ms: list[float] = field(default_factory=list)

    @classmethod
    def from_records(cls, records: pd.DataFrame) -> FileBounds:
        return cls(
            min_ms=[int(v) for v in records["min_timestamp_ms"]],
            max_backstep_ms=[
                np.nan if pd.isna(v) else float(v) for v in records["max_backstep_ms"]
            ],
        )


class ReadingOrder:
    """Says before which time no further row can arrive, chunk by chunk."""

    def __init__(self, bounds: FileBounds | None = None):
        self.bounds = bounds or FileBounds()
        # Earliest time in any file after each file.
        later = np.append(np.asarray(self.bounds.min_ms, dtype="float64"), np.inf)
        self._later_min = np.minimum.accumulate(later[::-1])[::-1][1:]
        self._highest: dict[int, int] = {}

    def safe_until(self, chunk: pd.DataFrame) -> float:
        """The time for all rows of a chunk, whichever device they are of."""
        if "file_index" not in chunk or not len(chunk):
            return -np.inf
        place = int(chunk["file_index"].iloc[-1])
        if place >= len(self.bounds.min_ms):
            return -np.inf
        highest = max(int(chunk["timestamp_ms"].max()), self._highest.get(place, 0))
        self._highest[place] = highest
        backstep = self.bounds.max_backstep_ms[place]
        here = self.bounds.min_ms[place] if np.isnan(backstep) else highest - backstep
        return min(here, self._later_min[place])


def _no_times() -> np.ndarray:
    return np.zeros(0, dtype="int64")


class LightPreprocessor:
    """
    Applies the rules above to the rows of one device.

    Parameters
    ----------
    max_waiting_rows
        Most rows that may wait at once.
    """

    def __init__(self, *, max_waiting_rows: int = 20_000_000):
        self.max_waiting_rows = int(max_waiting_rows)
        self.n_waiting = 0
        self.peak_waiting_rows = 0
        self.counts = dict.fromkeys(
            [
                "rows_in_episode",
                *(f"lux_{name}" for name in INVALID_REASONS),
                "n_invalid",
                "n_repeats",
                "n_conflicts",
                "n_valid",
                "n_times_conflict",
                "n_times_invalid",
                *(f"rows_color_{name}" for name in COLOR_STATES),
            ],
            0,
        )
        self._waiting: list[np.ndarray] = []
        self._released_ms = -np.inf
        self._held = None
        self._before = (-1, np.nan)

    # Rows -----------------------------------------------------------------

    def _rows(self, chunk: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Returns all rows as a matrix, and the times of the invalid ones."""
        times = chunk["timestamp_ms"].to_numpy(dtype="int64")
        lux = chunk["lux"].to_numpy(dtype="float64", na_value=np.nan)
        finite = np.isfinite(lux)
        negative = finite & (lux < 0)
        valid = finite & ~negative
        counts = self.counts
        counts["rows_in_episode"] += len(chunk)
        counts["lux_negative"] += int(negative.sum())
        lost = np.flatnonzero(~finite)
        if len(lost):
            if "lux_decoding" in chunk:
                states = chunk["lux_decoding"].iloc[lost].astype(str)
                for name, n in states.value_counts().items():
                    counts[f"lux_{name if name in INVALID_REASONS else MISSING}"] += (
                        int(n)
                    )
            else:
                infinite = int(np.isinf(lux[lost]).sum())
                counts[f"lux_{NON_FINITE}"] += infinite
                counts[f"lux_{MISSING}"] += len(lost) - infinite
        counts["n_invalid"] += int((~valid).sum())

        x, y, color = self._color(chunk)
        for code, name in enumerate(COLOR_STATES):
            counts[f"rows_color_{name}"] += int((color[valid] == code).sum())
        # Times and codes are exact as float64: both are far below 2 ** 53.
        rows = np.column_stack([times, lux, x, y, color, ~valid])
        return rows, times[~valid]

    @staticmethod
    def _color(chunk: pd.DataFrame):
        n = len(chunk)
        if "chromaticity_x" not in chunk or "chromaticity_y" not in chunk:
            none = np.full(n, _NO_COLOR)
            return none, none, np.full(n, COLOR_MISSING)
        x, y = (
            chunk[f"chromaticity_{axis}"].to_numpy(dtype="float64", na_value=np.nan)
            for axis in "xy"
        )
        possible = (x > 0) & (y > 0) & (x + y < 1)
        both = np.isfinite(x) & np.isfinite(y)
        color = np.where(possible, COLOR_VALID, COLOR_INVALID)
        if "chromaticity_decoding" in chunk:
            state = pd.Categorical(
                chunk["chromaticity_decoding"], categories=DECODING_STATES
            ).codes
            missing = state == DECODING_STATES.index(MISSING)
            color = np.where(both, color, COLOR_MALFORMED)
            color = np.where(~both & missing, COLOR_MISSING, color)
        else:
            color = np.where(both, color, COLOR_MISSING)
        used = color == COLOR_VALID
        return np.where(used, x, _NO_COLOR), np.where(used, y, _NO_COLOR), color

    # Waiting --------------------------------------------------------------

    def _take(self, until: float) -> np.ndarray:
        """Removes and returns waiting rows before a time."""
        if not self._waiting:
            return np.zeros((0, 6))
        rows = np.concatenate(self._waiting)
        ready = rows[:, _T] < until
        rest = rows[~ready]
        self._waiting = [rest] if len(rest) else []
        self.n_waiting = len(rest)
        return rows[ready]

    # Repeats and conflicts --------------------------------------------------

    def _distinct(self, rows: np.ndarray, invalid: np.ndarray):
        """Returns one row per reading, and what was left out."""
        bad = rows[:, _BAD] == 1
        bad_times = np.unique(rows[bad, _T]).astype("int64")
        rows = rows[~bad]
        # The color code is the last sort key. If repeats differ only in why
        # color is absent, the same one is always kept.
        order = np.lexsort(rows[:, : _COLOR + 1].T[::-1])
        rows = rows[order]
        times = rows[:, _T].astype("int64")
        same_reading = (rows[1:, :_COLOR] == rows[:-1, :_COLOR]).all(axis=1)
        repeat = np.append(False, same_reading)[: len(rows)]
        kept, kept_times = rows[~repeat], times[~repeat]
        same = np.append(False, kept_times[1:] == kept_times[:-1])[: len(kept)]
        disputed = same | np.append(same[1:], False)[: len(kept)]
        rejected = Rejected(
            invalid_ms=invalid,
            repeat_ms=times[repeat],
            conflict_ms=kept_times[disputed],
            conflict_time_ms=kept_times[disputed & ~same],
            invalid_time_ms=np.setdiff1d(bad_times, times, assume_unique=False),
        )
        counts = self.counts
        counts["n_repeats"] += int(repeat.sum())
        counts["n_conflicts"] += int(disputed.sum())
        counts["n_valid"] += int((~disputed).sum())
        counts["n_times_conflict"] += len(rejected.conflict_time_ms)
        counts["n_times_invalid"] += len(rejected.invalid_time_ms)
        return kept[~disputed], rejected

    def _linked(self, rows: np.ndarray, last: bool) -> Readings:
        """Returns all readings whose successor is known, with both neighbors."""
        if self._held is not None:
            rows = np.concatenate([self._held, rows])
        if not last and len(rows):
            self._held = rows[-1:]
        n = len(rows) if last else max(len(rows) - 1, 0)
        times = rows[:, _T].astype("int64")
        lux = rows[:, _LUX]
        prev_ms = np.append(self._before[0], times[:-1]).astype("int64")[:n]
        prev_lux = np.append(self._before[1], lux[:-1])[:n]
        if n:
            self._before = (int(times[n - 1]), float(lux[n - 1]))
        return Readings(
            times=times[:n],
            lux=lux[:n],
            color=rows[:n, _COLOR].astype("int64"),
            next_ms=np.append(times[1:], -1)[:n],
            next_lux=np.append(lux[1:], np.nan)[:n],
            prev_ms=prev_ms,
            prev_lux=prev_lux,
        )

    # Chunks -----------------------------------------------------------------

    def add(self, chunk: pd.DataFrame, until: float) -> tuple[Readings, Rejected]:
        """
        Takes the device's rows of one chunk and returns what is settled.

        Parameters
        ----------
        chunk
            Rows of the device; may be empty.
        until
            No later row has a time before this one (ReadingOrder.safe_until).

        Raises
        ------
        MemoryError
            If more than max_waiting_rows have to wait.
        ValueError
            If a row arrives too late, which means that a file does not match
            its manifest.
        """
        invalid = _no_times()
        if len(chunk):
            rows, invalid = self._rows(chunk)
            if rows[:, _T].min() < self._released_ms:
                raise ValueError(
                    "A row precedes readings that were already processed. "
                    "The source file does not match its manifest."
                )
            self._waiting.append(rows)
            self.n_waiting += len(rows)
            self.peak_waiting_rows = max(self.peak_waiting_rows, self.n_waiting)
        ready = np.zeros((0, 6))
        if until > self._released_ms:
            ready = self._take(until)
            self._released_ms = until
        if self.n_waiting > self.max_waiting_rows:
            raise MemoryError(
                f"{self.n_waiting:,} rows are waiting for overlapping files. "
                "Raise computation.max_buffered_rows, or rebuild the source "
                "manifest."
            )
        kept, rejected = self._distinct(ready, invalid)
        return self._linked(kept, last=False), rejected

    def finish(self) -> tuple[Readings, Rejected]:
        """Returns everything that still waits, once all rows were given."""
        kept, rejected = self._distinct(self._take(np.inf), _no_times())
        return self._linked(kept, last=True), rejected

    def run(
        self, chunks: Iterable[pd.DataFrame], bounds: FileBounds | None = None
    ) -> Iterator[tuple[Readings, Rejected]]:
        """Yields batches that together hold every reading once, in order."""
        order = ReadingOrder(bounds)
        for chunk in chunks:
            yield self.add(chunk, order.safe_until(chunk))
        yield self.finish()
