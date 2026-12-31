"""Fingerprints of the rows that a study read, taken while it reads them.

Size, name and time of change of a file do not say what is in it, and a file can be
replaced after a study was published. A study therefore keeps a SHA-256 of the rows it was
given, for every source and UTC hour. :class:`RecordedReader` takes it on the way from the
reader to the sensor's workflow, so the rows that are processed are the rows that are
fingerprinted, and nothing is read for it.

What counts: the time and every value of a row, its device, and the order in which rows of
a device were delivered. The order of whole files counts only where files of one device
overlap in time within an hour. What does not count: names and places of files, their times
of change, the size of the chunks, and who a study says that the source belongs to.

Equal fingerprints mean the same rows in that hour. Different ones mean other rows, or the
same rows cut into files at another place within that hour. No fingerprint shows a value, a
time or a coordinate. One of very few readings can be guessed by trying, so it stays with
the study, as its other tables do.

No reading is kept. What is kept grows with the hours that hold a row.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.canonical.reader import EpisodeReader

#: Of the fingerprints and of what they rest on. Those of two versions are not compared.
RECORDING_VERSION = "1.0"
#: Length of the pieces of UTC time that have a fingerprint of their own.
CELL_MS = 3_600_000
#: Rows that are turned into bytes at once, and what that needs at most.
SLICE_ROWS = 65_536
SLICE_BYTES = 16 * 1024**2
#: What is kept for a file of a device within one hour.
BYTES_PER_PART = 2048
#: Columns that say whose a row is or where it stood, and not what was recorded.
NOT_RECORDED = frozenset(
    {
        "study_id",
        "participant_id",
        "episode_id",
        "source_participant_id",
        "source_platform",
        "source_stream",
        "source_file",
        "file_index",
        "timestamp_ms",
        "timestamp_utc",
        "device_id",
    }
)


#: What stands for every missing value, in columns of numbers and of words. A column can
#: be empty in one chunk and have words in the next, and then has another type there.
_MISSING = np.array([np.nan]).view(np.uint64)[0]


def _words(column: pd.Series) -> np.ndarray:
    """One number for each word, the same in every process."""
    codes, words = pd.factorize(column.astype(object))
    known = [
        int.from_bytes(hashlib.sha256(b"w" + str(w).encode()).digest()[:8], "little")
        for w in words
    ]
    return np.array([*known, _MISSING], dtype=np.uint64)[codes]


def _numbers(column: pd.Series) -> np.ndarray:
    """The bits of each number as a double."""
    values = np.array(column.to_numpy(np.float64, na_value=np.nan), order="C")
    return np.where(np.isnan(values), _MISSING, values.view(np.uint64))


def _is_number(column: pd.Series) -> bool:
    kinds = pd.api.types
    return kinds.is_numeric_dtype(column.dtype) or kinds.is_bool_dtype(column.dtype)


@dataclass
class _Part:
    """The rows of one device from one file within one hour."""

    hash: Any
    low: int
    high: int
    n: int = 0


@dataclass
class Fingerprint:
    """Adds up the rows of one source inside ``[start_ms, end_ms)``."""

    start_ms: int
    end_ms: int
    memory: Any = None
    _parts: dict[int, dict[str, dict[int, _Part]]] = field(default_factory=dict)
    _n_parts: int = 0

    def add(self, chunk: pd.DataFrame, file: int = 0) -> None:
        """Takes the next rows. ``file`` is the place of their file in the order read."""
        for at in range(0, len(chunk), SLICE_ROWS):
            if self.memory is not None:
                self.memory.require(
                    SLICE_BYTES + self._n_parts * BYTES_PER_PART,
                    "fingerprinting a recording",
                )
            self._add(chunk.iloc[at : at + SLICE_ROWS], file)

    def _add(self, rows: pd.DataFrame, file: int) -> None:
        times = rows["timestamp_ms"].to_numpy(np.int64)
        names = sorted(set(rows.columns) - NOT_RECORDED)
        bits = np.empty((len(rows), len(names) + 1), dtype="<u8")
        bits[:, 0] = times.view(np.uint64)
        for i, name in enumerate(names, 1):
            bits[:, i] = (_numbers if _is_number(rows[name]) else _words)(rows[name])
        device, words = np.zeros(len(rows), dtype=np.int64), []
        if "device_id" in rows:
            device, words = pd.factorize(rows["device_id"].astype(object))
        # A missing device is "-"; a named one has "=" before its name.
        devices = [*("=" + str(w) for w in words), "-"]
        hour = times // CELL_MS
        order = np.lexsort((device, hour))  # Stable: rows keep the order delivered.
        hour, device, times, bits = (
            hour[order],
            device[order],
            times[order],
            bits[order],
        )
        new = (np.diff(hour) != 0) | (np.diff(device) != 0)
        cuts = np.concatenate([[0], np.flatnonzero(new) + 1, [len(rows)]])
        for a, b in zip(cuts[:-1].tolist(), cuts[1:].tolist(), strict=True):
            name = devices[device[a]] if "device_id" in rows else "-"
            files = self._parts.setdefault(int(hour[a]), {}).setdefault(name, {})
            if file not in files:
                head = json.dumps([RECORDING_VERSION, name, names])
                files[file] = _Part(
                    hashlib.sha256(head.encode()), int(times[a]), int(times[a])
                )
                self._n_parts += 1
            part = files[file]
            part.hash.update(bits[a:b].tobytes())
            part.low = min(part.low, int(times[a:b].min()))
            part.high = max(part.high, int(times[a:b].max()))
            part.n += b - a

    def cells(self) -> pd.DataFrame:
        """``start_ms``, ``end_ms``, ``n_rows`` and ``fingerprint`` of every hour with rows.

        An hour that the bounds cut has the part inside.
        """
        out = []
        for hour, devices in sorted(self._parts.items()):
            found = []
            for name, files in sorted(devices.items()):
                parts = [files[k] for k in sorted(files)]
                by_time = sorted(parts, key=lambda p: p.low)
                if all(a.high < b.low for a, b in itertools.pairwise(by_time)):
                    parts = by_time
                found.append([name, [[p.n, p.hash.hexdigest()] for p in parts]])
            text = json.dumps(found)
            out.append(
                {
                    "start_ms": max(hour * CELL_MS, self.start_ms),
                    "end_ms": min((hour + 1) * CELL_MS, self.end_ms),
                    "n_rows": sum(p.n for f in devices.values() for p in f.values()),
                    "fingerprint": hashlib.sha256(text.encode()).hexdigest(),
                }
            )
        columns = ["start_ms", "end_ms", "n_rows", "fingerprint"]
        table = pd.DataFrame(out, columns=columns)
        whole = dict.fromkeys(columns[:3], "int64")
        return table.astype({**whole, "fingerprint": object})


def overall(cells: pd.DataFrame) -> str:
    """One fingerprint of all hours of a source, with their bounds and counts."""
    names = ["start_ms", "end_ms", "n_rows", "fingerprint"]
    lines = zip(*(cells[c].tolist() for c in names), strict=True)
    text = "\n".join(":".join(map(str, line)) for line in sorted(lines))
    return hashlib.sha256(f"{RECORDING_VERSION}\n{text}".encode()).hexdigest()


def differing(
    one: pd.DataFrame, other: pd.DataFrame, keys: Iterable[str]
) -> pd.DataFrame:
    """Hours in which two studies did not get the same rows.

    Args:
        one, other: ``start_ms``, ``end_ms``, ``fingerprint`` and ``keys`` of every hour.
            A row that is in both, with all of these, is the same.
        keys: Columns that say whose the hours are.

    Returns:
        ``keys``, ``start_ms`` and ``end_ms``. An hour of which the two read other parts
        has the time of both parts.
    """
    keys = list(keys)
    names = [*keys, "start_ms", "end_ms", "fingerprint"]
    both = pd.concat([one[names], other[names]], ignore_index=True)
    alone = both[~both.duplicated(keep=False)]
    alone = alone.assign(cell=alone["start_ms"] // CELL_MS)
    found = alone.groupby([*keys, "cell"], sort=True, as_index=False).agg(
        start_ms=("start_ms", "min"), end_ms=("end_ms", "max")
    )
    return found[[*keys, "start_ms", "end_ms"]]


@dataclass(frozen=True)
class Pass:
    """What one reading of a source gave.

    ``is_whole`` is False when a file that the inventory calls readable was left out. Such
    a reading is described like any other and is not saved, since the next may have it.
    """

    episode_id: str
    cells: pd.DataFrame
    is_whole: bool


class RecordedReader(EpisodeReader):
    """A reader that fingerprints the rows it hands on. It changes none of them.

    A pass is noted when it came to its end. ``passes`` holds those since it was emptied.
    """

    def __init__(self, reader: EpisodeReader, memory=None):
        self.adapter, self.episodes = reader.adapter, reader.episodes
        self.memory = memory
        self.passes: list[Pass] = []

    def iter_stream(
        self, stream: str, *, episode_id: str, chunksize: int = 1_000_000
    ) -> Iterator[pd.DataFrame]:
        own = self.episode(episode_id)
        found = Fingerprint(int(own["start_ms"]), int(own["end_ms"]), self.memory)
        rows = super().iter_stream(stream, episode_id=episode_id, chunksize=chunksize)
        for chunk in rows:
            # The adapter notes a file when it opens it.
            found.add(chunk, len(self.adapter.last_audit.files))
            yield chunk
        failed = any(
            f["read_state"] == "unreadable" and f["file_state"] == "readable"
            for f in self.adapter.last_audit.files
        )
        self.passes.append(Pass(str(episode_id), found.cells(), not failed))


__all__ = [
    "CELL_MS",
    "RECORDING_VERSION",
    "Fingerprint",
    "Pass",
    "RecordedReader",
    "differing",
    "overall",
]
