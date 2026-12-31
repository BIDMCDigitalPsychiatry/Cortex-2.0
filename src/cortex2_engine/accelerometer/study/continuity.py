"""Which rows of an episode belong to one device, and what stays unverified.

Only a device id written in the export establishes identity. Rows with the same
id are one device in every file. Rows without an id are one source per file:
no other file, declared device or intermediate file is ever joined to them.
Agreement in time, size, orientation, unit, rate, file name or readings is no
identity, because two phones can agree in all of them. It is counted here as a
diagnostic and never changes a partition.

An id is opaque text. ``001``, ``1`` and ``1.0`` are three ids, as are ``a`` and
``A``, and ``x`` and ``x`` with a space before it.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cortex2_engine.windows.intervals import count_overlapping

#: Words an export writes where it has no device id, compared without case and
#: surrounding white space. The empty word covers blank cells. Every other text
#: is an id, ``NA``, ``N/A`` and ``0`` included.
MISSING_ID_WORDS = frozenset({"", "unknown", "nan", "none", "null", "<na>"})
#: The one source without an id of an episode. A missing-id word, so no real
#: device can have this name.
UNKNOWN_DEVICE = "unknown"
#: Start of the names of several such sources. Reserved: see ``check_id``.
UNIDENTIFIED_PREFIX = "<unidentified>-"


def is_missing_id(value: object) -> bool:
    """Whether a cell of the device column holds no id."""
    if isinstance(value, str):
        return value.strip().lower() in MISSING_ID_WORDS
    return bool(pd.isna(value))


def check_id(device_id: str) -> None:
    """Refuses an id that a generated source name could equal.

    Raises:
        ValueError: The id starts with the reserved prefix. It is not shown.
    """
    if device_id.startswith(UNIDENTIFIED_PREFIX):
        raise ValueError(
            f"A device id starts with {UNIDENTIFIED_PREFIX!r}, which is reserved "
            "for sources without a device id."
        )


#: How a declared unit or rate was found in a row. A literal ``unknown`` unit is
#: a value. ``NOT_READ``: the file has no such column, or the profile ignores it.
VALUE, EMPTY_CELL, NOT_A_NUMBER, NOT_READ = range(4)
#: Rows hashed at once, which bounds the working memory of the digest.
DIGEST_ROWS = 65_536
_RECORD = np.dtype(
    [("numbers", "<f8", 5), ("unit", "u1", 16), ("states", "u1", 2)], align=False
)


def unit_fingerprint(word: str) -> bytes:
    """Sixteen bytes that stand for a unit word, the same in every read."""
    return hashlib.blake2b(word.encode("utf-8"), digest_size=16).digest()


class RecordingDigest:
    """Digest of one file's delivered rows without an id, in delivered order.

    A row enters with its timestamp, x, y, z, declared unit, declared rate and
    how unit and rate were found. File name, file position, chunk edges and unit
    codes do not enter. Unusable numbers count as equal to each other, and 0 as
    equal to -0, because their bits can depend on how a chunk was parsed.
    """

    def __init__(self) -> None:
        self._sha256 = hashlib.sha256()

    def add(self, numbers: np.ndarray, units: np.ndarray, states: np.ndarray) -> None:
        """Takes in the next rows.

        Args:
            numbers: ``(n, 5)`` doubles: time, x, y, z and rate.
            units: ``(n, 16)`` bytes: :func:`unit_fingerprint` of each unit.
            states: ``(n, 2)`` state codes of unit and rate.
        """
        for a in range(0, len(numbers), DIGEST_ROWS):
            part = slice(a, a + DIGEST_ROWS)
            record = np.empty(len(numbers[part]), dtype=_RECORD)
            record["numbers"] = numbers[part] + 0.0
            record["numbers"][np.isnan(numbers[part])] = np.nan
            record["unit"] = units[part]
            record["states"] = states[part]
            self._sha256.update(record.tobytes())

    def hexdigest(self) -> str:
        return self._sha256.hexdigest()


@dataclass(frozen=True)
class SourceFacts:
    """Time bounds and :class:`RecordingDigest` of one file's rows without an id."""

    index: int
    lo: int
    hi: int
    sha256: str


@dataclass(frozen=True)
class SourceReport:
    """Names of the separate sources and what was not joined.

    ``names`` maps the file index to its source, numbered in time order.
    Each unordered pair of sources counts once per metric. ``n_overlaps``: they
    overlap in time, equal ends included. ``n_duplicates``: their delivered
    content is identical. ``n_withheld``: one starts after the other ends, by
    less than the replay's pair limit, so a join would have formed a pair of
    readings.
    """

    names: dict[int, str]
    n_overlaps: int
    n_duplicates: int
    n_withheld: int


def separate_sources(files: list[SourceFacts], max_pair_ms: int) -> SourceReport:
    """Names every file without a device id as a source of its own.

    The pairs are counted from sorted bounds and digest frequencies and never
    listed, so memory grows with the number of files and time with sorting them.

    Args:
        files: Facts of every file.
        max_pair_ms: Longest interval of a replay pair, exclusive.
    """
    files = sorted(files, key=lambda f: (f.lo, f.index))
    names = {f.index: f"{UNIDENTIFIED_PREFIX}{i + 1}" for i, f in enumerate(files)}
    if len(files) == 1:
        names = {files[0].index: UNKNOWN_DEVICE}
    n = len(files)
    lo = np.fromiter((f.lo for f in files), np.int64, n)
    hi = np.fromiter((f.hi for f in files), np.int64, n)
    # Files that start by the end of each file. In the order of the starts these
    # are the file itself, all before it and the later ones that overlap it.
    started = np.searchsorted(lo, hi, side="right")
    near = np.searchsorted(lo, hi + max_pair_ms, side="left")
    return SourceReport(
        names=names,
        n_overlaps=count_overlapping(lo, hi),
        n_duplicates=sum(
            k * (k - 1) // 2 for k in Counter(f.sha256 for f in files).values()
        ),
        n_withheld=int(np.maximum(near - started, 0).sum()),
    )
