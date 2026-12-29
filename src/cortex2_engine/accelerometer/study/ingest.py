"""Accelerometer-only reading of export files, with row and order accounting.

The shared mindLAMP adapter turns an unparsable axis into a null that
canonical validation then rejects, always emits an unknown unit and carries
neither device nor sampling rate. The signal package needs to count those
rows itself, so this adapter reads the same export layout and:

* selects by source identity and half-open ``[start_ms, end_ms)`` before any
  study identity is attached (``EpisodeReader`` attaches it afterwards);
* keeps rows with an unusable axis, counted, for ``preprocess`` to mark;
* keeps declared device, unit and sampling rate when the export has them;
* accounts for every row: read = undated + outside the interval + delivered;
* records file order and overlaps before anything is sorted;
* reads the files of several export roots in a stated order: root priority,
  then export number, then name, then the order of the rows.

Every raw byte comes through :class:`RawAccess`, which counts what is opened
and refuses in a run that may not read. Delivered rows stay in memory,
compressed per device and block. Nothing here writes raw samples to disk.
"""

from __future__ import annotations

import io
import itertools
import re
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import pyarrow as pa

from cortex2_engine.accelerometer.study.memory import (
    BYTES_PER_CHUNK_ROW,
    MemoryGuard,
)
from cortex2_engine.accelerometer.study.profile import IngestionSettings
from cortex2_engine.adapters.base import BaseAdapter
from cortex2_engine.adapters.mindlamp_manifest import (
    STREAMS,
    source_id_from_filename,
)
from cortex2_engine.canonical.episodes import DAY_MS
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.io.read_audit import ReadAudit

STREAM = "accelerometer"
UNKNOWN_DEVICE = "unknown"
FILE_STATES = ("readable", "empty", "unreadable", "derived_non_axis")
_SOURCE_COLUMNS = ("timestamp", "x", "y", "z")
_NUMBER = re.compile(r"(\d+)$")
# Columns of the in-memory row matrix.
_T, _X, _Y, _Z, _FILE, _UNIT, _HZ = range(7)
# Correctly rounded number parsing, so the same text gives the same doubles in
# every pandas version. It is the default from pandas 3, which rejects the option.
_EXACT = (
    {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}
)
#: Rows per chunk of a time-bounds scan.
SCAN_ROWS = 250_000
_MANIFEST_COLUMNS = (
    "stream",
    "source_platform",
    "source_participant_id",
    "source_file",
    "filename",
    "size_bytes",
    "modified_ns",
    "source_priority",
    "may_lack_axes",
    "header_has_axes",
    "scan_status",
    "scan_error",
    "n_rows",
    "n_valid_timestamps",
    "min_timestamp_ms",
    "max_timestamp_ms",
)


class RawReadNotAllowed(RuntimeError):
    """A raw read was needed in a run that allows none."""


class InventoryError(RawReadNotAllowed):
    """The saved inventory is missing or no longer matches the source files."""


class SourceReadError(RuntimeError):
    """A listed file could not be read to its end, or changed since listing.

    The episode fails and nothing of it is saved: the loss may be temporary.
    """


# Sources --------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportFile:
    """One export file with its place in the source order.

    Attributes:
        location: Path, or any name :class:`RawAccess` can open. Its last part
            is the export file name (``acc_<source>_<number>.csv``).
        priority: Order of the export root; 0 is read first and wins where two
            exports give one timestamp different values.
        size_bytes, modified_ns: Known size and version of a file that is not
            on this file system. Omit both for a local file.
        may_lack_axes: The file is known to be a derived export. It is left
            out when its header has no axes, and read when it has them.
    """

    location: str | Path
    priority: int = 0
    size_bytes: int | None = None
    modified_ns: int | None = None
    may_lack_axes: bool = False

    def described(self) -> ExportFile:
        """The same file with an absolute location, size and version."""
        if self.size_bytes is not None:
            return ExportFile(
                str(self.location),
                int(self.priority),
                int(self.size_bytes),
                int(self.modified_ns or 0),
                bool(self.may_lack_axes),
            )
        path = Path(self.location).resolve()
        stat = path.stat()
        return ExportFile(
            str(path),
            int(self.priority),
            int(stat.st_size),
            int(stat.st_mtime_ns),
            bool(self.may_lack_axes),
        )


class _CountedStream(io.RawIOBase):
    """Passes a binary stream on and counts its bytes."""

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self.n_bytes = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        data = self._stream.read(len(buffer))
        buffer[: len(data)] = data
        self.n_bytes += len(data)
        return len(data)


class RawAccess:
    """The only way to raw bytes, with a count of what was opened.

    Args:
        open_source: Returns a context manager over a binary stream for one
            location; local files by default. A remote reader must raise when
            its stream ends early. Nothing it reads is written to disk here.
        allow_reads: False refuses every open, scans included.
    """

    def __init__(
        self,
        open_source: Callable[[str], AbstractContextManager] | None = None,
        *,
        allow_reads: bool = True,
    ):
        self._open = open_source
        self.allow_reads = allow_reads
        self.n_scans = 0
        self.n_reads = 0

    def stream(self, location: str, purpose: str) -> AbstractContextManager:
        """Opens one file. ``purpose`` is ``scan`` or ``read``."""
        if not self.allow_reads:
            raise RawReadNotAllowed(
                "This run may not read raw data, but a stage needs it."
            )
        if purpose == "scan":
            self.n_scans += 1
        else:
            self.n_reads += 1
        return open(location, "rb") if self._open is None else self._open(location)

    def check_unchanged(self, record: dict) -> None:
        """A local file must still be the one that was listed."""
        if self._open is not None:
            return
        try:
            stat = Path(record["source_file"]).stat()
        except OSError as error:
            raise SourceReadError("A listed source file is gone.") from error
        if (stat.st_size, stat.st_mtime_ns) != (
            int(record["size_bytes"]),
            int(record["modified_ns"]),
        ):
            raise SourceReadError("A source file changed after it was listed.")


def _csv_chunks(
    stream, wanted: Iterable[str], chunk_rows: int
) -> tuple[list[str], Iterator[pd.DataFrame]]:
    """Header and chunks of a CSV stream, opened once and read forward only."""
    header: list[str] = []
    keep = set(wanted)

    def select(column) -> bool:
        header.append(column)
        return column in keep

    reader = pd.read_csv(stream, usecols=select, chunksize=chunk_rows, **_EXACT)
    return list(dict.fromkeys(header)), reader


def _scan(access: RawAccess, file: ExportFile, memory: MemoryGuard | None) -> dict:
    """Time bounds and header facts of one file, reading the time column only."""
    found = {
        "scan_status": "ok",
        "scan_error": None,
        "header_has_axes": None,
        "n_rows": 0,
        "n_valid_timestamps": 0,
        "min_timestamp_ms": None,
        "max_timestamp_ms": None,
    }
    if file.size_bytes == 0:
        return found  # A zero-byte file is readable as nothing, not an error.
    rows = SCAN_ROWS
    if memory is not None:
        rows = memory.chunk_rows(rows)
    try:
        with access.stream(str(file.location), "scan") as raw:
            counted = _CountedStream(raw)
            header, chunks = _csv_chunks(
                io.BufferedReader(counted, 2**20), ["timestamp"], rows
            )
            axes = set(_SOURCE_COLUMNS) <= set(header)
            found["header_has_axes"] = axes
            if file.may_lack_axes and not axes:
                return found
            if "timestamp" not in header:
                raise ValueError("header lacks timestamp")
            for chunk in chunks:
                times = _numbers(chunk["timestamp"])
                times = times[np.isfinite(times)]
                found["n_rows"] += len(chunk)
                found["n_valid_timestamps"] += len(times)
                if len(times):
                    low, high = int(times.min()), int(times.max())
                    seen = found["min_timestamp_ms"] is not None
                    found["min_timestamp_ms"] = (
                        min(found["min_timestamp_ms"], low) if seen else low
                    )
                    found["max_timestamp_ms"] = (
                        max(found["max_timestamp_ms"], high) if seen else high
                    )
        if counted.n_bytes != file.size_bytes:
            raise OSError("the stream ended early")
    except RawReadNotAllowed:
        raise
    except (OSError, ValueError) as error:
        found.update(
            scan_status="error",
            scan_error=type(error).__name__,
            n_rows=None,
            n_valid_timestamps=None,
            min_timestamp_ms=None,
            max_timestamp_ms=None,
        )
    return found


def export_order_key(path: str | Path) -> int:
    """Numeric export order of a file: the trailing number of its name."""
    found = _NUMBER.search(Path(path).stem)
    return int(found.group(1)) if found else np.iinfo(np.int64).max


def _described(files: Iterable, source_ids=None) -> list[ExportFile]:
    """Export files of the wanted sources; a file listed twice counts once."""
    wanted = None if source_ids is None else {str(s) for s in source_ids}
    prefix = STREAMS[STREAM]["prefix"]
    out: dict[str, ExportFile] = {}
    for item in files:
        file = item if isinstance(item, ExportFile) else ExportFile(item)
        name = Path(str(file.location))
        if wanted is not None and source_id_from_filename(name, prefix) not in wanted:
            continue
        file = file.described()
        kept = out.get(str(file.location))
        if kept is None or file.priority < kept.priority:
            out[str(file.location)] = file
    return [out[k] for k in sorted(out)]


def build_accelerometer_manifest(
    files,
    source_ids=None,
    existing: pd.DataFrame | None = None,
    *,
    access: RawAccess | None = None,
    memory: MemoryGuard | None = None,
) -> pd.DataFrame:
    """Lists export files with time bounds, state and read order.

    Args:
        files: Paths or :class:`ExportFile`; the latter carry the order of
            several export roots.
        source_ids: Sources to list; files of others are not scanned.
        existing: A saved manifest. A file whose size and modification time
            are unchanged keeps its scan, unless that scan had failed.
        access: Opens the files; local reading by default.
        memory: Optional guard of the scan.

    ``file_state`` is ``derived_non_axis`` for a known derived export without
    axes, ``unreadable`` when the scan failed, ``empty`` without a dated row,
    else ``readable``.
    """
    access = access or RawAccess()
    saved = {}
    if existing is not None and len(existing) and "header_has_axes" in existing:
        saved = {r["source_file"]: r for r in existing.to_dict("records")}
    prefix = STREAMS[STREAM]["prefix"]
    scanned = ("header_has_axes", *_MANIFEST_COLUMNS[10:])
    rows = []
    for file in _described(files, source_ids):
        old = saved.get(str(file.location))
        if (
            old is not None
            and old["scan_status"] == "ok"
            and int(old["size_bytes"]) == file.size_bytes
            and int(old["modified_ns"]) == file.modified_ns
            # A derived export is scanned for its times only once it is asked for.
            and bool(old["may_lack_axes"]) == file.may_lack_axes
        ):
            facts = {k: old[k] for k in scanned}
        else:
            facts = _scan(access, file, memory)
        name = Path(str(file.location))
        rows.append(
            {
                "stream": STREAM,
                "source_platform": "mindlamp",
                "source_participant_id": source_id_from_filename(name, prefix),
                "source_file": str(file.location),
                "filename": name.name,
                "size_bytes": file.size_bytes,
                "modified_ns": file.modified_ns,
                "source_priority": file.priority,
                "may_lack_axes": file.may_lack_axes,
                **facts,
            }
        )
    table = pd.DataFrame(rows, columns=list(_MANIFEST_COLUMNS))
    table["source_participant_id"] = table["source_participant_id"].astype(str)
    for name in (
        "n_rows",
        "n_valid_timestamps",
        "min_timestamp_ms",
        "max_timestamp_ms",
    ):
        table[name] = pd.to_numeric(table[name]).astype("Int64")
    for name in ("size_bytes", "modified_ns", "source_priority"):
        table[name] = table[name].astype("int64")
    table["scan_error"] = table["scan_error"].astype(object)
    table["may_lack_axes"] = table["may_lack_axes"].astype(bool)
    table["header_has_axes"] = table["header_has_axes"].astype("boolean")
    lacking = (~table["header_has_axes"].fillna(True)).to_numpy(dtype=bool)
    table["file_state"] = np.select(
        [
            table["may_lack_axes"].to_numpy() & lacking,
            (table["scan_status"] != "ok").to_numpy(),
            table["min_timestamp_ms"].isna().to_numpy(),
        ],
        ["derived_non_axis", "unreadable", "empty"],
        default="readable",
    )
    table["order_key"] = [export_order_key(p) for p in table["source_file"]]
    return _in_read_order(table)


def _in_read_order(table: pd.DataFrame) -> pd.DataFrame:
    order = ["source_priority", "order_key", "source_file"]
    if "source_priority" not in table:
        order = order[1:]
    return table.sort_values(["source_participant_id", *order], ignore_index=True)


def stale_sources(files, source_ids, saved: pd.DataFrame) -> dict[str, str]:
    """Sources whose files no longer match a saved manifest, with the reason.

    Reads names, sizes and modification times only. No file is opened.
    """
    columns = ["size_bytes", "modified_ns", "source_priority", "may_lack_axes"]
    prefix = STREAMS[STREAM]["prefix"]
    wanted = sorted({str(s) for s in source_ids})
    if not {"source_file", "header_has_axes", *columns} <= set(saved.columns):
        return dict.fromkeys(wanted, "it was written by an earlier version")
    before: dict[str, dict] = {}
    for r in saved.to_dict("records"):
        before.setdefault(str(r["source_participant_id"]), {})[r["source_file"]] = (
            tuple(int(r[c]) for c in columns)
        )
    now: dict[str, dict] = {}
    for f in _described(files, wanted):
        source = source_id_from_filename(Path(str(f.location)), prefix)
        now.setdefault(source, {})[str(f.location)] = (
            f.size_bytes,
            f.modified_ns,
            f.priority,
            int(f.may_lack_axes),
        )
    out = {}
    for source in wanted:
        old, new = before.get(source, {}), now.get(source, {})
        if old == new:
            continue
        if set(new) - set(old):
            out[source] = "a source file was added"
        elif set(old) - set(new):
            out[source] = "a source file was removed"
        else:
            out[source] = "a source file or its place in the source order changed"
    return out


@dataclass
class AccIngestAudit:
    """Row and file accounting of one request.

    ``rows`` is the shared audit: read = without time + outside + yielded.
    ``files`` has one entry per file in read order, named by index only.
    """

    rows: ReadAudit = field(default_factory=ReadAudit)
    files: list[dict] = field(default_factory=list)
    rows_axis_unusable: int = 0

    def check(self) -> None:
        r = self.rows
        if (
            r.rows_read
            != r.rows_without_time + r.rows_outside_interval + r.rows_yielded
        ):
            raise RuntimeError("Some source rows are not accounted for.")


class AccelerometerExportAdapter(BaseAdapter):
    """Reads accelerometer export files of one source at a time.

    Args:
        study_id: Study the rows belong to.
        records: Manifest of :func:`build_accelerometer_manifest`.
        settings: Ingestion settings.
        allow_reads: False refuses to open any file (eligibility-only runs).
        open_source: How a file is opened, see :class:`RawAccess`.
        access: An existing :class:`RawAccess`, in place of the two above.
    """

    adapter_name = "mindlamp_accelerometer"
    adapter_version = "1.1"

    def __init__(
        self,
        *,
        study_id: str,
        records: pd.DataFrame,
        settings: IngestionSettings | None = None,
        allow_reads: bool = True,
        open_source: Callable[[str], AbstractContextManager] | None = None,
        access: RawAccess | None = None,
    ):
        self.study_id = str(study_id)
        self.records = records
        self.settings = settings or IngestionSettings()
        self.access = access or RawAccess(open_source, allow_reads=allow_reads)
        self.last_audit = AccIngestAudit()

    @property
    def allow_reads(self) -> bool:
        return self.access.allow_reads

    @property
    def n_files_opened(self) -> int:
        """Files opened for their rows. Scans are in ``access.n_scans``."""
        return self.access.n_reads

    def available_streams(self) -> list[str]:
        return [STREAM]

    def source_records(self, source_participant_id: str) -> pd.DataFrame:
        """Files of one source in read order: root priority, number, name."""
        own = self.records[
            self.records["source_participant_id"].astype(str)
            == str(source_participant_id)
        ]
        return _in_read_order(own)

    def iter_canonical(
        self,
        stream: str,
        *,
        chunksize: int = 1_000_000,
        source_participant_id: str | None = None,
        start_ms: int | None = None,
        end_ms: int | None = None,
        audit: ReadAudit | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Yields delivered rows of one source inside ``[start_ms, end_ms)``.

        Columns: ``study_id``, ``source_participant_id``, ``source_platform``,
        ``source_stream``, ``timestamp_ms``, ``x``, ``y``, ``z``, ``unit``,
        ``source_file`` (the file's place in read order among the files that
        can hold rows of the interval, never its name), and ``device_id`` and
        ``sampling_hz`` when the export declares them.
        """
        if stream != STREAM:
            raise ValueError(f"Unsupported stream: {stream}")
        if source_participant_id is None or start_ms is None or end_ms is None:
            raise ValueError("Pass one source identity and a half-open interval.")
        own = AccIngestAudit()
        self.last_audit = own
        place = 0
        for index, record in enumerate(
            self.source_records(source_participant_id).to_dict("records")
        ):
            entry = {
                "file_index": index,
                "file_state": record["file_state"],
                "read_state": "not_opened",
                "error_type": None,
                "rows_read": 0,
                "rows_without_time": 0,
                "rows_outside_interval": 0,
                "rows_yielded": 0,
                "rows_axis_unusable": 0,
            }
            own.files.append(entry)
            if record["file_state"] == "unreadable":
                self._refuse(record, entry, "manifest_scan")
                continue
            if record["file_state"] != "readable":
                entry["read_state"] = record["file_state"]
                continue
            if not can_hold_rows(record, start_ms, end_ms):
                entry["read_state"] = "outside_interval_by_manifest"
                continue
            entry["read_state"] = "read"
            place += 1
            try:
                for chunk in self._chunks(record, chunksize):
                    out, counts = self._canonical(
                        chunk, str(source_participant_id), place - 1, start_ms, end_ms
                    )
                    for name, value in counts.items():
                        entry[name] += value
                    own.rows_axis_unusable += counts["rows_axis_unusable"]
                    shared = {
                        k: v for k, v in counts.items() if k != "rows_axis_unusable"
                    }
                    own.rows.add(**shared)
                    if audit is not None:
                        audit.add(**shared)
                    if len(out):
                        yield out
            except OSError as error:
                raise SourceReadError(
                    f"Accelerometer file #{index} could not be read to its end "
                    f"({type(error).__name__})."
                ) from error
            except ValueError as error:  # The content itself cannot be parsed.
                self._refuse(record, entry, type(error).__name__)
        own.check()

    def check_listed(self, records: pd.DataFrame) -> None:
        """Applies ``unreadable_files`` to a source's files as listed now.

        No file is opened. ``records`` is what :meth:`source_records` returns.
        A file whose content fails while it is read is met there.
        """
        for index, record in enumerate(records.to_dict("records")):
            if record["file_state"] == "unreadable":
                self._refuse(record, {"file_index": index}, "manifest_scan")

    def _refuse(self, record: dict, entry: dict, error_type: str) -> None:
        entry["read_state"] = "unreadable"
        entry["error_type"] = error_type
        if self.settings.unreadable_files == "fail":
            raise OSError(
                f"Accelerometer file #{entry['file_index']} cannot be read "
                f"({error_type}). Set ingestion.unreadable_files to "
                "skip_and_report to go on without it."
            )

    def _chunks(self, record: dict, chunksize: int) -> Iterator[pd.DataFrame]:
        s = self.settings
        optional = (
            [s.device_column, s.unit_column, s.sampling_hz_column]
            if s.use_declared_columns
            else []
        )
        wanted = [*_SOURCE_COLUMNS, *(c for c in optional if c)]
        opened = self.access.stream(record["source_file"], "read")
        with opened as raw:
            self.access.check_unchanged(record)
            counted = _CountedStream(raw)
            header, chunks = _csv_chunks(
                io.BufferedReader(counted, 2**20), wanted, chunksize
            )
            missing = [c for c in _SOURCE_COLUMNS if c not in header]
            if missing:
                raise ValueError(f"header lacks {missing}")
            yield from chunks
        if counted.n_bytes != int(record["size_bytes"]):
            raise OSError("the stream ended early")

    def _canonical(
        self, chunk: pd.DataFrame, source_id: str, file_index: int, start_ms, end_ms
    ) -> tuple[pd.DataFrame, dict]:
        s = self.settings
        stamp = _numbers(chunk["timestamp"])
        dated = np.isfinite(stamp)
        t = np.zeros(len(chunk), dtype=np.int64)
        t[dated] = stamp[dated].astype(np.int64)
        inside = dated & (t >= start_ms) & (t < end_ms)
        axes = {c: _numbers(chunk[c])[inside] for c in ("x", "y", "z")}
        unusable = ~(
            np.isfinite(axes["x"]) & np.isfinite(axes["y"]) & np.isfinite(axes["z"])
        )
        n = int(inside.sum())
        out = pd.DataFrame(
            {
                "study_id": pd.Categorical([self.study_id] * n),
                "source_participant_id": pd.Categorical([source_id] * n),
                "source_platform": pd.Categorical(["mindlamp"] * n),
                "source_stream": pd.Categorical([STREAM] * n),
                "timestamp_ms": t[inside],
                **axes,
                "source_file": np.full(n, file_index, dtype=np.int32),
            }
        )
        declared = s.use_declared_columns
        if declared and s.unit_column in chunk:
            unit = chunk[s.unit_column][inside].astype(object)
            out["unit"] = unit.where(unit.notna(), "unknown").to_numpy()
        else:
            out["unit"] = "unknown"
        if declared and s.sampling_hz_column in chunk:
            out["sampling_hz"] = _numbers(chunk[s.sampling_hz_column])[inside]
        if declared and s.device_column in chunk:
            out["device_id"] = chunk[s.device_column][inside].to_numpy(dtype=object)
        return out, {
            "rows_read": len(chunk),
            "rows_without_time": int((~dated).sum()),
            "rows_outside_interval": int((dated & ~inside).sum()),
            "rows_yielded": n,
            "rows_axis_unusable": int(unusable.sum()),
        }


def can_hold_rows(record: dict, start_ms: int, end_ms: int) -> bool:
    """Whether a readable file's time bounds overlap ``[start_ms, end_ms)``."""
    return (
        record["file_state"] == "readable"
        and int(record["max_timestamp_ms"]) >= start_ms
        and int(record["min_timestamp_ms"]) < end_ms
    )


def _numbers(column: pd.Series) -> np.ndarray:
    """A source column as doubles; anything that is not a number is NaN.

    A column that came in as text (one bad cell is enough) is converted cell
    by cell with Python's correctly rounded ``float``, so the same text gives
    the same double as in a clean column, in every pandas version.
    """
    if pd.api.types.is_numeric_dtype(column.dtype):
        return column.to_numpy(dtype=np.float64, na_value=np.nan)

    def parse(cell) -> float:
        if isinstance(cell, str) and "_" in cell:
            return np.nan
        try:
            return float(cell)
        except (TypeError, ValueError):
            return np.nan

    return np.fromiter((parse(cell) for cell in column), np.float64, len(column))


# In-memory rows -------------------------------------------------------------------


@dataclass
class DevicePartition:
    """Delivered rows of one device in one episode, by block key."""

    device_id: str
    device_state: str
    n_rows: int = 0
    pieces: dict[int, list[tuple[int, bytes]]] = field(default_factory=dict)
    files: dict[int, dict] = field(default_factory=dict)

    def keys(self) -> list[int]:
        return sorted(self.pieces)

    def rows_of(self, key: int) -> int:
        return sum(n for n, _ in self.pieces[key])

    def take(self, key: int) -> np.ndarray:
        """Returns and releases the rows of one block, in delivered order.

        Pieces are expanded into one array and released one by one, so the
        block is never held twice.
        """
        pieces = self.pieces.pop(key)[::-1]
        out = np.empty((sum(n for n, _ in pieces), 7), dtype=np.float64)
        at = 0
        while pieces:
            n, blob = pieces.pop()
            data = pa.decompress(blob, decompressed_size=n * 56, codec="zstd")
            out[at : at + n] = np.frombuffer(data, dtype=np.float64).reshape(n, 7)
            at += n
        return out

    def order_audit(self) -> dict:
        """File order facts of the delivered rows, before any sort."""
        files = [self.files[k] for k in sorted(self.files)]
        lows = np.array([f["min"] for f in files], dtype=np.int64)
        highs = np.array([f["max"] for f in files], dtype=np.int64)
        pairs = 0
        for i in range(len(files)):
            pairs += int(
                np.sum((lows[i + 1 :] <= highs[i]) & (highs[i + 1 :] >= lows[i]))
            )
        return {
            "n_files_delivering": len(files),
            "n_file_pairs_overlapping": pairs,
            "files_chronological": bool(np.all(np.diff(lows) >= 0)),
            "n_backward_steps_in_files": int(sum(f["backsteps"] for f in files)),
            "n_cross_file_backsteps": int(
                sum(b["first"] < a["last"] for a, b in itertools.pairwise(files))
            ),
        }


@dataclass
class EpisodeRows:
    """What one raw read of an episode delivered."""

    partitions: dict[str, DevicePartition]
    units: list[str]
    audit: AccIngestAudit
    device_column_present: bool
    n_rows_without_device: int


def block_frame(rows: np.ndarray, units: list[str], *, declared: bool) -> pd.DataFrame:
    """Rows of one block as the input frame of ``preprocess``."""
    frame = pd.DataFrame(
        {
            "timestamp_ms": rows[:, _T].astype(np.int64),
            "x": rows[:, _X],
            "y": rows[:, _Y],
            "z": rows[:, _Z],
        }
    )
    if declared:
        words = np.array([*units, "unknown"], dtype=object)
        frame["unit"] = words[rows[:, _UNIT].astype(np.int64)]
        if np.isfinite(rows[:, _HZ]).any():
            frame["sampling_hz"] = rows[:, _HZ]
    else:
        frame["unit"] = "unknown"
    frame["source_file"] = rows[:, _FILE].astype(np.int32)
    return frame


def read_episode_rows(
    reader: EpisodeReader,
    episode_id: str,
    *,
    chunk_rows: int,
    by_utc_day: bool,
    memory: MemoryGuard | None = None,
    fits: Callable[[int, int], None] | None = None,
) -> EpisodeRows:
    """Reads one episode's rows once and splits them by device and block.

    Identity is checked after the reader attached it: every chunk must carry
    the one participant and episode asked for.

    Args:
        reader, episode_id: What to read.
        chunk_rows: Most rows per read chunk; fewer when memory is short. The
            chunk size never changes a result.
        by_utc_day: Whether a block is a UTC day or the whole episode.
        memory: Checked before the first and before every further chunk.
        fits: Called with a block key and its rows so far. It raises as soon
            as the block could not be processed, so reading stops there.
    """
    adapter = reader.adapter
    episode = reader.episode(episode_id)
    partitions: dict[str, DevicePartition] = {}
    units: list[str] = []
    unit_code: dict[str, int] = {}
    device_seen = False
    n_without_device = 0
    if memory is not None:
        chunk_rows = memory.chunk_rows(chunk_rows)
    expected = {
        name: str(episode[name])
        for name in ("study_id", "participant_id", "source_participant_id")
        if name in episode
    }
    expected["episode_id"] = str(episode["episode_id"])
    stream = reader.iter_stream(STREAM, episode_id=episode_id, chunksize=chunk_rows)
    # Closed on every way out, so a stopped run leaves no source open.
    with closing(stream):
        for chunk in stream:
            for name, word in expected.items():
                if chunk[name].nunique() != 1 or str(chunk[name].iloc[0]) != word:
                    raise RuntimeError(f"A chunk carries a foreign {name}.")
            n = len(chunk)
            rows = np.empty((n, 7), dtype=np.float64)
            rows[:, _T] = chunk["timestamp_ms"].to_numpy()
            for place, name in ((_X, "x"), (_Y, "y"), (_Z, "z")):
                rows[:, place] = chunk[name].to_numpy()
            rows[:, _FILE] = chunk["source_file"].to_numpy()
            codes, words = pd.factorize(chunk["unit"].astype(object))
            lut = np.array(
                [unit_code.setdefault(str(w), len(unit_code)) for w in words],
                dtype=np.float64,
            )
            units[:] = list(unit_code)
            rows[:, _UNIT] = lut[codes]
            rows[:, _HZ] = (
                chunk["sampling_hz"].to_numpy() if "sampling_hz" in chunk else np.nan
            )
            if "device_id" in chunk:
                device_seen = True
                device = chunk["device_id"].astype(object)
                known = device.notna().to_numpy()
                n_without_device += int((~known).sum())
                labels = np.where(known, device.astype(str).to_numpy(), UNKNOWN_DEVICE)
            else:
                known = np.zeros(n, dtype=bool)
                labels = np.full(n, UNKNOWN_DEVICE, dtype=object)
            for label in pd.unique(labels):
                mask = labels == label
                part = partitions.get(label)
                if part is None:
                    state = "declared" if known[mask].all() else "unknown"
                    part = partitions[label] = DevicePartition(str(label), state)
                touched = _append(part, rows[mask], by_utc_day)
                if fits is not None:
                    for key in touched:
                        fits(key, part.rows_of(key))
            del chunk, rows
            if memory is not None:
                memory.require(chunk_rows * BYTES_PER_CHUNK_ROW, "reading source rows")
    audit = adapter.last_audit
    if sum(p.n_rows for p in partitions.values()) != audit.rows.rows_yielded:
        raise RuntimeError("Delivered rows and partition rows differ.")
    return EpisodeRows(
        partitions, list(unit_code), audit, device_seen, n_without_device
    )


def _append(part: DevicePartition, rows: np.ndarray, by_utc_day: bool) -> list[int]:
    """Adds delivered rows and returns the block keys they belong to."""
    t = rows[:, _T].astype(np.int64)
    part.n_rows += len(rows)
    # Per file, in delivered order: bounds, ends and backward steps.
    file_ids = rows[:, _FILE].astype(np.int64)
    for file_id in pd.unique(file_ids).tolist():
        ft = t[file_ids == file_id]
        seen = part.files.get(file_id)
        steps = np.diff(ft) if seen is None else np.diff(np.r_[seen["last"], ft])
        entry = seen or {
            "first": int(ft[0]),
            "min": int(ft[0]),
            "max": int(ft[0]),
            "backsteps": 0,
            "n": 0,
        }
        entry["min"] = min(entry["min"], int(ft.min()))
        entry["max"] = max(entry["max"], int(ft.max()))
        entry["last"] = int(ft[-1])
        entry["backsteps"] += int((steps < 0).sum())
        entry["n"] += int(ft.size)
        part.files[file_id] = entry
    keys = t // DAY_MS if by_utc_day else np.zeros(len(t), dtype=np.int64)
    touched = [int(key) for key in pd.unique(keys)]
    for key in touched:
        piece = np.ascontiguousarray(rows[keys == key])
        blob = pa.compress(piece.tobytes(), codec="zstd", asbytes=True)
        part.pieces.setdefault(key, []).append((len(piece), blob))
    return touched
