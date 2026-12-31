"""Accelerometer-only reading of export files, with row and order accounting.

The shared mindLAMP adapter turns an unparsable axis into a null that
canonical validation then rejects, always emits an unknown unit and carries
neither device nor sampling rate. The signal package needs to count those
rows itself, so this adapter reads the same export layout and:

* selects by source identity and half-open ``[start_ms, end_ms)`` before any
  study identity is attached (``EpisodeReader`` attaches it afterwards);
* keeps rows with an unusable axis, counted, for ``preprocess`` to mark;
* keeps declared device, unit and sampling rate when the export has them;
* reads a device id as the exact text of its cell, never as a number;
* never takes a missing device id for a shared device: every file without one
  is a source of its own (``study/continuity.py``);
* accounts for every row: read = undated + outside the interval + delivered;
* records file order and overlaps before anything is sorted;
* reads the files of several export roots in a stated order: root priority,
  then export number, then name, then the order of the rows.

The inventory, its freshness, the order of files, the row accounting and the
ownership check are shared code (``io/source_files.py``); this module gives them
the names, columns and parser of accelerometer exports. Every raw byte comes
through ``RawAccess``, which counts what is opened and refuses in a run that may
not read. Delivered rows stay in memory,
compressed per device and block. Nothing here writes raw samples to disk.
"""

from __future__ import annotations

import io
import itertools
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from cortex2_engine.accelerometer.study.continuity import (
    EMPTY_CELL,
    NOT_A_NUMBER,
    NOT_READ,
    UNKNOWN_DEVICE,
    VALUE,
    RecordingDigest,
    SourceFacts,
    check_id,
    is_missing_id,
    separate_sources,
    unit_fingerprint,
)
from cortex2_engine.accelerometer.study.memory import (
    BYTES_PER_CHUNK_ROW,
    MemoryGuard,
)
from cortex2_engine.accelerometer.study.profile import IngestionSettings
from cortex2_engine.accelerometer.study.replay import REPLAY_MAX_DT_MS
from cortex2_engine.adapters.base import BaseAdapter
from cortex2_engine.adapters.mindlamp_manifest import (
    STREAMS,
    source_id_from_filename,
)
from cortex2_engine.canonical.episodes import DAY_MS
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.io import source_files
from cortex2_engine.io.read_audit import ReadAudit
from cortex2_engine.io.source_files import (
    CountedStream,
    InventoryError,  # noqa: F401 - imported from here by callers
    RawAccess,
    RawReadNotAllowed,
    SourceAudit,
    SourceFile,
    SourceLayout,
    SourceReadError,  # noqa: F401
    build_source_manifest,
    can_hold_rows,  # noqa: F401
    check_listed,
    checked_records,
    dated_rows,
    owned_chunks,
    read_source_rows,
    reconcile,
)
from cortex2_engine.io.source_files import trailing_number as export_order_key
from cortex2_engine.windows.intervals import count_overlapping

STREAM = "accelerometer"
#: How sure the identity of a device partition is. ``unknown``: no id, and the
#: only source of the episode. ``unknown_isolated``: no id, and the episode has
#: other sources, none of which is joined with it.
DEVICE_STATES = ("declared", "unknown", "unknown_isolated")
FILE_STATES = ("readable", "empty", "unreadable", "derived_non_axis")
_SOURCE_COLUMNS = ("timestamp", "x", "y", "z")
_WHAT = "Accelerometer"  # in error messages
# Columns of the in-memory row matrix.
_T, _X, _Y, _Z, _FILE, _UNIT, _HZ = range(7)
# Correctly rounded number parsing, so the same text gives the same doubles in
# every pandas version. It is the default from pandas 3, which rejects the option.
_EXACT = (
    {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}
)
# The words pandas reads as missing by default. Named here because the defaults
# can only be switched off for all columns at once.
_PANDAS_NA_WORDS = (
    *("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan"),
    *("1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a"),
    *("nan", "null"),
)
#: Rows per chunk of a time-bounds scan.
SCAN_ROWS = 250_000
#: What :func:`_scan` promises. Raise the version whenever the same file could
#: get other bounds, counts or header facts; every file is then scanned again.
SCAN_CONTRACT = {
    "version": "1.0",
    "format": "csv",
    "timestamp_column": "timestamp",
    "timestamp_unit": "ms",
    "timestamp_epoch": "unix_utc",
    "timestamp_rule": "finite doubles, truncated to whole ms",
    "axis_columns": list(_SOURCE_COLUMNS[1:]),
    "bounds": "min and max of all dated rows, both included",
    "without_axes": "a file that may lack axes is not scanned for times",
}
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


# Sources --------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportFile(SourceFile):
    """One accelerometer export file with its place in the source order.

    Its name is ``acc_<source>_<number>.csv``. Where two exports give one
    timestamp different values, the one with the lower ``priority`` wins.

    Attributes:
        location, priority, size_bytes, modified_ns: As :class:`SourceFile`.
        may_lack_axes: The file is known to be a derived export. It is left
            out when its header has no axes, and read when it has them.
    """

    may_lack_axes: bool = False

    def facts(self) -> dict[str, bool]:
        # A derived export is scanned for its times only once it is asked for.
        return {"may_lack_axes": bool(self.may_lack_axes)}


def _csv_chunks(
    stream,
    wanted: Iterable[str],
    chunk_rows: int,
    text_column: str | None = None,
    word_column: str | None = None,
) -> tuple[list[str], Iterator[pd.DataFrame]]:
    """Header and chunks of a CSV stream, opened once and read forward only.

    The cells of ``text_column`` stay the text of the file: no type is inferred
    and no word is taken for a missing value. A converter would not do, since
    pandas 3 looks for its missing-value words after it. ``word_column`` is also
    read as text, so its words do not depend on the chunk, but keeps the missing
    values of pandas. The other columns are parsed as without these two.
    """
    header: list[str] = []
    keep = set(wanted)

    def select(column) -> bool:
        header.append(column)
        return column in keep

    text = {"dtype": {c: object for c in (text_column, word_column) if c is not None}}
    if text_column is not None:
        text["keep_default_na"] = False
        text["na_values"] = {c: _PANDAS_NA_WORDS for c in keep - {text_column}}
    reader = pd.read_csv(stream, usecols=select, chunksize=chunk_rows, **text, **_EXACT)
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
            counted = CountedStream(raw)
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
        counted.check_complete(file.size_bytes)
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


def _source_of(name: Path) -> str:
    return source_id_from_filename(name, STREAMS[STREAM]["prefix"])


def _derived(table: pd.DataFrame) -> np.ndarray:
    """Known derived exports that turned out to have no axes."""
    lacking = (~table["header_has_axes"].fillna(True)).to_numpy(dtype=bool)
    return table["may_lack_axes"].to_numpy() & lacking


def _layout(
    access: RawAccess | None = None, memory: MemoryGuard | None = None
) -> SourceLayout:
    """What the shared manifest needs to know about accelerometer exports."""
    return SourceLayout(
        stream=STREAM,
        platform="mindlamp",
        source_of=_source_of,
        scan=lambda file: _scan(access or RawAccess(), file, memory),
        columns=_MANIFEST_COLUMNS,
        order_of=export_order_key,
        as_file=ExportFile,
        fact_types={"may_lack_axes": "bool"},
        scan_columns={"header_has_axes": "boolean"},
        other_states={"derived_non_axis": _derived},
        scan_contract=SCAN_CONTRACT,
    )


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
        existing: A saved manifest. A file keeps its scan while its source,
            size, modification time and :data:`SCAN_CONTRACT` are the same,
            unless that scan had failed.
        access: Opens the files; local reading by default.
        memory: Optional guard of the scan.

    ``file_state`` is ``derived_non_axis`` for a known derived export without
    axes, ``unreadable`` when the scan failed, ``empty`` without a dated row,
    else ``readable``.
    """
    return build_source_manifest(_layout(access, memory), files, source_ids, existing)


def stale_sources(files, source_ids, saved: pd.DataFrame) -> dict[str, str]:
    """Sources whose files no longer match a saved manifest, with the reason.

    Reads names, sizes and modification times only. No file is opened.
    """
    return source_files.stale_sources(_layout(), files, source_ids, saved)


class AccIngestAudit(SourceAudit):
    """The shared accounting, and the delivered rows without a usable axis."""

    def __init__(self) -> None:
        super().__init__(more={"rows_axis_unusable": 0})

    @property
    def rows_axis_unusable(self) -> int:
        return self.more["rows_axis_unusable"]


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
    adapter_version = "1.3"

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
        """Files of one source in read order: root priority, number, name.

        The manifest is checked on every call, so neither a changed scan
        contract nor a replaced manifest goes unnoticed. No file is opened.
        None listed gives no rows: whether the list was complete is not known
        here.

        Raises:
            InventoryError: The manifest cannot be used for this source.
        """
        return checked_records(
            _layout(),
            self.records,
            source_participant_id,
            is_local=self.access.is_local,
        )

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
        ``sampling_hz`` when the export declares them. ``device_id`` is the
        exact text of the cell, empty where the cell is. ``unit_state`` and
        ``sampling_hz_state`` say how the two were found (``study/continuity.py``).
        """
        if stream != STREAM:
            raise ValueError(f"Unsupported stream: {stream}")
        if source_participant_id is None or start_ms is None or end_ms is None:
            raise ValueError("Pass one source identity and a half-open interval.")
        own = self.last_audit = AccIngestAudit()
        yield from read_source_rows(
            self.source_records(source_participant_id),
            start_ms,
            end_ms,
            chunks=lambda record: self._chunks(record, chunksize),
            convert=lambda chunk, place: self._canonical(
                chunk, str(source_participant_id), place, start_ms, end_ms
            ),
            audit=own,
            policy=self.settings.unreadable_files,
            what=_WHAT,
            also=audit,
        )

    def check_listed(self, records: pd.DataFrame) -> None:
        """Applies ``unreadable_files`` to a source's files as listed now.

        No file is opened. ``records`` is what :meth:`source_records` returns.
        A file whose content fails while it is read is met there.
        """
        check_listed(records, policy=self.settings.unreadable_files, what=_WHAT)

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
            counted = CountedStream(raw)
            header, chunks = _csv_chunks(
                io.BufferedReader(counted, 2**20),
                wanted,
                chunksize,
                *((s.device_column, s.unit_column) if s.use_declared_columns else ()),
            )
            missing = [c for c in _SOURCE_COLUMNS if c not in header]
            if missing:
                raise ValueError(f"header lacks {missing}")
            yield from chunks
        counted.check_complete(record["size_bytes"])

    def _canonical(
        self, chunk: pd.DataFrame, source_id: str, file_index: int, start_ms, end_ms
    ) -> tuple[pd.DataFrame, dict]:
        s = self.settings
        inside, t, counts = dated_rows(_numbers(chunk["timestamp"]), start_ms, end_ms)
        axes = {c: _numbers(chunk[c])[inside] for c in ("x", "y", "z")}
        unusable = ~(
            np.isfinite(axes["x"]) & np.isfinite(axes["y"]) & np.isfinite(axes["z"])
        )
        n = len(t)
        out = pd.DataFrame(
            {
                "study_id": pd.Categorical([self.study_id] * n),
                "source_participant_id": pd.Categorical([source_id] * n),
                "source_platform": pd.Categorical(["mindlamp"] * n),
                "source_stream": pd.Categorical([STREAM] * n),
                "timestamp_ms": t,
                **axes,
                "source_file": np.full(n, file_index, dtype=np.int32),
            }
        )
        declared = s.use_declared_columns
        if declared and s.unit_column in chunk:
            unit = chunk[s.unit_column][inside].astype(object)
            out["unit"] = unit.where(unit.notna(), "unknown").to_numpy()
            found = np.where(unit.notna(), VALUE, EMPTY_CELL)
            out["unit_state"] = found.astype(np.uint8)
        else:
            out["unit"] = "unknown"
            out["unit_state"] = np.uint8(NOT_READ)
        if declared and s.sampling_hz_column in chunk:
            rate = chunk[s.sampling_hz_column][inside]
            out["sampling_hz"] = _numbers(rate)
            found = np.where(np.isnan(out["sampling_hz"]), NOT_A_NUMBER, VALUE)
            found[rate.isna()] = EMPTY_CELL
            out["sampling_hz_state"] = found.astype(np.uint8)
        else:
            out["sampling_hz_state"] = np.uint8(NOT_READ)
        if declared and s.device_column in chunk:
            out["device_id"] = chunk[s.device_column][inside].to_numpy(dtype=object)
        return out, {**counts, "rows_axis_unusable": int(unusable.sum())}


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
    """Delivered rows of one device in one episode, by block key.

    ``evidence`` says what makes the rows one device: ``declared`` (the same id)
    or ``single_file``.
    """

    device_id: str
    device_state: str
    evidence: str = "declared"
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
        return {
            "n_files_delivering": len(files),
            "n_file_pairs_overlapping": count_overlapping(lows, highs),
            "files_chronological": bool(np.all(np.diff(lows) >= 0)),
            "n_backward_steps_in_files": int(sum(f["backsteps"] for f in files)),
            "n_cross_file_backsteps": int(
                sum(b["first"] < a["last"] for a, b in itertools.pairwise(files))
            ),
        }


@dataclass
class EpisodeRows:
    """What one raw read of an episode delivered.

    ``n_rows_without_device`` counts the delivered rows without a usable id,
    whether the cell or the whole column is missing or the profile ignores it.
    ``device_column_present`` says whether an id column was read at all.
    """

    partitions: dict[str, DevicePartition]
    units: list[str]
    audit: AccIngestAudit
    device_column_present: bool
    n_rows_without_device: int
    n_unknown_sources: int = 0
    n_unknown_overlaps: int = 0
    n_unknown_duplicates: int = 0
    n_joins_withheld: int = 0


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

    Rows with the same device id are one partition across files. Rows without
    one are a partition per file: ``unknown`` when there is one such file, else
    ``<unidentified>-1`` and so on in time order.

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
    partitions: dict[str, DevicePartition] = {}
    unknown: dict[int, DevicePartition] = {}
    content: dict[int, RecordingDigest] = {}
    fingerprints: list[bytes] = []
    units: list[str] = []
    unit_code: dict[str, int] = {}
    device_seen = False
    n_without_device = 0
    if memory is not None:
        chunk_rows = memory.chunk_rows(chunk_rows)
    stream = owned_chunks(
        reader,
        STREAM,
        episode_id,
        chunk_rows=chunk_rows,
        memory=memory,
        bytes_per_row=BYTES_PER_CHUNK_ROW,
    )
    # Closed on every way out, so a stopped run leaves no source open.
    with closing(stream):
        for chunk in stream:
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
            fingerprints += map(unit_fingerprint, units[len(fingerprints) :])
            rows[:, _UNIT] = lut[codes]
            rows[:, _HZ] = (
                chunk["sampling_hz"].to_numpy() if "sampling_hz" in chunk else np.nan
            )
            states = np.stack([_state(chunk, c) for c in ("unit", "sampling_hz")], 1)
            known = np.zeros(n, dtype=bool)
            if "device_id" in chunk:
                device_seen = True
                labels = chunk["device_id"].to_numpy(dtype=object)
                codes, words = pd.factorize(labels)
                # Code -1, a null of another adapter, takes the last place.
                has_id = np.array([*(not is_missing_id(w) for w in words), False])
                known = has_id[codes]
                for code in np.flatnonzero(has_id).tolist():
                    label = str(words[code])
                    part = partitions.get(label)
                    if part is None:
                        check_id(label)
                        part = partitions[label] = DevicePartition(label, "declared")
                    touched = _append(part, rows[codes == code], by_utc_day)
                    if fits is not None:
                        for key in touched:
                            fits(key, part.rows_of(key))
            n_without_device += int((~known).sum())
            unit_bytes = np.frombuffer(b"".join(fingerprints), np.uint8).reshape(-1, 16)
            for index in np.unique(rows[~known, _FILE]).astype(int).tolist():
                part = unknown.get(index)
                if part is None:
                    part = unknown[index] = DevicePartition(
                        UNKNOWN_DEVICE, "unknown", "single_file"
                    )
                    content[index] = RecordingDigest()
                here = ~known & (rows[:, _FILE] == index)
                own = rows[here]
                content[index].add(
                    own[:, [_T, _X, _Y, _Z, _HZ]],
                    unit_bytes[own[:, _UNIT].astype(np.int64)],
                    states[here],
                )
                touched = _append(part, own, by_utc_day)
                if fits is not None:
                    for key in touched:
                        fits(key, part.rows_of(key))
            del chunk, rows  # Before the guard makes room for the next one.
    reconcile(
        n_without_device,
        [p.n_rows for p in unknown.values()],
        "Rows without a device id and their partitions differ.",
    )
    found = separate_sources(
        [
            SourceFacts(
                index, p.files[index]["min"], p.files[index]["max"], h.hexdigest()
            )
            for (index, p), h in zip(unknown.items(), content.values(), strict=True)
        ],
        REPLAY_MAX_DT_MS,
    )
    isolated = len(unknown) + len(partitions) > 1
    for index, name in found.names.items():
        part = partitions[name] = unknown[index]
        part.device_id = name
        part.device_state = "unknown_isolated" if isolated else "unknown"
    audit = adapter.last_audit
    reconcile(
        audit.rows.rows_yielded,
        [p.n_rows for p in partitions.values()],
        "Delivered rows and partition rows differ.",
    )
    return EpisodeRows(
        partitions,
        list(unit_code),
        audit,
        device_seen,
        n_without_device,
        len(unknown),
        found.n_overlaps,
        found.n_duplicates,
        found.n_withheld,
    )


def _state(chunk: pd.DataFrame, column: str) -> np.ndarray:
    """How ``column`` was found in each row, as the adapter says.

    An adapter that says nothing has values and nulls, or no column.
    """
    if f"{column}_state" in chunk:
        return chunk[f"{column}_state"].to_numpy(dtype=np.uint8)
    if column not in chunk:
        return np.full(len(chunk), NOT_READ, dtype=np.uint8)
    return np.where(chunk[column].isna(), EMPTY_CELL, VALUE).astype(np.uint8)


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
