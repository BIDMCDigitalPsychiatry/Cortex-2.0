"""Export files of a source: inventory, freshness, reading and row accounting.

What every sensor needs around its own parser:

* :class:`RawAccess` is the only way to raw bytes. It counts what is opened and
  refuses in a run that may not read.
* :func:`build_source_manifest` lists files with size, version, time bounds,
  state and a stated read order; a file keeps its scan while everything the
  scan rests on is the same, the way of scanning included.
  :func:`stale_sources` tells without opening a file whether it still holds.
  :func:`checked_records` does so for a manifest that is used without the
  file list it came from.
* :func:`read_source_rows` reads the files that can hold rows of an interval,
  in that order, and accounts for every row and every file.
* :func:`owned_chunks` passes an episode's rows on in bounded chunks and
  refuses rows of anyone else.

The adapter of a sensor says which files are its own, which source a name
belongs to, how a file is scanned and parsed, and what makes a row usable. Times
are UTC milliseconds and intervals are half-open. Nothing here writes raw rows
to disk, and no message names a file, a source or a person.

``file_state`` of a manifest row is ``readable``, ``empty`` (no dated row),
``unreadable`` (the scan failed) or a further word of the adapter for a file
that is no recording. Only a ``readable`` file is read.
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

from cortex2_engine.io.checkpoints import carries_only
from cortex2_engine.io.products import digest
from cortex2_engine.io.read_audit import ReadAudit

READABLE, EMPTY, UNREADABLE = "readable", "empty", "unreadable"
#: What a scan always finds. An adapter may add columns of its own.
SCAN_COLUMNS = (
    "scan_status",
    "scan_error",
    "n_rows",
    "n_valid_timestamps",
    "min_timestamp_ms",
    "max_timestamp_ms",
)
_BOUND_COLUMNS = SCAN_COLUMNS[2:]
#: Manifest column with the digest of the scan contract. Null: none is declared.
CONTRACT_COLUMN = "scan_contract"
#: Version of the identity below. A saved manifest of another one is not reused.
MANIFEST_VERSION = "2.0"
#: What a row's scan rests on, beside the sensor's file facts. The file's
#: location is its key.
_SCAN_IDENTITY = (
    "stream",
    "source_platform",
    "source_participant_id",
    "size_bytes",
    "modified_ns",
    CONTRACT_COLUMN,
)
#: Of these, what is the same for all files of a sensor.
_SCAN_BASIS = ("stream", "source_platform", CONTRACT_COLUMN)
#: Where a row stands among the files of its source.
_PLACE = ("source_priority", "order_key")
#: Row outcomes that together make up every row read.
ROW_OUTCOMES = ("rows_without_time", "rows_outside_interval", "rows_yielded")
_NUMBER = re.compile(r"(\d+)$")


class RawReadNotAllowed(RuntimeError):
    """A raw read was needed in a run that allows none."""


class InventoryError(RawReadNotAllowed):
    """The saved inventory is missing or no longer matches the source files."""


class RowAccountingError(RuntimeError):
    """An adapter's row counts differ from the rows it was given or gave back.

    This is an error of the adapter, not of a file, so no policy for unreadable
    files covers it.
    """


class SourceReadError(RuntimeError):
    """A listed file could not be read to its end, or changed since listing.

    The episode fails and nothing of it is saved: the loss may be temporary.
    """


def reconcile(total: int, parts: Mapping[str, int] | Iterable[int], message: str):
    """Refuses counts that do not add up to their total.

    Every member of the population must be in exactly one part, so flags that
    can hold together must not be passed as parts.

    Raises:
        RuntimeError: With ``message``.
    """
    values = parts.values() if isinstance(parts, Mapping) else parts
    if int(total) != sum(int(v) for v in values):
        raise RuntimeError(message)


# Raw access -----------------------------------------------------------------------


@dataclass(frozen=True)
class SourceFile:
    """One export file with its place in the source order.

    A sensor may add fields; :meth:`facts` then names those that decide how a
    file is scanned.

    Attributes:
        location: Path, or any name :class:`RawAccess` can open.
        priority: Order of the export root; 0 is read first.
        size_bytes, modified_ns: Known size and version of a file that is not
            on this file system. Omit both for a local file.
    """

    location: str | Path
    priority: int = 0
    size_bytes: int | None = None
    modified_ns: int | None = None

    def facts(self) -> dict[str, Any]:
        """Sensor facts of the file: manifest columns that a scan rests on."""
        return {}

    def described(self):
        """The same file with an absolute location, size and version."""
        location, size, modified = self.location, self.size_bytes, self.modified_ns
        if size is None:
            location = Path(location).resolve()
            stat = location.stat()
            size, modified = stat.st_size, stat.st_mtime_ns
        return replace(
            self,
            location=str(location),
            priority=int(self.priority),
            size_bytes=int(size),
            modified_ns=int(modified or 0),
        )


class CountedStream(io.RawIOBase):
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

    def check_complete(self, size_bytes: int) -> None:
        """OSError: fewer or more bytes came than the file was listed with."""
        if self.n_bytes != int(size_bytes):
            raise OSError("the stream ended early")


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

    @property
    def is_local(self) -> bool:
        """Whether locations are files of this machine, whose state can be asked."""
        return self._open is None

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

    def check_unchanged(self, record: Mapping[str, Any]) -> None:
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


# The manifest ---------------------------------------------------------------------


def trailing_number(path: str | Path) -> int:
    """Export number of a file: the trailing number of its name, else the last."""
    found = _NUMBER.search(Path(path).stem)
    return int(found.group(1)) if found else np.iinfo(np.int64).max


@dataclass(frozen=True)
class SourceLayout:
    """What a sensor's adapter says about its export files.

    Attributes:
        stream, platform: Written into every manifest row.
        source_of: File name -> source identity.
        scan: Reads the time bounds of one file: a dictionary of
            :data:`SCAN_COLUMNS` and ``scan_columns``. A failed scan has a
            ``scan_status`` other than ``ok`` and no bounds.
        columns: The manifest's columns, in order.
        order_of: File name -> place among the files of one root.
        as_file: Turns a bare path into the sensor's :class:`SourceFile`.
        fact_types: dtypes of the :meth:`SourceFile.facts` columns.
        scan_columns: dtypes of the columns a scan adds.
        other_states: File state -> which manifest rows have it. These win
            over ``unreadable`` and ``empty``.
        scan_contract: What ``scan`` promises, as plain values that JSON can
            hold: a version, the timestamp column and its unit, and every
            setting that can change a bound or a count. Change the version
            whenever the same file could be scanned differently. A callable is
            never compared, since it has no identity beyond its process.
            Without a contract no saved scan is verified, so none is reused.
    """

    stream: str
    platform: str
    source_of: Callable[[Path], str]
    scan: Callable[[SourceFile], dict[str, Any]]
    columns: Sequence[str]
    order_of: Callable[[str], int] = trailing_number
    as_file: Callable[[Any], SourceFile] = SourceFile
    fact_types: Mapping[str, str] = field(default_factory=dict)
    scan_columns: Mapping[str, str] = field(default_factory=dict)
    other_states: Mapping[str, Callable[[pd.DataFrame], np.ndarray]] = field(
        default_factory=dict
    )
    scan_contract: Mapping[str, Any] | None = None

    @property
    def contract_id(self) -> str | None:
        """Digest of the scan contract; the same in every process."""
        if not self.scan_contract:
            return None
        return digest(
            {
                "manifest": MANIFEST_VERSION,
                "columns": [*SCAN_COLUMNS, *self.scan_columns],
                "contract": dict(self.scan_contract),
            }
        )

    def identity(self, file: SourceFile) -> dict[str, Any]:
        """Everything that says which file this is, whose, and how it is read.

        ``file`` is described. The values are manifest columns.
        """
        name = Path(str(file.location))
        return {
            "stream": self.stream,
            "source_platform": self.platform,
            "source_participant_id": str(self.source_of(name)),
            "size_bytes": file.size_bytes,
            "modified_ns": file.modified_ns,
            "source_priority": file.priority,
            "order_key": self.order_of(str(file.location)),
            CONTRACT_COLUMN: self.contract_id,
            **file.facts(),
        }

    def files(self, files: Iterable, source_ids=None) -> list[SourceFile]:
        """Files of the wanted sources; a file listed twice counts once."""
        wanted = None if source_ids is None else {str(s) for s in source_ids}
        out: dict[str, SourceFile] = {}
        for item in files:
            file = item if isinstance(item, SourceFile) else self.as_file(item)
            if (
                wanted is not None
                and self.source_of(Path(str(file.location))) not in wanted
            ):
                continue
            file = file.described()
            kept = out.get(str(file.location))
            if kept is None or file.priority < kept.priority:
                out[str(file.location)] = file
        return [out[k] for k in sorted(out)]


def in_read_order(table: pd.DataFrame) -> pd.DataFrame:
    """Manifest rows by source, root priority, export number and name."""
    order = ["source_priority", "order_key", "source_file"]
    if "source_priority" not in table:
        order = order[1:]
    return table.sort_values(["source_participant_id", *order], ignore_index=True)


def _saved_rows(layout: SourceLayout, saved: pd.DataFrame | None):
    """Rows of a saved manifest by location, or None if it cannot be verified.

    The value of a row that cannot be trusted is the reason, as text.
    """
    needed = {"source_file", *_SCAN_IDENTITY, *_PLACE, *layout.fact_types}
    needed |= {*SCAN_COLUMNS, *layout.scan_columns, "file_state"}
    if saved is None or layout.contract_id is None or not needed <= set(saved.columns):
        return None
    records, states = saved.to_dict("records"), _states_or_none(layout, saved)
    if states is None:  # One bad value; find out whose.
        states = [
            (_states_or_none(layout, pd.DataFrame([row])) or [None])[0]
            for row in records
        ]
    out: dict[str, dict | str] = {}
    for row, state in zip(records, states, strict=True):
        name = str(row["source_file"])
        if name in out:
            out[name] = "it lists a source file twice"
        elif state is None or state != row["file_state"] or not _is_a_scan(row):
            out[name] = "its time bounds, counts or file states contradict each other"
        else:
            out[name] = row
    return out


def _count(value) -> int | None:
    """A whole number of zero or more, or None if the value is none."""
    if pd.isna(value) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        whole = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return whole if whole == value and whole >= 0 else None


def _states_or_none(layout: SourceLayout, saved: pd.DataFrame) -> list | None:
    """The state each saved row should have. None: a fact has no usable value."""
    try:
        types = {**layout.fact_types, **layout.scan_columns}
        table = saved.assign(**{k: saved[k].astype(v) for k, v in types.items()})
        return _file_states(layout, table).tolist()
    except (TypeError, ValueError):
        return None


def _is_a_scan(row: Mapping[str, Any]) -> bool:
    """Whether a scan could have found these counts and bounds together."""
    bounds = [row["min_timestamp_ms"], row["max_timestamp_ms"]]
    no_bounds = [bool(pd.isna(b)) for b in bounds]
    if row["scan_status"] == "ok":
        n_rows, n_valid = _count(row["n_rows"]), _count(row["n_valid_timestamps"])
        if n_rows is None or n_valid is None or n_valid > n_rows:
            return False
        if no_bounds != [n_valid == 0] * 2:
            return False
        try:
            return n_valid == 0 or bool(
                all(int(b) == b for b in bounds) and bounds[0] <= bounds[1]
            )
        except (TypeError, ValueError, OverflowError):
            return False
    return not pd.isna(row["scan_status"]) and all(no_bounds)


def _agrees(row: Mapping[str, Any] | None, identity: Mapping[str, Any], names) -> bool:
    """Whether a saved row has these values. A null agrees with nothing."""
    return isinstance(row, Mapping) and all(
        identity[k] is not None and not pd.isna(row[k]) and row[k] == identity[k]
        for k in names
    )


def _file_states(layout: SourceLayout, table: pd.DataFrame) -> np.ndarray:
    """The state of each file, from what its scan found."""
    return np.select(
        [
            *(holds(table) for holds in layout.other_states.values()),
            (table["scan_status"] != "ok").to_numpy(),
            table["min_timestamp_ms"].isna().to_numpy(),
        ],
        [*layout.other_states, UNREADABLE, EMPTY],
        default=READABLE,
    )


def build_source_manifest(
    layout: SourceLayout,
    files: Iterable,
    source_ids=None,
    existing: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Lists export files with time bounds, state and read order.

    Args:
        layout: What the sensor's adapter knows about its files.
        files: Paths or :class:`SourceFile`.
        source_ids: Sources to list; files of others are not scanned.
        existing: A saved manifest. A file keeps its scan when stream,
            platform, source, size, modification time, sensor facts and scan
            contract are what they were, unless that scan had failed. What is
            missing, ambiguous or of an earlier version is scanned again. The
            place in the read order is no part of a scan and is always taken
            anew.

    The manifest has the layout's columns and :data:`CONTRACT_COLUMN`.
    """
    scanned = (*layout.scan_columns, *SCAN_COLUMNS)
    saved = _saved_rows(layout, existing) or {}
    rows = []
    for file in layout.files(files, source_ids):
        old, identity = saved.get(str(file.location)), layout.identity(file)
        if _agrees(old, identity, (*_SCAN_IDENTITY, *file.facts())) and (
            old["scan_status"] == "ok"
        ):
            facts = {k: old[k] for k in scanned}
        else:
            facts = layout.scan(file)
        rows.append(
            {
                "source_file": str(file.location),
                "filename": Path(str(file.location)).name,
                **facts,
                **identity,
            }
        )
    columns = list(dict.fromkeys([*layout.columns, CONTRACT_COLUMN]))
    table = pd.DataFrame(rows, columns=columns)
    table["source_participant_id"] = table["source_participant_id"].astype(str)
    for name in _BOUND_COLUMNS:
        table[name] = pd.to_numeric(table[name]).astype("Int64")
    for name in ("size_bytes", "modified_ns", "source_priority"):
        table[name] = table[name].astype("int64")
    for name in ("scan_error", CONTRACT_COLUMN):
        table[name] = table[name].astype(object)
    for name, dtype in {**layout.fact_types, **layout.scan_columns}.items():
        table[name] = table[name].astype(dtype)
    table["file_state"] = _file_states(layout, table)
    table["order_key"] = [layout.order_of(p) for p in table["source_file"]]
    return in_read_order(table)


def stale_sources(
    layout: SourceLayout, files: Iterable, source_ids, saved: pd.DataFrame
) -> dict[str, str]:
    """Sources whose files no longer match a saved manifest, with the reason.

    The same identity decides as in :func:`build_source_manifest`, and the place
    in the read order as well. Reads names, sizes and modification times only.
    No file is opened.
    """
    wanted = sorted({str(s) for s in source_ids})
    if layout.contract_id is None:
        return dict.fromkeys(wanted, "no scan contract is declared to check it by")
    rows = _saved_rows(layout, saved)
    if rows is None:
        return dict.fromkeys(wanted, "it was written by an earlier version")
    before: dict[str, set] = {}
    for source, name in zip(
        saved["source_participant_id"], saved["source_file"], strict=True
    ):
        before.setdefault(str(source), set()).add(str(name))
    now: dict[str, dict] = {}
    for f in layout.files(files, wanted):
        identity = layout.identity(f)
        now.setdefault(identity["source_participant_id"], {})[str(f.location)] = (
            identity
        )
    out = {}
    for source in wanted:
        old, new = before.get(source, set()), now.get(source, {})
        if set(new) - old:
            out[source] = "a source file was added"
        elif old - set(new):
            out[source] = "a source file was removed"
        elif any(isinstance(rows[name], str) for name in new):
            out[source] = next(rows[n] for n in new if isinstance(rows[n], str))
        elif not all(_agrees(rows[n], new[n], _SCAN_BASIS) for n in new):
            out[source] = "it was made for another stream, platform or way of scanning"
        elif not all(_agrees(rows[n], new[n], new[n]) for n in new):
            out[source] = "a source file or its place in the source order changed"
    return out


def checked_records(
    layout: SourceLayout, manifest: pd.DataFrame, source_id: str, *, is_local: bool
) -> pd.DataFrame:
    """Manifest rows of one source in read order, or a refusal.

    For a manifest that is used without the file list it came from. The same
    identity decides as in :func:`stale_sources`: stream, platform, owner, place
    in the source order, scan contract, and size and modification time of a
    local file as it is now. No file is opened. Nothing is put right here, since
    a manifest is no evidence for itself.

    What this cannot show: that the manifest lists every file of the source.
    No row for a source means that none was listed. Nor can it show that bounds
    which fit all of the above were really found by a scan.

    Args:
        layout: What the sensor's adapter knows about its files.
        manifest: Rows of :func:`build_source_manifest`, of any sources.
        source_id: The source wanted.
        is_local: Whether locations are files of this machine. For others, size
            and version are what the caller stated.

    Raises:
        InventoryError: A row that belongs to the source, by its own word or by
            its file's name, cannot be used. The message names no file.
    """

    def refuse(why: str):
        raise InventoryError(
            f"The inventory of this source cannot be used: {why}. List its files "
            "again with the sensor's manifest builder; no result was taken from "
            "the old inventory."
        )

    unchecked = "it lacks the columns or the scan contract to check it by"
    if not {"source_participant_id", "source_file"} <= set(manifest.columns):
        refuse(unchecked)

    def owner(name: str) -> str | None:
        try:
            return str(layout.source_of(Path(name)))
        except ValueError:  # The name of another sensor's file.
            return None

    wanted = str(source_id)
    claims = np.array(
        [
            not pd.isna(c) and str(c) == wanted
            for c in manifest["source_participant_id"]
        ],
        dtype=bool,
    )
    named = np.array(
        [not pd.isna(f) and owner(str(f)) == wanted for f in manifest["source_file"]],
        dtype=bool,
    )
    own = manifest[claims | named]
    rows = _saved_rows(layout, own)
    if rows is None:
        refuse(unchecked)
    if (claims != named).any():
        refuse("a file is listed under another source than its name says")
    for name, row in rows.items():
        if isinstance(row, str):
            refuse(row)
        size, modified, priority = (
            _count(row[k]) for k in ("size_bytes", "modified_ns", "source_priority")
        )
        if None in (size, modified, priority) or any(
            pd.isna(row[k]) for k in layout.fact_types
        ):
            refuse("a file has no size, version, place or sensor facts")
        identity = layout.identity(SourceFile(name, priority, size, modified))
        if not _agrees(row, identity, _SCAN_BASIS):
            refuse("it was made for another stream, platform or way of scanning")
        if not _agrees(row, identity, identity):
            refuse("a file has another place in the source order")
        if is_local:
            try:
                stat = Path(name).stat()
            except OSError:
                refuse("a listed source file is gone")
            if (stat.st_size, stat.st_mtime_ns) != (size, modified):
                refuse("a source file changed after it was listed")
    return in_read_order(own)


def can_hold_rows(record: Mapping[str, Any], start_ms: int, end_ms: int) -> bool:
    """Whether a readable file's time bounds overlap ``[start_ms, end_ms)``."""
    return (
        record["file_state"] == READABLE
        and int(record["max_timestamp_ms"]) >= start_ms
        and int(record["min_timestamp_ms"]) < end_ms
    )


def input_files(
    records: pd.DataFrame, start_ms: int, end_ms: int, name_of: Callable[[str], str]
) -> list[dict[str, Any]]:
    """The files that can hold rows of an interval, as a stage dependency.

    In read order, with version, place in the source order and what the choice
    of files rests on: stream, platform and scan contract. A file that is
    empty, unreadable, derived or wholly outside delivers no row, so it is no
    input. ``name_of`` turns a location into a name that does not show it.
    """

    def known(record: Mapping[str, Any], name: str) -> str | None:
        value = record.get(name)
        return None if pd.isna(value) else str(value)

    return [
        {
            "source": name_of(r["source_file"]),
            "size_bytes": int(r["size_bytes"]),
            "modified_ns": int(r["modified_ns"]),
            "source_priority": int(r.get("source_priority", 0)),
            "order_key": int(r["order_key"]),
            "stream": known(r, "stream"),
            "platform": known(r, "source_platform"),
            "scan_contract": known(r, CONTRACT_COLUMN),
        }
        for r in records.to_dict("records")
        if can_hold_rows(r, start_ms, end_ms)
    ]


def dated_rows(
    stamp: np.ndarray, start_ms: int, end_ms: int
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Splits rows by time: undated, outside the interval, delivered.

    Args:
        stamp: Source times as doubles; NaN or infinite where there is none.
        start_ms, end_ms: Half-open interval.

    Returns:
        The rows inside, their integer times, and the counts of
        ``ReadAudit``, which add up to the rows given.
    """
    dated = np.isfinite(stamp)
    t = np.zeros(len(stamp), dtype=np.int64)
    t[dated] = stamp[dated].astype(np.int64)
    inside = dated & (t >= start_ms) & (t < end_ms)
    return (
        inside,
        t[inside],
        {
            "rows_read": len(stamp),
            "rows_without_time": int((~dated).sum()),
            "rows_outside_interval": int((dated & ~inside).sum()),
            "rows_yielded": int(inside.sum()),
        },
    )


# Reading --------------------------------------------------------------------------


@dataclass
class SourceAudit:
    """Row and file accounting of one request.

    ``rows`` is the shared audit: read = without time + outside + yielded.
    ``files`` has one entry per file in read order, named by index only.
    ``more`` counts what a sensor notes about delivered rows. A row can be in
    several of these, so they are no part of the sum.
    """

    rows: ReadAudit = field(default_factory=ReadAudit)
    files: list[dict[str, Any]] = field(default_factory=list)
    more: dict[str, int] = field(default_factory=dict)

    def check(self) -> None:
        reconcile(
            self.rows.rows_read,
            [getattr(self.rows, name) for name in ROW_OUTCOMES],
            "Some source rows are not accounted for.",
        )


def refuse_unreadable(
    entry: dict[str, Any], error_type: str, *, policy: str, what: str
) -> None:
    """Notes a file that cannot be read and applies the policy to it.

    Args:
        entry: The file's audit entry; ``file_index`` names it.
        error_type: Why, without any content.
        policy: ``fail`` or ``skip_and_report``.
        what: What to call the stream in the error.

    Raises:
        OSError: The policy is ``fail``.
    """
    entry["read_state"] = UNREADABLE
    entry["error_type"] = error_type
    if policy == "fail":
        raise OSError(
            f"{what} file #{entry['file_index']} cannot be read "
            f"({error_type}). Set ingestion.unreadable_files to "
            "skip_and_report to go on without it."
        )


def check_listed(records: pd.DataFrame, *, policy: str, what: str) -> None:
    """Applies the policy to files whose scan had failed. Opens no file."""
    for index, record in enumerate(records.to_dict("records")):
        if record["file_state"] == UNREADABLE:
            refuse_unreadable(
                {"file_index": index}, "manifest_scan", policy=policy, what=what
            )


def check_counts(
    counts: Mapping[str, int], n_read: int, n_out: int, more: Iterable[str]
) -> dict[str, int]:
    """An adapter's counts of one chunk, held against the rows themselves.

    Args:
        counts: What the adapter reports.
        n_read: Rows of the chunk it was given.
        n_out: Rows it gave back.
        more: Names of the sensor's own flags. Each counts some of the rows
            given back; they may overlap and are no part of the sum.

    Raises:
        RowAccountingError: A count is missing, unknown, no whole number of
            zero or more, or differs from the rows.
    """
    names = {"rows_read", *ROW_OUTCOMES}
    more = set(more)
    if not isinstance(counts, Mapping) or set(counts) != names | more:
        raise RowAccountingError("A chunk's row counts are missing or unknown.")
    found = {}
    for name, value in counts.items():
        whole = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
        if not whole or value < 0:
            raise RowAccountingError(f"The count {name} of a chunk is impossible.")
        found[name] = int(value)
    if found["rows_read"] != n_read:
        raise RowAccountingError("rows_read differs from the rows of the chunk.")
    if found["rows_yielded"] != n_out:
        raise RowAccountingError("rows_yielded differs from the rows given back.")
    if n_read != sum(found[name] for name in ROW_OUTCOMES):
        raise RowAccountingError("Some rows of a chunk are not accounted for.")
    if any(found[name] > n_out for name in more):
        raise RowAccountingError("A flag counts more rows than were given back.")
    return found


def read_source_rows(
    records: pd.DataFrame,
    start_ms: int,
    end_ms: int,
    *,
    chunks: Callable[[dict], Iterator[pd.DataFrame]],
    convert: Callable[[pd.DataFrame, int], tuple[pd.DataFrame, dict[str, int]]],
    audit: SourceAudit,
    policy: str,
    what: str,
    also: ReadAudit | None = None,
) -> Iterator[pd.DataFrame]:
    """Yields the delivered rows of one source inside ``[start_ms, end_ms)``.

    Files are read one after the other in the order of ``records``, rows in the
    order of the file. Each file ends as ``read``, ``unreadable``,
    ``outside_interval_by_manifest``, ``accounting_failed`` or with its own
    state in the audit.

    The rows themselves decide what was read and delivered. The counts of
    ``convert`` are held against them before a chunk is handed on.

    ``skip_and_report`` leaves out a whole file or nothing. Once rows of a file
    were handed on they cannot be taken back, so an error after that ends the
    request whatever the policy. No file is held back in memory to avoid it.
    The audit keeps what was delivered until then and names the failure.

    Args:
        records: Manifest rows of one source, in read order.
        start_ms, end_ms: Half-open interval.
        chunks: Opens a file and yields bounded chunks. ``OSError`` means that
            it could not be read to its end, ``ValueError`` that its content
            cannot be parsed.
        convert: Turns a chunk into canonical rows and counts. It gets the
            file's place among the files read. The counts hold those of
            ``ReadAudit`` and every key of ``audit.more``, and no other.
        audit: Filled while reading, and checked at the end.
        policy: ``fail`` or ``skip_and_report`` for unreadable files.
        what: What to call the stream in an error.
        also: A second row audit to keep.

    Raises:
        SourceReadError: A file could not be read to its end, or failed after
            some of its rows were delivered. No policy skips that.
        RowAccountingError: The counts of ``convert`` differ from the rows. The
            chunk is not handed on and no policy skips it.
        OSError: A file is unreadable, none of its rows were delivered and the
            policy is ``fail``.
    """
    place = 0
    for index, record in enumerate(records.to_dict("records")):
        entry = {
            "file_index": index,
            "file_state": record["file_state"],
            "read_state": "not_opened",
            "error_type": None,
            "rows_read": 0,
            **dict.fromkeys(ROW_OUTCOMES, 0),
            **dict.fromkeys(audit.more, 0),
        }
        audit.files.append(entry)
        if record["file_state"] == UNREADABLE:
            refuse_unreadable(entry, "manifest_scan", policy=policy, what=what)
            continue
        if record["file_state"] != READABLE:
            entry["read_state"] = record["file_state"]
            continue
        if not can_hold_rows(record, start_ms, end_ms):
            entry["read_state"] = "outside_interval_by_manifest"
            continue
        entry["read_state"] = "read"
        place += 1
        delivered = 0  # Rows of this file that were handed on, as they were.
        try:
            parts = chunks(record)
            with closing(parts) if hasattr(parts, "close") else nullcontext():
                for chunk in parts:
                    n_read = len(chunk)
                    out, counts = convert(chunk, place - 1)
                    counts = check_counts(counts, n_read, len(out), audit.more)
                    for name, value in counts.items():
                        entry[name] += value
                    shared = {k: v for k, v in counts.items() if k not in audit.more}
                    for name in audit.more:
                        audit.more[name] += counts[name]
                    audit.rows.add(**shared)
                    if also is not None:
                        also.add(**shared)
                    if len(out):
                        delivered += len(out)
                        yield out
        except RowAccountingError as error:
            entry.update(
                read_state="accounting_failed", error_type=type(error).__name__
            )
            raise
        except OSError as error:
            entry.update(read_state=UNREADABLE, error_type=type(error).__name__)
            raise SourceReadError(
                f"{what} file #{index} could not be read to its end "
                f"({type(error).__name__})."
            ) from error
        except ValueError as error:  # The content itself cannot be parsed.
            if delivered:
                entry.update(read_state=UNREADABLE, error_type=type(error).__name__)
                raise SourceReadError(
                    f"{what} file #{index} cannot be read past row "
                    f"{entry['rows_read']} ({type(error).__name__}), and rows of it "
                    "were already handed on. It cannot be skipped at this point."
                ) from error
            refuse_unreadable(entry, type(error).__name__, policy=policy, what=what)
    audit.check()


def owned_chunks(
    reader,
    stream: str,
    episode_id: str,
    *,
    chunk_rows: int,
    memory=None,
    bytes_per_row: int = 0,
) -> Iterator[pd.DataFrame]:
    """Chunks of one episode, each checked to belong to it alone.

    Every row of a chunk must carry the episode's own study, person, source and
    episode before the chunk is passed on. The episode names them; a study it
    does not name is that of the reader's adapter. The source is closed on every
    way out. Before each further chunk is read, the guard must have room for it; drop the last chunk by then.

    Args:
        reader: ``canonical.reader.EpisodeReader``.
        stream, episode_id: What to read.
        chunk_rows: Most rows per chunk. It never changes a result.
        memory: Guard of the run.
        bytes_per_row: What a row costs while it is read.

    Raises:
        RuntimeError: A chunk lacks one of these columns, or a row has none or
            another one. The message names the column only.
    """
    episode = reader.episode(episode_id)
    expected = {}
    for name in ("study_id", "participant_id", "source_participant_id", "episode_id"):
        owner = episode.get(name)
        if name == "study_id" and pd.isna(owner):
            owner = getattr(getattr(reader, "adapter", None), "study_id", None)
        if not pd.isna(owner):
            expected[name] = {str(owner)}
        elif name != "study_id":
            raise RuntimeError(f"The episode has no {name} to check its rows by.")
    rows = reader.iter_stream(stream, episode_id=episode_id, chunksize=chunk_rows)
    with closing(rows):
        for chunk in rows:
            for name, words in expected.items():
                if not carries_only(chunk, name, words):
                    raise RuntimeError(f"A chunk carries a missing or foreign {name}.")
            if "study_id" not in expected and "study_id" in chunk:
                raise RuntimeError("A chunk names a study that cannot be checked.")
            yield chunk
            del chunk
            if memory is not None:
                memory.require(chunk_rows * bytes_per_row, "reading source rows")
