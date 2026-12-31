"""GPS exports of mindLAMP: file list, scan, delivery.

Two inputs that exist already are read, and no copy of either is written:

* export files ``gps_<source>_<n>.csv`` with ``timestamp``, ``latitude``,
  ``longitude`` and ``accuracy``;
* a table of cached points of several sources (``gps_clinical_weekly_raw_points``
  or ``daily_ema_gps_raw_points``), named here as ``<table>#gps_<source>_1``.

The module says what a source holds. Which fix is valid, repeated or usable is
decided later (``features/gps_pipeline_qc.py`` and the settings of a workflow).

The inventory, its freshness, the order of files and the row accounting are
shared (``io/source_files.py``). GPS adds the change time and the file number to
what identifies a file, so a file that was replaced by one of the same size and
modification time is seen as another.
"""

from __future__ import annotations

import io
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cortex2_engine.adapters.base import BaseAdapter
from cortex2_engine.adapters.mindlamp_manifest import source_id_from_filename
from cortex2_engine.execution.memory import MemoryGuard
from cortex2_engine.io import source_files
from cortex2_engine.io.read_audit import ReadAudit
from cortex2_engine.io.source_files import (
    CountedStream,
    InventoryError,
    RawAccess,
    RawReadNotAllowed,
    SourceAudit,
    SourceFile,
    SourceLayout,
    SourceReadError,
    build_source_manifest,
    checked_records,
    dated_rows,
    read_source_rows,
)

STREAM = "gps"
PLATFORM = "mindlamp"
PREFIX = "gps"
COLUMNS = ("timestamp", "latitude", "longitude", "accuracy")
#: Column of a table of cached points that names the source.
CACHE_OWNER = "mindlamp_uid"
#: Between the table and the source in the name of a source's cached points.
CACHED = "#"

SCAN_ROWS = 250_000
MIN_CHUNK_ROWS = 5_000
#: Bytes per row while a chunk is parsed and made canonical. Measured: see
#: ``docs/gps/methods.md``, Memory.
BYTES_PER_CHUNK_ROW = 300
BYTES_PER_SCAN_ROW = 80
DAY_MS = 86_400_000
#: What :func:`_scan` promises. Raise the version whenever the same file could
#: get other bounds or counts; every file is then scanned again.
SCAN_CONTRACT = {
    "version": "1.0",
    "formats": ["csv", "parquet"],
    "timestamp_column": "timestamp",
    "timestamp_unit": "ms",
    "timestamp_epoch": "unix_utc",
    "timestamp_rule": "finite numbers, fractions of a millisecond dropped",
    "required_columns": list(COLUMNS),
    "bounds": "min and max of all rows with a usable time, both included",
    "max_rows_per_day": "most rows with a usable time on one UTC day",
}
_FACTS = {"changed_ns": "int64", "file_number": "int64"}
_MANIFEST_COLUMNS = (
    "stream",
    "source_platform",
    "source_participant_id",
    "source_file",
    "filename",
    "size_bytes",
    "modified_ns",
    *_FACTS,
    "source_priority",
    "scan_status",
    "scan_error",
    "n_rows",
    "n_valid_timestamps",
    "min_timestamp_ms",
    "max_timestamp_ms",
    "max_rows_per_day",
)


# Files --------------------------------------------------------------------------------


def file_of(location: str | Path) -> Path:
    """The file on disk behind a location."""
    return Path(str(location).split(CACHED, 1)[0])


def _version(location: str | Path) -> dict[str, int]:
    stat = file_of(location).stat()
    return {
        "size_bytes": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "changed_ns": stat.st_ctime_ns,
        "file_number": stat.st_ino,
    }


@dataclass(frozen=True)
class GPSFile(SourceFile):
    """A GPS source with the facts that a replacement cannot keep.

    Attributes:
        changed_ns, file_number: Change time and file number of a local file.
            Omit both; they are read with the size.
    """

    changed_ns: int | None = None
    file_number: int | None = None

    def facts(self) -> dict[str, Any]:
        return {"changed_ns": self.changed_ns, "file_number": self.file_number}

    def described(self) -> GPSFile:
        path, cached, rest = str(self.location).partition(CACHED)
        location = str(Path(path).resolve()) + cached + rest
        return GPSFile(location, int(self.priority), **_version(location))


def _source_of(name: Path) -> str:
    text = Path(name).name
    if CACHED in text:
        return source_id_from_filename(Path(text.split(CACHED, 1)[1]), PREFIX)
    return source_id_from_filename(Path(text), PREFIX)


def cached_points(path: str | Path, source_ids: Iterable[str]) -> list[GPSFile]:
    """The parts of one table of cached points, one for each source."""
    return [GPSFile(f"{path}{CACHED}{PREFIX}_{s}_1") for s in sorted(set(source_ids))]


def _csv(stream, wanted: tuple[str, ...], rows: int):
    """Header and chunks. Numbers are read by pandas' default parser, which is
    the one that made every earlier table of points."""
    header: list[str] = []

    def select(column) -> bool:
        header.append(column)
        return column in wanted

    reader = pd.read_csv(stream, usecols=select, chunksize=rows, low_memory=False)
    return list(dict.fromkeys(header)), reader


def _cached(stream, source: str, wanted: tuple[str, ...], rows: int):
    """Chunks of one source from a table of cached points, in the table's order."""
    table = pq.ParquetFile(stream)
    header = table.schema_arrow.names
    if CACHE_OWNER not in header:
        raise ValueError(f"the table has no {CACHE_OWNER}")

    def chunks() -> Iterator[pd.DataFrame]:
        columns = [c for c in (*wanted, CACHE_OWNER) if c in header]
        for batch in table.iter_batches(batch_size=rows, columns=columns):
            chunk = batch.to_pandas()
            own = chunk[CACHE_OWNER].astype(str) == source
            yield chunk.loc[own, [c for c in wanted if c in header]]

    return header, chunks()


def _open(raw, location: str, size: int, wanted: tuple[str, ...], rows: int):
    """The counted stream, and the chunks of a source with every needed column."""
    if CACHED in Path(location).name:
        counted = None  # A columnar file is not read from end to end.
        header, chunks = _cached(raw, _source_of(Path(location)), wanted, rows)
    else:
        counted = CountedStream(raw)
        header, chunks = _csv(io.BufferedReader(counted, 2**20), wanted, rows)
    missing = set(COLUMNS) - set(header)
    if missing:
        raise ValueError(f"header lacks {sorted(missing)}")
    return counted, chunks


def _times(values: pd.Series) -> np.ndarray:
    """Times as doubles; NaN where a row has none that can be placed."""
    ms = pd.to_numeric(values, errors="coerce").to_numpy(np.float64, na_value=np.nan)
    return np.where(np.abs(ms) < 2.0**53, np.trunc(ms), np.nan)


def _scan(access: RawAccess, file: SourceFile, memory: MemoryGuard | None) -> dict:
    """Time bounds and the busiest day of one source, from its times only."""
    counts = ("n_rows", "n_valid_timestamps", "max_rows_per_day")
    bounds = ("min_timestamp_ms", "max_timestamp_ms")
    found = {
        "scan_status": "ok",
        "scan_error": None,
        **dict.fromkeys(counts, 0),
        **dict.fromkeys(bounds),
    }
    if file.size_bytes == 0:
        return found  # A zero-byte file is readable as nothing, not an error.
    rows = SCAN_ROWS
    if memory is not None:
        rows = memory.rows_that_fit(
            rows,
            bytes_per_row=BYTES_PER_SCAN_ROW,
            at_least=MIN_CHUNK_ROWS,
            stage="scanning source files",
        )
    try:
        location = str(file.location)
        with access.stream(str(file_of(location)), "scan") as raw:
            counted, chunks = _open(
                raw, location, file.size_bytes, ("timestamp",), rows
            )
            days: dict[int, int] = {}
            for chunk in chunks:
                times = _times(chunk["timestamp"])
                found["n_rows"] += len(times)
                times = times[np.isfinite(times)].astype(np.int64)
                found["n_valid_timestamps"] += len(times)
                if not len(times):
                    continue
                for name, best in zip(bounds, (min, max), strict=True):
                    new = int(best(times.min(), times.max()))
                    old = found[name]
                    found[name] = new if old is None else best(old, new)
                which, n = np.unique(times // DAY_MS, return_counts=True)
                for day, count in zip(which.tolist(), n.tolist(), strict=True):
                    days[day] = days.get(day, 0) + count
            found["max_rows_per_day"] = max(days.values(), default=0)
        if counted is not None:
            counted.check_complete(file.size_bytes)
    except RawReadNotAllowed:
        raise
    except (OSError, ValueError) as error:
        found.update(dict.fromkeys((*counts, *bounds)))
        found.update(scan_status="error", scan_error=type(error).__name__)
    return found


def gps_layout(
    access: RawAccess | None = None, memory: MemoryGuard | None = None
) -> SourceLayout:
    """What the shared manifest needs to know about GPS exports."""
    return SourceLayout(
        stream=STREAM,
        platform=PLATFORM,
        source_of=_source_of,
        scan=lambda file: _scan(access or RawAccess(), file, memory),
        columns=_MANIFEST_COLUMNS,
        as_file=GPSFile,
        fact_types=_FACTS,
        scan_columns={"max_rows_per_day": "Int64"},
        scan_contract=SCAN_CONTRACT,
    )


def build_gps_manifest(
    files,
    source_ids=None,
    existing: pd.DataFrame | None = None,
    *,
    access: RawAccess | None = None,
    memory: MemoryGuard | None = None,
) -> pd.DataFrame:
    """Lists GPS sources: ``io.source_files.build_source_manifest``."""
    return build_source_manifest(
        gps_layout(access, memory), files, source_ids, existing
    )


def stale_sources(files, source_ids, saved: pd.DataFrame) -> dict[str, str]:
    """Sources whose files no longer match a saved manifest. Opens no file."""
    return source_files.stale_sources(gps_layout(), files, source_ids, saved)


# Delivery -----------------------------------------------------------------------------


class GPSExportAdapter(BaseAdapter):
    """Reads the GPS rows of one source at a time.

    Args:
        study_id: Study the rows belong to.
        records: Manifest of :func:`build_gps_manifest`.
        unreadable_files: ``fail`` or ``skip_and_report``.
        access: Opens the files and counts them.
    """

    adapter_name = "mindlamp_gps"
    adapter_version = "1.0"

    def __init__(
        self,
        *,
        study_id: str,
        records: pd.DataFrame,
        unreadable_files: str = "fail",
        access: RawAccess | None = None,
    ):
        self.study_id = str(study_id)
        self.records = records
        self.unreadable_files = unreadable_files
        self.access = access or RawAccess()
        self.last_audit = SourceAudit()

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
        """Files of one source in read order, checked on every call.

        Raises:
            InventoryError: The manifest cannot be used for this source, or a
                file is no longer the one that was listed.
        """
        records = checked_records(
            gps_layout(), self.records, source_participant_id, is_local=False
        )
        for record in records.to_dict("records"):
            if self._changed(record):
                raise InventoryError(
                    "The inventory of this source cannot be used: a source file is "
                    "gone, changed or was replaced after it was listed. List its "
                    "files again; no result was taken from the old inventory."
                )
        return records

    @staticmethod
    def _changed(record: dict) -> bool:
        try:
            now = _version(record["source_file"])
        except OSError:
            return True
        return any(int(record[name]) != value for name, value in now.items())

    def check_listed(self, records: pd.DataFrame) -> None:
        """Applies ``unreadable_files`` to the files as listed. Opens none."""
        source_files.check_listed(records, policy=self.unreadable_files, what="GPS")

    def iter_canonical(
        self,
        stream: str,
        *,
        chunksize: int = SCAN_ROWS,
        source_participant_id: str | None = None,
        start_ms: int | None = None,
        end_ms: int | None = None,
        audit: ReadAudit | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Yields the canonical rows of one source inside ``[start_ms, end_ms)``.

        The columns are those of ``schema_specs/gps.yaml``. A coordinate or an
        accuracy that is no number is null and the row stays: whether it counts
        is not decided here. Rows come in the order of the files and of their
        lines, which decides between two fixes of one time.
        """
        if stream != STREAM:
            raise ValueError(f"Unsupported stream: {stream}")
        if source_participant_id is None or start_ms is None or end_ms is None:
            raise ValueError("Pass one source identity and a half-open interval.")
        own = self.last_audit = SourceAudit()
        yield from read_source_rows(
            self.source_records(source_participant_id),
            start_ms,
            end_ms,
            chunks=lambda record: self._chunks(record, chunksize),
            convert=lambda chunk, place: self._canonical(
                chunk, str(source_participant_id), start_ms, end_ms
            ),
            audit=own,
            policy=self.unreadable_files,
            what="GPS",
            also=audit,
        )

    def _chunks(self, record: dict, rows: int) -> Iterator[pd.DataFrame]:
        location, size = record["source_file"], int(record["size_bytes"])
        with self.access.stream(str(file_of(location)), "read") as raw:
            self._check_same(record)
            counted, chunks = _open(raw, location, size, COLUMNS, rows)
            yield from chunks
        if counted is not None:
            counted.check_complete(size)
        self._check_same(record)

    def _check_same(self, record: dict) -> None:
        if self._changed(record):
            raise SourceReadError("A source file changed after it was listed.")

    def _canonical(
        self, chunk: pd.DataFrame, source_id: str, start_ms: int, end_ms: int
    ) -> tuple[pd.DataFrame, dict]:
        inside, times, counts = dated_rows(_times(chunk["timestamp"]), start_ms, end_ms)
        n, rows = len(times), chunk[inside]

        def number(name: str) -> np.ndarray:
            values = pd.to_numeric(rows[name], errors="coerce")
            return values.to_numpy(np.float64, na_value=np.nan)

        return (
            pd.DataFrame(
                {
                    "study_id": pd.Categorical([self.study_id] * n),
                    "source_participant_id": pd.Categorical([source_id] * n),
                    "source_platform": pd.Categorical([PLATFORM] * n),
                    "source_stream": pd.Categorical([STREAM] * n),
                    "timestamp_ms": times,
                    "timestamp_utc": pd.to_datetime(times, unit="ms", utc=True),
                    "latitude": number("latitude"),
                    "longitude": number("longitude"),
                    "accuracy_m": number("accuracy"),
                }
            ),
            counts,
        )
