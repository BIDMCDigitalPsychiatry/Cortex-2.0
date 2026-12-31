"""Ambient light exports of mindLAMP: file list, scan, decoding, delivery.

The export writes each reading as text that looks like a Python dictionary:

    lux           {'value': 12.0, 'unit': {'symbol': 'lx'}}
    chromaticity  {'x': 0.33, 'y': 0.35}

Values are found by pattern. The text is never evaluated as code. A value whose
declared unit is not lux is no lux value and is reported as such.

This module only reads what the source says. It does not decide whether a
reading is valid, repeated or eligible, and creates no reading.

The inventory, its freshness, the order of files and the row accounting are
shared (``io/source_files.py``). Here are the names, the columns, the rule for a
usable time and the parser. Every raw byte comes through ``RawAccess``. Nothing
is written to disk.
"""

from __future__ import annotations

import io
from collections.abc import Iterator

import numpy as np
import pandas as pd

from cortex2_engine.adapters.base import BaseAdapter
from cortex2_engine.adapters.mindlamp_manifest import source_id_from_filename
from cortex2_engine.execution.memory import MemoryGuard
from cortex2_engine.io import source_files
from cortex2_engine.io.read_audit import ReadAudit
from cortex2_engine.io.source_files import (
    CountedStream,
    RawAccess,
    RawReadNotAllowed,
    SourceAudit,
    SourceLayout,
    build_source_manifest,
    checked_records,
    dated_rows,
    read_source_rows,
)

STREAM = "ambient_light"
PLATFORM = "mindlamp"
#: Folder and file name prefix of the export: ``ambient_light_<source>_<n>.csv``.
FOLDER = PREFIX = "ambient_light"

DECODED = "decoded"
MISSING = "missing"
MALFORMED = "malformed"
NON_FINITE = "non_finite"
#: The export names a unit that is not lux.
OTHER_UNIT = "other_unit"
DECODING_STATES = [DECODED, MISSING, MALFORMED, NON_FINITE, OTHER_UNIT]

SOURCE_DTYPES = {
    "lux": "string",
    "chromaticity": "string",
    "placement": "string",
    "device_id": "string",
}

# mindLAMP times are milliseconds since 1970. These limits are 1973 and 2100.
# They catch times in seconds or microseconds, which would otherwise be read
# as dates in 1970 or in the far future.
EARLIEST_MS = 100_000_000_000
LATEST_MS = 4_102_444_800_000

_NUMBER = r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_NOT_FINITE = r"(?i)^[-+]?(?:nan|inf|infinity)$"


# How the export may name lux as the unit, and where it names a unit at all.
_LUX_WORDS = r"(?i)lx|lux"
_UNIT = r"['\"]unit['\"]\s*:\s*(?:\{[^}]*['\"]symbol['\"]\s*:\s*)?['\"]([^'\"]*)['\"]"
# The words pandas reads as missing by default, for all columns but device_id.
_NA_WORDS = (
    *("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan"),
    *("1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a"),
    *("nan", "null"),
)
#: Rows per chunk of a time scan.
SCAN_ROWS = 250_000
#: Bytes per row while a chunk is parsed and decoded. Measured: see
#: ``docs/ambient_light/methods.md``, Memory.
BYTES_PER_CHUNK_ROW = 1_500
BYTES_PER_SCAN_ROW = 200
MIN_CHUNK_ROWS = 5_000
#: What :func:`_scan` promises. Raise the version whenever the same file could
#: get other bounds, counts or order facts; every file is then scanned again.
SCAN_CONTRACT = {
    "version": "1.0",
    "format": "csv",
    "timestamp_column": "timestamp",
    "timestamp_unit": "ms",
    "timestamp_epoch": "unix_utc",
    "timestamp_rule": "whole ms by floor, inside the plausible years",
    "earliest_ms": EARLIEST_MS,
    "latest_ms": LATEST_MS,
    "required_columns": ["timestamp", "lux"],
    "bounds": "min and max of all rows with a usable time, both included",
    "max_backstep_ms": "furthest a usable time lies before an earlier one",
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
    "scan_status",
    "scan_error",
    "n_rows",
    "n_valid_timestamps",
    "min_timestamp_ms",
    "max_timestamp_ms",
    "max_backstep_ms",
)


def _decode_number(
    text: pd.Series,
    key: str,
    *,
    allow_plain: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the number stored under a key, and how it was decoded.

    The state is an index into DECODING_STATES. Only rows that do not match
    the usual pattern take the slower second look.
    """
    label = rf"['\"]{key}['\"]\s*:\s*"
    found = text.str.extract(rf"{label}({_NUMBER})\s*[,}}]", expand=False)
    values = (
        pd.to_numeric(found, errors="coerce")
        .to_numpy(dtype="float64", na_value=np.nan)
        .copy()
    )
    state = np.zeros(len(text), dtype="int8")
    odd = np.flatnonzero(~np.isfinite(values))

    if len(odd):
        rest = text.iloc[odd].fillna("").str.strip()
        token = rest.str.extract(rf"{label}([^,}}]*)", expand=False)
        nothing = rest.eq("") | token.isna() & rest.str.fullmatch(
            r"\{\s*\}|None|null|nan|NaN"
        )
        if allow_plain:
            token = token.where(token.notna(), rest)
        token = token.fillna("").str.strip()
        nothing |= token.str.fullmatch(r"|None|null")
        number = token.str.fullmatch(_NUMBER)
        not_finite = token.str.contains(_NOT_FINITE)
        plain = pd.to_numeric(token.where(number), errors="coerce").to_numpy(
            dtype="float64", na_value=np.nan
        )
        overflow = number.to_numpy(dtype=bool) & ~np.isfinite(plain)
        values[odd] = np.where(np.isfinite(plain), plain, np.nan)
        state[odd] = np.select(
            [
                nothing.to_numpy(dtype=bool),
                not_finite.to_numpy(dtype=bool) | overflow,
                number.to_numpy(dtype=bool),
            ],
            [
                DECODING_STATES.index(MISSING),
                DECODING_STATES.index(NON_FINITE),
                DECODING_STATES.index(DECODED),
            ],
            default=DECODING_STATES.index(MALFORMED),
        )

    return values, state


def _names_other_unit(text: pd.Series) -> np.ndarray:
    """True where the text names a unit and it is not lux."""
    usual = text.str.contains("'lx'", regex=False).fillna(False).to_numpy(dtype=bool)
    out = np.zeros(len(text), dtype=bool)
    odd = np.flatnonzero(~usual)
    if len(odd):
        unit = text.iloc[odd].str.extract(_UNIT, expand=False).fillna("").str.strip()
        lux = unit.str.fullmatch(_LUX_WORDS)
        out[odd] = (unit.ne("") & ~lux).to_numpy(dtype=bool)
    return out


def _decode_time(values: pd.Series) -> pd.Series:
    """
    Returns whole milliseconds, or missing for a time that cannot be real.

    Fractions of a millisecond are dropped.
    """
    ms = pd.to_numeric(values, errors="coerce").astype("float64")
    usable = np.isfinite(ms) & (ms >= EARLIEST_MS) & (ms < LATEST_MS)
    return np.floor(ms.where(usable)).astype("Int64")


def decode_ambient_light(chunk: pd.DataFrame) -> dict:
    """
    Decodes one chunk of an ambient light export.

    Raises
    ------
    ValueError
        If the file has no lux column. It is then not an ambient light export.
        A missing chromaticity or placement column is allowed.
    """
    if "lux" not in chunk:
        raise ValueError("Ambient light export has no 'lux' column.")

    lux, lux_state = _decode_number(chunk["lux"], "value", allow_plain=True)
    other = _names_other_unit(chunk["lux"]) & (
        lux_state == DECODING_STATES.index(DECODED)
    )
    lux[other], lux_state[other] = np.nan, DECODING_STATES.index(OTHER_UNIT)

    out = {
        "timestamp": _decode_time(chunk["timestamp"]),
        "lux": lux,
        "lux_decoding": pd.Categorical.from_codes(
            lux_state, categories=DECODING_STATES
        ),
    }

    if "chromaticity" in chunk:
        x, x_state = _decode_number(chunk["chromaticity"], "x", allow_plain=False)
        y, y_state = _decode_number(chunk["chromaticity"], "y", allow_plain=False)
        # A half-missing color point is malformed, not missing.
        state = np.where(
            x_state == y_state,
            x_state,
            np.where(
                (x_state == 0) | (y_state == 0),
                DECODING_STATES.index(MALFORMED),
                np.maximum(x_state, y_state),
            ),
        ).astype("int8")
    else:
        x = y = np.full(len(chunk), np.nan)
        state = np.full(len(chunk), DECODING_STATES.index(MISSING), dtype="int8")

    out["chromaticity_x"] = x
    out["chromaticity_y"] = y
    out["chromaticity_decoding"] = pd.Categorical.from_codes(
        state, categories=DECODING_STATES
    )

    if "placement" in chunk:
        out["sensor_placement"] = chunk["placement"]

    if "device_id" in chunk:
        out["device_id"] = chunk["device_id"]

    return out


# Files --------------------------------------------------------------------------------


def _source_of(name) -> str:
    return source_id_from_filename(name, PREFIX)


def _csv(stream, wanted, chunk_rows: int) -> tuple[list[str], Iterator[pd.DataFrame]]:
    """Header and chunks of a CSV stream, opened once and read forward only.

    A device id stays the exact text of its cell: no word is taken for a missing
    value and no number is read. The other columns keep pandas' missing words.
    """
    header: list[str] = []

    def select(column) -> bool:
        header.append(column)
        return column in wanted

    reader = pd.read_csv(
        stream,
        usecols=select,
        chunksize=chunk_rows,
        dtype={c: SOURCE_DTYPES[c] for c in wanted if c in SOURCE_DTYPES},
        keep_default_na=False,
        na_values={c: _NA_WORDS for c in wanted if c != "device_id"},
    )
    return list(dict.fromkeys(header)), reader


def _scan(access: RawAccess, file, memory: MemoryGuard | None) -> dict:
    """Time bounds and order of one file, reading the time column only."""
    nothing = {
        "n_rows": 0,
        "n_valid_timestamps": 0,
        "min_timestamp_ms": None,
        "max_timestamp_ms": None,
        "max_backstep_ms": 0,
    }
    found = {"scan_status": "ok", "scan_error": None, **nothing}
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
        with access.stream(str(file.location), "scan") as raw:
            counted = CountedStream(raw)
            header, chunks = _csv(
                io.BufferedReader(counted, 2**20), {"timestamp"}, rows
            )
            missing = {"timestamp", "lux"} - set(header)
            if missing:
                raise ValueError(f"header lacks {sorted(missing)}")
            low = high = None
            for chunk in chunks:
                times = _decode_time(chunk["timestamp"])
                times = times.dropna().to_numpy(dtype=np.int64)
                found["n_rows"] += len(chunk)
                found["n_valid_timestamps"] += len(times)
                if not len(times):
                    continue
                latest = np.maximum.accumulate(times)
                if high is not None:
                    latest = np.maximum(latest, high)
                found["max_backstep_ms"] = max(
                    found["max_backstep_ms"], int((latest - times).max())
                )
                low = int(times.min()) if low is None else min(low, int(times.min()))
                high = int(latest[-1])
            found["min_timestamp_ms"], found["max_timestamp_ms"] = low, high
        counted.check_complete(file.size_bytes)
    except RawReadNotAllowed:
        raise
    except (OSError, ValueError) as error:
        found.update(dict.fromkeys(nothing), scan_status="error")
        found["scan_error"] = type(error).__name__
    return found


def light_layout(
    access: RawAccess | None = None, memory: MemoryGuard | None = None
) -> SourceLayout:
    """What the shared manifest needs to know about ambient light exports."""
    return SourceLayout(
        stream=STREAM,
        platform=PLATFORM,
        source_of=_source_of,
        scan=lambda file: _scan(access or RawAccess(), file, memory),
        columns=_MANIFEST_COLUMNS,
        scan_columns={"max_backstep_ms": "Int64"},
        scan_contract=SCAN_CONTRACT,
    )


def build_light_manifest(
    files,
    source_ids=None,
    existing: pd.DataFrame | None = None,
    *,
    access: RawAccess | None = None,
    memory: MemoryGuard | None = None,
) -> pd.DataFrame:
    """Lists export files: ``io.source_files.build_source_manifest``."""
    return build_source_manifest(
        light_layout(access, memory), files, source_ids, existing
    )


def stale_sources(files, source_ids, saved: pd.DataFrame) -> dict[str, str]:
    """Sources whose files no longer match a saved manifest. Opens no file."""
    return source_files.stale_sources(light_layout(), files, source_ids, saved)


class AmbientLightExportAdapter(BaseAdapter):
    """Reads ambient light export files of one source at a time.

    Args:
        study_id: Study the rows belong to.
        records: Manifest of :func:`build_light_manifest`.
        unreadable_files: ``fail`` or ``skip_and_report``.
        access: Opens the files and counts them; local reading by default.
    """

    adapter_name = "mindlamp_ambient_light"
    adapter_version = "2.0"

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
            InventoryError: The manifest cannot be used for this source.
        """
        return checked_records(
            light_layout(),
            self.records,
            source_participant_id,
            is_local=self.access.is_local,
        )

    def check_listed(self, records: pd.DataFrame) -> None:
        """Applies ``unreadable_files`` to the files as listed. Opens none."""
        source_files.check_listed(
            records, policy=self.unreadable_files, what="Ambient light"
        )

    def iter_canonical(
        self,
        stream: str,
        *,
        chunksize: int = 250_000,
        source_participant_id: str | None = None,
        start_ms: int | None = None,
        end_ms: int | None = None,
        audit: ReadAudit | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Yields the canonical rows of one source inside ``[start_ms, end_ms)``.

        The columns are those of ``schema_specs/ambient_light.yaml`` and
        ``file_index``: the file's place among the files that are read for the
        interval, never its name. ``device_id`` is the exact text of the cell.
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
                chunk, str(source_participant_id), place, start_ms, end_ms
            ),
            audit=own,
            policy=self.unreadable_files,
            what="Ambient light",
            also=audit,
        )

    def _chunks(self, record: dict, chunksize: int) -> Iterator[pd.DataFrame]:
        with self.access.stream(record["source_file"], "read") as raw:
            self.access.check_unchanged(record)
            counted = CountedStream(raw)
            header, chunks = _csv(
                io.BufferedReader(counted, 2**20),
                {"timestamp", *SOURCE_DTYPES},
                chunksize,
            )
            missing = {"timestamp", "lux"} - set(header)
            if missing:
                raise ValueError(f"header lacks {sorted(missing)}")
            yield from chunks
        counted.check_complete(record["size_bytes"])

    def _canonical(
        self, chunk: pd.DataFrame, source_id: str, place: int, start_ms, end_ms
    ) -> tuple[pd.DataFrame, dict]:
        stamp = _decode_time(chunk["timestamp"]).to_numpy(np.float64, na_value=np.nan)
        inside, times, counts = dated_rows(stamp, start_ms, end_ms)
        n = len(times)
        decoded = decode_ambient_light(chunk[inside].reset_index(drop=True))
        decoded.pop("timestamp")
        return (
            pd.DataFrame(
                {
                    "study_id": pd.Categorical([self.study_id] * n),
                    "source_participant_id": pd.Categorical([source_id] * n),
                    "source_platform": pd.Categorical([PLATFORM] * n),
                    "source_stream": pd.Categorical([STREAM] * n),
                    "timestamp_ms": times,
                    "timestamp_utc": pd.to_datetime(times, unit="ms", utc=True),
                    "file_index": np.full(n, place, dtype=np.int32),
                    **decoded,
                }
            ),
            counts,
        )
