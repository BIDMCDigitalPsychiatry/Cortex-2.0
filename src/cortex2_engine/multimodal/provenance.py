"""Which recording the results of a source rest on.

A source is read by its sensor's workflow and once more for joint evidence, and both save
what they made. :class:`Recording` ties all of it to one content: every pass over the
source must give the same rows, and saved results count only while the fingerprint that was
saved after them is there and is of the files as they are now.

The fingerprint is saved last, when everything made from the rows is complete. Without it
nothing that was saved for the source is used: it is made again and never given a
fingerprint afterwards. Its key has the time of change that the file system keeps beside
the time of modification, so a file with other content is noticed even when size and time
of modification were put back.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

from cortex2_engine.adapters.mindlamp_gps import file_of
from cortex2_engine.io.checkpoints import StageKeys
from cortex2_engine.io.products import digest, write_atomic
from cortex2_engine.io.recordings import (
    BYTES_PER_PART,
    CELL_MS,
    RECORDING_VERSION,
    SLICE_BYTES,
    Fingerprint,
    overall,
)
from cortex2_engine.io.source_files import (
    InventoryError,
    SourceReadError,
    can_hold_rows,
    input_files,
)
from cortex2_engine.multimodal.config import ACC, GPS
from cortex2_engine.multimodal.tables import table_of

SOURCE, HOUR = "source", "hour"
_CHANGED = (
    "A source file changed while it was read. Nothing made from it was saved as "
    "complete. Run the study again."
)
_OTHER = (
    "Two passes over a source gave different rows, so its results do not rest on one "
    "recording. Nothing was published. Run the study again when the file is complete."
)


def files_of_link(stream: str, run, link) -> list[dict[str, Any]]:
    """The files that can hold rows of a link, with their time of change. Opens none."""
    lo, hi = int(link.start_ms), int(link.end_ms)
    records = run.adapter.source_records(str(link.source_participant_id))
    files = input_files(records, lo, hi, name_of=digest)
    used = [r for r in records.to_dict("records") if can_hold_rows(r, lo, hi)]
    for entry, record in zip(files, used, strict=True):
        if stream == GPS:
            entry["file_number"] = int(record["file_number"])
            entry["changed_ns"] = int(record["changed_ns"])
        elif run.access.is_local:
            entry["changed_ns"] = Path(record["source_file"]).stat().st_ctime_ns
    return files


def _ingestion(stream: str, run) -> dict[str, Any]:
    if stream == ACC:
        return run.study.profile.ingestion.model_dump(exclude={"chunk_rows"})
    return run.settings.ingestion.model_dump()


class _Unused:
    """A store whose saved stages are not used. What is saved replaces them."""

    def __init__(self, store):
        self._store = store

    def __getattr__(self, name: str):
        return getattr(self._store, name)

    def load(self, *args, **kwargs):
        return None


class Recording:
    """The content that everything made from one link rests on.

    Args:
        stream, run, link: The source, with its sensor's own study run.
        store: Where the fingerprints are kept.

    Attributes:
        is_saved: The saved results of the source are complete and of these files.
        cells: The hours with rows. None: not known yet.

    Raises:
        InventoryError: The inventory cannot be used for the source.
    """

    def __init__(self, stream: str, run, link, store):
        self.stream, self.run, self.link, self.store = stream, run, link, store
        refused = run.refused.get(str(link.source_participant_id))
        if refused is not None:
            raise InventoryError(refused)
        self.files = files_of_link(stream, run, link)
        self.keys = {
            "study_id": str(link.study_id),
            "participant_id": str(link.participant_id),
            "episode_id": str(link.episode_id),
        }
        owner = [self.keys, str(link.source_participant_id)]
        self._unit = digest([*owner, stream])
        self._deps = StageKeys(
            {"identity": digest([*owner, int(link.start_ms), int(link.end_ms)])},
            {"recording": RECORDING_VERSION},
        ).record(
            "recording",
            "recording",
            stream=stream,
            input=self.files,
            ingestion=_ingestion(stream, run),
        )
        saved = store.load(
            f"{stream}.recording", self._unit, self._deps, identity=self.keys,
            memory=run.memory,
        )  # fmt: skip
        self.is_saved, self.cells, self._is_whole = False, None, True
        if saved is not None:
            self.cells = saved["recording"].drop(columns=list(self.keys))
            self.is_saved = True
        self._reader = run.runner.reader
        self._reader.passes.clear()

    def own_store(self):
        """The store of the sensor's workflow, or one that gives nothing back."""
        store = self.run.runner.store
        return store if self.is_saved else _Unused(store)

    def take(self) -> None:
        """Takes the passes since the last call.

        Raises:
            SourceReadError: They gave other rows than an earlier one, or than what the
                saved results rest on.
        """
        for found in self._reader.passes:
            if found.episode_id != self.keys["episode_id"]:
                continue
            if self.cells is None:
                self.cells = found.cells
            elif overall(self.cells) != overall(found.cells):
                raise SourceReadError(_OTHER)
            self._is_whole &= found.is_whole
        self._reader.passes.clear()

    @property
    def id(self) -> str:
        """One fingerprint of all of it. Before any pass, that of nothing."""
        return overall(self._cells())

    def _cells(self) -> pd.DataFrame:
        if self.cells is None:
            if self.files:
                raise RuntimeError("A source was used without a pass over its files.")
            return Fingerprint(0, 0).cells()
        return self.cells

    def finish(self) -> None:
        """Saves the fingerprints: all that was made from the source is complete.

        Raises:
            SourceReadError: A file is no longer the one that was read.
        """
        cells = self._cells()
        if self.is_saved or not self._is_whole:
            return
        if files_of_link(self.stream, self.run, self.link) != self.files:
            raise SourceReadError(_CHANGED)
        self.store.save(
            f"{self.stream}.recording",
            self._unit,
            self._deps,
            {"recording": table_of(cells.assign(**self.keys).to_dict("records"),
                                   "recording")},
            run_id=digest(self._deps),
            identity=self.keys,
            memory=self.run.memory,
        )  # fmt: skip

    def rows(self) -> list[dict[str, Any]]:
        """Rows of the table ``recordings``: the source as a whole, then its hours."""
        cells = self._cells()
        own = {
            "stream": self.stream,
            "source_participant_id": str(self.link.source_participant_id),
        }
        whole = {
            "scope": SOURCE,
            "start_ms": int(self.link.start_ms),
            "end_ms": int(self.link.end_ms),
            "n_rows": int(cells["n_rows"].sum()),
            "fingerprint": self.id,
        }
        return [
            {**own, **whole},
            *({**own, "scope": HOUR, **r} for r in cells.to_dict("records")),
        ]


def bytes_needed(link) -> int:
    """What fingerprinting a source needs beside its rows, for two files in each hour."""
    n_hours = -((int(link.start_ms) - int(link.end_ms)) // CELL_MS) + 1
    return SLICE_BYTES + 2 * n_hours * BYTES_PER_PART


def _version_of(path: str | Path) -> list[int] | None:
    """Size, times of change and number of a file as it is now. None: it is gone."""
    try:
        stat = file_of(path).stat()
    except OSError:
        return None
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]


@contextmanager
def scanned_again(root: Path, files: Iterable[str | Path]) -> Iterator[None]:
    """Makes a sensor's inventory in the body, without scans of files replaced since.

    The inventories of the accelerometer and of light know a file by size and time of
    modification. A file that was put in its place with both the same would keep the time
    bounds of the old one, and its rows could be left out. The time of change is noted
    here beside the inventory, from before the scan. A file without the noted one is
    taken out of the saved inventory, so that it is scanned again.
    """
    folder = root / "inventory"
    path, note = folder / "source_files.parquet", folder / "file_versions.json"
    now = {digest(str(Path(f).resolve())): _version_of(f) for f in files}
    try:
        noted = json.loads(note.read_text())
    except (OSError, ValueError):
        noted = {}
    saved = pd.read_parquet(path) if path.is_file() else None
    if saved is not None and "source_file" in saved:
        names = [digest(str(n)) for n in saved["source_file"]]
        same = [n not in now or noted.get(n) == now[n] for n in names]
        if not all(same):
            kept = saved[same].reset_index(drop=True)
            write_atomic(path, lambda to: kept.to_parquet(to, index=False))
    yield
    write_atomic(note, lambda to: Path(to).write_text(json.dumps(now) + "\n"))


def versions_of(runs: Mapping[str, Any]) -> dict[str, list[int] | None]:
    """Every listed file as it is now."""
    out: dict[str, list[int] | None] = {}
    for run in runs.values():
        if not run.access.is_local:
            continue
        for name in run.manifest["source_file"]:
            out[str(name)] = _version_of(name)
    return out


def unit_of(measured) -> str | None:
    """The one unit in which every day of an accelerometer source was read, or None.

    The unit of a day without a clear one is that of the whole source, so a change on one
    day can reach the values of another. It did not when both have one known unit.
    """
    sampling = None if measured is None else measured.tables.get("sampling")
    if sampling is None or sampling.empty:
        return None
    units = set(sampling["units_resolved"].astype(object))
    if len(units) != 1 or sampling["n_unit_days_unknown"].ne(0).any():
        return None
    unit = units.pop()
    if pd.isna(unit) or unit in ("", "unknown") or "+" in unit:
        return None
    return str(unit)


def inconsistent(table: pd.DataFrame) -> set[tuple[str, str, str]]:
    """Enrollment, sensor and source of rows whose fingerprints do not fit together."""
    out = set()
    names = ["enrollment_id", "stream", "source_participant_id"]
    for name, own in table.groupby(names, observed=True):
        hours, used = own[own["scope"].eq(HOUR)], 0
        for source in own[own["scope"].eq(SOURCE)].itertuples():
            inside = hours[
                hours["start_ms"].ge(source.start_ms)
                & hours["end_ms"].le(source.end_ms)
            ]
            used += len(inside)
            if overall(inside) != source.fingerprint:
                out.add(tuple(map(str, name)))
        if used != len(hours):
            out.add(tuple(map(str, name)))
    return out


__all__ = [
    "HOUR",
    "SOURCE",
    "Recording",
    "bytes_needed",
    "files_of_link",
    "inconsistent",
    "scanned_again",
    "unit_of",
    "versions_of",
]
