"""Screen events of an episode, for workflows that use them as optional context.

The canonical events are ``screen_on``, ``screen_off``, ``lock``, ``unlock`` and
``unknown``, read through the shared mindLAMP adapter. Nothing is inferred here:
what an event says about the time after it is the caller's decision.

There are two ways to read. ``select`` and ``read`` use one list of files for the
fingerprint, the reads and the count, inside a memory limit: ambient light uses
these. ``fingerprint`` and ``events`` are the older way of the accelerometer
workflow, where the shared adapter finds the files of a source itself and does not
know the configured pattern.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cortex2_engine.adapters.mindlamp import MindLAMPAdapter
from cortex2_engine.adapters.mindlamp_manifest import STREAMS, source_id_from_filename
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.execution.memory import MemoryGuard
from cortex2_engine.io.products import digest
from cortex2_engine.io.source_files import RawReadNotAllowed

#: Most rows of a screen file that are decoded at once, and fewest.
CHUNK_ROWS = 250_000
MIN_CHUNK_ROWS = 1_000
#: Bytes per row while a chunk is decoded and checked, without its text.
BYTES_PER_CHUNK_ROW = 2_000
#: Bytes in memory per byte of text, for a file of short and unlike words.
BYTES_PER_TEXT_BYTE = 8
#: A row of a file has a character and a line end at least.
_MIN_ROW_TEXT = 2
#: Bytes per event that is kept: its time and a reference to its name.
_BYTES_PER_EVENT = 16


class ScreenFilesChangedError(RuntimeError):
    """The screen files are not the ones that were selected."""


@dataclass(frozen=True)
class ScreenSelection:
    """The screen files of one source, in read order, as they were found.

    ``versions`` has size, change times and inode of each file.
    """

    source_id: str
    paths: tuple[Path, ...]
    versions: tuple[tuple[int, int, int, int], ...]

    @property
    def fingerprint(self) -> str:
        """Every path and all of its version. What a saved product rests on.

        A file put in the place of another can keep its size and modification
        time, but not its inode and change time as well. The content is not
        read, so data that differ under equal metadata are not told apart.
        """
        return digest(
            [
                [digest(str(path)), *version]
                for path, version in zip(self.paths, self.versions, strict=True)
            ]
        )


class _SelectedScreenAdapter(MindLAMPAdapter):
    """The shared decoder over given files. It looks for no file itself."""

    def __init__(self, paths, opened, **options):
        super().__init__(**options)
        self._selected, self._opened = paths, opened

    def _paths(self, *args, **kwargs):
        for path in self._selected:
            self._opened()
            yield path


def _event_table(times: list, events: list) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp_ms": np.concatenate([np.zeros(0, "int64"), *times]),
            "event": np.concatenate([np.zeros(0, object), *events]),
        }
    )


class _CountingScreenAdapter(MindLAMPAdapter):
    """The shared adapter, counting each screen file as it is handed out."""

    n_files_opened = 0

    def _paths(self, *args, **kwargs):
        for path in super()._paths(*args, **kwargs):
            self.n_files_opened += 1
            yield path


class ScreenSource:
    """Reads the screen events of one episode at a time, and counts files.

    Args:
        stream: ``config.StreamConfig`` of the screen stream.
        study_id: The study.
        episodes: Episodes whose events may be asked for.
        allow_reads: False refuses to open any file.
    """

    def __init__(
        self,
        stream,
        study_id: str,
        episodes: pd.DataFrame,
        *,
        allow_reads: bool = True,
    ):
        self.folder = Path(stream.path)
        self.pattern = stream.filename_pattern
        self.study_id = study_id
        self.episodes = episodes
        self.allow_reads = allow_reads
        self.n_files_opened = 0

    def _files(self, source_id: str) -> list[Path]:
        prefix = STREAMS["screen"]["prefix"]
        return [
            path
            for path in sorted(self.folder.glob(self.pattern))
            if source_id_from_filename(path, prefix) == str(source_id)
        ]

    def fingerprint(self, source_id: str) -> str:
        """Names, sizes and versions of the files. Opens none."""
        return digest(
            [
                [digest(str(path)), path.stat().st_size, path.stat().st_mtime_ns]
                for path in self._files(source_id)
            ]
        )

    def events(self, episode_id: str) -> pd.DataFrame:
        if not self.allow_reads:
            raise RawReadNotAllowed("This run may not read the screen stream.")
        if self.folder.name != STREAMS["screen"]["folder"]:
            raise ValueError("The screen folder must be named 'screen'.")
        adapter = _CountingScreenAdapter(
            study_id=self.study_id, passive_root=self.folder.parent
        )
        reader = EpisodeReader(adapter, self.episodes)
        try:
            chunks = [
                chunk[["timestamp_ms", "event"]]
                for chunk in reader.iter_stream("screen", episode_id=episode_id)
            ]
        finally:
            self.n_files_opened += adapter.n_files_opened
        if not chunks:
            return pd.DataFrame(
                {
                    "timestamp_ms": pd.Series(dtype="int64"),
                    "event": pd.Series(dtype=object),
                }
            )
        events = pd.concat(chunks, ignore_index=True)
        events["timestamp_ms"] = events["timestamp_ms"].astype("int64")
        return events

    # One list of files ---------------------------------------------------------

    def select(self, source_id: str) -> ScreenSelection:
        """The source's files: folder, pattern and exact source id. Opens none."""
        paths = [path for path in self._files(source_id) if not path.is_dir()]
        facts = [path.stat() for path in paths]
        return ScreenSelection(
            str(source_id),
            tuple(paths),
            tuple((f.st_size, f.st_mtime_ns, f.st_ctime_ns, f.st_ino) for f in facts),
        )

    def _require_unchanged(self, selection: ScreenSelection) -> None:
        if self.select(selection.source_id) != selection:
            raise ScreenFilesChangedError(
                "The screen files changed after they were selected."
            )

    def read_need(self, selection: ScreenSelection) -> int:
        """Most memory that :meth:`read` asks for, with chunks of full size."""
        sizes = [size for size, *_ in selection.versions]
        rows = [min(CHUNK_ROWS, size // _MIN_ROW_TEXT + 1) for size in sizes]
        return max(
            (
                n * BYTES_PER_CHUNK_ROW + size * BYTES_PER_TEXT_BYTE
                for n, size in zip(rows, sizes, strict=True)
            ),
            default=0,
        )

    def read(
        self, episode_id: str, selection: ScreenSelection, memory: MemoryGuard
    ) -> pd.DataFrame:
        """The events of an episode from the selected files, and no others.

        The memory for a chunk is asked for before it is read, and the memory for
        joining the chunks before they are joined.

        Raises:
            RawReadNotAllowed: This source may not read.
            ScreenFilesChangedError: A file changed, came or went since it was
                selected. What was read must not be used.
            MemoryBudgetError, MemoryMeasurementError: A step does not fit.
        """
        if not self.allow_reads:
            raise RawReadNotAllowed("This run may not read the screen stream.")
        if self.folder.name != STREAMS["screen"]["folder"]:
            raise ValueError("The screen folder must be named 'screen'.")
        source = EpisodeReader(None, self.episodes).episode(episode_id)
        if str(source["source_participant_id"]) != selection.source_id:
            raise ValueError("The screen files were selected for another source.")
        self._require_unchanged(selection)
        times, events = [], []
        for path, (size, *_) in zip(selection.paths, selection.versions, strict=True):
            text = size * BYTES_PER_TEXT_BYTE
            rows = memory.rows_that_fit(
                min(CHUNK_ROWS, size // _MIN_ROW_TEXT + 1),
                bytes_per_row=BYTES_PER_CHUNK_ROW,
                at_least=MIN_CHUNK_ROWS,
                stage="reading screen events",
            )
            need = rows * BYTES_PER_CHUNK_ROW + text
            memory.require(need, "reading screen events")
            adapter = _SelectedScreenAdapter(
                [path],
                self._count_file,
                study_id=self.study_id,
                passive_root=self.folder.parent,
            )
            reader = EpisodeReader(adapter, self.episodes)
            for chunk in reader.iter_stream(
                "screen", episode_id=episode_id, chunksize=rows
            ):
                # Copies: a view would keep the whole chunk.
                times.append(chunk["timestamp_ms"].to_numpy("int64", copy=True))
                events.append(chunk["event"].to_numpy(object, copy=True))
                del chunk
                memory.require(need, "reading screen events")
        self._require_unchanged(selection)
        # The joined columns, and the table made of them.
        n_events = sum(map(len, times))
        memory.require(2 * n_events * _BYTES_PER_EVENT, "joining screen events")
        return _event_table(times, events)

    def _count_file(self) -> None:
        self.n_files_opened += 1
