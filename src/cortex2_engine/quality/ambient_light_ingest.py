"""The one raw pass over an episode's light readings.

Rows come through the shared reader (``io/source_files.owned_chunks``) in bounded
chunks and go to one preprocessor per device. What leaves this module are sums
by segment, bouts, runs and counts; no reading is kept or written.

Devices are separated by the exact id of the export, by the rules of
``accelerometer/study/continuity.py``. A file whose rows name no device is a
source of its own, unless the study states that all such files come from one
phone. Readings of two sources are never compared, so a repeat or a conflict is
only ever found within one.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.study.continuity import (
    UNIDENTIFIED_PREFIX,
    UNKNOWN_DEVICE,
    check_id,
    is_missing_id,
)
from cortex2_engine.adapters.mindlamp_ambient_light import (
    BYTES_PER_CHUNK_ROW,
    MIN_CHUNK_ROWS,
    STREAM,
)
from cortex2_engine.execution.memory import MemoryGuard
from cortex2_engine.io.source_files import owned_chunks, reconcile
from cortex2_engine.quality.ambient_light_config import AmbientLightConfig
from cortex2_engine.quality.ambient_light_context import ScreenCounts
from cortex2_engine.quality.ambient_light_preprocessing import (
    BYTES_PER_WAITING_ROW,
    FileBounds,
    LightPreprocessor,
    ReadingOrder,
)
from cortex2_engine.quality.ambient_light_segments import SUMS, SegmentAccumulator

NO_DEVICE = "none"


def name_unidentified(first_ms: dict[int, int]) -> dict[int, str]:
    """Names the files without a device id, numbered in time order.

    The same names as for the accelerometer: the only such file of an episode is
    ``unknown``.
    """
    order = sorted(first_ms, key=lambda index: (first_ms[index], index))
    if len(order) == 1:
        return {order[0]: UNKNOWN_DEVICE}
    return {index: f"{UNIDENTIFIED_PREFIX}{i + 1}" for i, index in enumerate(order)}


#: Key of all rows without an id under ``unidentified_files: one_device``.
_ONE = -1
#: Tables of the raw pass, one part per device.
DEVICE_TABLES = (
    "segments",
    "bouts",
    "zero_runs",
    "interval_counts",
    "repeat_runs",
    "concentration",
    "boundaries",
    "devices",
    "timing",
    "timing_class",
)


def device_bytes(n_segments: int, config: AmbientLightConfig) -> int:
    """Memory of one device's sums, before any reading."""
    rules = config.observation_time
    columns = len(SUMS) + len(rules.interval_edges_s) + 8
    # Twice: the sums, and the table made of them.
    return 16 * n_segments * columns + 8 * round(rules.bout_gap_s * 1000)


@dataclass
class _Device:
    work: LightPreprocessor
    sums: SegmentAccumulator
    screen: ScreenCounts | None
    declared: str | None
    n_files: set = field(default_factory=set)
    placements: set = field(default_factory=set)
    first_ms: int | None = None

    def take(self, batch) -> None:
        readings, rejected = batch
        self.sums.add(readings, rejected)
        if self.screen is not None:
            self.screen.add(readings)


class LightPass:
    """Collects everything one raw pass keeps, for all devices of an episode.

    Args:
        edges: Segment edges (``ambient_light_segments.segment_edges``).
        config: Light settings.
        memory: Guard of the run.
        screen_states: Known screen states, to count readings by; None for none.
    """

    def __init__(self, edges, config: AmbientLightConfig, memory, screen_states=None):
        self.edges = np.asarray(edges, dtype="int64")
        self.config, self.memory = config, memory
        self.screen_states = screen_states
        self.devices: dict[tuple, _Device] = {}
        self.n_rows_without_device = 0
        self.peak_waiting_rows = 0

    def device(self, key: tuple, declared: str | None) -> _Device:
        if key not in self.devices:
            rules = self.config.observation_time
            self.memory.require(
                device_bytes(len(self.edges), self.config), "adding a light device"
            )
            self.devices[key] = _Device(
                LightPreprocessor(
                    max_waiting_rows=self.config.computation.max_buffered_rows
                ),
                SegmentAccumulator(
                    self.edges,
                    bout_gap_ms=round(rules.bout_gap_s * 1000),
                    interval_edges_s=rules.interval_edges_s,
                    boundary_lux=self.config.measurement.candidate_boundary_lux,
                ),
                None
                if self.screen_states is None
                else ScreenCounts(self.edges, self.screen_states),
                declared,
            )
        return self.devices[key]

    def add(self, chunk: pd.DataFrame, until: float) -> None:
        """Takes one chunk of one file and settles what no later row can touch."""
        place = int(chunk["file_index"].iloc[-1])
        one = self.config.ingestion.unidentified_files == "one_device"
        if "device_id" in chunk:
            codes, words = pd.factorize(chunk["device_id"].astype(object))
        else:
            codes, words = np.full(len(chunk), -1), []
        missing = [i for i, word in enumerate(words) if is_missing_id(word)]
        codes = np.where(np.isin(codes, missing), -1, codes)
        self.n_rows_without_device += int((codes < 0).sum())
        seen = set()
        for code in np.unique(codes).tolist():
            if code < 0:
                key, declared = ("file", _ONE if one else place), None
            else:
                declared = str(words[code])
                check_id(declared)
                key = ("id", declared)
            rows = chunk if (codes == code).all() else chunk[codes == code]
            device = self.device(key, declared)
            device.n_files.add(place)
            if "sensor_placement" in rows:
                found = rows["sensor_placement"].dropna().astype(str).str.strip()
                device.placements |= set(found.unique()) - {""}
            first = int(rows["timestamp_ms"].min())
            if device.first_ms is None or first < device.first_ms:
                device.first_ms = first
            device.take(device.work.add(rows, until))
            seen.add(key)
        nothing = chunk.iloc[:0]
        for key, device in self.devices.items():
            if key not in seen:
                device.take(device.work.add(nothing, until))
        self._check_buffers()

    def _check_buffers(self) -> None:
        waiting = sum(d.work.n_waiting for d in self.devices.values())
        self.peak_waiting_rows = max(self.peak_waiting_rows, waiting)
        limit = self.config.computation.max_buffered_rows
        if waiting > limit:
            raise MemoryError(
                f"{waiting:,} rows of several devices are waiting for overlapping "
                "files. Raise computation.max_buffered_rows."
            )
        self.memory.require(
            waiting * BYTES_PER_WAITING_ROW
            + sum(d.sums.kept_bytes for d in self.devices.values()),
            "holding light readings",
        )

    def finish(self, keys: dict[str, str]) -> dict[str, pd.DataFrame]:
        """Settles the rest and returns the tables of all devices."""
        for device in self.devices.values():
            device.take(device.work.finish())
            self.memory.check("settling light readings")
        unnamed = {
            key[1]: d.first_ms or 0
            for key, d in self.devices.items()
            if d.declared is None
        }
        names = name_unidentified(unnamed)
        one = self.config.ingestion.unidentified_files == "one_device"
        parts: dict[str, list] = {name: [] for name in DEVICE_TABLES}
        if self.screen_states is not None:
            parts["context_segments"] = []
        named = []
        for key, device in self.devices.items():
            if device.declared is not None:
                named.append((device.declared, "declared", device))
                continue
            state = "stated_one_device" if one else "unknown"
            if not one and len(self.devices) > 1:
                state = "unknown_isolated"
            named.append((names[key[1]], state, device))
        for name, state, device in sorted(named, key=lambda d: d[0]):
            self.memory.require(
                device_bytes(len(self.edges), self.config) + device.sums.kept_bytes,
                "making the tables of a light device",
            )
            for table, part in _tables_of(device, state).items():
                parts[table].append(part.assign(**keys, device_id=name))
        return {
            name: pd.concat(found, ignore_index=True) for name, found in parts.items()
        }


def _tables_of(device: _Device, state: str) -> dict[str, pd.DataFrame]:
    counts = device.work.counts
    reconcile(
        counts["rows_in_episode"],
        [counts[c] for c in ("n_valid", "n_invalid", "n_repeats", "n_conflicts")],
        "Some light rows are not accounted for.",
    )
    tables = device.sums.tables()
    held = tables["segments"].loc[tables["segments"]["n_valid"] > 0]
    tables["interval_counts"] = tables.pop("intervals")
    tables["devices"] = pd.DataFrame(
        [
            {
                "device_state": state,
                "n_files_delivering": len(device.n_files),
                "sensor_placements": "+".join(sorted(device.placements)) or None,
                **counts,
                "first_reading_ms": int(held["first_ms"].iloc[0])
                if len(held)
                else None,
                "last_reading_ms": int(held["last_ms"].iloc[-1]) if len(held) else None,
            }
        ]
    )
    tables["timing"] = pd.DataFrame(
        [
            {
                **device.sums.tally.summary(),
                "n_exact_repeats": counts["n_repeats"],
                "n_conflicts": counts["n_conflicts"],
            }
        ]
    )
    tables["timing_class"] = pd.DataFrame(device.sums.tally.classes())
    if device.screen is not None:
        tables["context_segments"] = device.screen.table()
    return tables


def empty_pass(
    edges, config, memory, keys, *, device_id: str, screen_states=None
) -> dict[str, pd.DataFrame]:
    """The tables of a source without a row in the episode.

    ``unknown``: the source was read and has nothing. ``none``: nothing is known
    about a source, so there is no device and no timing either.
    """
    run = LightPass(edges, config, memory, screen_states)
    run.device(("file", 0), None)
    tables = run.finish(keys)
    for table in tables.values():
        table["device_id"] = device_id
    if device_id == NO_DEVICE:
        for name in ("devices", "timing", "timing_class"):
            tables[name] = tables[name].iloc[:0]
    else:
        tables["devices"]["device_state"] = UNKNOWN_DEVICE
    return tables


def read_light(
    reader,
    episode_id: str,
    used: pd.DataFrame,
    edges,
    config: AmbientLightConfig,
    memory: MemoryGuard,
    keys: dict[str, str],
    *,
    screen_states=None,
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Reads an episode's rows once.

    Args:
        reader: ``EpisodeReader`` over an ``AmbientLightExportAdapter``.
        used: Manifest rows of the files that can hold rows, in read order.
        edges, config, memory, screen_states: See :class:`LightPass`.
        keys: Study, participant and episode, written into every table.

    Returns:
        The tables, empty when no row was delivered, and what became of the
        rows (``reading`` table without its keys).
    """
    rows = memory.rows_that_fit(
        config.computation.chunk_rows,
        bytes_per_row=BYTES_PER_CHUNK_ROW,
        at_least=min(MIN_CHUNK_ROWS, config.computation.chunk_rows),
        stage="reading source rows",
    )
    run = LightPass(edges, config, memory, screen_states)
    order = ReadingOrder(FileBounds.from_records(used))
    stream = owned_chunks(
        reader,
        STREAM,
        episode_id,
        chunk_rows=rows,
        memory=memory,
        bytes_per_row=BYTES_PER_CHUNK_ROW,
    )
    with closing(stream):
        for chunk in stream:
            run.add(chunk, order.safe_until(chunk))
            del chunk
    audit = reader.adapter.last_audit
    audit.check()
    taken = sum(d.work.counts["rows_in_episode"] for d in run.devices.values())
    reconcile(audit.rows.rows_yielded, [taken], "Some light rows went to no device.")
    reading = {
        "n_files_in_episode": sum(f["read_state"] == "read" for f in audit.files),
        "n_files_failed_on_read": sum(
            f["read_state"] == "unreadable" and f["file_state"] == "readable"
            for f in audit.files
        ),
        "rows_read": audit.rows.rows_read,
        "rows_without_time": audit.rows.rows_without_time,
        "rows_outside_episode": audit.rows.rows_outside_interval,
        "rows_delivered": audit.rows.rows_yielded,
        "n_devices": len(run.devices),
        "n_rows_without_device": run.n_rows_without_device,
    }
    return (run.finish(keys) if run.devices else {}), reading
