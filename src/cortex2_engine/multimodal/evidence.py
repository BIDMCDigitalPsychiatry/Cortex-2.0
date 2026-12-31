"""What a source recorded, in the form that joint figures need.

The saved tables of a sensor hold how much time was supported, not which. Two
sensors can be compared only by which, so one pass over a source keeps:

* the supported time as merged runs (``support_runs``), for sensors that have any;
* how many admitted observations fell into each window, bin and local clock hour
  (``counts``), and how many lay outside the declared time of the source;
* how many of them are in no supported pair (``alone``). Without any, all lie on the
  runs, which can show that two recordings never met;
* for light, how many readings fell into time that GPS, the accelerometer or both
  support, and into time in which these can have recorded at all (``SensorWindow.reach``).

Rows are read, checked and admitted by the sensor's own functions, with the sensor's
own rule for the time between two readings. Nothing is decided anew here, and
``sensors.check_against`` holds the totals against those of the sensor's own run. No
reading, coordinate or single time leaves this module.

The runs do not depend on the windows, so other windows need them no second time.
The counts do, and are saved on their own; so are those that depend on the other
sensors.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.pipeline import preprocess
from cortex2_engine.accelerometer.study import episode as acc_pipeline
from cortex2_engine.accelerometer.study.blocks import HOUR_MS, check_block
from cortex2_engine.accelerometer.study.common import tally_block
from cortex2_engine.accelerometer.study.ingest import block_frame
from cortex2_engine.adapters import mindlamp_ambient_light as light_adapter
from cortex2_engine.features import gps_windows
from cortex2_engine.io.checkpoints import StageKeys, stage_code_digest
from cortex2_engine.io.products import digest
from cortex2_engine.io.source_files import (
    RawReadNotAllowed,
    SourceReadError,
    can_hold_rows,
    owned_chunks,
)
from cortex2_engine.multimodal.config import ACC, GPS, LIGHT
from cortex2_engine.multimodal.provenance import Recording
from cortex2_engine.multimodal.tables import CODE_VERSION, SCHEMA_VERSION, table_of
from cortex2_engine.quality import ambient_light_ingest as light_ingest
from cortex2_engine.quality import ambient_light_pipeline as light_pipeline
from cortex2_engine.quality import gps_pipeline, gps_quality
from cortex2_engine.quality.ambient_light_preprocessing import (
    FileBounds,
    LightPreprocessor,
    ReadingOrder,
)
from cortex2_engine.quality.ambient_light_segments import light_policy
from cortex2_engine.quality.source_availability import resolve_source_boundary
from cortex2_engine.windows.interval_sets import (
    EMPTY,
    BinRule,
    SupportRuns,
    contains,
    intersect,
    interval_set,
    length,
)
from cortex2_engine.windows.local_time import DAY_MS

EVIDENCE_VERSION = "2.0"
#: Kinds of a count of light readings in the time of other sensors: supported time,
#: and all time in which they can have recorded. ``in_support`` is that of both.
IN_SUPPORT = {
    (GPS,): "in_gps_support",
    (ACC,): "in_accelerometer_support",
    (GPS, ACC): "in_support",
}
IN_REACH = {
    (GPS,): "in_gps_reach",
    (ACC,): "in_accelerometer_reach",
    (GPS, ACC): "in_reach",
}
_OF_OTHERS = (*IN_SUPPORT.values(), *IN_REACH.values())
#: Source states in which nothing is known of any time.
NOTHING_KNOWN = ("source_unreadable", "no_source_file", "source_empty", "failed")
#: Bounds that no recording reaches, for a declaration that is open on one side.
_EDGE = 2**61


@cache
def evidence_code() -> dict[str, str]:
    """Content hashes of the code behind the evidence of each sensor."""
    here = Path(__file__).resolve().parent
    own = stage_code_digest(
        [
            here / "evidence.py",
            here / "provenance.py",
            here.parent / "io" / "recordings.py",
            here.parent / "windows" / "interval_sets.py",
            here.parent / "windows" / "intervals.py",
        ]
    )
    acc, light, gps = (
        m.stage_code() for m in (acc_pipeline, light_pipeline, gps_pipeline)
    )
    return {
        ACC: digest([own, acc["ingest"], acc["quality"]]),
        LIGHT: digest([own, light["readings"]]),
        GPS: digest([own, gps["evidence"]]),
        "schema": stage_code_digest(
            [here / "tables.py", here.parent / "io" / "checkpoints.py"]
        ),
    }


# What to count ------------------------------------------------------------------------


@dataclass(frozen=True)
class AskedWindow:
    """A window with the time it asks for and its bins of every width."""

    key: str
    members: np.ndarray
    bins: tuple[BinRule, ...]


@dataclass(frozen=True)
class Asked:
    """What one pass counts.

    Attributes:
        windows: The windows that the source is linked to.
        hours: Local clock hours, sorted and disjoint: rows of start and end.
        others: Window -> kind of :data:`IN_SUPPORT` and :data:`IN_REACH` -> that
            time; for light only, None when it is not asked for or not known.
    """

    windows: tuple[AskedWindow, ...]
    hours: np.ndarray
    others: dict[str, dict[str, np.ndarray]] | None = None

    def fingerprint(self) -> str:
        """The exact members, bins and hours. The time in ``others`` is apart."""
        return digest(
            [
                [
                    [w.key, w.members.tolist(), [[b.width, b.origin] for b in w.bins]]
                    for w in self.windows
                ],
                self.hours.tolist(),
            ]
        )

    def fingerprint_of_others(self) -> str:
        """The exact members with the time of the other sensors."""
        return digest(
            [
                [
                    w.key,
                    w.members.tolist(),
                    [[k, t.tolist()] for k, t in sorted(self.others[w.key].items())],
                ]
                for w in self.windows
            ]
        )


class Counter:
    """Counts the admitted observations of one device as they pass.

    It takes what an ``IntervalTally`` takes, so the sensors' own functions can feed
    it. What it keeps grows with the bins that hold an observation.
    """

    def __init__(self, asked: Asked, declared: tuple[int, int]):
        self.asked, self.declared = asked, declared
        self.support = SupportRuns()
        self.n = 0
        self._found: dict[tuple, int] = {}
        self._hours = np.zeros(len(asked.hours), dtype=np.int64)

    @property
    def kept_bytes(self) -> int:
        return 200 * len(self._found) + self._hours.nbytes

    def cut(self) -> None:
        self.support.cut()

    def restart(self) -> None:
        self.support.restart()

    def _add(self, kind: str, key: str, width: int, number: int, n: int) -> None:
        name = (kind, key, width, number)
        self._found[name] = self._found.get(name, 0) + n

    def _add_alone(self, times: np.ndarray) -> None:
        for window in self.asked.windows if len(times) else ():
            n = int(contains(window.members, times).sum())
            if n:
                self._add("alone", window.key, 0, 0, n)

    def add(self, times: np.ndarray, keys: np.ndarray, policy) -> None:
        """Takes the next observations in order of time."""
        if policy.credits_time:
            self._add_alone(self.support.add(times, keys, policy))
        if not len(times):
            return
        times = np.asarray(times, dtype=np.int64)
        self.n += len(times)
        for window in self.asked.windows:
            a = np.searchsorted(times, window.members[0, 0], "left")
            b = np.searchsorted(times, window.members[-1, 1], "left")
            own = times[a:b]
            own = own[contains(window.members, own)]
            if not len(own):
                continue
            self._add("window", window.key, 0, 0, len(own))
            low, high = self.declared
            n_outside = int(((own < low) | (own >= high)).sum())
            if n_outside:
                self._add("outside_declared", window.key, 0, 0, n_outside)
            for rule in window.bins:
                numbers, n = np.unique(rule.number(own), return_counts=True)
                for number, count in zip(numbers.tolist(), n.tolist(), strict=True):
                    self._add("bin", window.key, rule.width, number, count)
            if self.asked.others is not None:
                for kind, time in self.asked.others[window.key].items():
                    n_inside = int(contains(time, own).sum())
                    if n_inside:
                        self._add(kind, window.key, 0, 0, n_inside)
        if len(self._hours):
            place = np.searchsorted(self.asked.hours[:, 0], times, "right") - 1
            inside = place >= 0
            inside[inside] = times[inside] < self.asked.hours[place[inside], 1]
            np.add.at(self._hours, place[inside], 1)

    def rows(self) -> list[dict[str, Any]]:
        """The counts above zero, when no more observations will come."""
        self._add_alone(self.support.finish())
        out = [
            {"kind": kind, "window_key": key, "bin_ms": width, "number": number, "n": n}
            for (kind, key, width, number), n in sorted(self._found.items())
        ]
        for place in np.flatnonzero(self._hours).tolist():
            out.append(
                {
                    "kind": "hour",
                    "window_key": None,
                    "bin_ms": 0,
                    "number": int(self.asked.hours[place, 0]),
                    "n": int(self._hours[place]),
                }
            )
        return out


# One pass over a source ---------------------------------------------------------------

NewCounter = Callable[[], Counter]


def _acc_blocks(part, units, episode, profile, memory) -> Iterator[tuple]:
    """The blocks of one device as ``accelerometer/study/blocks.py`` forms them.

    The three policies are those of ``process_partition``; the totals are compared
    with that function's afterwards, so a difference stops the run.
    """
    lo, hi = episode
    signal, limits = profile.signal, profile.computation
    keys = part.keys()
    if signal.block_policy != "historical_utc_day":
        plan = [(0, (lo, hi))]
        if signal.block_policy == "utc_day":
            plan = [(d, (max(lo, d * DAY_MS), min(hi, (d + 1) * DAY_MS))) for d in keys]
        for key, window in plan:
            if key not in keys:
                continue
            n_rows = part.rows_of(key)
            check_block(memory, limits, n_rows, window[1] - window[0], 1)
            declared = profile.ingestion.use_declared_columns
            yield block_frame(part.take(key), units, declared=declared), window
        return
    for day in keys:
        check_block(memory, limits, part.rows_of(day), DAY_MS, 1, limit_rows=False)
        raw = pd.DataFrame(part.take(day)[:, :4], columns=["timestamp_ms", *"xyz"])
        raw["timestamp_ms"] = raw["timestamp_ms"].astype("int64")
        raw = raw.drop_duplicates().sort_values(
            "timestamp_ms", kind="stable", ignore_index=True
        )
        raw["unit"] = "unknown"
        size = signal.historical_max_block_rows
        width = HOUR_MS * max(1, 24 // int(np.ceil(len(raw) / size)))
        for _, piece in raw.groupby(raw["timestamp_ms"] // width, sort=False):
            if len(piece) >= 2 and piece["timestamp_ms"].nunique() >= 2:
                check_block(memory, limits, len(piece), DAY_MS, 1)
                yield piece.reset_index(drop=True), None


def _read_acc(run, episode_id: str, lo: int, hi: int, new: NewCounter):
    runner, profile = run.runner, run.study.profile
    rows, reading = runner._read(episode_id, lo, hi, 1)
    counters = {}
    for device in sorted(rows.partitions):
        part = rows.partitions.pop(device)
        counters[device] = counter = new()
        for frame, window in _acc_blocks(
            part, rows.units, (lo, hi), profile, run.memory
        ):
            pre = preprocess(
                frame,
                profile.signal.preprocess_config(),
                window=window,
                device_metadata=profile.signal.device_metadata,
            )
            tally_block(counter, pre)
            del pre, frame
            run.memory.check("counting accelerometer readings")
    return counters, reading["n_files_failed_on_read"]


def _read_gps(run, episode_id: str, lo: int, hi: int, new: NewCounter):
    runner, config = run.runner, run.settings
    starts = np.arange(lo // DAY_MS, -(-hi // DAY_MS), dtype=np.int64) * DAY_MS
    waiting, reading = runner._read(
        episode_id, pd.DataFrame({"start_ms": starts}), _older(run, episode_id)
    )
    policy = gps_quality.interval_policy(config.support.max_gap_ms)
    counter = new()
    for start in sorted(waiting):
        parts = waiting.pop(start)
        n = sum(p.shape[1] for p in parts)
        run.memory.require(n * gps_pipeline.BYTES_PER_DAY_FIX, "counting fixes")
        _, used, _ = gps_windows._admit(runner._fixes(parts), config)
        times = used["timestamp"].to_numpy(np.int64)
        # The GPS rule joins no two fixes of different UTC days.
        counter.restart()
        counter.add(times, np.zeros(len(times), dtype=np.int8), policy)
    # GPS exports name no device: the source is all there is to tell apart.
    found = {"source": counter} if counter.n else {}
    return found, reading["n_files_failed_on_read"]


def _older(run, episode_id: str) -> bool:
    """Whether the order of fixes of one time can change which times are used.

    Without quality control every time with coordinates is used, whichever of its
    fixes comes first. Then no order has to be repeated.
    """
    if not run.settings.fixes.quality_control:
        return False
    episode = run.reader.episode(episode_id)
    records = run.adapter.source_records(str(episode["source_participant_id"]))
    lo, hi = int(episode["start_ms"]), int(episode["end_ms"])
    used = [r for r in records.to_dict("records") if can_hold_rows(r, lo, hi)]
    return run.runner._in_older_order([r["source_file"] for r in used])


class _LightTimes:
    """Stands where the light workflow adds up its segments."""

    def __init__(self, counter: Counter, policy):
        self.counter, self.policy = counter, policy

    @property
    def kept_bytes(self) -> int:
        return self.counter.kept_bytes

    def add(self, readings, rejected) -> None:
        keys = np.zeros(len(readings.times), dtype=np.int8)
        self.counter.add(readings.times, keys, self.policy)


class _LightPass(light_ingest.LightPass):
    """The light workflow's own pass, with counts in place of segment sums."""

    def __init__(self, config, memory, new: NewCounter):
        super().__init__(np.empty(0, dtype=np.int64), config, memory)
        # The point rule: no two light readings support the time between them.
        gap = round(config.observation_time.bout_gap_s * 1000)
        self._policy = light_policy(gap)
        self._new = new

    def device(self, key: tuple, declared: str | None):
        if key not in self.devices:
            self.devices[key] = light_ingest._Device(
                LightPreprocessor(
                    max_waiting_rows=self.config.computation.max_buffered_rows
                ),
                _LightTimes(self._new(), self._policy),
                None,
                declared,
            )
        return self.devices[key]

    def counters(self) -> dict[str, Counter]:
        """The counts by device, under the names of the light workflow."""
        for device in self.devices.values():
            device.take(device.work.finish())
        unnamed = {
            key[1]: d.first_ms or 0
            for key, d in self.devices.items()
            if d.declared is None
        }
        names = light_ingest.name_unidentified(unnamed)
        return {
            names[key[1]] if d.declared is None else d.declared: d.sums.counter
            for key, d in self.devices.items()
        }


def _read_light(run, episode_id: str, lo: int, hi: int, new: NewCounter):
    config, memory = run.settings, run.memory
    source = str(run.reader.episode(episode_id)["source_participant_id"])
    records = run.adapter.source_records(source)
    used = records[[can_hold_rows(r, lo, hi) for r in records.to_dict("records")]]
    limit = config.computation.chunk_rows
    size = light_adapter.BYTES_PER_CHUNK_ROW
    rows = memory.rows_that_fit(
        limit,
        bytes_per_row=size,
        at_least=min(light_adapter.MIN_CHUNK_ROWS, limit),
        stage="reading source rows",
    )
    found = _LightPass(config, memory, new)
    order = ReadingOrder(FileBounds.from_records(used))
    stream = owned_chunks(
        run.runner.reader,
        LIGHT,
        episode_id,
        chunk_rows=rows,
        memory=memory,
        bytes_per_row=size,
    )
    with closing(stream):
        for chunk in stream:
            found.add(chunk, order.safe_until(chunk))
            del chunk
    audit = run.adapter.last_audit
    audit.check()
    n_failed = sum(
        f["read_state"] == "unreadable" and f["file_state"] == "readable"
        for f in audit.files
    )
    return found.counters(), n_failed


_READ = {ACC: _read_acc, GPS: _read_gps, LIGHT: _read_light}


# Evidence of one source ---------------------------------------------------------------


@dataclass
class Evidence:
    """What is known of one source in the time it is linked for.

    Attributes:
        link: The link, a row of the plan.
        state: ``readable``, ``partly_readable``, or one of :data:`NOTHING_KNOWN`.
        declared: Declared bounds; None where nothing is declared.
        runs: Device -> supported time. No entry: the device supports none.
        totals: Device -> observations and supported time over the whole link.
        counts: ``counts`` rows of all devices.
        stages: Which stage was ``computed`` or ``reused``.
        error: What failed, or None.
        recording: Rows of the table ``recordings``: what all of this rests on.
    """

    link: Any
    state: str
    declared: tuple[int | None, int | None] = (None, None)
    runs: dict[str, np.ndarray] = field(default_factory=dict)
    totals: dict[str, dict[str, int]] = field(default_factory=dict)
    counts: pd.DataFrame | None = None
    stages: dict[str, str] = field(default_factory=dict)
    error: BaseException | None = None
    recording: list[dict[str, Any]] = field(default_factory=list)

    @property
    def was_read(self) -> bool:
        return self.state not in NOTHING_KNOWN

    @property
    def linked(self) -> np.ndarray:
        return interval_set([self.link.start_ms], [self.link.end_ms])

    @property
    def known(self) -> np.ndarray:
        """Time in which no observation means that none was recorded.

        A file that could not be read may hold any time, so then there is none.
        """
        if self.state != "readable":
            return EMPTY
        low, high = _closed(self.declared)
        return intersect(self.linked, interval_set([low], [high]))


def _closed(declared) -> tuple[int, int]:
    low, high = declared
    return (-_EDGE if low is None else int(low), _EDGE if high is None else int(high))


def failed_evidence(link, error: BaseException) -> Evidence:
    return Evidence(link, "failed", error=error)


def _own_files(records: pd.DataFrame) -> pd.DataFrame:
    """The inventory without files that are no recording of the sensor."""
    return records[records["file_state"] != "derived_non_axis"]


def _settings(stream: str, run, episode_id: str) -> dict[str, Any]:
    """The settings that decide what is read, admitted and supported."""
    if stream == ACC:
        p = run.study.profile
        return {
            "signal": p.signal.model_dump(),
            "ingestion": p.ingestion.model_dump(exclude={"chunk_rows"}),
        }
    own = run.settings
    if stream == LIGHT:
        return {"ingestion": own.ingestion.model_dump()}
    return {
        "ingestion": own.ingestion.model_dump(),
        "fixes": own.fixes.model_dump(),
        "support": own.support.model_dump(),
        "order": run.runner._order_rule(_older(run, episode_id)),
    }


def read_evidence(
    stream: str, run, link, asked: Asked, store, recording: Recording
) -> Evidence:
    """The evidence of one link, saved or from one pass over the source.

    Args:
        stream: The sensor.
        run: The sensor's own study run, with its reader, settings and guard.
        link: A row of ``AnalysisPlan.links``.
        asked: What to count.
        store: Where the evidence is kept.
        recording: The content that it must rest on. Evidence that was saved is used
            only where that says so.

    Raises:
        InventoryError: The inventory cannot be used for the source.
        RawReadNotAllowed: Rows are needed and this run may not read.
        SourceReadError, OSError: A file cannot be read, and the sensor's settings do
            not let the run go on without it. Or the source gave other rows than before.
    """
    episode_id, source_id = str(link.episode_id), str(link.source_participant_id)
    lo, hi = int(link.start_ms), int(link.end_ms)
    records = run.adapter.source_records(source_id)
    n_missing = run.missing.get(source_id, 0) if stream == GPS else 0
    if n_missing and run.adapter.unreadable_files == "fail":
        raise SourceReadError(f"{n_missing} files that the inventory names are gone.")
    run.adapter.check_listed(records)
    files = recording.files
    intervals = run.runner.inputs.intervals_of(episode_id)
    declared = (None, None)
    if intervals is not None:
        found = resolve_source_boundary(intervals, episode_id=episode_id, stream=stream)
        declared = (found["source_start_ms"], found["source_end_ms"])

    keys = {
        "study_id": str(link.study_id),
        "participant_id": str(link.participant_id),
        "episode_id": episode_id,
    }
    code = evidence_code()

    def dependencies() -> dict[str, dict]:
        stage_keys = StageKeys(
            {
                "multimodal": [CODE_VERSION, SCHEMA_VERSION, EVIDENCE_VERSION],
                "schema": code["schema"],
                "stream": stream,
                "identity": digest([keys, source_id, lo, hi]),
                "input": files,
                "recording": recording.id,
                "settings": _settings(stream, run, episode_id),
            },
            code,
        )
        support = stage_keys.record("support", stream)
        out = {
            "support": support,
            "counts": stage_keys.record(
                "counts",
                stream,
                support=digest(support),
                asked=asked.fingerprint(),
                declared=list(declared),
            ),
        }
        if asked.others is not None:
            # Apart, so that a change of the other sensors leaves the light counts.
            out["in_support"] = stage_keys.record(
                "in_support",
                stream,
                support=digest(support),
                others=asked.fingerprint_of_others(),
            )
        return out

    names = ["support", "counts", *(["in_support"] if asked.others is not None else [])]
    unit = digest([keys, source_id, stream])

    saved: dict[str, dict[str, pd.DataFrame] | None] = dict.fromkeys(names)
    if recording.is_saved:
        for name, key in dependencies().items():
            saved[name] = store.load(
                f"{stream}.{name}", unit, key, identity=keys, memory=run.memory
            )
    stages = {n: "computed" if s is None else "reused" for n, s in saved.items()}
    n_failed = 0
    if None in saved.values():
        counters: dict[str, Counter] = {}
        if files:
            if not run.adapter.allow_reads:
                raise RawReadNotAllowed(
                    "Joint evidence needs source rows, and this run may not read. Run "
                    "the study once without reuse_only."
                )
            counters, n_failed = _READ[stream](
                run, episode_id, lo, hi, lambda: Counter(asked, _closed(declared))
            )
            recording.take()
        fresh = _tables(keys, counters)
        for name, key in dependencies().items():
            if saved[name] is None:
                saved[name] = fresh[name]
                # A file that failed may be readable later under the same key.
                if not n_failed:
                    store.save(
                        f"{stream}.{name}",
                        unit,
                        key,
                        fresh[name],
                        run_id=digest(key),
                        identity=keys,
                        memory=run.memory,
                    )
    parts = [saved[n]["counts"] for n in names if n != "support"]
    counts = pd.concat([p for p in parts if len(p)] or parts[:1], ignore_index=True)
    runs = saved["support"]["support_runs"]
    totals = saved["support"]["device_totals"]
    return Evidence(
        link,
        gps_quality.source_state(_own_files(records), n_missing, n_failed),
        declared,
        {
            str(device): own[["start_ms", "end_ms"]].to_numpy(np.int64)
            for device, own in runs.groupby("device_id", observed=True)
        },
        {
            str(t.device_id): {
                "n_observations": int(t.n_observations),
                "supported_ms": int(t.supported_ms),
            }
            for t in totals.itertuples()
        },
        counts.astype({"kind": object, "window_key": object, "device_id": object}),
        stages,
        recording=recording.rows(),
    )


def _tables(keys: dict[str, str], counters: dict[str, Counter]) -> dict[str, dict]:
    runs, totals, counts = [], [], []
    for device, counter in sorted(counters.items()):
        own = {**keys, "device_id": device}
        found = counter.support.runs()
        runs += [{**own, "start_ms": a, "end_ms": b} for a, b in found.tolist()]
        totals.append(
            {**own, "n_observations": counter.n, "supported_ms": length(found)}
        )
        counts += [{**own, **row} for row in counter.rows()]
    return {
        "support": {
            "support_runs": table_of(runs, "support_runs"),
            "device_totals": table_of(totals, "device_totals"),
        },
        "counts": {
            "counts": table_of(
                [c for c in counts if c["kind"] not in _OF_OTHERS], "counts"
            )
        },
        "in_support": {
            "counts": table_of([c for c in counts if c["kind"] in _OF_OTHERS], "counts")
        },
    }
