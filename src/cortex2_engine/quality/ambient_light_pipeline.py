"""Runs the ambient light stages for one episode.

Stages, each saved on its own and reused while nothing it depends on changed:

    readings     raw rows -> sums by segment, bouts, runs, counts, by device
    context      raw rows and screen events -> readings by screen state
    windows      segments -> quality measures by window
    eligibility  windows -> usable hours, eligible windows, reasons

Raw data are read once per episode for the first two, and not at all when only
later settings change. A saved stage without an edge that a new window needs is
computed again, or refused where the run may not read.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.adapters.mindlamp_ambient_light import PLATFORM, STREAM
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.execution.memory import (
    MemoryBudgetError,
    MemoryGuard,
    MemoryMeasurementError,
    PeakSampler,
    memory_limit_bytes,
)
from cortex2_engine.io import study_inputs as shared_inputs
from cortex2_engine.io.checkpoints import StageKeys, stage_code_digest, words_of
from cortex2_engine.io.products import digest
from cortex2_engine.io.source_files import (
    RawReadNotAllowed,
    can_hold_rows,
    input_files,
)
from cortex2_engine.io.study_inputs import StudyInputs
from cortex2_engine.io.study_tables import STUDY_INPUT_VERSION
from cortex2_engine.quality import ambient_light_quality as quality_stage
from cortex2_engine.quality.ambient_light_config import AmbientLightConfig
from cortex2_engine.quality.ambient_light_context import (
    known_states,
    summarize_context,
)
from cortex2_engine.quality.ambient_light_eligibility import (
    eligibility_table,
    rule_accounts,
)
from cortex2_engine.quality.ambient_light_ingest import (
    NO_DEVICE,
    empty_pass,
    read_light,
)
from cortex2_engine.quality.ambient_light_quality import EpisodeWindows
from cortex2_engine.quality.ambient_light_segments import SUMS, segment_edges
from cortex2_engine.quality.ambient_light_tables import (
    BYTES_PER_TABLE_ROW,
    CODE_VERSION,
    LightProductStore,
    conform,
    stack,
)
from cortex2_engine.quality.common_fields import declared_availability
from cortex2_engine.quality.source_availability import resolve_source_boundary

STAGES = ("readings", "context", "windows", "eligibility")
_MISSING_SOURCE = ("no_source_file", "source_unreadable")
#: Bytes per part of an hour while windows are cut into hours, copies included.
BYTES_PER_PIECE = 1_000
#: Bytes per minute of the local clock: four arrays kept, six while it is made, and
#: a second clock beside the first for whole hours.
BYTES_PER_CLOCK_MINUTE = 96
#: Bytes per row of the window tables while they are laid out, copies included.
BYTES_PER_LAYOUT_ROW = 200
#: Bytes per segment edge while edges are joined and sorted.
BYTES_PER_EDGE = 64
#: Bytes per screen state or segment while states are cut at segment edges.
BYTES_PER_STATE = 96
#: Saved tables that the windows of a device are made from.
_OF_WINDOWS = ("segments", "bouts", "zero_runs")
#: Resolutions whose windows are split into sampling interval classes.
_WITHOUT_CLASSES = ("minute", "hour", "time_of_day")


@cache
def stage_code() -> dict[str, str]:
    """Content hashes of the code behind each stage."""
    here = Path(__file__).resolve().parent
    engine = here.parent

    def light(*names: str) -> list[Path]:
        return [here / f"ambient_light_{name}.py" for name in names]

    reading = [
        *light("ingest", "preprocessing", "segments"),
        engine / "adapters" / "mindlamp_ambient_light.py",
        engine / "adapters" / "mindlamp_manifest.py",
        engine / "canonical" / "reader.py",
        engine / "accelerometer" / "study" / "continuity.py",
        engine / "io" / "read_audit.py",
        engine / "io" / "source_files.py",
        engine / "windows" / "intervals.py",
    ]
    return {
        "schema": stage_code_digest(
            [*light("tables"), engine / "io" / "checkpoints.py"]
        ),
        "readings": stage_code_digest(reading),
        "context": stage_code_digest(
            [
                *light("context"),
                here / "screen_state.py",
                engine / "adapters" / "mindlamp_screen.py",
                engine / "adapters" / "mindlamp.py",
            ]
        ),
        "windows": stage_code_digest(
            [
                *light("quality", "segments", "pipeline"),
                here / "common_fields.py",
                engine / "io" / "source_intervals.py",
                engine / "io" / "study_inputs.py",
                engine / "io" / "study_links.py",
                engine / "io" / "study_tables.py",
                engine / "windows" / "analysis_windows.py",
                engine / "windows" / "bounds.py",
                engine / "windows" / "intervals.py",
                engine / "windows" / "local_time.py",
                engine / "windows" / "pooling.py",
                engine / "windows" / "study_dates.py",
            ]
        ),
        "eligibility": stage_code_digest(light("eligibility", "pipeline")),
    }


def guard_for(config: AmbientLightConfig) -> MemoryGuard:
    """The guard of a run on its own, from its computation settings."""
    return MemoryGuard(memory_limit_bytes(config.computation.memory_fraction))


def link_inputs(
    episodes: pd.DataFrame, config: AmbientLightConfig, **tables
) -> StudyInputs:
    """Links the optional study tables: ``io.study_inputs.link_inputs``."""
    names = ("study_id", "all_episodes", "source_intervals", "supplied_windows")
    names += ("episode_links",)
    return shared_inputs.link_inputs(
        episodes,
        shared_inputs.clock_policy(config.time),
        shared_inputs.InputUse(
            stream=STREAM, platform=PLATFORM, workflow="ambient light"
        ),
        **{name: tables.pop(name, None) for name in names},
        **tables,
    )


def unit_of(keys: dict[str, str], source_id: str) -> str:
    """Names one episode of one person from one source, without showing it."""
    return digest({**keys, "source_participant_id": source_id, "stream": STREAM})


@dataclass
class EpisodeResult:
    """Tables and status of one episode run.

    ``links`` says whose the episode and its windows are, and ``study_inputs``
    holds the counts and settings of the study tables, without an identifier.
    """

    keys: dict[str, str]
    status: dict[str, Any]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    run_id: str | None = None
    unit: str = ""
    links: dict[str, pd.DataFrame] = field(default_factory=dict)
    study_inputs: dict[str, Any] = field(default_factory=dict)


def source_state(records: pd.DataFrame, reading: dict, n_valid: int) -> str:
    """What the source is known to hold, from the inventory and one read."""
    if reading["rows_delivered"]:
        return "observed" if n_valid else "only_unusable_observations"
    state = records["file_state"]
    if (state == "unreadable").any() or reading["n_files_failed_on_read"]:
        return "source_unreadable"
    if state.empty:
        return "no_source_file"
    if (state == "empty").all():
        return "source_empty"
    return "no_observation_in_episode"


class EpisodeRunner:
    """Runs the ambient light stages of one episode at a time.

    Args:
        reader: ``EpisodeReader`` over an ``AmbientLightExportAdapter``.
        config: Light settings.
        store: Where stages are saved, or the folder for it.
        screen: Optional ``adapters.mindlamp_screen.ScreenSource``. One
            ``select`` gives the files for the key, the reads and their count.
        supplied_windows, source_intervals, episode_links: Optional study
            tables: a DataFrame, or a CSV or Parquet file.
        all_episodes: Every episode of the study, for rows without an
            ``episode_id`` when the reader has only some.
        inputs: Tables that were already read and linked. The four above are
            then not given.
        memory: Guard of the run; one for this process and its children by
            default.

    The tables are checked and linked here, before any file is read, by the
    same shared rules as in a study run.

    Raises:
        StudyInputError: A table cannot be used.
    """

    def __init__(
        self,
        reader: EpisodeReader,
        config: AmbientLightConfig,
        store: LightProductStore | str | Path,
        *,
        screen=None,
        supplied_windows=None,
        source_intervals=None,
        episode_links=None,
        all_episodes: pd.DataFrame | None = None,
        inputs: StudyInputs | None = None,
        memory: MemoryGuard | None = None,
    ):
        self.adapter, self.config, self.screen = reader.adapter, config, screen
        if not isinstance(store, LightProductStore):
            store = LightProductStore(store)
        self.store = store
        tables = {
            "supplied_windows": supplied_windows,
            "source_intervals": source_intervals,
            "episode_links": episode_links,
            "all_episodes": all_episodes,
        }
        if inputs is None:
            inputs = link_inputs(
                reader.episodes, config, study_id=self.adapter.study_id, **tables
            )
        elif any(t is not None for t in tables.values()):
            raise ValueError("Give either linked inputs or the tables, not both.")
        self.inputs = inputs
        # A copy of the caller's reader with the validated bounds: the same
        # adapter and rows, and one meaning of an episode from here on.
        self.reader = copy.copy(reader)
        self.reader.episodes = inputs.normalized(reader.episodes)
        self.memory = memory or guard_for(config)

    # What an episode needs ---------------------------------------------------

    def _boundary(self, episode_id: str) -> tuple[int | None, int | None]:
        intervals = self.inputs.intervals_of(episode_id)
        if intervals is None:
            return None, None
        found = resolve_source_boundary(intervals, episode_id=episode_id, stream=STREAM)
        return found["source_start_ms"], found["source_end_ms"]

    def _supplied(self, episode_id: str) -> pd.DataFrame | None:
        table = self.inputs.windows
        if table is None:
            return None
        table = table[table["episode_id"].astype(str) == str(episode_id)]
        columns = ["window_id", "start_ms", "end_ms", "min_eligible_days"]
        return table[columns].reset_index(drop=True) if len(table) else None

    def layout(self, episode_id: str, first_ms: int | None = None) -> EpisodeWindows:
        """All windows of an episode. The memory is asked for first."""
        episode = self.reader.episode(episode_id)
        self.memory.require(self.layout_need(episode_id), "laying out the windows")
        return EpisodeWindows(
            episode["start_ms"],
            episode["end_ms"],
            self.config,
            first_observation_ms=first_ms,
            supplied=self._supplied(episode_id),
            source_bounds=self._boundary(episode_id),
        )

    def edges(self, layout: EpisodeWindows) -> np.ndarray:
        """The segment edges that a layout needs."""
        return segment_edges(
            layout.start_ms,
            layout.end_ms,
            self.config.time.segment_minutes,
            layout.edges(),
        )

    def layout_need(self, episode_id: str) -> int:
        """Most memory of :meth:`layout` and :meth:`edges`, before either is made."""
        episode, time = self.reader.episode(episode_id), self.config.time
        length = int(episode["end_ms"]) - int(episode["start_ms"])
        # The clock is kept to the minute and padded by whole days. A table with
        # one row per day has no more rows than the clock has days.
        days = length // 86_400_000 + 2 * max(9, (time.rolling_days or 0) + 2) + 2
        rows = days * (6 + 2 * len(time.time_of_day))
        rows += 2 * (length // 3_600_000 + 2 * days)
        if "minute" in time.resolutions:
            rows += length // 60_000 + 2
        asked = self.inputs.windows
        if asked is not None:
            rows += int((asked["episode_id"].astype(str) == str(episode_id)).sum())
        steps = length // (time.segment_minutes * 60_000) + 2
        return int(
            days * 1_440 * BYTES_PER_CLOCK_MINUTE
            + rows * BYTES_PER_LAYOUT_ROW
            + steps * BYTES_PER_EDGE
        )

    def window_need(
        self, layout: EpisodeWindows, n_devices: int, saved: dict | None = None
    ) -> int:
        """Most memory of all window and eligibility work of an episode.

        The tables that are kept, one device's copies of its saved tables, and
        the scratch space of one table. No step lists the runs, gaps or segments
        of overlapping windows, so nothing here grows with windows times runs.

        Args:
            layout: The windows.
            n_devices: Devices whose windows are described.
            saved: The saved readings, once they are known. Without them, runs
                and gaps are left out.
        """
        n_classes = len(self.config.observation_time.interval_edges_s)
        rows = pieces = longest = 0
        for name, table in layout.tables.items():
            longest = max(longest, len(table))
            # Quality, common and eligibility rows, and one per usable-hour rule.
            rows += len(table) * (4 + len(layout.time_of_day))
            if name not in _WITHOUT_CLASSES:
                rows += len(table) * n_classes
            if name != "minute":
                pieces += quality_stage.count_hour_pieces(
                    table["start_ms"], table["end_ms"], layout, name
                )
        if saved is None:
            own = len(self.edges(layout)) * 8 * (len(SUMS) + n_classes + 8)
        else:
            own = sum(
                int(saved[name].memory_usage(index=False).sum()) for name in _OF_WINDOWS
            )
        return int(
            n_devices * (rows * BYTES_PER_TABLE_ROW + pieces * BYTES_PER_PIECE)
            # A filtered copy, its reset, and gaps and one window's values.
            + 4 * own
            + quality_stage.grouped_bytes(longest)
        )

    # Keys --------------------------------------------------------------------

    def _dependencies(self, identity, files, rows: str, supplied, bounds, screen_key):
        c, code = self.config, stage_code()
        keys = StageKeys(
            {
                "light_code": CODE_VERSION,
                "schema": code["schema"],
                "sensor": STREAM,
                "identity": digest(identity),
            },
            code,
        )
        rules = c.observation_time
        readings = keys.record(
            "readings",
            "readings",
            input=files,
            rows=rows,
            ingestion=c.ingestion.model_dump(),
            settings={
                "bout_gap_s": rules.bout_gap_s,
                "interval_edges_s": rules.interval_edges_s,
                "candidate_boundary_lux": c.measurement.candidate_boundary_lux,
                "segment_minutes": c.time.segment_minutes,
            },
        )
        limits = None
        if supplied is not None:
            limits = supplied[["window_id", "start_ms", "end_ms"]]
            limits = digest(limits.astype(str).to_numpy().tolist())
        windows = keys.record(
            "windows",
            "windows",
            readings=digest(readings),
            inputs=STUDY_INPUT_VERSION,
            time=c.time.model_dump(),
            duration_edges_s=rules.duration_edges_s,
            source_bounds=list(bounds),
            supplied=limits,
        )
        asked = None
        if supplied is not None:
            asked = supplied["min_eligible_days"].astype(str).tolist()
        out = {
            "readings": readings,
            "windows": windows,
            "eligibility": keys.record(
                "eligibility",
                "eligibility",
                windows=digest(windows),
                rules=c.eligibility.model_dump(),
                min_eligible_days=asked,
            ),
        }
        if c.context is not None:
            out["context"] = keys.record(
                "context",
                "context",
                readings=digest(readings),
                context=c.context.model_dump(),
                screen=screen_key,
            )
        return out

    # Screen --------------------------------------------------------------------

    def _select_screen(self, source_id: str):
        """The screen files of the source and their key.

        Files that cannot be listed give the name of the error instead: nothing
        is then read, and no product is saved that rests on them.
        """
        if self.config.context is None or self.screen is None:
            return None, None
        try:
            selection = self.screen.select(source_id)
            return selection, selection.fingerprint
        except (MemoryError, MemoryBudgetError, MemoryMeasurementError):
            raise
        except Exception as error:  # noqa: BLE001 - an optional stream never stops the run
            return type(error).__name__, f"failed:{type(error).__name__}"

    def screen_need(self, source_id: str) -> int:
        """Most memory for reading the source's screen events; 0 if none are read."""
        selection, _ = self._select_screen(source_id)
        if selection is None or isinstance(selection, str):
            return 0
        return self.screen.read_need(selection)

    def _screen_states(self, episode_id: str, selection):
        """Known states, what is known about the stream, and its error."""
        if self.screen is None:
            return None, "not_configured", None
        if isinstance(selection, str):
            if not self.screen.allow_reads:
                raise RawReadNotAllowed("This run may not read the screen stream.")
            return None, "failed", selection
        try:
            events = self.screen.read(episode_id, selection, self.memory)
            if not len(events):
                return None, "no_events", None
            self.memory.require(len(events) * 200, "forming screen states")
            return known_states(events, self.config.context), "available", None
        except (
            RawReadNotAllowed,
            MemoryError,
            MemoryBudgetError,
            MemoryMeasurementError,
        ):
            raise
        except Exception as error:  # noqa: BLE001 - an optional stream never stops the run
            return None, "failed", type(error).__name__

    # Stages --------------------------------------------------------------------

    @staticmethod
    def _has_edges(table: pd.DataFrame, needed: np.ndarray) -> bool:
        """Whether every device's saved segments have every needed edge."""
        for _, part in table.groupby("device_id", observed=True):
            have = np.append(part["start_ms"].to_numpy(), part["end_ms"].iloc[-1])
            if not np.isin(needed, have).all():
                return False
        return len(table) > 0

    def run(self, episode_id: str) -> EpisodeResult:
        """Runs or reuses every stage of one episode.

        Returns:
            The tables ``integrity``, ``devices``, ``sampling``, ``timing``,
            ``timing_class``, ``durations``, ``boundaries``,
            ``quality_<resolution>``, ``intervals_<resolution>``,
            ``eligibility_<resolution>``, ``usable_hours``, ``common_window``,
            ``common_accounting`` and, with context, ``context_<resolution>``
            and ``context_state``.

        Raises:
            ValueError: The reader treats unreadable files in another way than
                the settings.
            InventoryError: The manifest cannot be used for the source.
            RawReadNotAllowed: A stage needs rows and the run may not read.
            MemoryBreachError: The process tree was measured above the limit.
        """
        if self.adapter.unreadable_files != self.config.ingestion.unreadable_files:
            raise ValueError(
                "The reader and the settings differ in ingestion.unreadable_files."
            )
        with PeakSampler(self.memory):
            result = self._run(str(episode_id))
        self.memory.check("finishing the episode")
        return result

    def _run(self, episode_id: str) -> EpisodeResult:
        config, store, memory = self.config, self.store, self.memory
        episode = self.reader.episode(episode_id)
        keys = {
            "study_id": str(episode.get("study_id", self.adapter.study_id)),
            "participant_id": str(episode["participant_id"]),
            "episode_id": str(episode["episode_id"]),
        }
        if keys["study_id"] != str(self.adapter.study_id):
            raise ValueError("The episode and the source adapter name two studies.")
        lo, hi = int(episode["start_ms"]), int(episode["end_ms"])
        source_id = str(episode["source_participant_id"])
        unit = unit_of(keys, source_id)
        identity = {
            **keys,
            "source_participant_id": source_id,
            "start_ms": lo,
            "end_ms": hi,
        }
        bounds, supplied = self._boundary(episode_id), self._supplied(episode_id)
        records = self.adapter.source_records(source_id)
        # Before any saved stage is accepted: the files as they are listed now.
        self.adapter.check_listed(records)
        files = input_files(records, lo, hi, name_of=digest)
        nothing = dict.fromkeys(
            (
                "n_files_in_episode",
                "n_files_failed_on_read",
                "rows_read",
                "rows_without_time",
                "rows_outside_episode",
                "rows_delivered",
                "n_devices",
                "n_rows_without_device",
            ),
            0,
        )
        # Without a file that can hold a row, the inventory alone says why.
        known = "files" if files else source_state(records, nothing, 0)
        selection, screen_key = self._select_screen(source_id)
        deps = self._dependencies(identity, files, known, supplied, bounds, screen_key)
        stage = {
            "readings": "reused",
            "context": "reused" if config.context is not None else "not_requested",
            "windows": "reused",
            "eligibility": "reused",
        }
        opened = self.adapter.n_files_opened
        screens = 0 if self.screen is None else self.screen.n_files_opened

        def load(name: str) -> dict | None:
            found = store.load(name, unit, deps[name], identity=keys, memory=memory)
            return found

        def save(name: str, tables: dict) -> None:
            store.save(
                name,
                unit,
                deps[name],
                tables,
                run_id=digest(deps[name]),
                identity=keys,
                memory=memory,
            )

        layout = self.layout(episode_id)
        edges = self.edges(layout)
        saved = load("readings")
        why = None
        if saved is None:
            first = store.record("readings", unit) is None
            why = "first_run" if first else "input_or_settings_changed"
        elif not self._has_edges(saved["segments"], edges):
            saved, why = None, "a_window_needs_another_edge"

        # Context first asks the screen stream, then counts readings by it.
        want, states, screen_state, screen_error = False, None, None, None
        context = None
        if config.context is not None:
            context = None if saved is None else load("context")
            if (
                context is not None
                and len(context["context_segments"])
                and not self._has_edges(context["context_segments"], edges)
            ):
                context = None
            want = context is None
        if want and known in _MISSING_SOURCE:
            states, screen_state, screen_error = None, "not_read", None
        elif want:
            states, screen_state, screen_error = self._screen_states(
                episode_id, selection
            )
        if want and saved is not None and states is not None:
            why = "context_needs_readings"

        def not_allowed(reason: str) -> None:
            if not self.adapter.allow_reads:
                raise RawReadNotAllowed(
                    f"A stage needs source rows ({reason}), and this run may not read."
                )

        reason = None
        fresh, reading = None, None
        if saved is None or states is not None:
            if files:
                not_allowed(why)
                reason = why
                if states is not None:
                    memory.require(
                        (len(states) + len(edges)) * BYTES_PER_STATE,
                        "counting readings by screen state",
                    )
                used = records[
                    [can_hold_rows(r, lo, hi) for r in records.to_dict("records")]
                ]
                fresh, reading = read_light(
                    self.reader,
                    episode_id,
                    used,
                    edges,
                    config,
                    memory,
                    keys,
                    screen_states=states,
                )
            if not fresh:
                reading = reading or dict(nothing)
                missing = source_state(records, reading, 0) in _MISSING_SOURCE
                fresh = empty_pass(
                    edges,
                    config,
                    memory,
                    keys,
                    device_id=NO_DEVICE if missing else "unknown",
                    screen_states=states,
                )
        counted = None if fresh is None else fresh.pop("context_segments", None)
        if saved is None:
            stage["readings"] = "computed"
            fresh["reading"] = pd.DataFrame([{**keys, **reading}])
            saved = {name: conform(table, name) for name, table in fresh.items()}
            save("readings", saved)
        if want:
            stage["context"] = "computed"
            context = {
                "context_segments": stack(
                    [] if counted is None else [counted], "context_segments"
                ),
                "context_state": conform(
                    pd.DataFrame(
                        [
                            {
                                **keys,
                                "stream": "screen",
                                "stream_state": screen_state,
                                "stream_error": screen_error,
                            }
                        ]
                    ),
                    "context_state",
                ),
            }
            # A failure of an optional stream may pass, so it is not kept.
            if screen_state != "failed":
                save("context", context)
        del fresh

        reading = saved["reading"].iloc[0].to_dict()
        n_valid = int(saved["segments"]["n_valid"].sum())
        state = source_state(records, reading, n_valid)
        devices = sorted(words_of(saved["segments"]["device_id"]))
        memory.require(
            self.window_need(layout, len(devices), saved), "making the window tables"
        )

        # The first valid reading of the episode, over all devices.
        firsts = saved["devices"]["first_reading_ms"].dropna()
        layout = self.layout(episode_id, int(firsts.min()) if len(firsts) else None)
        windows = load("windows")
        if windows is None:
            stage["windows"] = "computed"
            windows = self._windows(keys, saved, devices, layout, state)
            save("windows", windows)
        eligible = load("eligibility")
        if eligible is None:
            stage["eligibility"] = "computed"
            eligible = self._eligibility(keys, windows, devices, layout)
            save("eligibility", eligible)

        run_id = digest({name: digest(d) for name, d in deps.items()})
        tables = {
            "integrity": self._integrity(keys, lo, hi, records, reading, state, bounds),
            "devices": saved["devices"],
            "timing": saved["timing"],
            "timing_class": saved["timing_class"],
            "boundaries": self._real(saved["boundaries"]),
            "sampling": self._sampling(keys, saved, devices),
            **{k: v for k, v in windows.items() if not k.startswith("pieces_")},
            **eligible,
            **self._common(keys, reading, saved, windows, eligible, devices),
        }
        if context is not None:
            tables |= self._context(keys, windows, context, devices)
        status = {
            **keys,
            "processing_state": "complete",
            "source_state": state,
            "n_devices": int(reading["n_devices"]),
            "raw_read": self.adapter.n_files_opened > opened,
            "raw_read_reason": reason,
            "n_files_opened": self.adapter.n_files_opened - opened,
            "n_screen_files_opened": 0
            if self.screen is None
            else self.screen.n_files_opened - screens,
            **{f"stage_{name}": word for name, word in stage.items()},
            "run_id": run_id,
            "stop_reason": None,
            "error_type": None,
            "error": None,
        }
        tables["status"] = conform(pd.DataFrame([status]), "status")
        return EpisodeResult(
            keys,
            status,
            tables,
            run_id,
            unit,
            {
                "episodes": self.inputs.episode_table([episode_id]),
                "windows": self.inputs.window_table([episode_id]),
            },
            self.inputs.report,
        )

    # Tables --------------------------------------------------------------------

    @staticmethod
    def _real(table: pd.DataFrame) -> pd.DataFrame:
        """Rows of real devices: a missing source has none."""
        return table[table["device_id"].astype(str) != NO_DEVICE].reset_index(drop=True)

    @staticmethod
    def _own(tables: dict, device: str, names) -> dict[str, pd.DataFrame]:
        out = {}
        for name in names:
            table = tables[name]
            table = table[table["device_id"].astype(str) == device]
            out[name] = table.reset_index(drop=True)
        return out

    def _windows(self, keys, saved, devices, layout, state) -> dict:
        rules, minutes = self.config.observation_time, self.config.time.segment_minutes
        parts: dict[str, list] = {}

        def add(name: str, table: pd.DataFrame, device: str) -> None:
            if len(table):
                table = table.assign(**keys, device_id=device)
                parts.setdefault(name, []).append(conform(table, name))
            else:
                parts.setdefault(name, [])

        for device in devices:
            own = self._own(saved, device, _OF_WINDOWS)
            for name, table in layout.tables.items():
                self.memory.check("making the window tables")
                quality, pieces = quality_stage.summarize_windows(
                    table,
                    name,
                    own,
                    layout,
                    source_state=state,
                    segment_minutes=minutes,
                )
                add(f"quality_{name}", quality, device)
                if name != "minute":
                    add(f"pieces_{name}", pieces, device)
                if name not in _WITHOUT_CLASSES:
                    classes = quality_stage.interval_classes(
                        table,
                        own["segments"],
                        rules.interval_edges_s,
                        quality["n_valid"].isna(),
                    )
                    add(f"intervals_{name}", classes, device)
            if device != NO_DEVICE:
                durations = quality_stage.duration_classes(
                    own["bouts"], rules.duration_edges_s
                )
                add("durations", durations, device)
        parts.setdefault("durations", [])
        return {name: stack(found, name) for name, found in parts.items()}

    def _eligibility(self, keys, windows, devices, layout) -> dict:
        parts: dict[str, list] = {"usable_hours": []}
        for device in devices:
            for name, table in layout.tables.items():
                if name == "minute":
                    continue
                own = self._own(windows, device, (f"quality_{name}", f"pieces_{name}"))
                judged, usable = eligibility_table(
                    own[f"quality_{name}"],
                    own[f"pieces_{name}"].astype({"inside": object}),
                    name,
                    self.config.eligibility,
                    table.get("min_eligible_days"),
                )
                for key, part in ((f"eligibility_{name}", judged),) + (
                    (("usable_hours", usable),) if len(usable) else ()
                ):
                    part = part.assign(**keys, device_id=device)
                    parts.setdefault(key, []).append(conform(part, key))
        return {name: stack(found, name) for name, found in parts.items()}

    def _sampling(self, keys, saved, devices) -> pd.DataFrame:
        names = ("interval_counts", "repeat_runs", "concentration")
        rows = [
            {
                **keys,
                "device_id": device,
                **quality_stage.sampling_row(self._own(saved, device, names)),
            }
            for device in devices
            if device != NO_DEVICE
        ]
        return stack([pd.DataFrame(rows)] if rows else [], "sampling")

    def _common(self, keys, reading, saved, windows, eligible, devices) -> dict:
        """The common fields and accounting of every sensor."""
        rows = [
            {**keys, "device_id": NO_DEVICE, **r}
            for r in quality_stage.reading_accounts(reading)
        ]
        for row in saved["devices"].to_dict("records"):
            for found in quality_stage.device_accounts(row):
                rows.append({**keys, "device_id": row["device_id"], **found})
        parts = []
        for device in devices:
            for name in windows:
                if not name.startswith("quality_"):
                    continue
                own = self._own(windows, device, (name,))[name]
                part = quality_stage.common_window_table(own)
                parts.append(part.assign(**keys, device_id=device))
                resolution = name.removeprefix("quality_")
                for found in quality_stage.state_accounts(
                    own["observation_state"], resolution
                ):
                    rows.append({**keys, "device_id": device, **found})
                rule = f"eligibility_{resolution}"
                if rule in eligible:
                    judged = self._own(eligible, device, (rule,))[rule]
                    if len(judged):
                        for found in rule_accounts(judged, resolution):
                            rows.append({**keys, "device_id": device, **found})
        return {
            "common_window": stack(parts, "common_window"),
            "common_accounting": conform(pd.DataFrame(rows), "common_accounting"),
        }

    def _context(self, keys, windows, context, devices) -> dict:
        segments, state = context["context_segments"], context["context_state"]
        word = str(state["stream_state"].iloc[0])
        parts: dict[str, list] = {}
        for device in devices:
            counts = segments[segments["device_id"].astype(str) == device]
            counts = counts.reset_index(drop=True) if len(counts) else None
            for name in windows:
                if not name.startswith("quality_") or name == "quality_minute":
                    continue
                own = self._own(windows, device, (name,))[name]
                key = name.replace("quality_", "context_", 1)
                part = summarize_context(own, counts, word)
                parts.setdefault(key, []).append(part.assign(**keys, device_id=device))
        out = {name: stack(found, name) for name, found in parts.items()}
        return {**out, "context_state": state}

    def _integrity(self, keys, lo, hi, records, reading, state, bounds):
        """File, row and boundary facts, with the files as they are listed now."""
        files = records["file_state"]
        status, _ = declared_availability(np.array([lo]), np.array([hi]), *bounds)
        row = {
            **reading,
            **keys,
            "source_state": state,
            "episode_start_ms": lo,
            "episode_end_ms": hi,
            "n_files_source": len(records),
            **{
                f"n_files_{name}": int((files == name).sum())
                for name in ("readable", "empty", "unreadable")
            },
            "boundary_known": bounds != (None, None),
            "boundary_status": status[0],
            "source_start_ms": bounds[0],
            "source_end_ms": bounds[1],
        }
        return conform(pd.DataFrame([row]), "integrity")


def run_episode(
    reader: EpisodeReader,
    episode_id: str,
    config: AmbientLightConfig,
    store: LightProductStore | str | Path,
    **options,
) -> EpisodeResult:
    """Runs the ambient light workflow for one episode.

    ``options`` are those of :class:`EpisodeRunner`.
    """
    return EpisodeRunner(reader, config, store, **options).run(episode_id)
