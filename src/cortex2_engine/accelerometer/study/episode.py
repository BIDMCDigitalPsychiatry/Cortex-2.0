"""One episode, in saved stages.

Stages and what each depends on:

==================  =========================================================
``ingest``          the files that can hold episode rows, in read order;
                    episode bounds; ingestion settings
``quality``         ``ingest``; signal settings; the accelerometer package
``features.<m>``    ``quality``; the measure
``context``         ``quality``; context settings; clock; the screen source
``windows.quality`` ``quality``; the source evidence; clock, resolutions and
                    supplied windows
``windows.<m>``     ``features.<m>``; the source evidence; the same settings
``eligibility.<p>`` ``windows.quality`` and the features a rule set names; the
                    rule set
==================  =========================================================

Every stage also depends on its own code, on the table schemas and on the
full identity of the episode: study, participant, source participant, episode
and UTC bounds. A stage is computed again only when one of its dependencies
changed, so:

* a new eligibility rule recomputes ``eligibility`` from saved epoch tables;
* a new resolution or supplied window recomputes the window stages;
* a measure that was never stored needs the rows again, because raw samples
  and native or grid arrays are never saved. Stored measures are kept.

The *source evidence* is what the inventory says about the listed files: how
many there are, how many are empty or unreadable, and the declared source
interval. It is taken anew from the inventory in every run and is no part of
the signal stages. A file that is empty or wholly outside the episode so
updates ``integrity``, the window states and eligibility without touching a
feature value.

Raw rows are read at most once per run and only when ``ingest``, ``quality``,
a requested measure or the requested context is not stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.features import FEATURE_CODE_VERSION
from cortex2_engine.accelerometer.inactivity import inactive_duration
from cortex2_engine.accelerometer.sampling import INVALID_REASONS
from cortex2_engine.accelerometer.study.blocks import (
    PartitionOutput,
    check_block,
    process_partition,
)
from cortex2_engine.accelerometer.study.eligibility import (
    COMMON,
    eligibility_epoch_table,
    epoch_codes,
    measure_arrays,
    range_sums,
    window_rule,
)
from cortex2_engine.accelerometer.study.ingest import (
    STREAM,
    UNKNOWN_DEVICE,
    EpisodeRows,
    RawReadNotAllowed,
    can_hold_rows,
    read_episode_rows,
)
from cortex2_engine.accelerometer.study.measures import MEASURES, ORIGINAL_JERK
from cortex2_engine.accelerometer.study.memory import (
    BYTES_PER_TABLE_ROW,
    MemoryGuard,
    PeakSampler,
    guard_for,
)
from cortex2_engine.accelerometer.study.profile import (
    EPOCH_MS,
    AccStudyProfile,
    IngestionSettings,
)
from cortex2_engine.accelerometer.study.replay import REPLAY_VERSION
from cortex2_engine.accelerometer.study.tables import (
    DEVICE_KEYS,
    MISSINGNESS_STATES,
    STUDY_CODE_VERSION,
    AccProductStore,
    belongs_to,
    conform,
    empty_table,
    stack,
    study_schema,
    words_of,
)
from cortex2_engine.accelerometer.study.windows import (
    WINDOW_COLUMNS,
    build_windows,
    epoch_ranges,
    pooled,
    supplied_for,
)
from cortex2_engine.accelerometer.tables import RUN_ID_ATTR, config_hash
from cortex2_engine.canonical.episodes import DAY_MS
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.io.products import code_digest, digest
from cortex2_engine.quality.source_availability import resolve_source_boundary

NO_DEVICE = "none"
_TIME_STATES = (
    "multi_source",
    "run_binned",
    "run_uncertain",
    "run_rate_unknown",
    "gap_carried",
    "gap_carried_uncertain",
    "gap_rate_unknown",
)
_MISSING_SOURCE = ("no_source_file", "source_unreadable", "source_empty")
_UNKNOWN_BOUNDARY = {
    "boundary_known": False,
    "source_start_ms": None,
    "source_end_ms": None,
}
_NO_ORDER = {
    "n_files_delivering": 0,
    "n_file_pairs_overlapping": 0,
    "files_chronological": True,
    "n_backward_steps_in_files": 0,
    "n_cross_file_backsteps": 0,
}
_WINDOW_STEP_MS = {"minute": 60_000, "five_minute": 300_000, "hour": 3_600_000}


@cache
def stage_code() -> dict[str, str]:
    """Content hashes of the code behind each stage."""
    here = Path(__file__).resolve().parent
    package = here.parent
    engine = package.parent

    def study(*names: str) -> list[Path]:
        return [here / name for name in names]

    return {
        "schema": code_digest(study("tables.py")),
        "ingest": code_digest(
            [
                *study("ingest.py"),
                engine / "adapters" / "mindlamp_manifest.py",
                engine / "canonical" / "reader.py",
                engine / "io" / "read_audit.py",
            ]
        ),
        "quality": code_digest([*sorted(package.glob("*.py")), *study("blocks.py")]),
        "features": code_digest(study("replay.py", "measures.py")),
        "context": code_digest(study("episode.py")),
        "windows": code_digest(
            [*study("windows.py", "episode.py"), engine / "windows" / "local_time.py"]
        ),
        "eligibility": code_digest(study("eligibility.py", "windows.py", "episode.py")),
    }


def boundary_columns(
    start: np.ndarray, end: np.ndarray, boundary: dict
) -> tuple[np.ndarray, pd.arrays.IntegerArray]:
    """Declared-source status and available time of many windows at once.

    The same rule as ``quality.source_availability.classify_source_interval``
    and ``source_interval_overlap``, for arrays. An unknown boundary gives no
    available time rather than a guess from observed samples.
    """
    low, high = boundary.get("source_start_ms"), boundary.get("source_end_ms")
    n = len(start)
    if low is None and high is None:
        status = np.full(n, "boundary_unknown", dtype=object)
        available = pd.array([pd.NA] * n, dtype="Int64")
    else:
        status = np.full(n, "within_declared_boundary", dtype=object)
        first, last = start, end
        if low is not None:
            status[end <= low] = "outside_declared_start"
            first = np.maximum(start, low)
        if high is not None:
            status[start >= high] = "outside_declared_end"
            last = np.minimum(end, high)
        available = pd.array(np.maximum(last - first, 0), dtype="Int64")
    status[end <= start] = "not_applicable"
    return status, available


def identity_digest(
    study_id: str, participant_id: str, source_participant_id: str, episode_id: str
) -> str:
    """Names one episode of one person from one source, without showing it."""
    return digest(
        {
            "study_id": str(study_id),
            "participant_id": str(participant_id),
            "source_participant_id": str(source_participant_id),
            "episode_id": str(episode_id),
        }
    )


def check_same_ingestion(reader: IngestionSettings, profile: IngestionSettings) -> None:
    """Refuses a reader that would read files in another way than the profile.

    The reader decides how files are read and the profile how the result is
    stored, so the two must say the same. ``chunk_rows`` changes no result and
    may differ, as may the names of columns that neither side uses.

    Raises:
        ValueError: The settings contradict each other.
    """
    columns = {"device_column", "unit_column", "sampling_hz_column"}
    unused = {"chunk_rows"}
    if not (reader.use_declared_columns or profile.use_declared_columns):
        unused |= columns
    ours, theirs = (s.model_dump(exclude=unused) for s in (profile, reader))
    differ = [
        f"{name} is {theirs[name]!r} in the reader and {ours[name]!r} in the profile"
        for name in ours
        if ours[name] != theirs[name]
    ]
    if differ:
        raise ValueError(
            "The reader and the profile have different ingestion settings: "
            f"{'; '.join(differ)}. Build the reader's adapter with the profile's "
            "settings: AccelerometerExportAdapter(..., settings=profile.ingestion)."
        )


@dataclass
class EpisodeResult:
    """Tables and status of one episode run.

    ``unit`` is the name of the episode in the product store; ``products``
    lists the saved epoch tables as ``(table, member, folder)``.
    """

    keys: dict[str, str]
    measures: tuple[str, ...]
    status: dict[str, Any]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    run_id: str | None = None
    unit: str = ""
    products: list[tuple[str, str, Path]] = field(default_factory=list)


def _na(n: int, dtype: str = "Int64"):
    return pd.array([pd.NA] * n, dtype=dtype)


def _window_base(win: pd.DataFrame) -> pd.DataFrame:
    return win[list(WINDOW_COLUMNS)].reset_index(drop=True)


def quality_window_table(
    win: pd.DataFrame, quality: pd.DataFrame | None, boundary: dict, absent: str | None
) -> pd.DataFrame:
    """Pools one device's quality epochs into windows.

    Counts are summed over the whole epochs inside each window and divided
    afterwards. ``quality`` is None for a source that is missing: every count
    is then missing and the state says why (``absent``).
    """
    start = win["start_ms"].to_numpy()
    end = win["end_ms"].to_numpy()
    n = len(win)
    out = _window_base(win)
    out["window_ms"] = end - start
    out["nominal_ms"] = (win["nominal_end_ms"] - win["nominal_start_ms"]).to_numpy()
    out["is_clipped"] = (start != win["nominal_start_ms"].to_numpy()) | (
        end != win["nominal_end_ms"].to_numpy()
    )
    out["expected_epochs"] = (end - start) / EPOCH_MS
    slots = (
        quality["epoch_start_ms"].to_numpy()
        if quality is not None
        else np.empty(0, dtype=np.int64)
    )
    a, b, inside, straddling = epoch_ranges(slots, start, end)
    out["n_epochs_inside"] = inside
    out["n_epochs_straddling"] = straddling
    status, available = boundary_columns(start, end, boundary)
    counted = [
        "n_epochs_processed",
        *(f"n_state_{s}" for s in MISSINGNESS_STATES),
        "n_empty_onsets",
        "n_grid_expected",
        "n_grid_supported",
        "n_grid_gap_filled",
        "n_grid_filter_edge",
        "n_grid_missing",
        "n_native_rows",
        "n_native_valid",
        "n_native_invalid",
        "processed_ms",
    ]
    if quality is None:
        for name in counted:
            out[name] = _na(n)
        out["slot_coverage"] = np.nan
        state = np.full(n, absent, dtype=object)
    else:

        def total(values) -> np.ndarray:
            return pooled(np.asarray(values, dtype=np.float64), a, b).astype(np.int64)

        words = quality["state"].astype(object).to_numpy()
        rows = sum(
            quality[f"n_native_rows_{s}"].to_numpy(np.int64) for s in _TIME_STATES
        )
        invalid = sum(
            quality[f"n_invalid_{r}"].to_numpy(np.int64) for r in INVALID_REASONS
        )
        out["n_epochs_processed"] = b - a
        for word in MISSINGNESS_STATES:
            out[f"n_state_{word}"] = total(words == word)
        out["n_empty_onsets"] = total(quality["empty_onset"])
        expected = total(quality["n_expected"])
        supported = total(quality["n_supported"])
        out["n_grid_expected"] = expected
        out["n_grid_supported"] = supported
        out["n_grid_gap_filled"] = total(quality["n_gap_filled"])
        out["n_grid_filter_edge"] = total(quality["n_filter_edge"])
        out["n_grid_missing"] = total(quality["n_missing"])
        n_rows = total(rows)
        n_valid = total(rows - invalid)
        out["n_native_rows"] = n_rows
        out["n_native_valid"] = n_valid
        out["n_native_invalid"] = n_rows - n_valid
        out["processed_ms"] = total(quality["window_ms"])
        # An undefined ratio stays missing: no expected slot, no coverage.
        out["slot_coverage"] = np.where(
            expected > 0, supported / np.where(expected > 0, expected, 1), np.nan
        )
        state = np.select(
            [b - a == 0, supported > 0, n_valid > 0, n_rows > 0],
            [
                "not_processed",
                "observed",
                "valid_without_support",
                "only_unusable_observations",
            ],
            default="no_observation",
        ).astype(object)
    state[np.isin(status, ("outside_declared_start", "outside_declared_end"))] = (
        "outside_declared_source"
    )
    state[end <= start] = "outside_episode"
    out["source_available_ms"] = available
    out["boundary_status"] = status
    out["observation_state"] = state
    return out


def feature_window_table(
    win: pd.DataFrame,
    slots: np.ndarray,
    measure: str,
    arrays: dict[str, np.ndarray] | None,
    state: np.ndarray,
) -> pd.DataFrame:
    """Equal-epoch means of one measure and one device, by window.

    The mean runs over the whole epochs inside the window that have a value.
    No epoch is weighted by its input count and none is prorated.
    """
    start = win["start_ms"].to_numpy()
    end = win["end_ms"].to_numpy()
    n = len(win)
    a, b, inside, _ = epoch_ranges(slots, start, end)
    out = _window_base(win)
    out["measure_id"] = measure
    out["unit"] = MEASURES[measure].unit
    out["averaging"] = "equal_epoch_mean"
    out["n_epochs_inside"] = inside
    reason = np.full(n, None, dtype=object)
    if arrays is None:
        out["value"] = np.nan
        out["n_epochs_available"] = _na(n)
        out["n_used"] = _na(n)
        out["pair_ms"] = _na(n)
        reason[:] = state
    else:
        value = arrays["value"]
        have = np.isfinite(value)
        count = pooled(have, a, b).astype(np.int64)
        total = range_sums(np.where(have, value, 0.0), a, b)
        out["value"] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        out["n_epochs_available"] = count
        out["n_used"] = pooled(arrays["n_used"], a, b).astype(np.int64)
        pair = arrays["pair_ms"]
        out["pair_ms"] = (
            pd.array(pooled(np.nan_to_num(pair), a, b).astype(np.int64), dtype="Int64")
            if np.isfinite(pair).any()
            else _na(n)
        )
        empty = count == 0
        reason[empty] = "no_available_epoch"
        reason[empty & (b - a == 0)] = "not_processed"
        reason[empty & (inside == 0)] = "no_whole_epoch_in_window"
    for word in ("outside_declared_source", "outside_episode"):
        reason[(state == word) & pd.isna(out["value"]).to_numpy()] = word
    out["reason"] = reason
    return out


class AccEpisodeRunner:
    """Runs the accelerometer stages of one episode at a time.

    Args:
        reader: ``EpisodeReader`` over an ``AccelerometerExportAdapter`` built
            with ``settings=profile.ingestion``.
        profile: Accelerometer settings.
        store: Where stages are saved.
        screen: Optional screen source with ``fingerprint(source_id)`` and
            ``events(episode_id)`` (``timestamp_ms``, ``event``).
        supplied_windows: Optional table ``participant_id``, ``window_id``,
            ``start_ms``, ``end_ms``.
        source_intervals: Optional declared source boundaries, in the form
            ``quality.source_availability.resolve_source_boundary`` reads.
        memory: Guard of the run; one for this process and its children by
            default.
    """

    def __init__(
        self,
        reader: EpisodeReader,
        profile: AccStudyProfile,
        store: AccProductStore,
        *,
        screen=None,
        supplied_windows: pd.DataFrame | None = None,
        source_intervals: pd.DataFrame | None = None,
        memory: MemoryGuard | None = None,
    ):
        if profile.time.timezone is None:
            raise ValueError("The profile needs a time zone.")
        self.reader = reader
        self.adapter = reader.adapter
        self.profile = profile
        self.store = store
        self.screen = screen
        self.supplied_windows = supplied_windows
        self.source_intervals = source_intervals
        self.memory = memory or guard_for(profile.computation)

    # Dependencies ------------------------------------------------------------

    def _boundary(self, episode_id: str) -> dict:
        if self.source_intervals is None:
            return dict(_UNKNOWN_BOUNDARY)
        found = resolve_source_boundary(
            self.source_intervals, episode_id=episode_id, stream=STREAM
        )
        return {k: found[k] for k in _UNKNOWN_BOUNDARY}

    def _input(self, source_id: str, lo: int, hi: int) -> tuple[list, pd.DataFrame]:
        """The files that can hold rows of the episode, in read order.

        A file that is empty, unreadable, derived or wholly outside the
        episode delivers no row, so it is no input of the signal stages. Its
        part is in the source evidence.
        """
        records = self.adapter.source_records(source_id)
        files = [
            {
                "source": digest(r["source_file"]),
                "size_bytes": int(r["size_bytes"]),
                "modified_ns": int(r["modified_ns"]),
                "source_priority": int(r.get("source_priority", 0)),
                "order_key": int(r["order_key"]),
            }
            for r in records.to_dict("records")
            if can_hold_rows(r, lo, hi)
        ]
        return files, records

    def _base(self, identity: dict) -> dict:
        return {
            "study_code": STUDY_CODE_VERSION,
            "schema": stage_code()["schema"],
            "identity": digest(identity),
        }

    def _ingest_dependencies(self, identity: dict, files: list) -> dict:
        return {
            **self._base(identity),
            "stage": "ingest",
            "code": stage_code()["ingest"],
            "input": files,
            "episode": [identity["start_ms"], identity["end_ms"]],
            # The chunk size bounds memory and never changes a result.
            "ingestion": self.profile.ingestion.model_dump(exclude={"chunk_rows"}),
        }

    def _dependencies(
        self, identity, ingest: dict, kind: str, evidence, supplied, screen_key
    ) -> dict:
        p, code = self.profile, stage_code()
        base = self._base(identity)
        quality = {
            **base,
            "stage": "quality",
            "code": code["quality"],
            "ingest": digest(ingest),
            "rows": kind,
            "signal": p.signal.model_dump(),
        }
        quality_key = digest(quality)
        windows = {
            "evidence": evidence,
            "time": p.time.model_dump(),
            "supplied": None
            if supplied is None
            else digest(supplied.astype(str).to_numpy().tolist()),
        }
        out = {"quality": quality, "features": {}, "windows": {}}
        for measure in MEASURES:
            feature = {
                **base,
                "stage": f"features.{measure}",
                "code": code["features"],
                "quality": quality_key,
                "version": REPLAY_VERSION
                if measure == ORIGINAL_JERK
                else FEATURE_CODE_VERSION,
            }
            out["features"][measure] = feature
            out["windows"][measure] = {
                **base,
                "stage": f"windows.{measure}",
                "code": code["windows"],
                "features": digest(feature),
                **windows,
            }
        out["windows_quality"] = {
            **base,
            "stage": "windows.quality",
            "code": code["windows"],
            "quality": quality_key,
            **windows,
        }
        if p.context is not None:
            out["context"] = {
                **base,
                "stage": "context",
                "code": code["context"],
                "quality": quality_key,
                "context": p.context.model_dump(),
                "clock": [p.time.timezone, p.time.day_start],
                "screen": screen_key,
            }
        return out

    def _eligibility_dependencies(
        self, identity: dict, deps: dict, name: str, measures
    ) -> dict:
        return {
            **self._base(identity),
            "stage": f"eligibility.{name}",
            "code": stage_code()["eligibility"],
            "windows_quality": digest(deps["windows_quality"]),
            "features": {m: digest(deps["features"][m]) for m in measures},
            "rules": self.profile.eligibility[name].model_dump(),
        }

    # The raw pass ------------------------------------------------------------

    def _screen_events(
        self, episode_id: str
    ) -> tuple[pd.DataFrame | None, str, str | None]:
        if self.screen is None:
            return None, "not_configured", None
        try:
            events = self.screen.events(episode_id)
            events = events[["timestamp_ms", "event"]].reset_index(drop=True)
        except (RawReadNotAllowed, MemoryError):
            raise
        except Exception as error:  # noqa: BLE001 - an optional stream never stops the run
            return None, "failed", type(error).__name__
        return events, "available" if len(events) else "no_events", None

    def _context_hook(self, screen_events):
        p = self.profile

        def hook(pre):
            arguments = {
                "tz_name": p.time.timezone,
                "day_boundary_local": p.time.day_start,
                "threshold_g_s": p.context.threshold_g_s,
                "max_screen_gap_ms": p.context.max_screen_gap_ms,
            }
            out = {"screen_error": None, "motion_error": None, "days": None}
            for screen in (screen_events, None):
                try:
                    out["days"] = inactive_duration(
                        pre, screen=screen, **arguments
                    ).days
                    return out
                except Exception as error:  # noqa: BLE001 - context never changes the measures
                    if screen is None:
                        out["motion_error"] = type(error).__name__
                    else:
                        out["screen_error"] = type(error).__name__
                    if screen_events is None:
                        break
            return out

        return hook

    def _context_tables(
        self, keys, found_by_device, screen_state, screen_error, usable
    ):
        """Context tables from ``(device_id, hook result)`` pairs."""
        p = self.profile
        days, states = [], []
        for device_id, extra in found_by_device:
            device = {**keys, "device_id": device_id}
            found = extra if usable else None
            s_state, s_error = screen_state, screen_error
            if found is not None and found["screen_error"] is not None:
                s_state, s_error = "failed", found["screen_error"]
            if not usable:
                m_state, m_error = "not_available_under_block_policy", None
            elif found is None or found["days"] is None:
                m_state = "failed"
                m_error = None if found is None else found["motion_error"]
            else:
                m_state, m_error = "available", None
                table = found["days"].copy()
                table.attrs = {}
                if s_state not in ("available", "no_events"):
                    for column in table.columns:
                        if column.startswith("screen_off_"):
                            table[column] = pd.NA
                table = table.assign(
                    **device,
                    screen_state=s_state,
                    screen_policy=p.context.screen_policy,
                    max_screen_gap_ms=p.context.max_screen_gap_ms,
                    threshold_g_s=p.context.threshold_g_s,
                )
                days.append(conform(table, "context_day"))
            for stream, state, error, policy in (
                ("low_motion", m_state, m_error, "native_5hz_pairs"),
                ("screen", s_state, s_error, p.context.screen_policy),
            ):
                states.append(
                    {
                        **device,
                        "stream": stream,
                        "stream_state": state,
                        "stream_error": error,
                        "policy": policy,
                    }
                )
        return {
            "context_day": stack(days, "context_day"),
            "context_state": stack(
                [pd.DataFrame(states)] if states else [], "context_state"
            ),
        }

    @staticmethod
    def _source_state(records: pd.DataFrame, reading: dict, n_valid: int) -> str:
        """What the source is known to hold, from the inventory and one read."""
        if reading["rows_delivered"]:
            return "observed" if n_valid else "only_unusable_observations"
        state = records["file_state"]
        if (state == "unreadable").any() or reading["n_files_failed_on_read"]:
            return "source_unreadable"
        # A derived export without axes is no accelerometer recording.
        own = state[state != "derived_non_axis"]
        if own.empty:
            return "no_source_file"
        if (own == "empty").all():
            return "source_empty"
        return "no_observation_in_episode"

    def _integrity(self, keys, lo, hi, records, reading, state, boundary):
        """File, row and boundary facts, with the file facts as listed now."""
        files = records["file_state"]
        status, _ = boundary_columns(np.array([lo]), np.array([hi]), boundary)
        row = {
            **keys,
            "source_state": state,
            "episode_start_ms": lo,
            "episode_end_ms": hi,
            "n_files_source": len(records),
            **{
                f"n_files_{name}": int((files == name).sum())
                for name in ("readable", "empty", "unreadable", "derived_non_axis")
            },
            **reading,
            "boundary_status": status[0],
            "boundary_known": bool(boundary["boundary_known"]),
            "source_start_ms": boundary["source_start_ms"],
            "source_end_ms": boundary["source_end_ms"],
        }
        return conform(pd.DataFrame([row]), "integrity")

    def _read(self, episode_id: str, lo: int, hi: int, n_measures: int):
        """Reads the episode's rows once; returns them and the row facts."""
        p = self.profile
        policy = p.signal.block_policy

        def fits(key: int, n_rows: int) -> None:
            span = hi - lo if policy == "episode" else DAY_MS
            check_block(
                self.memory,
                p.computation,
                n_rows,
                span,
                n_measures,
                # The historical policy cuts a day into smaller blocks itself.
                limit_rows=policy != "historical_utc_day",
            )

        opened_before = self.adapter.n_files_opened
        rows = read_episode_rows(
            self.reader,
            episode_id,
            chunk_rows=p.ingestion.chunk_rows,
            by_utc_day=policy != "episode",
            memory=self.memory,
            fits=fits,
        )
        audit = rows.audit
        return rows, {
            "n_files_in_episode": sum(f["read_state"] == "read" for f in audit.files),
            "n_files_opened": self.adapter.n_files_opened - opened_before,
            "n_files_failed_on_read": sum(
                f["read_state"] == "unreadable" and f["file_state"] == "readable"
                for f in audit.files
            ),
            "rows_read": audit.rows.rows_read,
            "rows_without_time": audit.rows.rows_without_time,
            "rows_outside_episode": audit.rows.rows_outside_interval,
            "rows_delivered": audit.rows.rows_yielded,
            "rows_axis_unusable": audit.rows_axis_unusable,
            "device_column_present": rows.device_column_present,
            "n_rows_without_device": rows.n_rows_without_device,
            "n_devices": len(rows.partitions),
        }

    def _compute(
        self,
        keys,
        lo,
        hi,
        rows: EpisodeRows | None,
        kind: str,
        compute,
        want_context: bool,
    ):
        """Derives every table that needs rows, from rows already in memory.

        ``kind`` is ``delivered``, ``known_empty`` (a readable source without
        a row in the episode: processed as an empty device) or ``missing``
        (nothing is known, so there is no device and no epoch).
        """
        p = self.profile
        policy = p.signal.block_policy
        usable = policy == "episode"
        screen_events, screen_state, screen_error = (None, "not_configured", None)
        hook = None
        if want_context and kind != "missing":
            if usable:
                screen_events, screen_state, screen_error = self._screen_events(
                    keys["episode_id"]
                )
                hook = self._context_hook(screen_events)
            elif self.screen is not None:
                screen_state = "not_read"
        common = {
            "episode": (lo, hi),
            "signal": p.signal,
            "declared": p.ingestion.use_declared_columns,
            "measures": tuple(compute),
            "computation": p.computation,
            "on_pre": hook,
            "memory": self.memory,
        }
        order = {}
        parts: list[PartitionOutput] = []
        if kind == "delivered":
            for device in sorted(rows.partitions):
                part = rows.partitions.pop(device)
                order[device] = part.order_audit()
                parts.append(process_partition(part, rows.units, **common))
        elif kind == "known_empty":
            parts.append(process_partition(None, [], **common))
            order[UNKNOWN_DEVICE] = dict(_NO_ORDER)
        sampling, blocks, quality = [], [], []
        features: dict[str, list[pd.DataFrame]] = {m: [] for m in compute}
        for part in parts:
            device = {**keys, "device_id": part.device_id}
            done = [b for b in part.blocks if b.state == "processed"]

            def total(name: str, done=done) -> int:
                return int(sum(b.facts[name] for b in done))

            def words(name: str, done=done) -> str:
                return "+".join(sorted({str(w) for b in done for w in b.facts[name]}))

            sampling.append(
                {
                    **device,
                    "device_state": part.device_state,
                    "block_policy": policy,
                    "unit_run_id": part.unit_run_id,
                    "n_blocks": len(part.blocks),
                    "n_blocks_skipped": len(part.blocks) - len(done),
                    **part.counts,
                    "n_rows_out_of_window": total("n_rows_out_of_window"),
                    "n_rows_invalid_timestamp": total("n_rows_invalid_timestamp"),
                    "n_rows_in_window": total("n_rows_in_window"),
                    "n_ms": total("n_ms"),
                    "n_native_valid": total("n_native_valid"),
                    "n_native_feature_eligible": total("n_native_feature_eligible"),
                    "n_multi_row_ms": total("n_multi_row_ms"),
                    "n_same_ms_conflict": total("n_same_ms_conflict"),
                    **{
                        f"n_invalid_{r}": total(f"n_invalid_{r}")
                        for r in INVALID_REASONS
                    },
                    "n_ambiguous_zero": total("n_ambiguous_zero"),
                    "n_batch_ms": total("n_batch_ms"),
                    "units_resolved": words("units"),
                    "unit_sources": words("unit_sources"),
                    "n_unit_days": total("n_unit_days"),
                    "n_unit_days_unknown": total("n_unit_days_unknown"),
                    "nominal_rates_hz": words("rates"),
                    "n_runs": total("n_runs"),
                    "n_segments": total("n_segments"),
                    "n_segments_other_rate": total("n_segments_other_rate"),
                    "n_multi_source_tests_flagged": total(
                        "n_multi_source_tests_flagged"
                    ),
                    "n_clock_backsteps": total("n_clock_backsteps"),
                    **order[part.device_id],
                }
            )
            for block in part.blocks:
                f = block.facts
                blocks.append(
                    {
                        **device,
                        "block_index": block.index,
                        "block_state": block.state,
                        "window_start_ms": f.get("window_start_ms"),
                        "window_end_ms": f.get("window_end_ms"),
                        "window_source": f.get("window_source"),
                        "n_rows": block.n_rows,
                        "run_id": f.get("run_id"),
                        "input_sha256": f.get("input_sha256"),
                        "config_hash": f.get("config_hash"),
                        "code_version": f.get("code_version"),
                        "quality_config_hash": f.get("quality_config_hash"),
                        "units_resolved": "+".join(f["units"]) if f else None,
                        "rate_label": f.get("rate_label"),
                    }
                )
            if len(part.quality):
                quality.append(conform(part.quality.assign(**device), "quality_epoch"))
            for measure, table in part.features.items():
                features[measure].append(
                    conform(table.assign(**device), "features_epoch")
                )
        held = sum(
            len(part.quality) + sum(len(t) for t in part.features.values())
            for part in parts
        )
        self.memory.require(held * BYTES_PER_TABLE_ROW, "joining devices")
        ids = {part.device_id: part.unit_run_id for part in parts}
        if not ids:
            run_id = None
        elif len(ids) == 1:
            run_id = next(iter(ids.values()))
        else:
            run_id = config_hash({"devices": ids})
        tables = {
            "sampling": stack([pd.DataFrame(sampling)] if sampling else [], "sampling"),
            "blocks": stack([pd.DataFrame(blocks)] if blocks else [], "blocks"),
            "quality_epoch": stack(quality, "quality_epoch"),
        }
        feature_tables = {
            m: stack(frames, "features_epoch") for m, frames in features.items()
        }
        context = (
            self._context_tables(
                keys,
                [(part.device_id, part.extra) for part in parts],
                screen_state,
                screen_error,
                usable,
            )
            if want_context
            else None
        )
        return tables, feature_tables, context, run_id

    # Windows and eligibility -------------------------------------------------

    def _devices(
        self, sampling: pd.DataFrame, quality: pd.DataFrame, source_state: str
    ):
        """(device, quality epochs) per processed device.

        A missing source has no device: one placeholder with no epochs at
        all (None). A device whose blocks were all skipped keeps an empty
        epoch table, so its windows say ``not_processed``.
        """
        if source_state in _MISSING_SOURCE or sampling.empty:
            return [(NO_DEVICE, None)]
        owner = quality["device_id"].astype(object).to_numpy()
        return [
            (device, quality[owner == device].reset_index(drop=True))
            for device in sorted(sampling["device_id"].astype(str))
        ]

    def _arrays(self, quality, features: dict[str, pd.DataFrame], device: str):
        if quality is None:
            return {}
        own = {
            m: t[t["device_id"].astype(object).to_numpy() == device]
            for m, t in features.items()
        }
        joined = pd.concat(list(own.values()), ignore_index=True) if own else None
        return {} if joined is None else measure_arrays(quality, joined, list(own))

    def run(self, episode_id: str, measures=None) -> EpisodeResult:
        """Runs or reuses every stage of one episode.

        Args:
            episode_id: An episode of the reader.
            measures: One measure id, a list, or None for the profile's.

        Returns:
            The episode's tables: ``integrity``, ``sampling``, ``blocks``,
            ``quality_epoch``, ``features_epoch``, ``quality_<resolution>``,
            ``features_<resolution>``, ``eligibility_epoch``,
            ``eligibility_<resolution>`` and, with context, ``context_day``
            and ``context_state``.

        Raises:
            ValueError: The reader's ingestion settings contradict the
                profile's. Nothing is looked up, read or saved.
            MemoryBreachError: The process tree was measured above the limit
                during the call, however briefly.
        """
        check_same_ingestion(self.adapter.settings, self.profile.ingestion)
        # An active sampler of the same guard goes on; else one runs for this call.
        with PeakSampler(self.memory):
            result = self._run(episode_id, measures)
        # After the sampler's last reading, so that one counts as well.
        self.memory.check("finishing the episode")
        return result

    def _run(self, episode_id: str, measures) -> EpisodeResult:
        p, store, memory = self.profile, self.store, self.memory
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
        unit = identity_digest(
            keys["study_id"], keys["participant_id"], source_id, keys["episode_id"]
        )
        identity = {
            **keys,
            "source_participant_id": source_id,
            "start_ms": lo,
            "end_ms": hi,
        }
        measures = p.requested_measures(measures)
        boundary = self._boundary(keys["episode_id"])
        supplied = supplied_for(self.supplied_windows, keys["participant_id"])
        files, records = self._input(source_id, lo, hi)
        # Before any saved stage is accepted: the files as they are listed now.
        self.adapter.check_listed(records)
        want_context = p.context is not None
        screen_key = None
        if want_context and self.screen is not None:
            try:
                screen_key = self.screen.fingerprint(source_id)
            except Exception as error:  # noqa: BLE001 - an optional stream never stops the run
                screen_key = f"failed:{type(error).__name__}"

        def load(stage_name, dependencies, devices=None, target=unit):
            return store.load(
                stage_name,
                target,
                dependencies,
                identity=keys,
                devices=devices,
                memory=memory,
            )

        def save(stage_name, dependencies, tables, run=None, target=unit):
            store.save(
                stage_name,
                target,
                dependencies,
                tables,
                run_id=run,
                identity=keys,
                memory=memory,
            )

        stage = dict.fromkeys(
            ("ingest", "quality", "features", "context", "windows", "eligibility"),
            "reused",
        )
        opened = self.adapter.n_files_opened
        rows, reason = None, None

        def read(why: str):
            """Reads the rows, unless this run may not."""
            nonlocal reason
            reason = why
            if not self.adapter.allow_reads:
                raise RawReadNotAllowed(
                    f"A stage needs source rows ({why}), and this run may not read."
                )
            return self._read(keys["episode_id"], lo, hi, len(measures))

        # What one read of the rows found. No file can hold a row: no read.
        ingest_deps = self._ingest_dependencies(identity, files)
        saved = load("ingest", ingest_deps)
        new_reading = saved is None
        if not new_reading:
            row = saved["reading"].iloc[0].to_dict()
            reading = {k: v for k, v in row.items() if k not in keys}
        elif files:
            first = store.record("ingest", unit) is None
            rows, reading = read("first_run" if first else "input_or_settings_changed")
        else:
            reading = {
                **dict.fromkeys(study_schema("reading")["required"], 0),
                "device_column_present": False,
            }
            reading = {k: v for k, v in reading.items() if k not in keys}

        # The kind of input: rows, a readable source without any, or unknown.
        if reading["rows_delivered"]:
            kind = "delivered"
        elif self._source_state(records, reading, 0) in _MISSING_SOURCE:
            kind = "missing"
        else:
            kind = "known_empty"
        deps = self._dependencies(
            identity, ingest_deps, kind, None, supplied, screen_key
        )

        # What is stored of the stages that need rows.
        quality = load("quality", deps["quality"])
        run_id = (store.record("quality", unit) or {}).get("run_id")
        known = None if quality is None else words_of(quality["sampling"]["device_id"])
        with_epochs = (
            None if quality is None else words_of(quality["quality_epoch"]["device_id"])
        )
        stored = {}
        for m in measures:
            found = None
            if quality is not None:
                found = load(f"features.{m}", deps["features"][m], known)
            if found is not None and (
                words_of(found["features_epoch"]["device_id"]) != with_epochs
            ):
                found = None  # A device of the partition is not in it.
            stored[m] = found
        context = None
        if want_context and quality is not None:
            context = load("context", deps["context"], known)
        missing = [m for m in measures if stored[m] is None]
        need_context = want_context and context is None
        if need_context and quality is not None and p.signal.block_policy != "episode":
            # Context needs one uncut call; nothing to read for it here.
            context = self._context_tables(
                keys,
                [(d, None) for d in sorted(known)],
                "not_configured" if self.screen is None else "not_read",
                None,
                False,
            )
            save("context", deps["context"], context)
            stage["context"], need_context = "computed", False

        if quality is None or missing or need_context:
            if kind == "delivered" and rows is None:
                rows, again = read(
                    "input_or_settings_changed"
                    if quality is None
                    else "measure_not_stored"
                    if missing
                    else "context_not_stored"
                )
                if again["rows_delivered"] != reading["rows_delivered"]:
                    raise RuntimeError("Two reads of the same files differ.")
            if (
                need_context
                and kind != "missing"
                and self.screen is not None
                and not self.adapter.allow_reads
            ):
                raise RawReadNotAllowed(
                    "Context needs the screen events, and this run may not read."
                )
            new, new_features, new_context, new_run = self._compute(
                keys, lo, hi, rows, kind, missing, need_context
            )
            rows = None
            if quality is not None and new_run != run_id:
                raise RuntimeError(
                    "The same inputs and settings gave another run identity "
                    "than the stored quality stage. Remove the episode's "
                    "stored stages and run again."
                )
            run_id = new_run
            if quality is None:
                quality = new
                save("quality", deps["quality"], quality, run_id)
                stage["quality"] = "computed"
            for m, table in new_features.items():
                stored[m] = {"features_epoch": table}
                save(f"features.{m}", deps["features"][m], stored[m], run_id)
            if missing:
                stage["features"] = (
                    "computed" if len(missing) == len(measures) else "partly_reused"
                )
            if new_context is not None:
                context = new_context
                save("context", deps["context"], context, run_id)
                stage["context"] = "computed"
        if new_reading:
            table = conform(pd.DataFrame([{**keys, **reading}]), "reading")
            save("ingest", ingest_deps, {"reading": table})
            stage["ingest"] = "computed"
        if not want_context:
            stage["context"] = "not_requested"

        # The source evidence of this run, from the inventory as it is now.
        n_valid = int(quality["sampling"]["n_native_valid"].sum())
        source_state = self._source_state(records, reading, n_valid)
        integrity = self._integrity(
            keys, lo, hi, records, reading, source_state, boundary
        )
        deps = self._dependencies(
            identity,
            ingest_deps,
            kind,
            {"source_state": source_state, "boundary": boundary},
            supplied,
            screen_key,
        )
        epochs = quality["quality_epoch"]
        features = {m: stored[m]["features_epoch"] for m in measures}
        self._check_windows_fit(lo, hi, supplied, measures)
        windows = build_windows(lo, hi, p.time, supplied)
        devices = self._devices(quality["sampling"], epochs, source_state)
        named = {device for device, _ in devices}
        absent = source_state if source_state in _MISSING_SOURCE else "not_processed"
        memory.require(
            (len(epochs) + sum(map(len, features.values()))) * BYTES_PER_TABLE_ROW,
            "joining epoch tables",
        )
        arrays = {device: self._arrays(q, features, device) for device, q in devices}

        # Window stages: quality, then one product per measure.
        saved = load("windows.quality", deps["windows_quality"], named)
        if saved is None:
            stage["windows"] = "computed"
            saved = {
                f"quality_{res}": stack(
                    [
                        quality_window_table(win, q, boundary, absent).assign(
                            **keys, device_id=device
                        )
                        for device, q in devices
                    ],
                    f"quality_{res}",
                )
                for res, win in windows.items()
            }
            save("windows.quality", deps["windows_quality"], saved, run_id)
        quality_windows = saved
        states = {
            (res, device): table.loc[
                table["device_id"].astype(object).to_numpy() == device,
                "observation_state",
            ]
            .astype(object)
            .to_numpy()
            for res, table in ((r, quality_windows[f"quality_{r}"]) for r in windows)
            for device, _ in devices
        }
        feature_windows: dict[str, list[pd.DataFrame]] = {res: [] for res in windows}
        for m in measures:
            saved = load(f"windows.{m}", deps["windows"][m], named)
            if saved is None:
                stage["windows"] = "computed"
                saved = {
                    f"features_{res}": stack(
                        [
                            feature_window_table(
                                win,
                                q["epoch_start_ms"].to_numpy()
                                if q is not None
                                else np.empty(0, dtype=np.int64),
                                m,
                                arrays[device].get(m),
                                states[res, device],
                            ).assign(**keys, device_id=device)
                            for device, q in devices
                        ],
                        f"features_{res}",
                    )
                    for res, win in windows.items()
                }
                save(f"windows.{m}", deps["windows"][m], saved, run_id)
            for res in windows:
                feature_windows[res].append(saved[f"features_{res}"])

        # Eligibility: from the tables above only.
        products = [("quality_epoch", "quality", store.folder("quality", unit))]
        products += [
            ("features_epoch", m, store.folder(f"features.{m}", unit)) for m in measures
        ]
        eligible_epochs = []
        eligible_windows: dict[str, list[pd.DataFrame]] = {res: [] for res in windows}
        skipped = []
        for name, rules in p.eligibility.items():
            if rules.kind == "common":
                targets = {COMMON: list(rules.measures)}
                if not set(rules.measures) <= set(measures):
                    skipped.append(name)
                    continue
            else:
                targets = {m: [m] for m in rules.measures if m in measures}
            for target, members in targets.items():
                dependencies = self._eligibility_dependencies(
                    identity, deps, name, members
                )
                target_unit = f"{unit}::{target}"
                saved = load(f"eligibility.{name}", dependencies, named, target_unit)
                if saved is None:
                    stage["eligibility"] = "computed"
                    saved = self._eligibility(
                        keys,
                        name,
                        rules,
                        target,
                        members,
                        devices,
                        arrays,
                        windows,
                        states,
                    )
                    save(
                        f"eligibility.{name}", dependencies, saved, run_id, target_unit
                    )
                products.append(
                    (
                        "eligibility_epoch",
                        f"{name}:{target}",
                        store.folder(f"eligibility.{name}", target_unit),
                    )
                )
                eligible_epochs.append(saved["eligibility_epoch"])
                for res in windows:
                    eligible_windows[res].append(saved[f"eligibility_{res}"])

        tables = {
            "integrity": integrity,
            "sampling": quality["sampling"],
            "blocks": quality["blocks"],
            "quality_epoch": epochs,
            "features_epoch": stack(list(features.values()), "features_epoch"),
            **quality_windows,
            **{
                f"features_{r}": stack(t, f"features_{r}")
                for r, t in feature_windows.items()
            },
            "eligibility_epoch": stack(eligible_epochs, "eligibility_epoch"),
            **{
                f"eligibility_{r}": stack(t, f"eligibility_{r}")
                for r, t in eligible_windows.items()
            },
        }
        if want_context:
            tables.update(context)
        for name, table in tables.items():
            if not belongs_to(table, keys):
                raise RuntimeError(f"{name} holds rows of another identity.")
            table.attrs = (
                {} if run_id is None or name == "integrity" else {RUN_ID_ATTR: run_id}
            )
        status = {
            **keys,
            "processing_state": "complete",
            "source_state": source_state,
            "n_devices": int(integrity["n_devices"].iloc[0]),
            "measures": "+".join(measures),
            "raw_read": self.adapter.n_files_opened > opened,
            "raw_read_reason": reason,
            "n_files_opened": self.adapter.n_files_opened - opened,
            "n_screen_files_opened": 0,
            **{f"stage_{k}": v for k, v in stage.items()},
            "run_id": run_id,
            "stop_reason": None,
            "error_type": None,
            "error": None,
            "eligibility_skipped": skipped,
        }
        return EpisodeResult(keys, measures, status, tables, run_id, unit, products)

    def _check_windows_fit(self, lo, hi, supplied, measures) -> None:
        """Window tables grow with the episode's length, not with its rows."""
        n = 0 if supplied is None else len(supplied)
        for resolution in self.profile.time.resolutions:
            n += (hi - lo) // _WINDOW_STEP_MS.get(resolution, DAY_MS) + 2
        members = sum(len(r.measures) for r in self.profile.eligibility.values())
        self.memory.require(
            n * (1 + len(measures) + members) * BYTES_PER_TABLE_ROW,
            "building window tables",
        )

    def _eligibility(
        self, keys, name, rules, target, members, devices, arrays, windows, states
    ) -> dict[str, pd.DataFrame]:
        """Epoch and window eligibility of one target, from saved summaries."""
        epoch_parts = []
        window_parts: dict[str, list[pd.DataFrame]] = {res: [] for res in windows}
        for device, quality in devices:
            identity = {**keys, "device_id": device}
            code = None
            if quality is not None:
                one = (
                    rules
                    if rules.kind == "common"
                    else rules.model_copy(update={"measures": members})
                )
                codes = epoch_codes(quality, arrays[device], one)
                code = None if codes is None else codes.get(target)
                if code is not None:
                    epoch_parts.append(
                        eligibility_epoch_table(identity, quality, name, {target: code})
                    )
            slots = (
                quality["epoch_start_ms"].to_numpy()
                if quality is not None
                else np.empty(0, dtype=np.int64)
            )
            for res, win in windows.items():
                start, end = win["start_ms"].to_numpy(), win["end_ms"].to_numpy()
                n = len(win)
                a, b, _, _ = epoch_ranges(slots, start, end)
                expected = (end - start) / EPOCH_MS
                state = states[res, device]
                if code is None:
                    count, coverage = _na(n), np.full(n, np.nan)
                    known = np.zeros(n, dtype=np.int64)
                else:
                    ok = code == 0
                    known = pooled(ok, a, b).astype(np.int64)
                    count = pd.array(known, dtype="Int64")
                    # No whole expected epoch: the ratio is undefined.
                    coverage = np.where(
                        expected > 0,
                        known / np.where(expected > 0, expected, 1),
                        np.nan,
                    )
                is_eligible, reasons = window_rule(coverage, state, rules)
                for m in members:
                    value = np.full(n, np.nan)
                    if code is not None:
                        total = range_sums(
                            np.where(ok, arrays[device][m]["value"], 0.0), a, b
                        )
                        value = np.where(
                            known > 0, total / np.maximum(known, 1), np.nan
                        )
                    table = _window_base(win).assign(
                        **identity,
                        profile=name,
                        rule_version=rules.rule_version,
                        target=target,
                        measure_id=m,
                        unit=MEASURES[m].unit,
                        expected_epochs=expected,
                        n_epochs_eligible=count,
                        epoch_coverage=coverage,
                        value=value,
                        is_eligible=is_eligible,
                        reason=reasons,
                    )
                    window_parts[res].append(table)
        return {
            "eligibility_epoch": stack(epoch_parts, "eligibility_epoch"),
            **{
                f"eligibility_{res}": stack(parts, f"eligibility_{res}")
                for res, parts in window_parts.items()
            },
        }


def run_episode(
    reader: EpisodeReader,
    episode_id: str,
    profile: AccStudyProfile,
    store: AccProductStore | str | Path,
    *,
    measures=None,
    screen=None,
    supplied_windows: pd.DataFrame | None = None,
    source_intervals: pd.DataFrame | None = None,
    memory: MemoryGuard | None = None,
) -> EpisodeResult:
    """Runs the accelerometer workflow for one episode.

    Args:
        reader: ``EpisodeReader`` over an ``AccelerometerExportAdapter`` built
            with ``settings=profile.ingestion``. Another way to read files is
            refused with ``ValueError``; only ``chunk_rows`` may differ.
        episode_id: The episode to run.
        profile: Accelerometer settings.
        store: An ``AccProductStore`` or the folder for one.
        measures: One measure id, a list, or None for the profile's.
        screen, supplied_windows, source_intervals, memory: See
            :class:`AccEpisodeRunner`. The guard is sampled during the call.
            After a ``MemoryBreachError`` use a new one.
    """
    if not isinstance(store, AccProductStore):
        store = AccProductStore(store)
    runner = AccEpisodeRunner(
        reader,
        profile,
        store,
        screen=screen,
        supplied_windows=supplied_windows,
        source_intervals=source_intervals,
        memory=memory,
    )
    return runner.run(episode_id, measures)


__all__ = [
    "DEVICE_KEYS",
    "NO_DEVICE",
    "AccEpisodeRunner",
    "EpisodeResult",
    "boundary_columns",
    "empty_table",
    "feature_window_table",
    "identity_digest",
    "quality_window_table",
    "run_episode",
    "stage_code",
]
