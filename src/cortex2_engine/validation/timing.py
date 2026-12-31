"""How the times of a recording lie, and what the schedule alone does to a measure.

Cadence is described from the readings that the sensor's own workflow admits. A
departure from a declared schedule is reported as that. It is no drift of the clock:
a clock that runs fast and a phone that samples more often leave the same times, so a
drift cannot be told without a clock outside the phone. Light has no schedule here.
Its readings come with events, and an interval without one is no missing sample.

:func:`known_motion` separates the schedule from the coverage. One motion that is given
by a formula is sampled at several schedules, each a recording of its own, and goes
through the accelerometer's own functions.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer.study.blocks import process_block
from cortex2_engine.accelerometer.study.measures import ORIGINAL_JERK
from cortex2_engine.accelerometer.study.profile import EPOCH_MS, AccStudyProfile
from cortex2_engine.io.source_files import input_files
from cortex2_engine.multimodal import evidence as joint_evidence
from cortex2_engine.multimodal.config import LIGHT, STREAMS
from cortex2_engine.multimodal.plan import source_key
from cortex2_engine.validation.config import TimingSettings
from cortex2_engine.windows.local_time import LocalClock

#: Why a measure of 5 Hz has no value on readings of another or no steady rate.
NOT_5HZ = "rate_not_admitted_as_5_hz"
QUANTILES = (1, 5, 25, 50, 75, 95, 99)
#: Edges of the interval histogram: whole ms to 1 s, then within 1 in 100.
_EDGES = np.unique(
    np.r_[np.arange(0, 1001), np.ceil(1000 * 1.01 ** np.arange(0, 1250))]
).astype(np.int64)


class CadenceCounter:
    """Intervals between admitted readings of one device, as they pass.

    It stands where the joint evidence counts readings and keeps histograms only: one
    for each local hour and one for each study day.
    """

    def __init__(self, days: np.ndarray, clock: LocalClock, burst_ms: int, gap_ms: int):
        self.days, self.clock = days, clock
        self.limits = burst_ms, gap_ms
        self.n = 0
        self._last: int | None = None
        self._groups: dict[tuple[str, int], dict] = {}

    @property
    def kept_bytes(self) -> int:
        return len(self._groups) * 8 * len(_EDGES)

    def cut(self) -> None:
        self._last = None

    restart = cut

    def finish(self) -> None:
        """Nothing is waiting."""

    def add(self, times: np.ndarray, keys, policy) -> None:
        if not len(times):
            return
        times = np.asarray(times, dtype=np.int64)
        self.n += len(times)
        first = self._last is None
        whole = times if first else np.r_[self._last, times]
        gaps, later = np.diff(whole), whole[1:]
        self._last = int(times[-1])
        for name, own, at in (
            ("local_hour", self.clock.clock_hour(times), self.clock.clock_hour(later)),
            ("study_day", self._day(times), self._day(later)),
        ):
            for level in np.unique(own).tolist():
                self._add((name, level), int((own == level).sum()), gaps[at == level])

    def _day(self, times: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.days, times, "right")

    def _add(self, key, n: int, gaps: np.ndarray) -> None:
        group = self._groups.setdefault(
            key,
            {
                "n": 0,
                "bins": np.zeros(len(_EDGES), np.int64),
                "max": -1,
                "b": 0,
                "g": 0,
            },
        )
        group["n"] += n
        if len(gaps):
            place = np.searchsorted(_EDGES, gaps, "right") - 1
            np.add.at(group["bins"], place, 1)
            group["max"] = max(group["max"], int(gaps.max()))
            group["b"] += int((gaps < self.limits[0]).sum())
            group["g"] += int((gaps > self.limits[1]).sum())

    def groups(self) -> Iterable[tuple[str, str, dict]]:
        """Dimension, level and counts; ``all`` first."""
        hours = [g for (name, _), g in self._groups.items() if name == "local_hour"]
        if hours:
            yield "all", "all", _join(hours)
        for (name, level), group in sorted(self._groups.items()):
            text = f"{level:02d}" if name == "local_hour" else f"{level:04d}"
            yield name, text, group


def _join(groups: list[dict]) -> dict:
    return {
        "n": sum(g["n"] for g in groups),
        "bins": sum(g["bins"] for g in groups),
        "max": max(g["max"] for g in groups),
        "b": sum(g["b"] for g in groups),
        "g": sum(g["g"] for g in groups),
    }


def quantile(bins: np.ndarray, share: float) -> float | None:
    """Smallest interval that at least this share of all intervals does not exceed."""
    total = int(bins.sum())
    if not total:
        return None
    place = np.searchsorted(np.cumsum(bins), max(1, int(np.ceil(share * total))))
    return float(_EDGES[place])


def stratum(jitter: float | None, limits: list[float]) -> str | None:
    """Name of the stratum of a jitter, by limits fixed in the study file."""
    if jitter is None or pd.isna(jitter):
        return None
    edges = sorted(limits)
    place = int(np.searchsorted(edges, jitter, "right"))
    low = "0" if place == 0 else f"{edges[place - 1]:g}"
    return f"{low} to {edges[place]:g}" if place < len(edges) else f"{low} or more"


def cadence_rows(
    run, reference, enrollment_id: str, settings: TimingSettings, owner: dict, platform
) -> list[dict]:
    """Describes the times of every device of an enrollment in one pass per source.

    Args:
        run: The study's own run, which may read and has no mask.
    """
    plan, windows = reference.plan, reference.study.windows
    own = plan.enrollments.set_index("enrollment_id").loc[enrollment_id]
    low, high = int(own["start_ms"]), int(own["end_ms"])
    clock = LocalClock(low, high, windows.timezone)
    days = clock.days(windows.day_start)["start_ms"].to_numpy(np.int64)
    _, links = plan.of_enrollment(enrollment_id)
    out = []
    for stream in STREAMS:
        limits = settings.burst_ms[stream], settings.gap_ms[stream]
        sensor = run.sensors.runs.get(stream)
        if sensor is None:
            continue
        for link in links[links["stream"] == stream].itertuples():
            bounds = int(link.start_ms), int(link.end_ms)
            records = sensor.adapter.source_records(str(link.source_participant_id))
            if not input_files(records, *bounds, name_of=str):
                continue  # Nothing was recorded, so there are no times.
            counters, _ = joint_evidence._READ[stream](
                sensor,
                str(link.episode_id),
                *bounds,
                partial(CadenceCounter, days, clock, *limits),
            )
            for device, counter in sorted(counters.items()):
                keys = {**owner, "stream": stream, "device_id": device}
                keys["phone_platform"] = platform
                for name, level, group in counter.groups():
                    out.append(
                        {
                            **keys,
                            "dimension": name,
                            "level": level,
                            **_described(group, stream, settings),
                        }
                    )
            run.memory.check("the next source")
    return out


def _described(group: dict, stream: str, settings: TimingSettings) -> dict:
    values = {p: quantile(group["bins"], p / 100) for p in QUANTILES}
    middle = values[50]
    jitter = None if not middle else (values[75] - values[25]) / middle
    nominal = None if stream == LIGHT else settings.nominal_ms.get(stream)
    return {
        "n_observations": group["n"],
        "n_intervals": int(group["bins"].sum()),
        **{f"p{p:02d}_ms": v for p, v in values.items()},
        "max_ms": None if group["max"] < 0 else group["max"],
        "jitter": jitter,
        "jitter_stratum": stratum(jitter, settings.jitter_strata),
        "n_bursts": group["b"],
        "n_gaps": group["g"],
        "nominal_ms": nominal,
        "nominal_departure": None
        if nominal is None or middle is None
        else middle / nominal - 1,
        "n_repeated_times": None,
        "n_conflicting_times": None,
        "clock_drift": "not_identifiable",
    }


def add_repeats(rows: list[dict], measured: dict, evidence: dict) -> None:
    """Adds what the sensors' own workflows found of repeated times."""
    found = {}
    for stream, sources in evidence.items():
        for e in sources:
            own = measured.get(source_key(e.link))
            timing = None if own is None else own.tables.get("timing")
            if timing is None or "n_exact_repeats" not in timing:
                continue
            for t in timing.itertuples():
                key = (stream, str(t.device_id))
                before = found.get(key, (0, 0))
                more = int(t.n_exact_repeats), int(t.n_conflicts)
                found[key] = (before[0] + more[0], before[1] + more[1])
    for row in rows:
        key = (row["stream"], str(row["device_id"]))
        if row["dimension"] == "all" and key in found:
            row["n_repeated_times"], row["n_conflicting_times"] = found[key]


# One motion, several schedules --------------------------------------------------------

#: Schedule -> what it is. Every one covers the whole motion.
SCHEDULES = {
    "even_5hz": "a reading every 200 ms",
    "jitter_20ms": "every 200 ms, each moved by up to 20 ms",
    "jitter_60ms": "every 200 ms, each moved by up to 60 ms",
    "alternating": "150 ms and 250 ms in turn",
    "short_long": "100 ms and 300 ms in turn",
    "every_250ms": "a reading every 250 ms",
    "every_400ms": "a reading every 400 ms",
    "every_100ms": "a reading every 100 ms",
}
_FIRST = 1_748_822_400_000  # A midnight in UTC; no recording is from there.


def motion(times_ms: np.ndarray) -> np.ndarray:
    """The known motion in g: gravity with quiet and active minutes in turn."""
    t = (np.asarray(times_ms, dtype=float) - _FIRST) / 1000
    active = np.where((t // 60) % 2 == 1, 0.25, 0.02)
    x = active * np.sin(2 * np.pi * 0.7 * t)
    y = active * np.sin(2 * np.pi * 1.1 * t + 0.5)
    z = 1.0 + active * np.sin(2 * np.pi * 0.4 * t + 1.0)
    return np.column_stack([x, y, z])


def schedule_times(name: str, length_ms: int, seed: int) -> np.ndarray:
    """The times of one schedule over the whole motion."""
    if name.startswith("every_"):
        step = int(name.removeprefix("every_").removesuffix("ms"))
        return _FIRST + np.arange(0, length_ms, step, dtype=np.int64)
    even = np.arange(0, length_ms, 200, dtype=np.int64)
    if name.startswith("jitter_"):
        most = int(name.removeprefix("jitter_").removesuffix("ms"))
        moved = np.random.default_rng(seed).integers(-most, most, len(even) - 1)
        even[1:] += moved
    elif name in ("alternating", "short_long"):
        even[1::2] -= 50 if name == "alternating" else 100
    return _FIRST + even


def known_motion(
    profile: AccStudyProfile, minutes: int, seed_for, measures: tuple[str, ...]
) -> list[dict]:
    """The accelerometer measures of one motion under every schedule.

    Args:
        profile: The study's own; nothing of it is changed.
        minutes: Length of the motion.
        seed_for: Name of a schedule -> seed.
        measures: Measures to compute.
    """
    length_ms = minutes * 60_000
    window = (_FIRST, _FIRST + length_ms)
    out, even = [], {}
    for name, text in SCHEDULES.items():
        times = schedule_times(name, length_ms, seed_for(name))
        rate = 1000 / float(np.median(np.diff(times)))
        frame = pd.DataFrame(motion(times), columns=list("xyz"))
        frame.insert(0, "timestamp_ms", times)
        frame["unit"], frame["sampling_hz"] = "g", rate
        block = process_block(
            frame, index=0, window=window, signal=profile.signal, measures=measures
        )
        quality = block.quality
        covered = float(quality["supported_pair_ms"].sum()) / length_ms
        # A measure of 5 Hz is no measure of 5 Hz at another rate, even where the
        # arithmetic gives a number. Original Jerk divides by the time that passed.
        fits = ~quality["other_rate"].to_numpy(bool)
        fits &= quality["ms_run_binned"].to_numpy() > 0
        for measure in measures:
            table = block.features[measure]
            values = table["value"].to_numpy(float)
            computed = np.isfinite(values)
            known = computed & fits if measure != ORIGINAL_JERK else computed
            value = float(values[known].mean()) if known.any() else None
            if name == "even_5hz":
                even[measure] = value
            reason = None
            if value is None:
                reason = NOT_5HZ if not fits.any() else "no_value"
            out.append(
                {
                    "schedule": name,
                    "description": text,
                    "measure_id": measure,
                    "n_readings": len(times),
                    "coverage": covered,
                    "n_epochs": length_ms // EPOCH_MS,
                    "n_epochs_available": int(known.sum()),
                    "rate_admitted": bool(fits.all()),
                    "value": value,
                    "even_value": even[measure],
                    "difference": None
                    if value is None or even[measure] is None
                    else value - even[measure],
                    "reason": reason,
                }
            )
    return out
