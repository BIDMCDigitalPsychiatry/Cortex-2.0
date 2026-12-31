"""Synthetic ambient light studies for tests. Nothing here is real data."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cortex2_engine.adapters.mindlamp_ambient_light import (
    AmbientLightExportAdapter,
    build_light_manifest,
)
from cortex2_engine.canonical.reader import EpisodeReader
from cortex2_engine.config import load_ambient_light_profile
from cortex2_engine.execution.memory import MemoryGuard
from cortex2_engine.io.source_files import RawAccess
from cortex2_engine.quality.ambient_light_config import AmbientLightConfig
from cortex2_engine.quality.ambient_light_tables import read_table

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "configs" / "ambient_light"
SECOND = 1000
HOUR = 3_600_000


def ms(text, zone="America/New_York"):
    """Local clock time to UTC milliseconds."""
    return int(pd.Timestamp(text, tz=zone).timestamp() * 1000)


def lux_text(value):
    return f"{{'value': {value}, 'unit': {{'symbol': 'lx'}}}}"


def write_light(
    folder, times, lux, xy=(0.33, 0.35), uid="U1", number=1, device="phone-a"
):
    """Writes one export file. xy and device are one value, or one per row."""
    folder = Path(folder) / "ambient_light"
    folder.mkdir(parents=True, exist_ok=True)
    n = len(times)
    points = [xy] * n if isinstance(xy, tuple) else list(xy)
    path = folder / f"ambient_light_{uid}_{number}.csv"
    table = pd.DataFrame(
        {
            "timestamp": list(times),
            "lux": [v if isinstance(v, str) else lux_text(v) for v in lux],
            "chromaticity": [
                p if isinstance(p, str) else f"{{'x': {p[0]}, 'y': {p[1]}}}"
                for p in points
            ],
            "placement": 1,
        }
    )
    if device is not None:
        table["device_id"] = device
    table.to_csv(path)
    return path


def profile(name="digital_clinic_v2", **changes):
    """Returns profile settings with nested changes, such as time__x=1."""
    raw = load_ambient_light_profile(PROFILES / f"{name}.yaml")
    for key, value in changes.items():
        target, *path = raw, *key.split("__")
        for part in path[:-1]:
            target = target.setdefault(part, {})
        if value is ...:
            target.pop(path[-1], None)
        else:
            target[path[-1]] = value
    return raw


def study(root, settings, start="2024-01-10", end="2024-01-10", **options):
    """Writes a study file in a temporary folder and returns its path."""
    root = Path(root)
    people = options.pop("people", [("P1", "U1", start, end)])
    pd.DataFrame(people, columns=["person", "source", "first", "last"]).to_csv(
        root / "windows.csv", index=False
    )
    (root / "raw" / "ambient_light").mkdir(parents=True, exist_ok=True)
    streams = {
        "ambient_light": {
            "path": "raw/ambient_light",
            "filename_pattern": "ambient_light_*.csv",
        }
    }
    raw = {
        "name": "synthetic",
        "timezone": "America/New_York",
        "output_dir": "out",
        "windows": {
            "path": "windows.csv",
            "participant_id_column": "person",
            "sensor_id_column": "source",
            "start_column": "first",
            "end_column": "last",
        },
        "ambient_light": settings,
        **options,
        "streams": streams | options.get("streams", {}),
    }
    path = root / "study.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def tables_of(result):
    folder = Path(result["root"]) / "tables"
    return {p.stem: read_table(p)[0] for p in sorted(folder.glob("*.parquet"))}


def episode_reader(
    root, start_ms, end_ms, *, uid="U1", allow_reads=True, unreadable="fail"
):
    """A reader over the light files of one made-up episode."""
    files = sorted((Path(root) / "ambient_light").glob("*.csv"))
    records = build_light_manifest(files, {uid})
    adapter = AmbientLightExportAdapter(
        study_id="synthetic",
        records=records,
        unreadable_files=unreadable,
        access=RawAccess(allow_reads=allow_reads),
    )
    episodes = pd.DataFrame(
        {
            "study_id": ["synthetic"],
            "episode_id": ["E1"],
            "participant_id": ["P1"],
            "source_participant_id": [uid],
            "source_platform": ["mindlamp"],
            "start_ms": [int(start_ms)],
            "end_ms": [int(end_ms)],
        }
    )
    return EpisodeReader(adapter, episodes)


def settings(name="digital_clinic_v2", **changes) -> AmbientLightConfig:
    return AmbientLightConfig.model_validate(profile(name, **changes))


def roomy_guard() -> MemoryGuard:
    """A guard that measures nothing, for tests of something else."""
    return MemoryGuard(8 * 1024**3, measure=lambda: 200 * 1024**2)


def messy_day(seed=3, start="2024-01-10 03:30", hours=26):
    """Irregular readings with gaps, zeros, repeats and conflicts."""
    rng = np.random.default_rng(seed)
    step = rng.choice(
        [250, 1000, 1000, 1003, 1900, 2000, 2001, 9999, 10_000, 10_001]
        + [60_000, 1_500_000],
        size=9000,
        p=[0.05, 0.3, 0.3, 0.1, 0.05, 0.05, 0.05, 0.03, 0.03, 0.02, 0.01, 0.01],
    )
    times = ms(start) + np.cumsum(step)
    times = times[times < ms(start) + hours * HOUR]
    n = len(times)
    lux = rng.choice([0, 0, 5, 5, 120, 150_000, 7.5], size=n)
    xy = np.array([(0.33, 0.35), (0.4, 0.6), (0.31, 0.33)])[rng.integers(0, 3, n)]
    table = pd.DataFrame({"t": times, "lux": lux, "x": xy[:, 0], "y": xy[:, 1]})
    repeats = table.sample(200, random_state=seed)
    clashes = table.sample(40, random_state=seed + 1).assign(lux=999.0)
    invalid = table.sample(30, random_state=seed + 2).assign(lux=-1.0)
    return pd.concat([table, repeats, clashes, invalid], ignore_index=True)
