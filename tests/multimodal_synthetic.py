"""Made-up studies with three sensors. No person and no real place."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ambient_light_synthetic import write_light

from cortex2_engine.features.gps_shared_place_reference import save_reference
from cortex2_engine.multimodal import load_multimodal_study, read_table
from cortex2_engine.multimodal.study import run_multimodal_study

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
MINUTE, HOUR, DAY = 60_000, 3_600_000, 86_400_000
HOME, WORK = (10.0, -30.0), (10.03, -30.01)


def ms(text: str, zone: str = "UTC") -> int:
    """Clock time as UTC milliseconds."""
    return int(pd.Timestamp(text, tz=zone).timestamp() * 1000)


def write_gps(root: Path, times, *, source="G1", number=1, at=HOME) -> Path:
    """Fixes at one place. ``times`` is a list of milliseconds."""
    folder = Path(root) / "raw" / "gps"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"gps_{source}_{number}.csv"
    table = pd.DataFrame({"timestamp": np.asarray(times, dtype=np.int64)})
    table["latitude"], table["longitude"], table["accuracy"] = at[0], at[1], 5.0
    table.to_csv(path, index=False)
    return path


def write_acc(
    root, times, *, source="A1", number=1, device=None, xyz=None, hz=None
) -> Path:
    """Readings in g: at rest unless ``xyz`` is given.

    A few readings alone tell neither unit nor rate, so ``hz`` declares both.
    """
    folder = Path(root) / "raw" / "acc"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"acc_{source}_{number}.csv"
    times = np.asarray(times, dtype=np.int64)
    if xyz is None:
        xyz = np.tile([0.0, 0.0, 1.0], (len(times), 1))
    table = pd.DataFrame(xyz, columns=list("xyz"))
    table.insert(0, "timestamp", times)
    if device is not None:
        table["device_id"] = device
    if hz is not None:
        table["unit"], table["sampling_hz"] = "g", float(hz)
    table.to_csv(path, index=False, float_format="%.17g")
    return path


def light(root, times, lux=None, *, source="L1", number=1, device="phone-a", **more):
    """Light readings; 10 lux unless given."""
    lux = [10.0] * len(times) if lux is None else lux
    return write_light(
        Path(root) / "raw", times, lux, uid=source, number=number, device=device, **more
    )


def every(start: int, end: int, step: int) -> np.ndarray:
    """Times from ``start`` to before ``end``."""
    return np.arange(start, end, step, dtype=np.int64)


def reference(root: Path, person: str, dates: list[str]) -> None:
    """A place reference with one stay of eight hours a day at home."""
    rows = []
    for date in dates:
        start = ms(date) + 8 * HOUR
        rows.append((date, 0, 8.0 * HOUR, start, start + 8 * HOUR))
    names = ["date", "place_candidate_id", "duration_ms"]
    stays = pd.DataFrame(rows, columns=[*names, "episode_start_ms", "episode_end_ms"])
    places = pd.DataFrame(
        {
            "place_candidate_id": [0, 1],
            "representative_latitude": [HOME[0], WORK[0]],
            "representative_longitude": [HOME[1], WORK[1]],
        }
    )
    home = {"home_place_candidate_id": 0, "home_status": "observed_or_reconstructed"}
    save_reference(person, stays, places, home, dates, root=root / "references")


def one_person(day: str, end: str | None = None, **links) -> dict:
    """Tables of a study of one person, with a source for every sensor."""
    sources = {"gps": "G1", "accelerometer": "A1", "ambient_light": "L1", **links}
    return {
        "enrollments": [("P1", "E1", day, end or day)],
        "source_links": [
            {
                "participant_id": "P1",
                "enrollment_id": "E1",
                "stream": stream,
                "source_participant_id": source,
                "evidence": "made up",
            }
            for stream, source in sources.items()
            if source is not None
        ],
    }


def study(root: Path, tables: dict, **changes):
    """Writes the study tables and the study file, and loads it.

    ``changes`` replace settings; ``sensors`` updates those of single sensors, and
    None takes a sensor out.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("gps", "acc", "ambient_light"):
        (root / "raw" / name).mkdir(parents=True, exist_ok=True)
    names = ["participant_id", "enrollment_id", "period_start", "period_end"]
    pd.DataFrame(tables["enrollments"], columns=names).to_csv(
        root / "enrollments.csv", index=False
    )
    pd.DataFrame(tables["source_links"]).to_csv(root / "links.csv", index=False)
    sensors = {
        "gps": {
            "profile": str(CONFIGS / "gps" / "daily_ema_v1.yaml"),
            "path": "raw/gps",
        },
        "accelerometer": {
            "profile": str(CONFIGS / "accelerometer" / "four_measure_v2.yaml"),
            "path": "raw/acc",
        },
        "ambient_light": {
            "profile": str(CONFIGS / "ambient_light" / "digital_clinic_v2.yaml"),
            "path": "raw/ambient_light",
        },
    }
    for stream, own in changes.pop("sensors", {}).items():
        if own is None:
            del sensors[stream]
        else:
            sensors[stream].update(own)
    raw = {
        "name": "synthetic",
        "output_dir": "out",
        "enrollments": "enrollments.csv",
        "source_links": "links.csv",
        "windows": {"kind": "daily"},
        "sensors": sensors,
        **changes,
    }
    for name in ("aliases", "source_intervals"):
        if name in tables:
            pd.DataFrame(tables[name]).to_csv(root / f"{name}.csv", index=False)
            raw[name] = f"{name}.csv"
    for name in ("table", "parts", "assessments"):
        if name in tables:
            pd.DataFrame(tables[name]).to_csv(root / f"{name}.csv", index=False)
            raw["windows"] = {**raw["windows"], name: f"{name}.csv"}
    path = root / "study.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_multimodal_study(path)


def supplied(*rows, person="P1", enrollment="E1") -> list[dict]:
    """Rows of a window or part table: ``(window_id, start_ms, end_ms)``."""
    return [
        {
            "participant_id": person,
            "enrollment_id": enrollment,
            "window_id": name,
            "start_ms": a,
            "end_ms": b,
        }
        for name, a, b in rows
    ]


class Result:
    """A run with its tables at hand."""

    def __init__(self, summary: dict):
        self.summary = summary
        folder = Path(summary["root"]) / "tables"
        self.tables = {p.stem: read_table(p)[0] for p in folder.glob("*.parquet")}

    def rows(self, table: str, **where) -> pd.DataFrame:
        """Rows of a table with these values."""
        own = self.tables[table]
        for column, value in where.items():
            own = own[own[column].astype(object) == value]
        return own

    def one(self, table: str, **where) -> pd.Series:
        """The one row of a table with these values."""
        own = self.rows(table, **where)
        assert len(own) == 1, f"{table} has {len(own)} rows for {where}"
        return own.iloc[0]


def run(made, **options) -> Result:
    return Result(run_multimodal_study(made, **options))
