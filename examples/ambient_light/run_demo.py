"""Runs the ambient light workflow on made-up data.

    PYTHONPATH=src python examples/ambient_light/run_demo.py --folder outputs/light_demo

It shows the 61-second case of docs/ambient_light/methods.md, a small study with
the study profile and an illustrative rule, and what is made again after three
kinds of change. No real data are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cortex2_engine.config import load_ambient_light_profile
from cortex2_engine.quality.ambient_light_study import run_ambient_light_study

REPO = Path(__file__).resolve().parents[2]
PROFILES = REPO / "configs" / "ambient_light"
ZONE = "America/New_York"
FIRST_DAY = pd.Timestamp("2024-03-04", tz=ZONE)
N_DAYS = 10  # includes the spring clock change


def write_file(folder: Path, person: str, number: int, times, lux, color) -> None:
    """Writes one mindLAMP-style file."""
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "timestamp": times,
            "lux": [f"{{'value': {v}, 'unit': {{'symbol': 'lx'}}}}" for v in lux],
            "chromaticity": color,
            "placement": 1,
            "device_id": f"phone-{person}",
        }
    ).to_csv(folder / f"ambient_light_{person}_{number}.csv")


def write_study(folder: Path, periods: list, settings: dict, **more) -> Path:
    """Writes one study file and returns its path."""
    folder.mkdir(parents=True, exist_ok=True)
    columns = ["participant", "sensor_id", "start", "end"]
    pd.DataFrame(periods, columns=columns).to_csv(folder / "windows.csv", index=False)
    study = {
        "name": "demo",
        "timezone": ZONE,
        "output_dir": "out",
        "windows": {
            "path": "windows.csv",
            "participant_id_column": "participant",
            "sensor_id_column": "sensor_id",
            "start_column": "start",
            "end_column": "end",
        },
        "streams": {
            "ambient_light": {
                "path": "raw/ambient_light",
                "filename_pattern": "ambient_light_*.csv",
            }
        },
        "ambient_light": settings,
        **more,
    }
    path = folder / "study.yaml"
    path.write_text(yaml.safe_dump(study, sort_keys=False))
    return path


def table(result: dict, name: str) -> pd.DataFrame:
    return pd.read_parquet(Path(result["root"]) / "tables" / f"{name}.parquet")


def run(path: Path, title: str, **options) -> dict:
    """Runs a study and says which stages were made again."""
    result = run_ambient_light_study(path, **options)
    opened = result["raw_access"]
    print(f"\n{title}\n  {result['complete']} complete, {result['failed']} failed")
    for stage, how in result["stages"].items():
        print(f"  {stage:12s}" + ", ".join(f"{n} {k}" for k, n in how.items() if n))
    print(f"  source files opened: {opened['total']}")
    return result


def small_case(folder: Path) -> None:
    """Four readings in 61 seconds, and the silence between two of them."""
    start = pd.Timestamp("2024-03-04T17:00:00Z")
    ms = start.value // 10**6
    write_file(
        folder / "raw" / "ambient_light",
        "case",
        1,
        [ms, ms + 1000, ms + 2000, ms + 60_000],
        [0, 10, 20, 30],
        ["{'x': 0.33, 'y': 0.34}", "", "{'x': 0.33, 'y': 0.34}", ""],
    )
    asked = {"all": (0, 61), "silent": (3, 60)}
    pd.DataFrame(
        {
            "participant_id": "A",
            "window_id": list(asked),
            "start_ms": [ms + a * 1000 for a, _ in asked.values()],
            "end_ms": [ms + b * 1000 for _, b in asked.values()],
        }
    ).to_csv(folder / "asked.csv", index=False)
    settings = load_ambient_light_profile(PROFILES / "digital_clinic_v2.yaml")
    settings.pop("context")
    path = write_study(
        folder,
        [("A", "case", "2024-03-04", "2024-03-04")],
        settings,
        analysis_windows="asked.csv",
    )
    result = run(path, "Four readings in 61 seconds")
    columns = ["window_id", "n_valid", "zero_fraction", "color_valid_fraction"]
    print(table(result, "quality_window")[columns].to_string(index=False))


def write_exports(folder: Path) -> None:
    """Two people whose files overlap. A third has no file."""
    rng = np.random.default_rng(0)
    for person, chance in {"demo1": 0.7, "demo2": 0.25}.items():
        times = []
        for hour in range(24 * N_DAYS):
            if rng.random() > chance:
                continue
            start = FIRST_DAY + pd.Timedelta(hours=hour + rng.random() * 0.5)
            n = int(rng.integers(20, 300))
            times.append(int(start.timestamp() * 1000) + np.arange(n) * 5000)
        times = np.unique(np.concatenate(times))
        lux = rng.choice([0, 2, 45, 300, 5000], len(times))
        color = np.where(lux > 0, "{'x': 0.33, 'y': 0.34}", "")
        half = len(times) // 2
        for number, part in ((1, slice(0, half + 50)), (2, slice(half, None))):
            write_file(folder, person, number, times[part], lux[part], color[part])


def show(result: dict) -> None:
    keys = ["participant_id"]
    quality = table(result, "quality_episode").astype({"participant_id": str})
    days = table(result, "eligibility_day").astype({"participant_id": str})
    counts = pd.crosstab(days["participant_id"], days["rule_result"].astype(str))
    columns = ["observation_state", "n_valid", "zero_fraction", "occupancy_fraction"]
    found = quality[keys + columns].merge(counts.add_prefix("days "), on=keys)
    print(found.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, required=True)
    folder = parser.parse_args().folder
    small_case(folder / "case")

    root = folder / "study"
    write_exports(root / "raw" / "ambient_light")
    first, last = FIRST_DAY, FIRST_DAY + pd.Timedelta(days=N_DAYS - 1)
    periods = [
        (who, source, f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}")
        for who, source in (("A", "demo1"), ("B", "demo2"), ("C", "demo3"))
    ]
    settings = load_ambient_light_profile(PROFILES / "digital_clinic_v2.yaml")
    settings.pop("context")
    path = write_study(root, periods, settings)
    show(run(path, "Study profile: the hour rule is not decided"))
    run(path, "Same settings again")

    # A made-up number, to show the mechanics. It is not advice.
    settings["eligibility"] |= {"min_hour_readings": 60, "rule_version": "demo"}
    write_study(root, periods, settings)
    show(run(path, "An illustrative hour rule", eligibility_only=True))

    settings["time"]["week_start"] = "monday"
    write_study(root, periods, settings)
    run(path, "Weeks from Monday")

    settings["observation_time"]["bout_gap_s"] = 30
    write_study(root, periods, settings)
    run(path, "Another gap rule needs the readings")


if __name__ == "__main__":
    main()
