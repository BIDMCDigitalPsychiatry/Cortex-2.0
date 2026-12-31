"""Aligns GPS, motion and light of one made-up person in the open Atlantic.

    PYTHONPATH=src python examples/multimodal/run_demo.py --folder outputs/joint_demo

The first hour has every sensor and not one moment that two of them share. The second
hour has 5 s that GPS and motion share. The study is then run again without opening
a file, and once more with another choice for several devices.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cortex2_engine.multimodal import (
    load_multimodal_study,
    read_table,
    run_multimodal_study,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
MINUTE, HOUR = 60_000, 3_600_000
NINE = int(pd.Timestamp("2025-06-02 09:00", tz="UTC").timestamp() * 1000)
TRIPLE = "gps+accelerometer+ambient_light"


def every(start: int, end: int, step: int) -> np.ndarray:
    return np.arange(start, end, step, dtype=np.int64)


def write_recordings(raw: Path) -> None:
    for name in ("gps", "acc", "ambient_light"):
        (raw / name).mkdir(parents=True, exist_ok=True)
    ten = NINE + HOUR
    # Fixes support 10:00:00 to 10:00:10 and motion 10:00:05 to 10:00:25.
    gps = [every(NINE, NINE + 20 * MINUTE, 30_000), every(ten, ten + 15_000, 5000)]
    fixes = pd.DataFrame({"timestamp": np.concatenate(gps)})
    fixes["latitude"], fixes["longitude"], fixes["accuracy"] = 10.0, -30.0, 5.0
    fixes.to_csv(raw / "gps" / "gps_g1_1.csv", index=False)
    motion = [every(NINE + 20 * MINUTE, NINE + 40 * MINUTE, 200)]
    motion.append(every(ten + 5000, ten + 25_001, 200))
    acc = pd.DataFrame({"timestamp": np.concatenate(motion), "x": 0.0, "y": 0.0})
    acc["z"], acc["device_id"] = 1.0, "phone"
    acc.to_csv(raw / "acc" / "acc_a1_1.csv", index=False)
    times = every(NINE + 40 * MINUTE, NINE + HOUR, 10_000)
    times = np.append(times, [ten + 5000, ten + 9999, ten + 10_000])
    light = pd.DataFrame({"timestamp": times})
    light["lux"] = "{'value': 10.0, 'unit': {'symbol': 'lx'}}"
    light["chromaticity"] = "{'x': 0.33, 'y': 0.35}"
    light["device_id"] = "phone"
    light.to_csv(raw / "ambient_light" / "ambient_light_l1_1.csv", index=False)


def write_study(folder: Path) -> Path:
    person = {"participant_id": "demo", "enrollment_id": "demo-1"}
    days = {"period_start": "2025-06-02", "period_end": "2025-06-02"}
    pd.DataFrame([{**person, **days}]).to_csv(folder / "enrollments.csv", index=False)
    sources = {"gps": "g1", "accelerometer": "a1", "ambient_light": "l1"}
    pd.DataFrame(
        [
            {
                **person,
                "stream": stream,
                "source_participant_id": source,
                "evidence": "made up for this example",
            }
            for stream, source in sources.items()
        ]
    ).to_csv(folder / "source_links.csv", index=False)
    windows = [("09:00", NINE), ("10:00", NINE + HOUR)]
    pd.DataFrame(
        [
            {**person, "window_id": name, "start_ms": start, "end_ms": start + HOUR}
            for name, start in windows
        ]
    ).to_csv(folder / "windows.csv", index=False)
    raw = {
        "name": "demo",
        "output_dir": "out",
        "enrollments": "enrollments.csv",
        "source_links": "source_links.csv",
        "windows": {"kind": "supplied", "table": "windows.csv"},
        "bins": {"widths_ms": [HOUR, 20 * MINUTE]},
        "sensors": {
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
        },
        "eligibility": {
            "example": {
                "gps": {"measure": "shared_eligible_location_entropy_nats"},
                "accelerometer": {
                    "measure": "original_jerk",
                    "rules": "per_feature_v2",
                },
                "ambient_light": {"measure": "zero_fraction"},
            }
        },
    }
    path = folder / "study.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def tables(out: dict) -> dict[str, pd.DataFrame]:
    folder = Path(out["root"]) / "tables"
    return {p.stem: read_table(p)[0] for p in folder.glob("*.parquet")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--folder", type=Path, required=True)
    folder = parser.parse_args().folder.resolve()
    write_recordings(folder / "raw")
    path = write_study(folder)

    study = load_multimodal_study(path)
    out = run_multimodal_study(study)
    print(f"published: {out['published']}, files opened: "
          f"{out['raw_access']['files_opened']}")  # fmt: skip
    found = tables(out)
    bins = found["joint_occupancy"]
    for row in bins[bins["combination"] == TRIPLE].itertuples():
        print(f"{row.window_id}  all three in {row.n_occupied} of {row.n_bins} bins of "
              f"{row.bin_ms // MINUTE} minutes")  # fmt: skip
    support = found["joint_support"]
    for row in support[support["combination"] == "gps+accelerometer"].itertuples():
        print(f"{row.window_id}  GPS and motion supported at once: "
              f"{row.supported_ms / 1000:g} s")  # fmt: skip
    print("\nLight inside that time, counted and never timed")
    columns = ["window_id", "n_light_observations", "n_light_in_support"]
    print(found["light_in_support"][columns].to_string(index=False))
    print("\nWhy the three are not eligible together")
    decided = found["joint_eligibility"]
    for row in decided[decided["combination"] == TRIPLE].itertuples():
        print(f"{row.window_id}  {row.decision}")
        for reason in row.reasons.split("|"):
            print(f"         {reason}")

    out = run_multimodal_study(study, reuse_only=True)
    print(f"\nagain, files opened: {out['raw_access']['total']}")
    other = study.model_copy(update={"devices": "single"})
    out = run_multimodal_study(other)
    print(f"other device policy, files opened: {out['raw_access']['total']}")


if __name__ == "__main__":
    main()
