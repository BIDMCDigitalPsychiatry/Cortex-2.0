"""Carries out a small validation run on made-up people.

    PYTHONPATH=src python examples/validation/run_demo.py --folder outputs/validation_demo

Eight made-up people carry a phone for two weeks in the open Atlantic. Motion is recorded
for 10 s every 15 minutes, positions every minute and light every 5 minutes. Hours are
lost by accident; some people are recorded mostly in the morning in one week and mostly
in the evening in the other, which moves their figures although nothing about them
changed. Three multimodal studies are made from the recordings, and the validation run
takes them as its references. It compares windows of 1 minute, 5 minutes, 1 hour, 1 day,
1 week and the whole enrollment. The figures say nothing about real people.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cortex2_engine.features.gps_shared_place_reference import save_reference
from cortex2_engine.multimodal import load_multimodal_study, run_multimodal_study
from cortex2_engine.validation import (
    check_validation,
    load_validation_study,
    plan_validation,
    run_validation,
)

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SECOND, MINUTE, HOUR, DAY = 1000, 60_000, 3_600_000, 86_400_000
FIRST = int(pd.Timestamp("2025-06-02", tz="UTC").timestamp() * 1000)  # a Monday
FOLDERS = {"gps": "gps", "accelerometer": "acc", "ambient_light": "ambient_light"}
SOURCES = {"gps": "g", "accelerometer": "a", "ambient_light": "l"}
SETS = {
    "in_use": {
        "gps": {"measure": "location_entropy_nats"},
        "accelerometer": {"measure": "original_jerk", "rules": "per_feature_v2"},
        "ambient_light": {"measure": "zero_fraction"},
    }
}


def activity_of_hours(random, n_days: int) -> np.ndarray:
    """Made-up activity for every hour: quiet nights, busy evenings, own level."""
    hour = np.arange(24)
    day = 0.02 + 0.10 * np.exp(-((hour - 17) ** 2) / 18) * (hour >= 6)
    level = random.lognormal(0, 0.35)
    week = np.where(np.arange(n_days) % 7 >= 5, 0.7, 1.0)
    noise = random.lognormal(0, 0.15, (n_days, 24))
    return level * week[:, None] * day[None, :] * noise


def lost_hours(random, n_days: int, person: int) -> dict[str, np.ndarray]:
    """Hours without a recording, for each sensor."""
    out = {}
    for stream in FOLDERS:
        start = random.random((n_days, 24)) < 0.015
        gone = start.copy()
        for shift in (1, 2):  # An outage lasts three hours.
            gone.ravel()[shift:] |= start.ravel()[:-shift]
        out[stream] = gone
    if person % 3 == 0:  # Recorded in other halves of the day in the two weeks.
        late = np.arange(24) >= 14
        gone = out["accelerometer"]
        first = np.arange(n_days) < n_days // 2
        gone |= np.where(first[:, None], late[None, :], (np.arange(24) < 10)[None, :])
    return out


def write_person(raw: Path, person: int, n_days: int) -> None:
    random = np.random.default_rng([7, person])
    active = activity_of_hours(random, n_days)
    lost = lost_hours(random, n_days, person)
    end = FIRST + n_days * DAY

    def kept(times: np.ndarray, stream: str) -> np.ndarray:
        return ~lost[stream].ravel()[(times - FIRST) // HOUR]

    times = np.arange(FIRST, end, MINUTE)
    hour, day = (times - FIRST) // HOUR % 24, (times - FIRST) // DAY
    away = (hour >= 9) & (hour < 17) & (day % 7 < 5)
    walk = np.cumsum(random.normal(0, 4e-6, (len(times), 2)), axis=0) * away[:, None]
    fixes = pd.DataFrame({"timestamp": times})
    fixes["latitude"] = 10.0 + 0.03 * away + walk[:, 0]
    fixes["longitude"] = -30.0 - 0.01 * (1 + person % 4) * away + walk[:, 1]
    fixes["accuracy"] = 5.0
    fixes = fixes[kept(times, "gps")]
    fixes.to_csv(raw / "gps" / f"gps_g{person}_1.csv", index=False)

    starts = np.arange(FIRST, end, 15 * MINUTE)
    times = (starts[:, None] + np.arange(0, 10 * SECOND + 1, 200)[None, :]).ravel()
    amplitude = active.ravel()[(times - FIRST) // HOUR][:, None]
    xyz = random.normal(0, 1, (len(times), 3)) * amplitude + [0, 0, 1]
    if person % 2:  # One half of the phones keeps time less evenly.
        times = times + random.integers(-20, 21, len(times))
        times = np.maximum(times, FIRST)
    motion = pd.DataFrame(np.round(xyz, 5), columns=list("xyz"))
    motion.insert(0, "timestamp", times)
    motion["device_id"], motion["unit"] = "phone", "g"
    motion["sampling_hz"] = 5.0
    motion = motion[kept(times, "accelerometer")]
    motion.to_csv(raw / "acc" / f"acc_a{person}_1.csv", index=False)

    times = np.arange(FIRST, end, 5 * MINUTE) + random.integers(0, 60_000, n_days * 288)
    hour = (times - FIRST) // HOUR % 24
    lux = np.where((hour < 6) | (hour > 22), 0.0, random.lognormal(4, 1, len(times)))
    light = pd.DataFrame({"timestamp": times})
    light["lux"] = [f"{{'value': {v:.1f}, 'unit': {{'symbol': 'lx'}}}}" for v in lux]
    light["chromaticity"] = "{'x': 0.33, 'y': 0.35}"
    light["device_id"] = "phone"
    light = light[kept(times, "ambient_light")]
    name = f"ambient_light_l{person}_1.csv"
    light.to_csv(raw / "ambient_light" / name, index=False)


def write_places(folder: Path, name: str, person: int, n_days: int) -> None:
    """The two places of a person. A study makes such a reference from all its days."""
    stays = []
    for d in range(n_days):
        start = FIRST + d * DAY
        date = str(pd.Timestamp(start, unit="ms").date())
        parts = [(0, 0, 24)] if d % 7 >= 5 else [(0, 0, 9), (1, 9, 17), (0, 17, 24)]
        stays += [
            {
                "date": date,
                "place_candidate_id": place,
                "duration_ms": float((b - a) * HOUR),
                "episode_start_ms": start + a * HOUR,
                "episode_end_ms": start + b * HOUR,
            }
            for place, a, b in parts
        ]
    stays = pd.DataFrame(stays)
    places = pd.DataFrame(
        {
            "place_candidate_id": [0, 1],
            "representative_latitude": [10.0, 10.03],
            "representative_longitude": [-30.0, -30.0 - 0.01 * (1 + person % 4)],
        }
    )
    home = {"home_place_candidate_id": 0, "home_status": "observed_or_reconstructed"}
    save_reference(
        name, stays, places, home, stays["date"].unique(), root=folder / "references"
    )


def write_studies(folder: Path, n_people: int, n_days: int) -> dict[str, Path]:
    """Recordings, tables and study files. Returns the study files."""
    raw = folder / "raw"
    for name in FOLDERS.values():
        (raw / name).mkdir(parents=True, exist_ok=True)
    people = [f"made-up-{i + 1:02d}" for i in range(n_people)]
    for i in range(n_people):
        write_person(raw, i, n_days)
        write_places(folder, people[i], i, n_days)

    def owner(name: str) -> dict:
        return {"participant_id": name, "enrollment_id": f"{name}-a"}

    def date(day: int) -> str:
        return str(pd.Timestamp(FIRST + day * DAY, unit="ms").date())

    last = {"period_start": date(0), "period_end": date(n_days - 1)}
    pd.DataFrame([{**owner(p), **last} for p in people]).to_csv(
        folder / "enrollments.csv", index=False
    )
    links = [
        {
            **owner(p),
            "stream": stream,
            "source_participant_id": f"{SOURCES[stream]}{i}",
            "evidence": "made up for this example",
            "phone_platform": "ios" if i % 2 else "android",
        }
        for i, p in enumerate(people)
        for stream in FOLDERS
    ]
    pd.DataFrame(links).to_csv(folder / "links.csv", index=False)
    pd.DataFrame(
        [
            {**owner(p), "window_id": f"h{h:03d}", "start_ms": FIRST + h * HOUR,
             "end_ms": FIRST + (h + 1) * HOUR}
            for p in people
            for h in range(24 * n_days)
        ]
    ).to_csv(folder / "hours.csv", index=False)  # fmt: skip
    weeks = range(6, n_days, 7)
    pd.DataFrame(
        [
            {**owner(p), "window_id": f"week-{n + 1}", "assessment_date": date(d)}
            for p in people
            for n, d in enumerate(weeks)
        ]
    ).to_csv(folder / "assessments.csv", index=False)

    motion = yaml.safe_load(
        (CONFIGS / "accelerometer/four_measure_v2.yaml").read_text()
    )
    motion["accelerometer"]["time"]["day_start"] = "00:00"
    kinds = {
        "daily": ("daily_ema_v1", {"kind": "daily"}, [HOUR, 5 * MINUTE, MINUTE]),
        "hourly": (
            "daily_ema_v1",
            {"kind": "supplied", "table": "hours.csv"},
            [HOUR, 5 * MINUTE, MINUTE],
        ),
    }
    if len(weeks):
        kinds["weekly"] = (
            "clinical_weekly_v1",
            {"kind": "weekly", "assessments": "assessments.csv"},
            [DAY, HOUR, 5 * MINUTE, MINUTE],
        )
    out = {}
    for name, (gps, windows, widths) in kinds.items():
        raw = {
            "name": name,
            "profile": name,
            "output_dir": "studies",
            "enrollments": "enrollments.csv",
            "source_links": "links.csv",
            "windows": windows,
            "bins": {"widths_ms": widths},
            "sensors": {
                "gps": {
                    "profile": str(CONFIGS / f"gps/{gps}.yaml"), "path": "raw/gps",
                    "references": "references",
                },
                "accelerometer": {
                    "profile": motion["accelerometer"], "path": "raw/acc",
                },
                "ambient_light": {
                    "profile": str(CONFIGS / "ambient_light/digital_clinic_v2.yaml"),
                    "path": "raw/ambient_light",
                },
            },
        }  # fmt: skip
        if name != "weekly":
            raw["eligibility"] = SETS
        out[name] = folder / f"{name}.yaml"
        out[name].write_text(yaml.safe_dump(raw, sort_keys=False))
    return out


def write_validation(folder: Path, studies: dict[str, Path], workers: int) -> Path:
    """The study file: the shipped settings with fewer experiments."""
    raw = yaml.safe_load((CONFIGS / "validation/observability_v1.yaml").read_text())
    lost = [k for k in ("daily", "weekly") if k in studies]
    raw |= {
        "name": "demo",
        "output_dir": "out",
        "is_synthetic": True,
        "studies": {k: p.name for k, p in studies.items()},
        # Motion is recorded for 10 s in 15 minutes, so its supported share is small.
        "reference_windows": {
            "gps": {"min_supported_fraction": 0.6, "min_hours_observed": 16},
            "accelerometer": {"min_hours_observed": 9},
            "ambient_light": {"min_observations": 48, "min_hours_observed": 12},
        },
    }
    raw["loss"] |= {
        "studies": lost, "retained": [0.7, 0.4], "replicates": 1,
        "slot_ms": 15 * MINUTE, "placements": ["active", "quiet"],
    }  # fmt: skip
    raw["synchrony"]["replicates"] = raw["mechanisms"]["replicates"] = 1
    raw["thresholds"]["max_error"] = {"mad_native_5hz": 5.0}
    raw["thresholds"]["min_participants"] = 4
    raw["statistics"] |= {"n_bootstrap": 200, "min_participants": 4}
    # Hours, days and weeks are published. The sensors' workflows make the other three
    # lengths of the same recordings, the short ones for the first day of each person.
    raw["resolution"] |= {
        "studies": ["daily"],
        "scales": {
            "compute": ["1_minute", "5_minutes", "whole_enrollment"],
            "base": "daily",
            "days": 1,
        },
    }
    raw["computation"]["workers"] = workers
    path = folder / "validation.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def new_folder(text: str) -> Path:
    """A folder with nothing in it, so that recordings and references are of one kind."""
    folder = Path(text).resolve()
    if folder.exists() and any(folder.iterdir()):
        raise argparse.ArgumentTypeError("choose a folder that is new or empty")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--folder", type=new_folder, required=True)
    parser.add_argument("--people", type=int, default=8)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--workers", type=int, default=4)
    chosen = parser.parse_args()
    folder = chosen.folder
    files = write_studies(folder, chosen.people, chosen.days)
    for name, path in files.items():
        study = load_multimodal_study(path)
        study.computation.workers = chosen.workers
        out = run_multimodal_study(study)
        print(f"reference {name}: published {out['published']}")

    study = load_validation_study(write_validation(folder, files, chosen.workers))
    plan = plan_validation(study)
    print("\nplan:", json.dumps(plan["work"]), json.dumps(plan["raw_access"]))
    for row in plan["analyses"]:
        if row["state"] != "available":
            print(f"  unavailable: {row['analysis']} ({row['reason']})")
    out = run_validation(study)
    print(f"\npublished: {out['published']}, files opened: "
          f"{out['raw_access']['files_opened']}, peak memory of all processes: "
          f"{out['memory']['peak_aggregate_rss_bytes'] / 2**20:.0f} MiB")  # fmt: skip
    if out["errors"]:
        print("errors:", out["errors"], out["error_texts"])
    again = run_validation(study, reuse_only=True)
    print(f"again, files opened: {again['raw_access']['total']}")
    check_validation(study)
    print(f"tables, figures and captions: {again['root']}")


if __name__ == "__main__":
    main()
