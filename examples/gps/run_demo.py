"""Runs both GPS workflows on made-up fixes in the open Atlantic.

    PYTHONPATH=src python examples/gps/run_demo.py --folder outputs/gps_demo

It shows a small day worked out by hand, a clinical week with one trip a day, the
same day seen by the daily workflow, and what is made again after a change.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cortex2_engine.features.gps_shared_place_reference import save_reference
from cortex2_engine.quality.gps_config import load_gps_profile
from cortex2_engine.quality.gps_requests import GPSStudy
from cortex2_engine.quality.gps_study import run_gps_study

PROFILES = Path(__file__).resolve().parents[2] / "configs" / "gps"
DATES = pd.date_range("2025-06-02", periods=7)
DAY_MS = 86_400_000
HOME, WORK = (10.0, -30.0), (10.03, -30.01)


def ms(when) -> int:
    return int(pd.Timestamp(when, tz="UTC").timestamp() * 1000)


def fixes(start: int, minutes: int, a, b=None) -> pd.DataFrame:
    """One fix every 30 seconds at ``a``, or on the way to ``b``."""
    b, n = b or a, minutes * 2
    part = np.arange(n) / n
    return pd.DataFrame(
        {
            "timestamp": start + np.arange(n) * 30_000,
            "latitude": a[0] + (b[0] - a[0]) * part,
            "longitude": a[1] + (b[1] - a[1]) * part,
            "accuracy": 5.0,
        }
    )


def write_inputs(folder: Path) -> None:
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    parts = []
    for date in DATES[1:]:
        noon = ms(date) + DAY_MS // 2
        parts += [
            fixes(noon, 240, HOME),
            fixes(noon + 240 * 60_000, 20, HOME, WORK),
            fixes(noon + 260 * 60_000, 160, WORK),
        ]
    # The first day by hand: gaps of 60,000 and 60,001 ms, a repeat, an invalid fix.
    start = ms(DATES[0])
    small = pd.DataFrame(
        [
            (start, *HOME, 5.0),
            (start + 60_000, *HOME, 5.0),
            (start + 60_000, *HOME, 5.0),
            (start + 90_000, 95.0, -30.0, 5.0),
            (start + 120_001, *HOME, 5.0),
        ],
        columns=["timestamp", "latitude", "longitude", "accuracy"],
    )
    pd.concat([small, *parts]).to_csv(raw / "gps_demo1_1.csv", index=False)


def write_reference(folder: Path) -> None:
    """A reference with two places. A study makes it from all days of a person."""
    stays = []
    for date in DATES[1:]:
        noon = ms(date) + DAY_MS // 2
        for place, start, minutes in ((0, noon, 240), (1, noon + 260 * 60_000, 160)):
            end = start + minutes * 60_000 - 30_000
            stays.append((date.strftime("%Y-%m-%d"), place, end - start, start, end))
    names = ["date", "place_candidate_id", "duration_ms"]
    names += ["episode_start_ms", "episode_end_ms"]
    places = pd.DataFrame(
        {
            "place_candidate_id": [0, 1],
            "representative_latitude": [HOME[0], WORK[0]],
            "representative_longitude": [HOME[1], WORK[1]],
        }
    )
    home = {"home_place_candidate_id": 0, "home_status": "observed_or_reconstructed"}
    save_reference(
        "demo",
        pd.DataFrame(stays, columns=names).astype({"duration_ms": float}),
        places,
        home,
        list(DATES.strftime("%Y-%m-%d")),
        root=folder / "references",
    )


def studies(folder: Path) -> dict[str, GPSStudy]:
    days = pd.DataFrame(
        {
            "clinical_window_id": "week",
            "participant_id": "demo",
            "mindlamp_uid": "demo1",
            "cohort": "demo",
            "assessment_date": DATES[-1],
            "date": DATES,
            "window_day": range(-6, 1),
            "start_ms": [ms(d) for d in DATES],
        }
    )
    days["end_ms"] = days["start_ms"] + DAY_MS
    scores = {"depression_score": [4], "anxiety_score": [3]}
    survey = {"anxiety": 1, "mood": 2, "daily_function": 3}
    common = {
        "name": "demo",
        "references": folder / "references",
        "output_dir": folder / "out",
        "source_folder": folder / "raw",
    }
    return {
        "clinical_weekly_v1": GPSStudy(
            requests=days,
            assessments=pd.DataFrame({"clinical_window_id": ["week"], **scores}),
            **common,
        ),
        "daily_ema_v1": GPSStudy(
            requests=pd.DataFrame(
                {
                    "cortex_participant_id": "demo",
                    "date": DATES[:2].strftime("%Y-%m-%d"),
                    **survey,
                }
            ),
            participants=pd.DataFrame(
                {"participant_id": ["demo"], "source_participant_id": ["demo1"]}
            ),
            **common,
        ),
    }


def run(title: str, study: GPSStudy, settings, **options) -> dict:
    out = run_gps_study(study, settings, **options)
    opened = out["raw_access"]["total"]
    print(f"\n{title}\n  {out['stages']}\n  GPS files opened: {opened}")
    return out


def show(out: dict, table: str, columns: list[str]) -> None:
    path = Path(out["root"]) / "tables" / f"{table}.parquet"
    print(pd.read_parquet(path)[columns].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--folder", type=Path, required=True)
    folder = parser.parse_args().folder
    write_inputs(folder)
    write_reference(folder)
    made = studies(folder)
    counts = ["date", "n_rows", "n_supported_edges", "supported_duration_ms"]
    counts += ["day_state"]

    weekly = load_gps_profile(PROFILES / "clinical_weekly_v1.yaml")
    out = run("Clinical week", made[weekly.profile], weekly)
    show(out, "source_days", counts)
    week = ["days_with_raw", "location_entropy_mean", "trip_count_obs_weekly"]
    show(out, "windows", week)

    daily = load_gps_profile(PROFILES / "daily_ema_v1.yaml")
    out = run("Daily survey, two of the same days", made[daily.profile], daily)
    show(out, "source_days", [*counts, "n_kept_out_of_range"])

    run("The week again", made[weekly.profile], weekly, reuse_only=True)
    scores = made[weekly.profile].assessments
    scores["anxiety_score"] = 5
    run("Another score", made[weekly.profile], weekly, reuse_only=True)
    changes = {"compatibility_multiplier": 1.5}
    other = weekly.model_copy(
        update={"places": weekly.places.model_copy(update=changes)}
    )
    run("Another rule for places", made[weekly.profile], other)


if __name__ == "__main__":
    main()
