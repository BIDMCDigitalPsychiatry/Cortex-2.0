"""Runs the unified 5 Hz accelerometer workflow on synthetic data.

    PYTHONPATH=src python examples/accelerometer/run_demo.py [--out FOLDER]

It writes a small synthetic export (one participant, two New York study days
across the spring clock change, one participant without any file), then:

1. runs the four reporting measures;
2. asks for MAD alone: nothing is read again;
3. tightens the eligibility rules with ``eligibility_only``: only the
   eligibility stage is recomputed, from saved ten-second summaries.

No real data is used. Without ``--out`` the files go to a new temporary folder.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cortex2_engine.accelerometer.study import (
    load_profile,
    read_study_table,
    run_accelerometer_study,
)

REPO = Path(__file__).resolve().parents[2]
PROFILE = REPO / "configs" / "accelerometer" / "four_measure_v1.yaml"
HOUR = 3_600_000


def recording(start_ms: int, hours: float, seed: int) -> pd.DataFrame:
    """5 Hz rows in g: rest, with a bout of movement every quarter hour."""
    rng = np.random.default_rng(seed)
    n = int(hours * 3600 * 5)
    t = start_ms + 200 * np.arange(n) + rng.integers(-8, 9, n)
    s = (t - start_ms) / 1000
    amp = np.where(np.sin(2 * np.pi * s / 900) > 0.5, 0.25, 0.003)
    return pd.DataFrame(
        {
            "timestamp": np.sort(t),
            "x": amp * np.sin(2 * np.pi * 1.2 * s) + rng.normal(0, 0.002, n),
            "y": amp * np.sin(2 * np.pi * 0.8 * s + 1) + rng.normal(0, 0.002, n),
            "z": 1 + amp * np.sin(2 * np.pi * 1.6 * s + 2) + rng.normal(0, 0.002, n),
        }
    )


def write_study(root: Path) -> Path:
    start = int(
        pd.Timestamp("2025-03-08 04:00", tz="America/New_York").value // 1_000_000
    )
    (root / "raw" / "acc").mkdir(parents=True, exist_ok=True)
    (root / "raw" / "screen").mkdir(exist_ok=True)
    recording(start + 2 * HOUR, 6, 1).to_csv(
        root / "raw" / "acc" / "acc_DEMO1_1.csv", index=False
    )
    recording(start + 26 * HOUR, 8, 2).to_csv(
        root / "raw" / "acc" / "acc_DEMO1_2.csv", index=False
    )
    pd.DataFrame(
        {
            "timestamp": [
                start + 3 * HOUR,
                start + 4 * HOUR,
                start + 5 * HOUR,
                start + 6 * HOUR,
            ],
            "representation": ["screen_off", "screen_on", "locked", "unlocked"],
        }
    ).to_csv(root / "raw" / "screen" / "screen_DEMO1_1.csv", index=False)
    pd.DataFrame(
        {
            "participant_id": ["demo_a", "demo_b"],
            "mindlamp_uid": ["DEMO1", "DEMO2"],  # DEMO2 has no file
            "clinical_start": ["2025-03-08", "2025-03-08"],
            "clinical_end": ["2025-03-09", "2025-03-08"],
        }
    ).to_csv(root / "windows.csv", index=False)
    study = {
        "name": "accelerometer_demo",
        "timezone": "America/New_York",
        "output_dir": "output",
        "windows": {"path": "windows.csv"},
        "streams": {
            "accelerometer": {"path": "raw/acc", "filename_pattern": "acc_*.csv"},
            "screen": {"path": "raw/screen", "filename_pattern": "screen_*.csv"},
        },
        "accelerometer": str(PROFILE),
    }
    (root / "study.yaml").write_text(yaml.safe_dump(study, sort_keys=False))
    # The same study with stricter eligibility, for step 3.
    section = load_profile(PROFILE)
    for rules in section["eligibility"].values():
        rules["min_slot_coverage"] = 1.0
        rules["min_n_used"] = dict.fromkeys(rules["min_n_used"], 50)
        rules["min_window_epoch_coverage"] = 0.2
    (root / "study_strict.yaml").write_text(
        yaml.safe_dump({**study, "accelerometer": section}, sort_keys=False)
    )
    return root / "study.yaml"


def show(label: str, summary: dict) -> None:
    stages = {
        name: "/".join(sorted(map(str, counts)))
        for name, counts in summary["stages"].items()
    }
    print(f"\n{label}")
    print(f"  raw reads: {summary['n_raw_reads']}   stages: {stages}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", help="Folder for the synthetic study (default: temporary)."
    )
    args = parser.parse_args()
    root = (
        Path(args.out)
        if args.out
        else Path(tempfile.mkdtemp(prefix="cortex2_acc_demo_"))
    )
    root.mkdir(parents=True, exist_ok=True)
    config = write_study(root)

    first = run_accelerometer_study(config)
    show("1. Four reporting measures", first)
    tables = Path(first["root"]) / "tables"
    day, _ = read_study_table(tables / "features_day.parquet")
    quality, _ = read_study_table(tables / "quality_day.parquet")
    print(
        day[
            [
                "participant_id",
                "window_id",
                "measure_id",
                "unit",
                "value",
                "n_epochs_available",
                "reason",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        quality[
            [
                "participant_id",
                "window_id",
                "window_ms",
                "n_grid_supported",
                "n_grid_expected",
                "slot_coverage",
                "n_empty_onsets",
                "observation_state",
            ]
        ].to_string(index=False)
    )

    show(
        "2. MAD alone (reuses saved stages)",
        run_accelerometer_study(config, measures="mad_uniform_5hz"),
    )

    strict = run_accelerometer_study(root / "study_strict.yaml", eligibility_only=True)
    show("3. Stricter eligibility, no raw read", strict)
    eligible, _ = read_study_table(tables / "eligibility_day.parquet")
    print(
        eligible[eligible["profile"] == "four_measure_common_v1"][
            [
                "participant_id",
                "window_id",
                "measure_id",
                "n_epochs_eligible",
                "epoch_coverage",
                "value",
                "is_eligible",
                "reason",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"\nTables: {tables}\nRun summary: {Path(first['root']) / 'run.json'}")


if __name__ == "__main__":
    main()
