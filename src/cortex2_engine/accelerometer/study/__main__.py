"""Local command of the accelerometer study workflow.

    python -m cortex2_engine.accelerometer.study --config study.yaml
    python -m cortex2_engine.accelerometer.study --config study.yaml \\
        --measures mad_uniform_5hz
    python -m cortex2_engine.accelerometer.study --config study.yaml \\
        --eligibility-only
"""

from __future__ import annotations

import argparse
import json
import sys

from cortex2_engine.accelerometer.study.measures import MEASURES
from cortex2_engine.accelerometer.study.study import run_accelerometer_study


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cortex2_engine.accelerometer.study",
        description="Run the unified 5 Hz accelerometer workflow for a study.",
    )
    parser.add_argument("--config", help="Study file with an accelerometer section.")
    parser.add_argument(
        "--measures",
        nargs="+",
        metavar="ID",
        help="Measures to compute. Default: the profile's (the four reporting measures).",
    )
    parser.add_argument(
        "--eligibility-only",
        action="store_true",
        help="Open no source file: reuse saved stages and recompute eligibility.",
    )
    parser.add_argument("--episodes", nargs="+", metavar="ID", help="Episodes to run.")
    parser.add_argument(
        "--fail-fast", action="store_true", help="Stop at the first episode error."
    )
    parser.add_argument(
        "--list-measures", action="store_true", help="List measure ids and stop."
    )
    args = parser.parse_args(argv)
    if args.list_measures:
        for measure in MEASURES.values():
            print(f"{measure.measure_id}\t{measure.unit}\t{measure.display_name}")
        return 0
    if not args.config:
        parser.error("--config is required")
    summary = run_accelerometer_study(
        args.config,
        measures=args.measures,
        eligibility_only=args.eligibility_only,
        episodes=args.episodes,
        fail_fast=args.fail_fast,
    )
    shown = {
        k: summary[k]
        for k in (
            "profile",
            "measures",
            "n_episodes",
            "processing_state",
            "source_state",
            "n_raw_reads",
            "raw_read_reason",
            "raw_access",
            "stages",
            "errors",
            "published",
            "not_published_because",
            "root",
        )
    }
    print(json.dumps(shown, indent=2))
    return 0 if set(summary["processing_state"]) <= {"complete"} else 1


if __name__ == "__main__":
    sys.exit(main())
