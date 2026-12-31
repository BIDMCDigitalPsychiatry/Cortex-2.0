"""Commands of the GPS workflows; the scripts under ``workflows/`` only call them.

Without arguments each command uses the folders and file names it always had.
Every path, the person and the settings can be given instead. Nothing is read
from a file that happens to exist: a result is complete when the study's own
manifest says so (``quality/gps_study.py``).

Exit codes: 0 done, 1 refused (a request, reference or setting), 2 a person
failed or the published study does not pass ``--check``.
"""

from __future__ import annotations

import argparse
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from cortex2_engine.execution.memory import MemoryBudgetError
from cortex2_engine.features.gps_shared_place_reference import (
    REFERENCE_ROOT,
    PlaceReferenceError,
)
from cortex2_engine.io.products import write_atomic
from cortex2_engine.io.publication import UnsafeMigrationError
from cortex2_engine.io.study_tables import StudyInputError
from cortex2_engine.quality.gps_config import DAILY, WEEKLY, load_gps_profile
from cortex2_engine.quality.gps_requests import GPSStudy, clinical_windows
from cortex2_engine.quality.gps_study import SET_ASIDE, check_study, run_gps_study

DATA = Path("/shared/Digital Clinic")
OUTPUTS = DATA / "cortex2_outputs" / "digital_clinic"
EARLIER = DATA / "raphe_outputs" / "digital_clinic"
CLINICAL = OUTPUTS / "feature_reliability" / "gps_clinical"
DAILY_EMA = OUTPUTS / "clinical" / "daily_ema"
PROFILES = Path(__file__).resolve().parents[3] / "configs" / "gps"
#: Environment variable by which one person was chosen before.
PARTICIPANT_VARIABLE = "CORTEX2_PARTICIPANT_ID"


def _first(*paths: Path) -> Path:
    """The first path that exists; the last one if none does."""
    return next((p for p in paths if p.exists()), paths[-1])


def _parser(text: str, profile: str, output_dir: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=text)
    add = parser.add_argument
    add("--config", type=Path, default=PROFILES / profile, help="GPS profile")
    add("--output-dir", type=Path, default=output_dir)
    add("--references", type=Path, default=REFERENCE_ROOT, help="place references")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inventory", type=Path, help="list of export files")
    source.add_argument("--source-folder", type=Path, help="folder of export files")
    source.add_argument("--raw-points", type=Path, help="table of cached points")
    add("--periods", type=Path, help="periods of enrollment")
    add("--source-intervals", type=Path, help="declared intervals of the sources")
    add("--episode-links", type=Path, help="links of windows to periods")
    add("--aliases", type=Path, help="which names are one person")
    add("--participant", help="one person; the study is then not published")
    add("--study-name", default="digital_clinic")
    add("--workers", type=int)
    add("--chunk-rows", type=int)
    add("--memory-fraction", type=float, help="of physical memory, at most 0.5")
    add("--reuse-only", action="store_true", help="open no GPS file")
    add("--check", action="store_true", help="only check the published study")
    return parser


def _study(args, **inputs) -> GPSStudy:
    given = (args.inventory, args.source_folder, args.raw_points)
    if all(g is None for g in given):
        args.inventory = _first(
            OUTPUTS / "inventory" / "source_files" / "gps.parquet",
            EARLIER / "inventory" / "source_files" / "gps.parquet",
        )
    return GPSStudy(
        name=args.study_name,
        references=args.references,
        output_dir=args.output_dir,
        inventory=args.inventory,
        source_folder=args.source_folder,
        raw_points=args.raw_points,
        aliases=args.aliases,
        periods=args.periods,
        source_intervals=args.source_intervals,
        episode_links=args.episode_links,
        **inputs,
    )


def _run(args, study: GPSStudy, workflow: str) -> int:
    settings = load_gps_profile(args.config)
    if settings.workflow != workflow:
        raise ValueError(f"The profile is for {settings.workflow}, not {workflow}.")
    settings = settings.with_computation(
        workers=args.workers,
        chunk_rows=args.chunk_rows,
        memory_fraction=args.memory_fraction,
    )
    if args.check:
        try:
            summary = check_study(study, settings)
        except RuntimeError as error:
            print(f"The published study does not pass: {error}")
            return 2
        print(
            f"The published study is whole: {summary['n_episodes']} periods, "
            f"{summary['n_windows']} windows."
        )
        if not summary["older_names"]:
            print("It was published without the older names in the output folder.")
        return 0
    if args.participant is not None and not args.participant.strip():
        raise StudyInputError("--participant is empty. Name a person or leave it out.")
    # An empty variable is one that is not set.
    person = args.participant or os.environ.get(PARTICIPANT_VARIABLE) or None
    out = run_gps_study(
        study,
        settings,
        reuse_only=args.reuse_only,
        participants=None if person is None else [person],
        older_links=person is None,
    )
    root = Path(out["root"])
    print(f"Periods complete: {out['complete']} of {out['n_episodes']}")
    print(f"Windows: {out['n_windows']}, days: {out['n_window_days']}")
    print(f"Stages: {out['stages']}")
    print(f"GPS files opened: {out['raw_access']['total']}")
    print(f"Manifest: {root / 'run.json'}")
    if out["failed"]:
        print(f"Failed: {out['errors']}. See tables/status.parquet beside it.")
        print("The published study is as it was. Run the command again to go on.")
        return 2
    if person is not None:
        # One person's tables get names of their own, beside the study's.
        for name in out["older"]:
            made = root / "older" / name
            to = study.output_dir / f"{made.stem}_{person}{made.suffix}"
            write_atomic(to, lambda path, made=made: shutil.copyfile(made, path))
        print("One person was run: the published study is as it was.")
        return 0
    if out["set_aside"]:
        n = len(out["set_aside"])
        print(f"{n} earlier files were kept under {SET_ASIDE}/{out['attempt']}/.")
    return 0


def _refusals(command):
    """Turns a refusal into one line and exit code 1. It names no person."""

    def call(argv: Sequence[str] | None = None) -> int:
        try:
            return command(argv)
        except (
            StudyInputError,
            PlaceReferenceError,
            MemoryBudgetError,
            UnsafeMigrationError,
        ) as error:
            print(f"Refused: {error}")
            return 1

    call.__doc__, call.__name__ = command.__doc__, command.__name__
    return call


@_refusals
def weekly_main(argv: Sequence[str] | None = None) -> int:
    """GPS features of the clinical windows. Finished persons are reused."""
    parser = _parser(weekly_main.__doc__, "clinical_weekly_v1.yaml", CLINICAL)
    parser.add_argument("--requested-days", type=Path)
    parser.add_argument("--assessments", type=Path)
    args = parser.parse_args(argv)
    folder = args.output_dir
    study = _study(
        args,
        requests=args.requested_days
        or folder / "gps_clinical_weekly_requested_days.parquet",
        assessments=args.assessments or folder / "gps_clinical_weekly_assessments.csv",
    )
    return _run(args, study, WEEKLY)


@_refusals
def daily_main(argv: Sequence[str] | None = None) -> int:
    """GPS features of the dates of the daily survey."""
    parser = _parser(daily_main.__doc__, "daily_ema_v1.yaml", DAILY_EMA)
    parser.add_argument("--ema", type=Path)
    parser.add_argument("--participant-map", type=Path)
    args = parser.parse_args(argv)
    people = args.participant_map
    if people is None and args.periods is None:
        people = EARLIER / "inventory" / "raphe_participant_map.csv"
    study = _study(
        args,
        requests=args.ema or args.output_dir / "daily_ema_gps_participants.csv",
        participants=people,
    )
    return _run(args, study, DAILY)


@_refusals
def windows_main(argv: Sequence[str] | None = None) -> int:
    """Clinical windows: assessments and the seven UTC dates each one asks for."""
    parser = argparse.ArgumentParser(description=windows_main.__doc__)
    add = parser.add_argument
    add("--participant-map", type=Path)
    add("--survey", type=Path, default=DATA / "active" / "survey_tabular_long.csv")
    add(
        "--inventory",
        type=Path,
        default=EARLIER / "inventory" / "source_files" / "gps.parquet",
    )
    add("--aliases", type=Path, help="which names are one person")
    add("--output-dir", type=Path, default=CLINICAL)
    args = parser.parse_args(argv)
    name = Path("inventory") / "raphe_participant_map.csv"
    people = args.participant_map or _first(OUTPUTS / name, EARLIER / name)
    listed = pd.read_parquet(
        args.inventory, columns=["source_participant_id", "scan_status"]
    )
    sources = listed.loc[listed["scan_status"].eq("ok"), "source_participant_id"]
    assessments, days = clinical_windows(
        args.survey, people, set(sources.dropna().astype(str)), args.aliases
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(
        args.output_dir / "gps_clinical_weekly_assessments.csv",
        lambda path: assessments.to_csv(path, index=False),
    )
    write_atomic(
        args.output_dir / "gps_clinical_weekly_requested_days.parquet",
        lambda path: days.to_parquet(path, index=False),
    )
    print(f"Windows: {len(assessments)}, requested days: {len(days)}")
    return 0
