import argparse
import time
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

from validate_extrasensory_home import (
    build_participant_places,
    infer_home,
    haversine_m,
)

GPS_DIR = (
    Path.home()
    / "dropbox_ali"
    / "Social Media Phase 2"
    / "passive"
    / "gps"
)

REFERENCE_DIR = (
    Path.home()
    / "Research"
    / "degauss_social_media"
)

OUTPUT_DIR = REFERENCE_DIR / "validation_50m"

MAX_GAP_MS = 60_000

GPS_COLUMNS = [
    "timestamp",
    "latitude",
    "longitude",
    "accuracy",
]


def index_gps_files():
    result = defaultdict(list)

    for path in GPS_DIR.iterdir():
        match = re.fullmatch(
            r"gps_(U\d+)_(\d+)\.csv",
            path.name,
        )

        if match:
            uid, part = match.groups()
            result[uid].append((int(part), path))

    return {
        uid: [p for _, p in sorted(files)]
        for uid, files in result.items()
    }


def load_gps(files):
    frames = []

    for path in files:
        df = pd.read_csv(
            path,
            usecols=GPS_COLUMNS,
        )

        frames.append(df)

    fixes = pd.concat(
        frames,
        ignore_index=True,
    )

    for col in GPS_COLUMNS:
        fixes[col] = pd.to_numeric(
            fixes[col],
            errors="coerce",
        )

    fixes = fixes.dropna(subset=["timestamp"])

    fixes = fixes.loc[
        np.isfinite(fixes["timestamp"])
    ].copy()

    if not fixes.empty:
        median_ts = fixes["timestamp"].median()

        if 1e9 <= median_ts < 1e10:
            fixes["timestamp"] *= 1000

        elif not 1e12 <= median_ts < 1e13:
            raise ValueError(
                "Unexpected GPS timestamp units"
            )

        if not fixes["timestamp"].between(
            1e12, 1e13
        ).all():
            raise ValueError(
                "Inconsistent GPS timestamp units"
            )

    return (
        fixes.drop_duplicates()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def get_timezone(fixes, tf):
    valid = fixes[
        fixes["latitude"].between(-90, 90)
        & fixes["longitude"].between(-180, 180)
    ]

    if valid.empty:
        return None

    return tf.timezone_at(
        lat=float(valid["latitude"].median()),
        lng=float(valid["longitude"].median()),
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--cohort",
        choices=["primary", "all"],
        default="primary",
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be nonnegative")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
        mode=0o700,
    )

    reference_name = (
        "reference_home_coordinates_primary.csv"
        if args.cohort == "primary"
        else "reference_home_coordinates.csv"
    )

    reference = pd.read_csv(
        REFERENCE_DIR / reference_name,
        dtype={
            "participant_id": str,
            "mindlamp_uid": str,
        },
    )

    gps_index = index_gps_files()

    # Only participant IDs are used for selection.
    selected = (
        reference[
            ["participant_id", "mindlamp_uid"]
        ]
        .sort_values("mindlamp_uid")
        .sample(
            frac=1,
            random_state=args.seed,
        )
        .reset_index(drop=True)
    )

    if args.limit > 0:
        selected = selected.head(args.limit)

    tf = TimezoneFinder()

    rows = []

    print("=" * 65)
    print("SOCIAL MEDIA HOME LOCATION VALIDATION")
    print("=" * 65)

    print("Cohort:", args.cohort)
    print("Selected participants:", len(selected))
    print("Maximum GPS gap (seconds):", MAX_GAP_MS / 1000)
    print("Random seed:", args.seed)
    print("=" * 65, flush=True)

    output = OUTPUT_DIR / (
        f"inferred_homes_{args.cohort}"
        f"_n{len(selected)}_seed{args.seed}.csv"
    )

    # Resume from completed participant-level checkpoints.
    checkpoints = [
        OUTPUT_DIR / "inferred_homes_primary_n5_seed42.csv",
        output,
    ]

    completed = {}

    for checkpoint in checkpoints:
        if not checkpoint.exists():
            continue

        previous = pd.read_csv(
            checkpoint,
            dtype={
                "participant_id": str,
                "mindlamp_uid": str,
            },
        )

        for record in previous.to_dict("records"):
            if record.get("home_status") == "processing_error":
                continue

            completed[record["mindlamp_uid"]] = record

    selected_uids = set(selected["mindlamp_uid"])

    completed = {
        uid: record
        for uid, record in completed.items()
        if uid in selected_uids
    }

    rows = list(completed.values())

    print(
        "Previously completed participants:",
        len(completed),
        flush=True,
    )

    for i, participant in enumerate(
        selected.itertuples(index=False),
        start=1,
    ):
        if participant.mindlamp_uid in completed:
            continue
        started = time.monotonic()

        uid = participant.mindlamp_uid

        row = {
            "participant_id": participant.participant_id,
            "mindlamp_uid": uid,
        }

        print(
            f"\n[{i}/{len(selected)}] Processing participant",
            flush=True,
        )

        try:
            files = gps_index.get(uid, [])

            if not files:
                row["home_status"] = "missing_gps_files"

            else:
                row["n_gps_files"] = len(files)

                fixes = load_gps(files)

                row["n_input_rows"] = len(fixes)

                print(
                    "GPS rows:",
                    f"{len(fixes):,}",
                    flush=True,
                )

                timezone = get_timezone(fixes, tf)

                row["timezone"] = timezone

                if timezone is None:
                    row["home_status"] = "timezone_unresolved"

                else:
                    (
                        clean_fixes,
                        assignments,
                        places,
                        total_supported_ms,
                    ) = build_participant_places(
                        fixes,
                        timezone,
                        MAX_GAP_MS,
                    )

                    home = infer_home(
                        clean_fixes,
                        assignments,
                        places,
                        total_supported_ms,
                        timezone,
                        MAX_GAP_MS,
                    )

                    row.update({
                        "n_clean_fixes": len(clean_fixes),
                        "n_assignments": len(assignments),
                        "n_places": len(places),
                        "supported_hours":
                            total_supported_ms / 3_600_000,
                        **home,
                    })

        except Exception as exc:
            row["home_status"] = "processing_error"
            row["error_type"] = type(exc).__name__

        row["runtime_seconds"] = (
            time.monotonic() - started
        )

        rows.append(row)

        # Save after each participant.
        temporary = output.with_suffix(".tmp")

        pd.DataFrame(rows).to_csv(
            temporary,
            index=False,
        )

        temporary.chmod(0o600)
        temporary.replace(output)

        print(
            "Status:",
            row.get("home_status"),
            flush=True,
        )

        print(
            "Runtime:",
            round(row["runtime_seconds"], 1),
            "seconds",
            flush=True,
        )

    # Reference coordinates are introduced only
    # after all selected homes have been inferred.

    results = pd.DataFrame(rows)

    results = results.merge(
        reference,
        on=["participant_id", "mindlamp_uid"],
        how="left",
        validate="one_to_one",
    )

    for col in [
        "inferred_latitude",
        "inferred_longitude",
    ]:
        if col not in results:
            results[col] = np.nan

    valid = (
        results["inferred_latitude"].between(-90, 90)
        & results["inferred_longitude"].between(-180, 180)
        & results["reference_home_latitude"].between(-90, 90)
        & results["reference_home_longitude"].between(-180, 180)
    )

    results["home_error_m"] = np.nan

    for idx in results.index[valid]:
        r = results.loc[idx]

        results.loc[idx, "home_error_m"] = haversine_m(
            r["inferred_latitude"],
            r["inferred_longitude"],
            r["reference_home_latitude"],
            r["reference_home_longitude"],
        )

    evaluation_path = OUTPUT_DIR / (
        f"home_validation_{args.cohort}"
        f"_n{len(selected)}_seed{args.seed}.csv"
    )

    results.to_csv(evaluation_path, index=False)
    evaluation_path.chmod(0o600)

    errors = results["home_error_m"].dropna()

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print("Participants attempted:", len(results))
    print("Homes successfully located:", len(errors))

    print(
        "Detection coverage:",
        f"{len(errors) / len(results):.1%}",
    )

    print("\nHOME STATUS")
    print(results["home_status"].value_counts())

    if not errors.empty:
        print("\nHOME LOCATION ERROR (meters)")
        print(errors.describe().round(2))

        print("\nDISTANCE THRESHOLDS")

        for threshold in [50, 100, 200, 500]:
            n = (errors <= threshold).sum()

            print(
                f"Within {threshold} m:",
                f"{n}/{len(errors)}",
                f"({n / len(errors):.1%})",
            )

    print("\nResults saved to:", evaluation_path)
    print("=" * 65)


if __name__ == "__main__":
    main()
