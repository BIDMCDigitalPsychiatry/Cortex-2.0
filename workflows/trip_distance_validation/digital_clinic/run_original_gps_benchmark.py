from pathlib import Path
import argparse
import hashlib
import json
import runpy
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from cortex2_engine.features.gps_trip_features import (
    compute_smoothed_trip_path_distance,
)

ROOT = Path("outputs/trip_distance_validation/digital_clinic")
CACHE = ROOT / "cleaned_gps"
MANIFEST = ROOT / "full_benchmark/benchmark_manifest.csv"
OUT = ROOT / "original_gps_benchmark"
PARTICIPANTS = OUT / "participants"

GEO_PATH = Path(
    "workflows/trip_distance_validation/geolife/"
    "run_sampling_degradation_benchmark.py"
)

INTERVALS = (5, 10, 30, 60, 120, 300)
Q_VALUES = (0.5, 1.0, 2.0)

geo = runpy.run_path(str(GEO_PATH))


def timestamp_ms(value):
    return int(
        pd.Timestamp(value).to_datetime64()
        .astype("datetime64[ms]").astype("int64")
    )


def load_reference(row):
    path = CACHE / row.uid / "gps_cleaned.parquet"

    dataset = ds.dataset(str(path), format="parquet")
    table = dataset.to_table(
        filter=(
            (ds.field("timestamp") >= int(row.start_ms))
            & (ds.field("timestamp") <= int(row.end_ms))
        ),
        columns=["timestamp", "latitude", "longitude", "accuracy"],
    )

    df = (
        table.to_pandas()
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )

    if len(df) < 2:
        raise ValueError("Insufficient reference points")

    df["timestamp"] = (
        pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        .dt.tz_localize(None)
    )

    return df


def evaluate_segment(row):
    reference = load_reference(row)
    reference_distance = float(
        geo["raw_path_distance_m"](reference)
    )

    accuracy = pd.to_numeric(
        reference["accuracy"], errors="coerce"
    )

    rows = []

    for interval in INTERVALS:
        # Exactly the same sampling function as GeoLife.
        sampled = geo["deterministic_downsample"](
            reference, interval
        )

        # No added noise and no replacement of GPS accuracy.
        edges = geo["build_cortex_edges"](sampled)

        raw_all = float(
            geo["raw_path_distance_m"](sampled)
        )
        raw_supported = float(
            geo["supported_raw_distance_m"](edges)
        )
        legacy = float(
            geo["legacy_displacement_m"](edges)
        )
        support = float(
            geo["supported_fraction"](edges)
        )

        result = {
            "uid": row.uid,
            "segment_id": int(row.segment_id),
            "sampling_interval_s": interval,
            "reference_distance_m": reference_distance,
            "reference_n_points": len(reference),
            "n_sampled_points": len(sampled),
            "reference_duration_s": (
                timestamp_ms(reference.timestamp.iloc[-1])
                - timestamp_ms(reference.timestamp.iloc[0])
            ) / 1000.0,
            "reference_median_accuracy_m": (
                float(accuracy[accuracy > 0].median())
            ),
            "sampled_invalid_accuracy_points": int(
                (
                    ~np.isfinite(
                        pd.to_numeric(
                            sampled["accuracy"], errors="coerce"
                        )
                    )
                    |
                    (
                        pd.to_numeric(
                            sampled["accuracy"], errors="coerce"
                        ) <= 0
                    )
                ).sum()
            ),
            "supported_fraction": support,
            "raw_all_distance_m": raw_all,
            "raw_supported_distance_m": raw_supported,
            "legacy_supported_displacement_m": legacy,
        }

        start_ms = timestamp_ms(sampled.timestamp.iloc[0])
        end_ms = timestamp_ms(sampled.timestamp.iloc[-1])

        for q in Q_VALUES:
            smooth = compute_smoothed_trip_path_distance(
                edges,
                trip_start_ms=start_ms,
                trip_end_ms=end_ms,
                acceleration_noise_density_m_s1p5=q,
            )

            label = str(q).replace(".", "_")
            result[f"smooth_{label}_m"] = (
                smooth["path_distance_smooth_obs_m"]
            )
            result[f"smooth_{label}_coverage"] = (
                smooth["smoothing_coverage_fraction"]
            )
            result[f"smooth_{label}_blocks"] = (
                smooth["n_smoothed_blocks"]
            )
            result[f"smooth_{label}_failed_blocks"] = (
                smooth["n_unsmoothed_blocks"]
            )

        rows.append(result)

    return rows


def process_participant(uid, selection):
    dest = PARTICIPANTS / uid
    dest.mkdir(parents=True, exist_ok=True)

    final = dest / "benchmark.csv"
    marker = dest / "COMPLETE"

    if marker.exists() and final.exists():
        return None

    start = time.time()
    rows = []

    for row in selection.itertuples(index=False):
        rows.extend(evaluate_segment(row))

    result = pd.DataFrame(rows)
    expected = len(selection) * len(INTERVALS)

    if len(result) != expected:
        raise RuntimeError(
            f"Expected {expected} records, obtained {len(result)}"
        )

    temp = dest / "benchmark.csv.tmp"
    result.to_csv(temp, index=False)
    temp.replace(final)

    summary = {
        "uid": uid,
        "segments": len(selection),
        "records": len(result),
        "finite_smooth_0_5": int(
            np.isfinite(result["smooth_0_5_m"]).sum()
        ),
        "elapsed_s": round(time.time() - start, 1),
    }

    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    marker.write_text("complete\n")
    return summary


def aggregate():
    files = sorted(
        p for p in PARTICIPANTS.glob("U*/benchmark.csv")
        if (p.parent / "COMPLETE").exists()
    )

    if not files:
        return

    df = pd.concat(
        [pd.read_csv(p) for p in files],
        ignore_index=True,
    )

    df.to_parquet(
        OUT / "all_benchmark_records.parquet",
        index=False,
    )

    methods = {
        "Raw GPS": "raw_all_distance_m",
        "Raw supported": "raw_supported_distance_m",
        "Legacy Cortex": "legacy_supported_displacement_m",
        "Kalman/RTS 0.5": "smooth_0_5_m",
        "Kalman/RTS 1.0": "smooth_1_0_m",
        "Kalman/RTS 2.0": "smooth_2_0_m",
    }

    summary_rows = []

    for interval, group in df.groupby("sampling_interval_s"):
        for name, column in methods.items():
            valid = (
                np.isfinite(group[column])
                & np.isfinite(group["reference_distance_m"])
            )

            sub = group.loc[valid].copy()

            if sub.empty:
                continue

            sub["absolute_error"] = (
                sub[column] - sub["reference_distance_m"]
            ).abs()

            per_person = (
                sub.groupby("uid")["absolute_error"].mean()
            )

            summary_rows.append({
                "sampling_s": interval,
                "method": name,
                "n_participants": len(per_person),
                "availability_pct": round(
                    100 * valid.mean(), 2
                ),
                "participant_mean_MAE_m": round(
                    per_person.mean(), 2
                ),
                "participant_median_MAE_m": round(
                    per_person.median(), 2
                ),
                "median_supported_fraction": round(
                    group.supported_fraction.median(), 3
                ),
            })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUT / "participant_level_summary.csv",
        index=False,
    )

    print("\n=== ORIGINAL DIGITAL CLINIC GPS RESULTS ===")
    print("Participants:", df.uid.nunique())
    print("Reference segments:",
          df[["uid", "segment_id"]].drop_duplicates().shape[0])
    print("Experimental records:", len(df))
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, default=0)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    PARTICIPANTS.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    groups = list(manifest.groupby("uid", sort=True))

    # Preserve the experiment definition and source code hashes.
    files = [
        Path(__file__),
        GEO_PATH,
        Path("src/cortex2_engine/features/gps_trip_features.py"),
        Path("src/cortex2_engine/features/gps_intervals.py"),
        Path("src/cortex2_engine/features/gps_spatial_semantics.py"),
        Path("src/cortex2_engine/features/gps_trajectory_plausibility.py"),
        MANIFEST,
    ]

    config = {
        "intervals_s": INTERVALS,
        "q_values": Q_VALUES,
        "noise_added": False,
        "reference": "dense_observed_gps",
        "source_hashes": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    }

    config_file = OUT / "run_configuration.json"

    if config_file.exists():
        saved = json.loads(config_file.read_text())
        if saved != json.loads(json.dumps(config)):
            raise RuntimeError(
                "Code or benchmark manifest changed. "
                "Existing checkpoints must be reviewed."
            )
    else:
        config_file.write_text(
            json.dumps(config, indent=2)
        )

    if args.pilot:
        groups = groups[:args.pilot]

    print(
        f"Processing {len(groups)} participants "
        f"from a frozen {len(manifest)}-segment manifest",
        flush=True,
    )

    for i, (uid, selection) in enumerate(groups, 1):
        try:
            result = process_participant(uid, selection)

            if result is None:
                print(
                    f"[{i}/{len(groups)}] {uid} SKIP",
                    flush=True,
                )
            else:
                print(
                    f"[{i}/{len(groups)}] {uid} "
                    f"records={result['records']} "
                    f"finite_smooth={result['finite_smooth_0_5']} "
                    f"time={result['elapsed_s']}s",
                    flush=True,
                )

        except Exception as exc:
            print(
                f"[{i}/{len(groups)}] {uid} FAILED: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            with (OUT / "failures.log").open("a") as f:
                f.write(f"{uid}: {type(exc).__name__}: {exc}\n")

    aggregate()


if __name__ == "__main__":
    main()
