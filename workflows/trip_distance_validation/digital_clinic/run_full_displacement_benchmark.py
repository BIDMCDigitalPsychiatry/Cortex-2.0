from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from cortex2_engine.features.gps_trip_features import (
    compute_smoothed_trip_path_distance,
)

ROOT = Path("outputs/trip_distance_validation/digital_clinic")
CACHE = ROOT / "cleaned_gps"
OUT = ROOT / "full_benchmark"
RESULTS = OUT / "participants"
MANIFEST = OUT / "benchmark_manifest.csv"

GEO_FILE = Path(
    "workflows/trip_distance_validation/geolife/"
    "run_sampling_degradation_benchmark.py"
)

INTERVALS = (5, 10, 30, 60, 120, 300)
ACCURACIES = (5.0, 15.0, 30.0)
Q_VALUES = (0.5, 1.0, 2.0)
N_REPLICATES = 5
SEGMENTS_PER_PARTICIPANT = 2
MAX_REFERENCE_WINDOW_S = 1800
SEED = 20261116

geo = runpy.run_path(str(GEO_FILE))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration():
    source_files = [
        GEO_FILE,
        Path("src/cortex2_engine/features/gps_trip_features.py"),
        Path("src/cortex2_engine/features/gps_intervals.py"),
        Path("src/cortex2_engine/features/gps_spatial_semantics.py"),
        Path("src/cortex2_engine/features/gps_trajectory_plausibility.py"),
        Path(__file__),
    ]

    return {
        "sampling_intervals_s": list(INTERVALS),
        "accuracy68_levels_m": list(ACCURACIES),
        "acceleration_noise_density_grid": list(Q_VALUES),
        "replicates": N_REPLICATES,
        "segments_per_participant": SEGMENTS_PER_PARTICIPANT,
        "max_reference_window_s": MAX_REFERENCE_WINDOW_S,
        "random_seed": SEED,
        "code_hashes": {
            str(p): file_hash(p) for p in source_files
        },
    }


def verify_environment():
    from cortex2_engine.features.gps_intervals import (
        build_gps_intervals,
    )

    # Catch the Pandas 3 timestamp-unit bug before processing.
    example_ms = 1749694564332
    test = pd.DataFrame({
        "timestamp": pd.to_datetime(
            [example_ms, example_ms + 1000],
            unit="ms",
            utc=True,
        ).tz_localize(None),
        "latitude": [42.35, 42.351],
        "longitude": [-71.2, -71.201],
        "accuracy": [15.0, 15.0],
    })

    raw = geo["to_cortex_raw"](test)
    actual = int(raw.timestamp.iloc[0])

    if actual != example_ms:
        raise RuntimeError(
            f"Incorrect timestamp conversion: "
            f"{actual} != {example_ms}"
        )

    if geo["CORTEX_MAX_GAP_MS"] != 60_000:
        raise RuntimeError("GeoLife support threshold changed")

    if not callable(build_gps_intervals):
        raise RuntimeError("Cortex intervals unavailable")

    print("PASS: timestamp conversion and Cortex imports",
          flush=True)


def build_manifest():
    if MANIFEST.exists():
        print("Using frozen benchmark manifest", flush=True)
        return pd.read_csv(MANIFEST)

    source = ROOT / "reference_candidate_cohort_summary.csv"
    candidates = pd.read_csv(source)

    candidates = candidates[
        candidates["candidate_300s"]
        .astype(str).str.lower().eq("true")
    ].copy()

    selected = []

    for uid, group in candidates.groupby("uid", sort=True):
        cache_file = CACHE / uid / "gps_cleaned.parquet"
        marker = CACHE / uid / "COMPLETE"

        if not (marker.exists() and cache_file.exists()):
            raise RuntimeError(
                f"Missing completed GPS cache: {uid}"
            )

        group = group.sort_values(
            ["start_ms", "segment_id"]
        ).reset_index(drop=True)

        seed = int.from_bytes(
            hashlib.sha256(
                f"{SEED}:{uid}:selection".encode()
            ).digest()[:8],
            "little",
        )

        rng = np.random.default_rng(seed)

        indices = rng.choice(
            len(group),
            size=min(SEGMENTS_PER_PARTICIPANT, len(group)),
            replace=False,
        )

        for index in sorted(indices):
            r = group.iloc[index]

            start_ms = int(r.start_ms)
            end_ms = min(
                int(r.end_ms),
                start_ms + MAX_REFERENCE_WINDOW_S * 1000,
            )

            selected.append({
                "uid": uid,
                "segment_id": int(r.segment_id),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "original_segment_end_ms": int(r.end_ms),
                "selection": "seeded_random",
            })

    manifest = pd.DataFrame(selected).sort_values(
        ["uid", "segment_id"]
    ).reset_index(drop=True)

    OUT.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST, index=False)

    print("Created frozen benchmark manifest", flush=True)
    return manifest


def load_reference(row):
    path = CACHE / row.uid / "gps_cleaned.parquet"

    dataset = ds.dataset(str(path), format="parquet")

    table = dataset.to_table(
        filter=(
            (ds.field("timestamp") >= int(row.start_ms))
            &
            (ds.field("timestamp") <= int(row.end_ms))
        ),
        columns=[
            "timestamp", "latitude",
            "longitude", "accuracy"
        ],
    )

    df = table.to_pandas()

    df = (
        df.sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )

    if len(df) < 2:
        raise ValueError("Reference has fewer than 2 points")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], unit="ms", utc=True
    ).dt.tz_localize(None)

    return df


def timestamp_ms(value):
    return int(
        pd.Timestamp(value)
        .to_datetime64()
        .astype("datetime64[ms]")
        .astype("int64")
    )


def noise_seed(uid, segment_id, interval, accuracy, replicate):
    key = (
        f"{SEED}:{uid}:{segment_id}:"
        f"{interval}:{accuracy}:{replicate}"
    )
    return int.from_bytes(
        hashlib.sha256(key.encode()).digest()[:8],
        "little",
    )


def evaluate_segment(row):
    reference = load_reference(row)

    reference_distance = float(
        geo["raw_path_distance_m"](reference)
    )

    result_rows = []

    start_time = timestamp_ms(
        reference.timestamp.iloc[0]
    )
    end_time = timestamp_ms(
        reference.timestamp.iloc[-1]
    )

    for interval in INTERVALS:
        sampled = geo["deterministic_downsample"](
            reference, interval
        )

        for accuracy in ACCURACIES:
            for replicate in range(N_REPLICATES):
                rng = np.random.default_rng(
                    noise_seed(
                        row.uid,
                        int(row.segment_id),
                        interval,
                        accuracy,
                        replicate,
                    )
                )

                degraded = geo["add_controlled_noise"](
                    sampled, accuracy, rng
                )

                edges = geo["build_cortex_edges"](
                    degraded
                )

                raw_all = float(
                    geo["raw_path_distance_m"](degraded)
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

                out = {
                    "uid": row.uid,
                    "segment_id": int(row.segment_id),
                    "sampling_interval_s": interval,
                    "accuracy68_m": accuracy,
                    "replicate": replicate,
                    "reference_n_points": len(reference),
                    "reference_duration_s": (
                        (end_time - start_time) / 1000.0
                    ),
                    "reference_distance_m": reference_distance,
                    "n_sampled_points": len(degraded),
                    "supported_fraction": support,
                    "raw_all_distance_m": raw_all,
                    "raw_supported_distance_m": raw_supported,
                    "legacy_supported_displacement_m": legacy,
                }

                for q in Q_VALUES:
                    smoothed = (
                        compute_smoothed_trip_path_distance(
                            edges,
                            trip_start_ms=timestamp_ms(
                                degraded.timestamp.iloc[0]
                            ),
                            trip_end_ms=timestamp_ms(
                                degraded.timestamp.iloc[-1]
                            ),
                            acceleration_noise_density_m_s1p5=q,
                        )
                    )

                    label = str(q).replace(".", "_")

                    out[f"smooth_{label}_m"] = (
                        smoothed["path_distance_smooth_obs_m"]
                    )
                    out[f"smooth_{label}_coverage"] = (
                        smoothed["smoothing_coverage_fraction"]
                    )
                    out[f"smooth_{label}_blocks"] = (
                        smoothed["n_smoothed_blocks"]
                    )
                    out[f"smooth_{label}_failed_blocks"] = (
                        smoothed["n_unsmoothed_blocks"]
                    )

                result_rows.append(out)

    return result_rows


def process_participant(uid, selection):
    dest = RESULTS / uid
    dest.mkdir(parents=True, exist_ok=True)

    final = dest / "benchmark.csv"
    marker = dest / "COMPLETE"

    if marker.exists() and final.exists():
        return None

    started = time.time()
    rows = []

    for row in selection.itertuples(index=False):
        rows.extend(evaluate_segment(row))

    result = pd.DataFrame(rows)

    if result.empty:
        raise RuntimeError("No benchmark records generated")

    # A completed checkpoint must contain the full
    # experimental grid for the selected segments.
    expected = (
        len(selection)
        * len(INTERVALS)
        * len(ACCURACIES)
        * N_REPLICATES
    )

    if len(result) != expected:
        raise RuntimeError(
            f"Expected {expected} rows, got {len(result)}"
        )

    temp = dest / "benchmark.csv.tmp"
    result.to_csv(temp, index=False)
    temp.replace(final)

    summary = {
        "uid": uid,
        "segments": len(selection),
        "records": len(result),
        "seconds": round(time.time() - started, 1),
        "finite_smoothed_estimates": int(
            np.isfinite(
                result["smooth_1_0_m"]
            ).sum()
        ),
    }

    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    # Written last so interrupted participants rerun.
    marker.write_text("complete\n")

    return summary


def aggregate():
    files = sorted(
        RESULTS.glob("U*/benchmark.csv")
    )

    completed_files = [
        p for p in files
        if (p.parent / "COMPLETE").exists()
    ]

    if not completed_files:
        return

    frames = [
        pd.read_csv(p)
        for p in completed_files
    ]

    combined = pd.concat(
        frames, ignore_index=True
    )

    # Pooling is for convenience; final inference must
    # account for participant-level clustering.
    combined.to_parquet(
        OUT / "all_benchmark_records.parquet",
        index=False,
    )

    methods = [
        "raw_all_distance_m",
        "raw_supported_distance_m",
        "legacy_supported_displacement_m",
        "smooth_0_5_m",
        "smooth_1_0_m",
        "smooth_2_0_m",
    ]

    rows = []

    for method in methods:
        data = combined.copy()

        estimate = pd.to_numeric(
            data[method], errors="coerce"
        )
        reference = data["reference_distance_m"]

        valid = (
            np.isfinite(estimate)
            & np.isfinite(reference)
        )

        errors = (
            estimate[valid] - reference[valid]
        )

        rows.append({
            "method": method,
            "n_valid": int(valid.sum()),
            "availability_fraction": float(valid.mean()),
            "mae_m": float(np.abs(errors).mean())
                if valid.any() else np.nan,
            "rmse_m": float(np.sqrt(
                np.mean(errors ** 2)
            )) if valid.any() else np.nan,
            "bias_m": float(errors.mean())
                if valid.any() else np.nan,
        })

    pd.DataFrame(rows).to_csv(
        OUT / "preliminary_pooled_summary.csv",
        index=False,
    )

    print(
        f"\nAggregated {len(completed_files)} participants",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot",
        type=int,
        default=0,
        help="Process only the first N participants",
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    verify_environment()

    config_path = OUT / "run_configuration.json"
    current = configuration()

    if config_path.exists():
        previous = json.loads(
            config_path.read_text()
        )
        if previous != current:
            raise RuntimeError(
                "Benchmark code or configuration changed. "
                "Existing checkpoints cannot be silently reused."
            )
    else:
        config_path.write_text(
            json.dumps(current, indent=2)
        )

    manifest = build_manifest()

    groups = list(
        manifest.groupby("uid", sort=True)
    )

    total = len(groups)

    if args.pilot:
        groups = groups[:args.pilot]

    print(
        f"Selected participants: {total} | "
        f"Segments: {len(manifest)}",
        flush=True,
    )
    print(
        f"Participants in this invocation: {len(groups)}",
        flush=True,
    )

    for i, (uid, selection) in enumerate(groups, 1):
        try:
            result = process_participant(
                uid, selection
            )

            if result is None:
                print(
                    f"[{i}/{len(groups)}] {uid} SKIP",
                    flush=True,
                )
            else:
                print(
                    f"[{i}/{len(groups)}] {uid} "
                    f"segments={result['segments']} "
                    f"records={result['records']} "
                    f"finite_smooth={result['finite_smoothed_estimates']} "
                    f"time={result['seconds']}s",
                    flush=True,
                )

        except Exception as exc:
            print(
                f"[{i}/{len(groups)}] {uid} "
                f"FAILED: {type(exc).__name__}: {exc}",
                flush=True,
            )
            with (OUT / "failures.log").open("a") as f:
                f.write(
                    f"{uid}: {type(exc).__name__}: {exc}\n"
                )

    aggregate()

    completed = len(
        list(RESULTS.glob("U*/COMPLETE"))
    )

    print(
        f"\nCompleted checkpoints: {completed}/{total}",
        flush=True,
    )


if __name__ == "__main__":
    main()
