from pathlib import Path
import argparse
import hashlib
import json
import runpy

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from cortex2_engine.features.gps_gap_imputation import (
    ImputationConfig,
    impute_timelines,
    pool_multiple_imputations,
    _haversine,
)
from cortex2_engine.features.gps_trip_features import (
    compute_smoothed_trip_path_distance,
)

ROOT = Path("outputs/trip_distance_validation/digital_clinic")
CACHE = ROOT / "cleaned_gps"
MANIFEST = ROOT / "full_benchmark/benchmark_manifest.csv"
OUT = ROOT / "full_pipeline_masked_validation"
GEO = runpy.run_path(
    "workflows/trip_distance_validation/geolife/"
    "run_sampling_degradation_benchmark.py"
)

OUT.mkdir(parents=True, exist_ok=True)


def read_gps(uid, start_ms, end_ms):
    dataset = ds.dataset(
        str(CACHE / uid / "gps_cleaned.parquet"),
        format="parquet",
    )
    table = dataset.to_table(
        columns=["timestamp", "latitude", "longitude", "accuracy"],
        filter=(
            (ds.field("timestamp") >= int(start_ms))
            & (ds.field("timestamp") <= int(end_ms))
        ),
    )
    return (
        table.to_pandas()
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )


def path_distance(fixes):
    if len(fixes) < 2:
        return np.nan
    a = fixes[["latitude", "longitude"]].to_numpy(float)
    return float(
        np.sum(
            _haversine(
                a[:-1, 0], a[:-1, 1],
                a[1:, 0], a[1:, 1],
            )
        )
    )


def smooth_distance(fixes):
    if len(fixes) < 2:
        return np.nan

    frame = fixes.copy()
    frame["timestamp"] = pd.to_datetime(
        frame["timestamp"], unit="ms", utc=True
    ).dt.tz_localize(None)

    edges = GEO["build_cortex_edges"](frame)

    result = compute_smoothed_trip_path_distance(
        edges,
        trip_start_ms=int(fixes.timestamp.iloc[0]),
        trip_end_ms=int(fixes.timestamp.iloc[-1]),
        acceleration_noise_density_m_s1p5=1.0,
    )
    return result["path_distance_smooth_obs_m"]


def build_donors(fixes, exclude_start, exclude_end, max_donors=60):
    # Exclude the entire reference source segment, not just hidden fixes.
    outside = fixes.loc[
        (fixes.timestamp < exclude_start)
        | (fixes.timestamp > exclude_end)
    ].copy()

    if outside.empty:
        return []

    t = outside.timestamp.to_numpy(np.int64)
    cuts = np.r_[
        0,
        np.flatnonzero(np.diff(t) > 60_000) + 1,
        len(outside),
    ]

    donors = []
    for start, end in zip(cuts[:-1], cuts[1:]):
        part = outside.iloc[start:end].reset_index(drop=True)

        if len(part) < 3:
            continue
        if part.timestamp.iloc[-1] - part.timestamp.iloc[0] < 60_000:
            continue

        donors.append(part)

    # Deterministic, bounded pilot workload.
    donors.sort(
        key=lambda d: (
            -len(d),
            int(d.timestamp.iloc[0]),
        )
    )
    return donors[:max_donors]


def select_mask(reference, duration_ms=120_000, fraction=0.5):
    t = reference.timestamp.to_numpy(np.int64)
    midpoint = int(t[0] + fraction * (t[-1] - t[0]))

    li = int(np.argmin(abs(t - (midpoint - duration_ms // 2))))
    ri = int(np.argmin(abs(t - (midpoint + duration_ms // 2))))

    if li < 2 or ri >= len(t) - 2 or ri <= li + 3:
        raise ValueError("Insufficient observations around mask")

    if abs(int(t[ri] - t[li]) - duration_ms) > 30_000:
        raise ValueError("Could not construct two-minute gap")

    withheld = reference.iloc[li:ri + 1].copy()

    if np.diff(withheld.timestamp.to_numpy(np.int64)).max() > 60_000:
        raise ValueError("Withheld reference is not continuous")

    masked = pd.concat([
        reference.iloc[:li + 1],
        reference.iloc[ri:],
    ], ignore_index=True)

    return masked, withheld


def run_one(uid, row, fraction=0.5):
    reference = read_gps(uid, row.start_ms, row.end_ms)
    if len(reference) < 12:
        raise ValueError("Reference too short")

    masked, withheld = select_mask(reference, fraction=fraction)

    # Donors are drawn from other recorded periods of this participant.
    # The full reference segment is excluded.
    day = 86_400_000
    surrounding = read_gps(
        uid,
        int(row.start_ms) - day,
        int(row.end_ms) + day,
    )
    donors = build_donors(
        surrounding,
        int(row.start_ms),
        int(row.end_ms),
    )

    cfg = ImputationConfig(
        m=20,
        seed=int(
            hashlib.sha256(uid.encode()).hexdigest()[:8], 16
        ),
    )

    timelines, diagnostics = impute_timelines(
        masked,
        donors,
        config=cfg,
        window_start_ms=int(reference.timestamp.iloc[0]),
        window_end_ms=int(reference.timestamp.iloc[-1]),
    )

    t0 = int(withheld.timestamp.iloc[0])
    t1 = int(withheld.timestamp.iloc[-1])
    truth = path_distance(withheld)
    endpoint = float(_haversine(
        withheld.latitude.iloc[0],
        withheld.longitude.iloc[0],
        withheld.latitude.iloc[-1],
        withheld.longitude.iloc[-1],
    ))

    # Smooth only measured GPS intervals.
    # The masked gap is unsupported (>60 s), so the
    # smoother does not connect its two endpoints.
    observed_smooth = smooth_distance(masked)

    all_draws = []

    for i, timeline in enumerate(timelines):
        timeline = timeline.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        portion = timeline.loc[
            timeline.timestamp.between(t0, t1)
        ].copy()

        n_imputed = (
            int(portion.imputed.fillna(False).sum())
            if "imputed" in portion.columns else 0
        )

        resolved = n_imputed > 0

        if resolved:
            gap_distance = path_distance(portion)

            # Existing implementation:
            # smooth real and synthetic positions together.
            current_full = smooth_distance(timeline)

            # Proposed separated integration:
            # smooth measured intervals only, then add
            # the imputed missing-distance contribution.
            separated_full = (
                observed_smooth + gap_distance
                if np.isfinite(observed_smooth)
                and np.isfinite(gap_distance)
                else np.nan
            )
        else:
            gap_distance = np.nan
            current_full = np.nan
            separated_full = np.nan

        all_draws.append({
            "imputation": i,
            "resolved": resolved,
            "imputed_points": n_imputed,
            "gap_distance_raw_m": gap_distance,
            "full_distance_smooth_m": current_full,
            "separated_full_distance_m": separated_full,
        })

    draws = pd.DataFrame(all_draws)

    # Distinguish uncertainty spread from formal confidence intervals.
    pooled = pool_multiple_imputations(
        draws[[
            "imputation",
            "gap_distance_raw_m",
            "full_distance_smooth_m",
            "separated_full_distance_m",
        ]]
    )

    raw_pool = pooled.loc[
        pooled.feature.eq("gap_distance_raw_m")
    ]

    estimate = (
        float(raw_pool.estimate.iloc[0])
        if not raw_pool.empty else np.nan
    )

    current_mean = float(
        draws["full_distance_smooth_m"].mean()
    )
    separated_mean = float(
        draws["separated_full_distance_m"].mean()
    )

    reference_full = path_distance(reference)

    valid_gap_distances = (
        draws.loc[
            draws.resolved, "gap_distance_raw_m"
        ].dropna()
    )

    distinct_gap_distances = int(
        valid_gap_distances.round(6).nunique()
    )

    def absolute_error(estimate, reference_value):
        if not (
            np.isfinite(estimate)
            and np.isfinite(reference_value)
        ):
            return np.nan
        return abs(estimate - reference_value)

    return {
        "uid": uid,
        "segment_id": int(row.segment_id),
        "mask_position": fraction,
        "n_reference_points": len(reference),
        "n_withheld_points": len(withheld) - 2,
        "n_donors": len(donors),
        "observed_only_smooth_m": observed_smooth,
        "current_full_smooth_m": current_mean,
        "separated_full_distance_m": separated_mean,
        "current_full_abs_error_m": absolute_error(
            current_mean, reference_full
        ),
        "separated_full_abs_error_m": absolute_error(
            separated_mean, reference_full
        ),
        "current_minus_separated_m": (
            current_mean - separated_mean
            if np.isfinite(current_mean)
            and np.isfinite(separated_mean)
            else np.nan
        ),
        "distinct_imputed_gap_distances": distinct_gap_distances,
        "n_draws": len(draws),
        "resolved_draws": int(draws.resolved.sum()),
        "reference_gap_distance_m": truth,
        "endpoint_distance_m": endpoint,
        "endpoint_absolute_error_m": abs(endpoint - truth),
        "imputed_gap_distance_m": estimate,
        "imputed_gap_absolute_error_m": (
            abs(estimate - truth) if np.isfinite(estimate)
            else np.nan
        ),
        "mean_full_smoothed_distance_m": (
            float(draws.full_distance_smooth_m.mean())
            if draws.resolved.any() else np.nan
        ),
        "reference_full_distance_m": path_distance(reference),
        "diagnostic_types": json.dumps(
            diagnostics.gap_type.value_counts().to_dict()
            if not diagnostics.empty else {}
        ),
        "interval_type": (
            str(raw_pool.interval_type.iloc[0])
            if not raw_pool.empty else "unavailable"
        ),
    }




def main():
    audit = pd.read_csv(OUT / "masked_gap_reference_audit.csv")
    manifest = pd.read_csv(MANIFEST)

    required = {"uid", "segment_id", "mask_position"}
    missing = required - set(audit.columns)
    if missing:
        raise ValueError(f"Missing audit columns: {sorted(missing)}")

    selected = audit.merge(
        manifest[["uid", "segment_id", "start_ms", "end_ms"]],
        on=["uid", "segment_id"],
        how="inner",
        validate="many_to_one",
    )

    selected = selected.drop_duplicates(
        ["uid", "segment_id", "mask_position"]
    ).reset_index(drop=True)

    output = OUT / "full_cohort_results_ground200.csv"

    if output.exists():
        results = pd.read_csv(output).to_dict("records")
    else:
        results = []

    completed = {
        (str(r["uid"]), int(r["segment_id"]), float(r["mask_position"]))
        for r in results
    }

    print("=== FULL DIGITAL CLINIC VALIDATION ===", flush=True)
    print("Audited cases:", len(selected), flush=True)
    print("Previously completed:", len(completed), flush=True)

    for index, row in enumerate(selected.itertuples(index=False), 1):
        key = (
            str(row.uid),
            int(row.segment_id),
            float(row.mask_position),
        )

        if key in completed:
            continue

        try:
            result = run_one(
                row.uid,
                row,
                fraction=float(row.mask_position),
            )
            result["error"] = ""

        except Exception as exc:
            result = {
                "uid": row.uid,
                "segment_id": int(row.segment_id),
                "mask_position": float(row.mask_position),
                "error": f"{type(exc).__name__}: {exc}",
            }

        results.append(result)
        completed.add(key)

        # Checkpoint each completed case.
        pd.DataFrame(results).to_csv(output, index=False)

        print(
            f"[{index}/{len(selected)}] {row.uid} "
            f"segment={row.segment_id} "
            f"resolved={result.get('resolved_draws', 0)} "
            f"error={result.get('error', '')}",
            flush=True,
        )

    df = pd.DataFrame(results)
    valid = df.loc[df.error.fillna("").eq("")].copy()

    resolved = valid.loc[
        pd.to_numeric(
            valid.imputed_gap_distance_m, errors="coerce"
        ).notna()
    ]

    paired = valid.dropna(subset=[
        "current_full_abs_error_m",
        "separated_full_abs_error_m",
    ])

    print("\n=== FINAL COHORT RESULTS ===")
    print("Total audited cases:", len(selected))
    print("Successfully evaluated:", len(valid))
    print("Reconstructed gaps:", len(resolved))
    print("Unresolved or failed:", len(selected) - len(resolved))

    if len(valid):
        print(
            "Endpoint MAE (m):",
            valid.endpoint_absolute_error_m.mean(),
        )

    if len(resolved):
        print(
            "Imputation MAE (m):",
            resolved.imputed_gap_absolute_error_m.mean(),
        )

    if len(paired):
        print("Matched full-distance cases:", len(paired))
        print(
            "Previous completed-timeline MAE (m):",
            paired.current_full_abs_error_m.mean(),
        )
        print(
            "Separated observed + imputed MAE (m):",
            paired.separated_full_abs_error_m.mean(),
        )

    print("\nResults:", output)



if __name__ == "__main__":
    main()
