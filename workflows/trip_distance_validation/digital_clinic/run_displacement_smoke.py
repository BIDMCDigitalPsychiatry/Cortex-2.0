from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from cortex2_engine.features.gps_trip_features import (
    compute_smoothed_trip_path_distance,
)

ROOT = Path("outputs/trip_distance_validation/digital_clinic")
CACHE = ROOT / "cleaned_gps"
OUT = ROOT / "displacement_smoke"
MANIFEST = ROOT / "displacement_smoke_manifest.csv"

INTERVALS = [5, 10, 30, 60]
ACCURACY68_M = 15.0
Q = 1.0
MAX_GAP_S = 60.0
MAX_SPEED_KMH = 1000.0
R = 6371008.8
SIGMA = ACCURACY68_M / np.sqrt(-2 * np.log(1 - 0.68))


def haversine(lat1, lon1, lat2, lon2):
    a = np.deg2rad(lat1)
    b = np.deg2rad(lat2)
    dlat = b - a
    dlon = np.deg2rad(lon2 - lon1)
    h = (
        np.sin(dlat / 2) ** 2
        + np.cos(a) * np.cos(b) * np.sin(dlon / 2) ** 2
    )
    return 2 * R * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def select_segment(row):
    path = CACHE / row.uid / "gps_cleaned.parquet"
    data = ds.dataset(str(path), format="parquet")

    table = data.to_table(
        filter=(
            (ds.field("timestamp") >= int(row.start_ms))
            & (ds.field("timestamp") <= int(row.end_ms))
        ),
        columns=["timestamp", "latitude", "longitude", "accuracy"],
    )

    df = table.to_pandas().sort_values("timestamp")
    df = df.drop_duplicates("timestamp").reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("Insufficient reference points")
    return df


def reference_distance(df):
    t = df.timestamp.to_numpy(dtype=np.int64)
    lat = df.latitude.to_numpy(dtype=float)
    lon = df.longitude.to_numpy(dtype=float)

    dt = np.diff(t) / 1000
    d = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])

    with np.errstate(divide="ignore", invalid="ignore"):
        speed = d / dt * 3.6

    good = (
        (dt > 0)
        & (dt <= 5)
        & np.isfinite(d)
        & (speed <= MAX_SPEED_KMH)
    )
    return float(d[good].sum())


def downsample(df, interval_s):
    t = df.timestamp.to_numpy(dtype=np.int64)
    grid = np.arange(t[0], t[-1] + 1, interval_s * 1000)
    indices = np.searchsorted(t, grid, side="left")
    indices = np.unique(indices[indices < len(t)])

    if indices[-1] != len(t) - 1:
        indices = np.append(indices, len(t) - 1)

    return df.iloc[indices].reset_index(drop=True)


def add_noise(df, seed):
    rng = np.random.default_rng(seed)
    out = df.copy()
    lat0 = float(out.latitude.mean())

    dx = rng.normal(0, SIGMA, len(out))
    dy = rng.normal(0, SIGMA, len(out))

    out["latitude"] = (
        out.latitude.to_numpy()
        + np.rad2deg(dy / R)
    )
    out["longitude"] = (
        out.longitude.to_numpy()
        + np.rad2deg(
            dx / (R * np.cos(np.deg2rad(lat0)))
        )
    )
    out["accuracy"] = ACCURACY68_M
    return out


def make_edges(df):
    t = df.timestamp.to_numpy(dtype=np.int64)
    lat = df.latitude.to_numpy(dtype=float)
    lon = df.longitude.to_numpy(dtype=float)
    acc = df.accuracy.to_numpy(dtype=float)

    duration = np.diff(t)
    dt = duration / 1000
    dist = haversine(
        lat[:-1], lon[:-1],
        lat[1:], lon[1:]
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        speed = dist / dt * 3.6

    supported = (
        (dt > 0)
        & (dt <= MAX_GAP_S)
        & np.isfinite(dist)
        & (speed <= MAX_SPEED_KMH)
    )

    return pd.DataFrame({
        "start_ms": t[:-1],
        "end_ms": t[1:],
        "duration_ms": duration,
        "start_latitude": lat[:-1],
        "start_longitude": lon[:-1],
        "end_latitude": lat[1:],
        "end_longitude": lon[1:],
        "start_accuracy_m": acc[:-1],
        "end_accuracy_m": acc[1:],
        "distance_m": dist,
        "supported": supported,
        "trajectory_status": np.where(
            speed > MAX_SPEED_KMH,
            "implausible_speed",
            "observed",
        ),
    })



def run_one(row):
    import importlib.util

    geolife_path = Path(
        "workflows/trip_distance_validation/geolife/"
        "run_sampling_degradation_benchmark.py"
    )

    spec = importlib.util.spec_from_file_location(
        "geolife_benchmark", geolife_path
    )
    geo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geo)

    df = select_segment(row)

    # GeoLife functions use datetime timestamps.
    # Digital Clinic cache stores Unix milliseconds.
    dense = df.copy()
    dense["timestamp"] = pd.to_datetime(
        dense["timestamp"], unit="ms", utc=True
    ).dt.tz_localize(None)

    reference = float(geo.raw_path_distance_m(dense))

    seed_base = int.from_bytes(
        hashlib.sha256(
            f"{row.uid}:{row.segment_id}".encode()
        ).digest()[:8],
        "little",
    )

    results = []

    for interval in [5, 10, 30, 60]:
        sampled = geo.deterministic_downsample(
            dense, interval
        )

        rng = np.random.default_rng(seed_base + interval)

        degraded = geo.add_controlled_noise(
            sampled, 15.0, rng
        )

        edges = geo.build_cortex_edges(degraded)

        raw_all = float(
            geo.raw_path_distance_m(degraded)
        )

        raw_supported = float(
            geo.supported_raw_distance_m(edges)
        )

        support = float(
            geo.supported_fraction(edges)
        )

        start_ms = int(
            degraded["timestamp"].iloc[0].timestamp() * 1000
        )
        end_ms = int(
            degraded["timestamp"].iloc[-1].timestamp() * 1000
        )

        row_out = {
            "uid": row.uid,
            "segment_id": int(row.segment_id),
            "interval_s": interval,
            "accuracy68_m": 15.0,
            "n_original_points": len(dense),
            "n_sampled_points": len(degraded),
            "reference_distance_m": reference,
            "raw_all_distance_m": raw_all,
            "raw_supported_distance_m": raw_supported,
            "supported_fraction": support,
            "raw_all_absolute_error_m": abs(
                raw_all - reference
            ),
            "raw_supported_absolute_error_m": abs(
                raw_supported - reference
            ),
        }

        for q in [0.5, 1.0, 2.0]:
            smooth = compute_smoothed_trip_path_distance(
                edges,
                trip_start_ms=start_ms,
                trip_end_ms=end_ms,
                acceleration_noise_density_m_s1p5=q,
            )

            label = str(q).replace(".", "_")
            value = smooth["path_distance_smooth_obs_m"]

            row_out[f"smooth_{label}_m"] = value

            row_out[f"smooth_{label}_mae_m"] = (
                abs(value - reference)
                if np.isfinite(value)
                else np.nan
            )

            row_out[f"smooth_{label}_coverage"] = (
                smooth["smoothing_coverage_fraction"]
            )

        results.append(row_out)

    return pd.DataFrame(results)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(MANIFEST)

    for row in manifest.itertuples(index=False):
        path = OUT / f"{row.uid}_{int(row.segment_id)}.csv"

        if path.exists():
            print(f"{row.uid}: SKIP (checkpoint exists)", flush=True)
            continue

        print(f"{row.uid}: processing", flush=True)
        result = run_one(row)

        temp = path.with_suffix(".csv.tmp")
        result.to_csv(temp, index=False)
        temp.replace(path)

        print(
            result[[
                "interval_s",
                "reference_distance_m",
                "raw_all_absolute_error_m",
                "raw_supported_absolute_error_m",
                "smooth_1_0_mae_m",
                "supported_fraction",
            ]].round(2).to_string(index=False),
            flush=True,
        )

    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()
