#!/usr/bin/env python3
"""Read-only Digital Clinic GPS reference pilot using GeoLife audit thresholds."""

from pathlib import Path
import re
import numpy as np
import pandas as pd

GPS_DIR = Path.home() / "dropbox_ali/Digital Clinic/passive/gps"
OUT = Path("outputs/trip_distance_validation/digital_clinic/reference_all_participants_first_file.csv")

GAPS = [5, 10, 30, 60]
MAX_SPEED_KMH = 1000.0
EARTH_RADIUS_M = 6_371_008.8
MAX_ROWS = 150_000
N_PARTICIPANTS = 283


def haversine(lat1, lon1, lat2, lon2):
    a1, a2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dlat = a2 - a1
    dlon = np.deg2rad(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(a1) * np.cos(a2) * np.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arctan2(
        np.sqrt(np.clip(a, 0, 1)),
        np.sqrt(np.clip(1 - a, 0, 1)),
    )


def audit(path, uid):
    columns = ["timestamp", "latitude", "longitude", "accuracy"]
    df = pd.read_csv(
        path, usecols=lambda col: col in columns, nrows=MAX_ROWS + 1
    )

    for col in ["timestamp", "latitude", "longitude"]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    truncated = len(df) > MAX_ROWS
    df = df.iloc[:MAX_ROWS].copy()
    n_raw = len(df)

    for col in columns:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    valid = (
        df["timestamp"].between(946684800000, 4102444800000)
        & df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    )

    df = (
        df.loc[valid]
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )

    row = {
        "uid": uid,
        "source_file": path.name,
        "rows_read": n_raw,
        "truncated": truncated,
        "valid_unique_points": len(df),
    }

    if len(df) < 2:
        return row

    t = df["timestamp"].to_numpy(dtype=float)
    lat = df["latitude"].to_numpy(dtype=float)
    lon = df["longitude"].to_numpy(dtype=float)

    dt = np.diff(t) / 1000.0
    dist = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])

    with np.errstate(divide="ignore", invalid="ignore"):
        speed = dist / dt * 3.6

    good = (
        np.isfinite(dt)
        & (dt > 0)
        & np.isfinite(dist)
        & (dist >= 0)
        & np.isfinite(speed)
        & (speed <= MAX_SPEED_KMH)
    )

    row.update({
        "duration_hours": round((t[-1] - t[0]) / 3_600_000, 3),
        "median_interval_s": round(float(np.median(dt)), 3),
        "pct_edges_le_5s": round(100 * float(np.mean(dt <= 5)), 2),
        "n_positive_distance_edges": int(np.sum(good & (dist > 0))),
        "n_speed_rejected": int(np.sum(np.isfinite(speed) & (speed > MAX_SPEED_KMH))),
    })

    if "accuracy" in df:
        accuracy = df["accuracy"].to_numpy(dtype=float)
        accuracy = accuracy[np.isfinite(accuracy) & (accuracy >= 0)]
        row["median_accuracy_m"] = (
            round(float(np.median(accuracy)), 2)
            if len(accuracy) else np.nan
        )

    for gap in GAPS:
        supported = good & (dt <= gap)
        row[f"edges_le_{gap}s"] = int(supported.sum())
        row[f"observed_hours_le_{gap}s"] = round(
            float(dt[supported].sum()) / 3600, 3
        )
        row[f"reference_distance_km_le_{gap}s"] = round(
            float(dist[supported].sum()) / 1000, 4
        )
        row[f"positive_distance_edges_le_{gap}s"] = int(
            np.sum(supported & (dist > 0))
        )

    return row


def main():
    if not GPS_DIR.is_dir():
        raise FileNotFoundError(GPS_DIR)

    first_file = {}
    n_files = 0

    for path in GPS_DIR.iterdir():
        match = re.fullmatch(r"gps_(U\d+)_\d+\.csv", path.name)
        if match:
            n_files += 1
            first_file.setdefault(match.group(1), path)

    uids = sorted(first_file)
    print(f"GPS files: {n_files:,}")
    print(f"Participants: {len(uids):,}")

    if not uids:
        raise RuntimeError("No participant GPS files found")

    indices = np.linspace(
        0, len(uids) - 1, min(N_PARTICIPANTS, len(uids)), dtype=int
    )

    results = []

    for index in indices:
        uid = uids[index]
        try:
            row = audit(first_file[uid], uid)
            results.append(row)
            print(
                f"{uid} | points={row['valid_unique_points']:,} "
                f"| median_dt={row.get('median_interval_s', np.nan)}s "
                f"| distance_5s={row.get('reference_distance_km_le_5s', np.nan)}km"
                + (" [TRUNCATED]" if row["truncated"] else "")
            )
        except Exception as exc:
            results.append({
                "uid": uid,
                "source_file": first_file[uid].name,
                "error": str(exc),
            })
            print(f"{uid} | ERROR: {exc}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUT, index=False)

    print(f"\nSaved: {OUT}")
    print("Pilot only: one GPS file per participant, not full trajectories.")


if __name__ == "__main__":
    main()
