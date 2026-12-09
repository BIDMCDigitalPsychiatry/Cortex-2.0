from pathlib import Path
import csv
import json
import time

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("outputs/trip_distance_validation/digital_clinic")
CACHE = ROOT / "cleaned_gps"
OUT = ROOT / "reference_candidates"

GAPS = (5, 10, 30, 60)
MAX_SPEED_KMH = 1000.0
R = 6_371_008.8

FIELDS = [
    "segment_id", "start_point_index", "end_point_index",
    "start_ms", "end_ms", "n_points", "duration_s",
    "observed_distance_m", "positive_distance_edges",
    "candidate_300s"
]


def haversine(lat1, lon1, lat2, lon2):
    a1 = np.deg2rad(lat1)
    a2 = np.deg2rad(lat2)
    dlat = a2 - a1
    dlon = np.deg2rad(lon2 - lon1)

    h = (
        np.sin(dlat / 2) ** 2
        + np.cos(a1) * np.cos(a2) * np.sin(dlon / 2) ** 2
    )
    return 2 * R * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def process(uid, path):
    dest = OUT / uid
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "COMPLETE"

    if marker.exists():
        return None

    started = time.time()
    temp = dest / "segments.csv.tmp"

    sums = {
        g: {"edges": 0, "duration_s": 0.0, "distance_m": 0.0}
        for g in GAPS
    }

    count = 0
    n_segments = 0
    n_long = 0
    rejected = 0
    previous = None
    active = None

    def new_segment(index, timestamp):
        return {
            "first_index": index,
            "last_index": index,
            "start": int(timestamp),
            "end": int(timestamp),
            "points": 1,
            "distance": 0.0,
            "moving_edges": 0,
        }

    with open(temp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

        def flush():
            nonlocal active, n_segments, n_long
            if active is None or active["points"] < 2:
                return

            n_segments += 1
            duration = (active["end"] - active["start"]) / 1000.0
            eligible = duration >= 300
            n_long += int(eligible)

            writer.writerow({
                "segment_id": n_segments,
                "start_point_index": active["first_index"],
                "end_point_index": active["last_index"],
                "start_ms": active["start"],
                "end_ms": active["end"],
                "n_points": active["points"],
                "duration_s": round(duration, 3),
                "observed_distance_m": round(active["distance"], 3),
                "positive_distance_edges": active["moving_edges"],
                "candidate_300s": eligible,
            })

        parquet = pq.ParquetFile(path)

        for batch in parquet.iter_batches(
            batch_size=100_000,
            columns=["timestamp", "latitude", "longitude"],
        ):
            data = batch.to_pydict()
            t = np.asarray(data["timestamp"], dtype=np.int64)
            lat = np.asarray(data["latitude"], dtype=float)
            lon = np.asarray(data["longitude"], dtype=float)

            if len(t) == 0:
                continue

            if previous is not None:
                t = np.concatenate(([previous[0]], t))
                lat = np.concatenate(([previous[1]], lat))
                lon = np.concatenate(([previous[2]], lon))
                first_index = count - 1
            else:
                first_index = count
                active = new_segment(first_index, t[0])

            count += len(t) - (previous is not None)

            dt = np.diff(t).astype(float) / 1000.0
            distance = haversine(
                lat[:-1], lon[:-1], lat[1:], lon[1:]
            )

            with np.errstate(divide="ignore", invalid="ignore"):
                speed = distance / dt * 3.6

            plausible = (
                (dt > 0)
                & np.isfinite(distance)
                & np.isfinite(speed)
                & (speed <= MAX_SPEED_KMH)
            )

            rejected += int(np.sum(
                (dt > 0) & np.isfinite(speed)
                & (speed > MAX_SPEED_KMH)
            ))

            for gap in GAPS:
                keep = plausible & (dt <= gap)
                sums[gap]["edges"] += int(keep.sum())
                sums[gap]["duration_s"] += float(dt[keep].sum())
                sums[gap]["distance_m"] += float(distance[keep].sum())

            good5 = plausible & (dt <= 5)

            def extend(a, b):
                if b <= a:
                    return
                active["last_index"] = first_index + b
                active["end"] = int(t[b])
                active["points"] += b - a
                active["distance"] += float(distance[a:b].sum())
                active["moving_edges"] += int(
                    np.count_nonzero(distance[a:b] > 0)
                )

            start = 0
            for break_at in np.flatnonzero(~good5):
                extend(start, break_at)
                flush()
                active = new_segment(
                    first_index + break_at + 1,
                    t[break_at + 1],
                )
                start = break_at + 1

            extend(start, len(dt))
            previous = (int(t[-1]), float(lat[-1]), float(lon[-1]))

        flush()

    temp.replace(dest / "segments.csv")

    summary = {
        "uid": uid,
        "total_points": count,
        "all_continuous_segments": n_segments,
        "segments_at_least_300s": n_long,
        "rejected_speed_edges": rejected,
        "gap_sensitivity": sums,
        "elapsed_s": round(time.time() - started, 2),
    }

    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    marker.write_text("complete\n")
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    completed = sorted(CACHE.glob("U*/COMPLETE"))
    print(
        f"Available completed GPS caches: {len(completed)}",
        flush=True,
    )

    for i, marker in enumerate(completed, 1):
        uid = marker.parent.name
        path = marker.parent / "gps_cleaned.parquet"

        if not path.exists():
            continue

        if (OUT / uid / "COMPLETE").exists():
            print(f"[{i}/{len(completed)}] {uid} SKIP", flush=True)
            continue

        try:
            result = process(uid, path)
            print(
                f"[{i}/{len(completed)}] {uid} "
                f"points={result['total_points']:,} "
                f"segments={result['all_continuous_segments']:,} "
                f"300s_candidates={result['segments_at_least_300s']:,} "
                f"time={result['elapsed_s']}s",
                flush=True,
            )
        except Exception as e:
            print(f"{uid} FAILED: {e}", flush=True)

    print("Reference candidate pass complete.", flush=True)


if __name__ == "__main__":
    main()
