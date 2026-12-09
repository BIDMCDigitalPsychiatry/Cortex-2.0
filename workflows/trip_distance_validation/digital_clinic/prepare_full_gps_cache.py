from pathlib import Path
from collections import defaultdict
import json
import re
import sqlite3
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE = Path.home() / "dropbox_ali/Digital Clinic/passive/gps"
OUT = Path("outputs/trip_distance_validation/digital_clinic/cleaned_gps")
TEMP = OUT / "_working"
COLUMNS = ["timestamp", "latitude", "longitude", "accuracy"]

SCHEMA = pa.schema([
    ("timestamp", pa.int64()),
    ("latitude", pa.float64()),
    ("longitude", pa.float64()),
    ("accuracy", pa.float64()),
])


def inventory():
    groups = defaultdict(list)
    for path in SOURCE.iterdir():
        m = re.fullmatch(r"gps_(U\d+)_(\d+)\.csv", path.name)
        if m:
            groups[m.group(1)].append((int(m.group(2)), path))
    return {
        uid: [p for _, p in sorted(items)]
        for uid, items in sorted(groups.items())
    }


def prepare(uid, paths):
    folder = OUT / uid
    folder.mkdir(parents=True, exist_ok=True)

    marker = folder / "COMPLETE"
    final = folder / "gps_cleaned.parquet"
    metadata = folder / "summary.json"

    if marker.exists() and final.exists() and metadata.exists():
        return "SKIP"

    dbpath = TEMP / f"{uid}.sqlite"
    partial = folder / "gps_cleaned.parquet.tmp"

    for p in (dbpath, partial, marker):
        p.unlink(missing_ok=True)

    start = time.time()
    raw_count = 0
    valid_count = 0
    unique_count = 0

    db = sqlite3.connect(dbpath)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("""
        CREATE TABLE gps (
            timestamp INTEGER,
            latitude REAL,
            longitude REAL,
            accuracy REAL
        )
    """)

    try:
        for path in paths:
            for chunk in pd.read_csv(
                path,
                usecols=lambda c: c in COLUMNS,
                chunksize=100_000,
            ):
                raw_count += len(chunk)

                required = {"timestamp", "latitude", "longitude"}
                if not required.issubset(chunk.columns):
                    raise ValueError(f"Missing required columns: {path}")

                for col in COLUMNS:
                    if col not in chunk.columns:
                        chunk[col] = np.nan
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

                valid = (
                    chunk["timestamp"].between(
                        946684800000, 4102444800000
                    )
                    & chunk["latitude"].between(-90, 90)
                    & chunk["longitude"].between(-180, 180)
                )

                clean = chunk.loc[valid, COLUMNS].copy()
                clean["timestamp"] = clean["timestamp"].astype("int64")
                valid_count += len(clean)

                if not clean.empty:
                    clean.to_sql(
                        "gps", db, if_exists="append",
                        index=False, chunksize=10_000,
                    )

        db.commit()
        db.execute("CREATE INDEX gps_time_idx ON gps(timestamp)")

        cursor = db.execute("""
            SELECT timestamp, latitude, longitude, accuracy
            FROM gps ORDER BY timestamp, rowid
        """)

        writer = None
        last_timestamp = None

        try:
            while True:
                records = cursor.fetchmany(100_000)
                if not records:
                    break

                rows = []
                for ts, lat, lon, accuracy in records:
                    if ts == last_timestamp:
                        continue
                    last_timestamp = ts
                    rows.append((
                        int(ts), float(lat), float(lon),
                        float(accuracy) if accuracy is not None else None
                    ))

                if not rows:
                    continue

                table = pa.Table.from_pydict({
                    col: [row[i] for row in rows]
                    for i, col in enumerate(COLUMNS)
                }, schema=SCHEMA)

                if writer is None:
                    writer = pq.ParquetWriter(
                        partial, SCHEMA, compression="zstd"
                    )

                writer.write_table(table)
                unique_count += len(rows)

            if writer is None:
                writer = pq.ParquetWriter(
                    partial, SCHEMA, compression="zstd"
                )
        finally:
            if writer is not None:
                writer.close()

        partial.replace(final)

        summary = {
            "uid": uid,
            "files": len(paths),
            "raw_rows": raw_count,
            "valid_rows": valid_count,
            "unique_rows": unique_count,
            "elapsed_s": round(time.time() - start, 1),
            "file": str(final),
        }

        metadata.write_text(json.dumps(summary, indent=2))
        marker.write_text("complete\n")
        return summary

    finally:
        db.close()
        dbpath.unlink(missing_ok=True)


def main():
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)

    OUT.mkdir(parents=True, exist_ok=True)
    TEMP.mkdir(parents=True, exist_ok=True)

    groups = inventory()
    print(
        f"Participants: {len(groups)} | "
        f"Files: {sum(map(len, groups.values())):,}",
        flush=True,
    )

    for i, (uid, paths) in enumerate(groups.items(), 1):
        try:
            result = prepare(uid, paths)
            if result == "SKIP":
                print(f"[{i}/{len(groups)}] {uid} SKIP", flush=True)
            else:
                print(
                    f"[{i}/{len(groups)}] {uid} "
                    f"files={result['files']} "
                    f"points={result['unique_rows']:,} "
                    f"time={result['elapsed_s']}s",
                    flush=True,
                )
        except Exception as exc:
            print(
                f"[{i}/{len(groups)}] {uid} FAILED: {exc}",
                flush=True,
            )

    summaries = []
    for p in sorted(OUT.glob("U*/summary.json")):
        if (p.parent / "COMPLETE").exists():
            summaries.append(json.loads(p.read_text()))

    if summaries:
        pd.DataFrame(summaries).to_csv(
            OUT.parent / "cleaned_gps_cohort_summary.csv",
            index=False,
        )

    print(f"Completed: {len(summaries)}/{len(groups)}", flush=True)


if __name__ == "__main__":
    main()
