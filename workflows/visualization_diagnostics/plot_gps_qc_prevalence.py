#!/usr/bin/env python3
"""How common each GPS data problem is across the whole cohort, for a meeting.

One streaming pass over the weekly clinical raw cache computes per
participant-day counts (cached to ``prevalence_days.parquet``); the chart
shows, for each problem, the share of participants with at least one
affected day and the share of participant-days affected.

Definitions mirror the pipeline:
    invalid field        NaN lat/lon/accuracy, lat/lon out of range, accuracy <= 0
    duplicate timestamp  a second fix with the same timestamp (first is kept)
    supported time       sum of gaps <= 60 s between consecutive clean fixes
    impossible jump      supported edge, distance > summed accuracies, > 1000 km/h
    coarse fix           reported accuracy > 1 km

    .venv/bin/python workflows/visualization_diagnostics/plot_gps_qc_prevalence.py \\
        --data-dir ~/dropbox_ali/Cortex-2.0          # add --rescan to recompute
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAX_GAP_MS = 60_000
MIN_SUPPORTED_MS = 6 * 3_600_000
MAX_SPEED_KMH = 1000.0
COARSE_M = 1000.0

PARTICIPANTS, DAYS = "#2F5597", "#A9BEE3"
TEXT, SUBTEXT, GRID = "#1F2A37", "#5B6573", "#E5E5E5"


# --------------------------------------------------------------------------
# One pass over the cache
# --------------------------------------------------------------------------

def _haversine_m(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 2 * 6_371_008.8 * np.arcsin(np.sqrt(h))


def _day_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per (participant, date) counts for one chunk of raw rows."""
    df = df.sort_values(["participant_id", "date", "timestamp"], kind="stable")
    key, uniq = pd.factorize(df["participant_id"] + "|" + df["date"])
    n = len(uniq)
    count = lambda m: np.bincount(key[m], minlength=n)  # noqa: E731

    lat, lon, acc = (df[c].to_numpy(float) for c in ("latitude", "longitude", "accuracy"))
    ts = df["timestamp"].to_numpy(np.int64)
    invalid = (~np.isfinite(lat) | ~np.isfinite(lon) | ~np.isfinite(acc)
               | (np.abs(lat) > 90) | (np.abs(lon) > 180) | (acc <= 0))
    out = {"n_raw": np.bincount(key, minlength=n), "n_invalid": count(invalid)}

    ok = ~invalid
    key, lat, lon, acc, ts = key[ok], lat[ok], lon[ok], acc[ok], ts[ok]
    dup = np.zeros(len(ts), bool)
    dup[1:] = (key[1:] == key[:-1]) & (ts[1:] == ts[:-1])
    out["n_duplicate"] = np.bincount(key[dup], minlength=n)

    key, lat, lon, acc, ts = key[~dup], lat[~dup], lon[~dup], acc[~dup], ts[~dup]
    out["n_clean"] = np.bincount(key, minlength=n)
    out["n_coarse"] = np.bincount(key[acc > COARSE_M], minlength=n)

    same = key[1:] == key[:-1]
    dt = np.diff(ts)
    supported = same & (dt > 0) & (dt <= MAX_GAP_MS)
    out["supported_ms"] = np.bincount(key[1:][supported], weights=dt[supported],
                                      minlength=n).astype(np.int64)
    dist = _haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    speed = np.divide(dist, dt / 1000.0, out=np.zeros_like(dist), where=dt > 0) * 3.6
    jump = supported & (dist > acc[:-1] + acc[1:]) & (speed > MAX_SPEED_KMH)
    out["n_impossible"] = np.bincount(key[1:][jump], minlength=n)

    res = pd.DataFrame(out)
    res[["participant_id", "date"]] = pd.Series(uniq).str.split("|", expand=True).to_numpy()
    return res


def scan(raw_path: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(raw_path)
    cols = ["participant_id", "date", "timestamp", "latitude", "longitude", "accuracy"]
    parts, carry, t0 = [], None, time.time()
    for i in range(pf.num_row_groups):
        df = pf.read_row_group(i, columns=cols).to_pandas()
        if carry is not None:
            df = pd.concat([carry, df], ignore_index=True)
        # Hold back the last participant-day: it may continue in the next row group.
        last = (df["participant_id"].iloc[-1], df["date"].iloc[-1])
        tail = (df["participant_id"] == last[0]) & (df["date"] == last[1])
        carry, df = df[tail], df[~tail]
        if len(df):
            parts.append(_day_stats(df))
        if i % 25 == 0:
            print(f"  row group {i + 1}/{pf.num_row_groups}  ({time.time() - t0:.0f} s)", flush=True)
    if carry is not None and len(carry):
        parts.append(_day_stats(carry))
    days = pd.concat(parts, ignore_index=True)
    # A participant-day split across chunks (should not happen) is summed back together.
    return days.groupby(["participant_id", "date"], as_index=False).sum()


# --------------------------------------------------------------------------
# Prevalence
# --------------------------------------------------------------------------

def prevalence(days: pd.DataFrame, requested: pd.DataFrame) -> pd.DataFrame:
    req = requested[["participant_id", "date"]].drop_duplicates().copy()
    req["date"] = pd.to_datetime(req["date"]).dt.strftime("%Y-%m-%d")
    d = req.merge(days, on=["participant_id", "date"], how="left").fillna(0)
    # Cohort = participants with any GPS; all their requested days are counted.
    gps_pids = d.loc[d["n_clean"] > 0, "participant_id"].unique()
    d = d[d["participant_id"].isin(gps_pids)].reset_index(drop=True)
    has_gps = d["n_clean"] > 0

    problems = [
        # (label, subtitle, mask over requested days, day denominator)
        ("No GPS", "", ~has_gps, None),
        ("Invalid fields", "fix level", d["n_invalid"] > 0, has_gps),
        ("Duplicate timestamps", "fix level", d["n_duplicate"] > 0, has_gps),
        ("Accuracies > 1 km", "fix level (toggled off)", d["n_coarse"] > 0, has_gps),
        ("Impossible speeds (> 1,000 km/hr)", "edge level", d["n_impossible"] > 0, has_gps),
        ("< 6 hr supported time", "feature level (home time missingness threshold)",
         has_gps & (d["supported_ms"] < MIN_SUPPORTED_MS), has_gps),
    ]
    rows = []
    for label, sub, mask, denom in problems:
        denom = pd.Series(True, index=d.index) if denom is None else denom
        pids = d.loc[mask & denom, "participant_id"].unique()
        rows.append({
            "problem": label,
            "level": sub,
            "participants": len(pids),
            "n_participants": len(gps_pids),
            "days": int((mask & denom).sum()),
            "n_days": int(denom.sum()),
        })
    p = pd.DataFrame(rows)
    p["pct_participants"] = 100 * p["participants"] / p["n_participants"]
    p["pct_days"] = 100 * p["days"] / p["n_days"]
    return p


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------

def plot(p: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11,
                         "axes.edgecolor": "#9AA0A6", "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT})
    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    fig.subplots_adjust(left=0.33, right=0.95, top=0.80, bottom=0.12)
    y = np.arange(len(p))[::-1]
    h = 0.36
    ax.barh(y + h / 2, p["pct_participants"], h, color=PARTICIPANTS, label="participants with ≥ 1 such day")
    ax.barh(y - h / 2, p["pct_days"], h, color=DAYS, label="participant-days")
    for yi, (_, r) in zip(y, p.iterrows()):
        ax.text(r["pct_participants"] + 1, yi + h / 2,
                f"{r['pct_participants']:.0f}%  ({r['participants']}/{r['n_participants']})",
                va="center", fontsize=9.5, color=TEXT)
        ax.text(r["pct_days"] + 1, yi - h / 2, f"{r['pct_days']:.1f}%",
                va="center", fontsize=9.5, color=SUBTEXT)
    ax.set_yticks(y, [""] * len(y))
    for yi, (_, r) in zip(y, p.iterrows()):
        ax.text(-0.02, yi + (0.12 if r["level"] else 0), r["problem"], transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=11, color=TEXT)
        ax.text(-0.02, yi - 0.22, r["level"], transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9, color=SUBTEXT, style="italic")
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=10)

    n_p = int(p["n_participants"].iloc[0])
    fig.text(0.03, 0.965, "Prevalence of GPS Quality Issues", ha="left", va="top",
             fontsize=16, weight="bold", color=TEXT)
    fig.text(0.03, 0.905,
             f"Out of the Digital Clinic cohort of {n_p} participants, the current QC steps remove just "
             "duplicates,\nand flag other steps for downstream features.",
             ha="left", va="top", fontsize=10, color=SUBTEXT)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"Saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gps_qc_meeting"))
    ap.add_argument("--rescan", action="store_true", help="recompute the per-day cache")
    a = ap.parse_args()

    cache = a.out_dir / "prevalence_days.parquet"
    if a.rescan or not cache.exists():
        print("Scanning the raw cache (one pass)...")
        days = scan(a.data_dir.expanduser() / "gps_clinical_weekly_raw_points.parquet")
        a.out_dir.mkdir(parents=True, exist_ok=True)
        days.to_parquet(cache, index=False)
    days = pd.read_parquet(cache)
    requested = pd.read_parquet(a.data_dir.expanduser() / "gps_clinical_weekly_requested_days.parquet")
    p = prevalence(days, requested)
    print(p.to_string(index=False))
    p.to_csv(a.out_dir / "prevalence_summary.csv", index=False)
    plot(p, a.out_dir / "6_prevalence.png")


if __name__ == "__main__":
    main()
