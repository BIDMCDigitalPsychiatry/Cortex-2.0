#!/usr/bin/env python3
"""The QC layer map as data streams, for one participant (meeting figure).

Study day across, time of day down (10-min bins), one row per QC layer:

    Raw GPS             fixes per bin in the cache
    Point-level QC      share of the bin's fixes removed (missing field,
                        lat/lon out of range, accuracy <= 0, duplicate timestamp)
    Edge semantics      stationary (within accuracy) / moving / impossible speed
    Feature gate        one cell per day: >= 6 h supported time or not

Outlier / fly-out detection is deliberately left out.

    .venv/bin/python workflows/visualization_diagnostics/plot_gps_qc_streams.py \\
        --data-dir ~/dropbox_ali/Cortex-2.0 --participant DCA753
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

BIN_MIN = 10
MAX_GAP_MS = 60_000
MIN_SUPPORTED_H = 6
MAX_SPEED_KMH = 1000.0
NO_DATA = "#FFFFFF"
TEXT, SUBTEXT = "#1F2A37", "#5B6573"

ROWS = [
    # (title, subtitle, [(label, colour), ...]); code 0 is always "no data"
    ("Raw GPS", "fixes per 10 min",
     [("no fixes", NO_DATA), ("1–9", "#C6D7EE"), ("10–99", "#7FA3D6"), ("100+", "#2F5597")]),
    ("Point-level QC", "fixes removed",
     [("no fixes", NO_DATA), ("none", "#D9D9D9"), ("< 10 %", "#F4C08A"),
      ("10–50 %", "#E8833A"), ("> 50 %", "#B5401B")]),
    ("Edge flags", "edges flagged",
     [("no supported edges", NO_DATA), ("stationary", "#BDBDBD"),
      ("moving", "#4F72B0"), ("impossible speed", "#D62728")]),
]


def _haversine_m(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 2 * 6_371_008.8 * np.arcsin(np.sqrt(h))


def build(raw: pd.DataFrame, dates: list[str]) -> tuple[list[np.ndarray], np.ndarray]:
    """Category grids (bins x days) for each row, and daily supported hours."""
    nb, nd = 24 * 60 // BIN_MIN, len(dates)
    col = {d: i for i, d in enumerate(dates)}
    raw = raw[raw["date"].isin(col)].sort_values(["date", "timestamp"], kind="stable")
    day = raw["date"].map(col).to_numpy()
    b = ((raw["timestamp"] - raw["day_start_ms"]) // (BIN_MIN * 60_000)).clip(0, nb - 1).to_numpy()

    def per_bin(mask, weights=None):
        g = np.zeros((nb, nd))
        np.add.at(g, (b[mask], day[mask]), 1 if weights is None else weights)
        return g

    lat, lon, acc = (raw[c].to_numpy(float) for c in ("latitude", "longitude", "accuracy"))
    ts = raw["timestamp"].to_numpy(np.int64)
    invalid = (~np.isfinite(lat) | ~np.isfinite(lon) | ~np.isfinite(acc)
               | (np.abs(lat) > 90) | (np.abs(lon) > 180) | (acc <= 0))
    dup = np.zeros(len(ts), bool)
    ok_idx = np.flatnonzero(~invalid)
    same = (day[ok_idx][1:] == day[ok_idx][:-1]) & (ts[ok_idx][1:] == ts[ok_idx][:-1])
    dup[ok_idx[1:][same]] = True
    keep = ~invalid & ~dup

    n_raw = per_bin(np.ones(len(ts), bool))
    n_removed = per_bin(~keep)

    # Edges between consecutive kept fixes on the same day, assigned to the start bin.
    k = np.flatnonzero(keep)
    s, e = k[:-1], k[1:]
    same_day = day[s] == day[e]
    s, e = s[same_day], e[same_day]
    dt = (ts[e] - ts[s]).astype(float)
    sup = (dt > 0) & (dt <= MAX_GAP_MS)
    s, e, dt = s[sup], e[sup], dt[sup]
    dist = _haversine_m(lat[s], lon[s], lat[e], lon[e])
    moving = dist > acc[s] + acc[e]
    impossible = moving & (dist / (dt / 1000) * 3.6 > MAX_SPEED_KMH)

    def edge_bin(weights):
        g = np.zeros((nb, nd))
        np.add.at(g, (b[s], day[s]), weights)
        return g

    sup_ms = edge_bin(dt)
    mov_ms = edge_bin(dt * moving)
    n_imp = edge_bin(impossible.astype(float))

    raw_cat = np.digitize(n_raw, [1, 10, 100])
    frac = np.divide(n_removed, n_raw, out=np.zeros_like(n_raw), where=n_raw > 0)
    rem_cat = np.where(n_raw == 0, 0, np.where(frac == 0, 1, np.digitize(frac, [1e-12, 0.1, 0.5]) + 1))
    rem_cat = np.where(n_raw == 0, 0, np.clip(rem_cat, 1, 4))
    cov = sup_ms / (BIN_MIN * 60_000)
    sup_cat = np.where(sup_ms == 0, 0, np.digitize(cov, [0.5, 0.9]) + 1)
    edge_cat = np.where(sup_ms == 0, 0, np.where(n_imp > 0, 3, np.where(mov_ms / np.maximum(sup_ms, 1) > 0.5, 2, 1)))
    daily_h = sup_ms.sum(axis=0) / 3_600_000
    pct = lambda a, b: np.divide(100 * a, b, out=np.full_like(a, np.nan), where=b > 0)  # noqa: E731
    has = n_raw.sum(axis=0) > 0
    trends = [
        np.where(has, (n_raw > 0).sum(axis=0) * BIN_MIN / 60, np.nan),   # hours with any fix
        pct(n_removed.sum(axis=0), n_raw.sum(axis=0)),                   # % of fixes removed
        np.where(has, daily_h, np.nan),                                  # supported hours
        pct(mov_ms.sum(axis=0), sup_ms.sum(axis=0)),                     # % of supported time moving
    ]
    impossible_days = n_imp.sum(axis=0) > 0
    return [raw_cat, rem_cat, sup_cat, edge_cat], daily_h, trends, impossible_days


TRENDS = [
    # (title, unit format, colour, fixed y-range or None, reference line or None)
    ("hours with any fix", "{:.0f} h", "#2F5597", (0, 24), None),
    ("% of fixes removed", "{:.1f} %", "#E8833A", None, None),
    ("% of supported time moving", "{:.0f} %", "#4F72B0", None, None),
]


def trend(ax, y, spec, x0, x1, flag_days=None) -> None:
    """Small per-day line, aligned with the stream's day axis (like a sparkline column)."""
    title, fmt, colour, ylim, ref = spec
    x = np.arange(1, len(y) + 1)
    ax.plot(x, y, color=colour, lw=1.4, marker="o", ms=2.2)
    if ref is not None:
        ax.axhline(ref[0], color="#9AA0A6", lw=0.9, ls="--")
        ax.text(x1, ref[0], f" {ref[1]}", fontsize=7.5, color=SUBTEXT, va="center", ha="right",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    if flag_days is not None and flag_days.any():
        ax.scatter(x[flag_days], np.nan_to_num(y[flag_days]), s=14, color="#D62728", zorder=3,
                   label="day with impossible speed")
        ax.text(0.97, 0.80, "red: impossible-speed day", transform=ax.transAxes, ha="right",
                fontsize=7.5, color="#D62728")
    ax.set_xlim(x0, x1)
    finite = y[np.isfinite(y)]
    top = ylim[1] if ylim else (max(finite.max() * 1.15, 1) if len(finite) else 1)
    ax.set_ylim(0, top)
    ax.set_xticks([])
    ax.set_yticks([0, top], [fmt.format(0), fmt.format(top)], fontsize=7.5, color=SUBTEXT)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.yaxis.tick_right()
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_color("#C8C8C8")
    ax.text(0, 1.03, title, transform=ax.transAxes, fontsize=9, color=TEXT, va="bottom")


def plot(grids, daily_h, trends, impossible_days, dates, pid, home, out: Path, n_requested: int) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    nd = len(dates)
    fig = plt.figure(figsize=(17, 8.6))
    gs = fig.add_gridspec(len(ROWS) + 1, 2, height_ratios=[1] * len(ROWS) + [0.16],
                          width_ratios=[4.2, 1], left=0.15, right=0.83, top=0.90, bottom=0.08,
                          hspace=0.18, wspace=0.04)
    x0, x1 = 0.5, nd + 0.5
    for i, ((title, sub, cats), grid) in enumerate(zip(ROWS, grids)):
        ax = fig.add_subplot(gs[i, 0])
        ax.imshow(grid, aspect="auto", interpolation="nearest", extent=(x0, x1, 24, 0),
                  cmap=ListedColormap([c for _, c in cats]), vmin=-0.5, vmax=len(cats) - 0.5)
        ax.set_yticks([0, 6, 12, 18, 24], ["0h", "6h", "12h", "18h", "24h"], fontsize=8, color=SUBTEXT)
        ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_color("#C8C8C8")
        ax.text(-0.075, 0.5, f"{title}\n", transform=ax.transAxes, ha="right", va="center",
                fontsize=11.5, weight="bold", color=TEXT)
        ax.text(-0.075, 0.42, sub, transform=ax.transAxes, ha="right", va="center",
                fontsize=9, color=SUBTEXT)
        tax = fig.add_subplot(gs[i, 1])
        if TRENDS[i] is None:
            tax.axis("off")
        else:
            trend(tax, trends[i], TRENDS[i], x0, x1, impossible_days if i == 2 else None)
        tax.legend(handles=[Patch(facecolor=c, edgecolor="#BBBBBB", lw=0.5, label=l) for l, c in cats],
                   loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False, fontsize=9)

    ax = fig.add_subplot(gs[-1, 0])
    gate = np.where(daily_h == 0, 0, np.where(daily_h >= MIN_SUPPORTED_H, 2, 1))[None, :]
    gcats = [("no GPS", NO_DATA), ("< 6 h: day dropped", "#E8833A"), ("≥ 6 h: day used", "#2E8B57")]
    ax.imshow(gate, aspect="auto", interpolation="nearest", extent=(x0, x1, 1, 0),
              cmap=ListedColormap([c for _, c in gcats]), vmin=-0.5, vmax=2.5)
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#C8C8C8")
    ax.text(-0.075, 0.95, "Feature gate", transform=ax.transAxes, ha="right", va="center",
            fontsize=11.5, weight="bold", color=TEXT)
    ax.text(-0.075, -0.35, "home time\nmissingness threshold", transform=ax.transAxes, ha="right",
            va="center", fontsize=9, color=SUBTEXT, linespacing=1.3)
    lax = fig.add_subplot(gs[-1, 1])
    lax.axis("off")
    lax.legend(handles=[Patch(facecolor=c, edgecolor="#BBBBBB", lw=0.5, label=l) for l, c in gcats],
               loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False, fontsize=9)
    step = 7 if nd > 21 else 1
    ax.set_xticks(range(1, nd + 1, step), [str(i) for i in range(1, nd + 1, step)])
    ax.set_xlabel("day", color=TEXT)

    fig.text(0.02, 0.975, f"GPS QC by layer (one participant, {nd} days)", ha="left", va="top",
             fontsize=16, weight="bold", color=TEXT)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    print(f"Saved {out}")


def main() -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--participant", default="DCA753")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gps_qc_meeting"))
    a = ap.parse_args()
    d, pid = a.data_dir.expanduser(), a.participant

    req = pd.read_parquet(d / "gps_clinical_weekly_requested_days.parquet")
    dates = sorted(pd.to_datetime(req.loc[req["participant_id"] == pid, "date"]).dt.strftime("%Y-%m-%d").unique())
    raw = pq.read_table(d / "gps_clinical_weekly_raw_points.parquet",
                        columns=["participant_id", "date", "timestamp", "day_start_ms",
                                 "latitude", "longitude", "accuracy"],
                        filters=[("participant_id", "=", pid)]).to_pandas()
    grids, daily_h, trends, impossible_days = build(raw, dates)
    # Temporal support tracks raw coverage closely, so that row is not drawn.
    grids, trends = grids[:2] + grids[3:], trends[:2] + trends[3:]
    has = np.flatnonzero(daily_h > 0)
    n_requested = len(dates)
    if len(has):  # trim requested days with no GPS at either end
        lo, hi = has[0], has[-1] + 1
        grids, daily_h, dates = [g[:, lo:hi] for g in grids], daily_h[lo:hi], dates[lo:hi]
        trends, impossible_days = [t[lo:hi] for t in trends], impossible_days[lo:hi]

    home = "not available"
    anchors = d / "participant_home_anchors.csv"
    if anchors.exists():
        r = pd.read_csv(anchors).query("participant_id == @pid")
        if len(r):
            r = r.iloc[0]
            conf = "" if pd.isna(r["home_confidence"]) else f", confidence {r['home_confidence']:.2f} (gate ≥ 0.5)"
            home = f"{r['home_status']}{conf}"
    plot(grids, daily_h, trends, impossible_days, dates, pid, home, a.out_dir / f"8_qc_streams_{pid}.png", n_requested)


if __name__ == "__main__":
    main()
