#!/usr/bin/env python3
"""Map of where GPS quality control happens in the Cortex-2.0 weekly build.

One vertical flow: point-level QC (one shared layer, gps_pipeline_qc), then
the edge-level flags, then the QC gates each feature branch applies.
A diagram only: no data is read.

    python workflows/visualization_diagnostics/plot_gps_qc_layer_map.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

BOX_EDGE = "#7F93BF"
PANEL_FILL, PANEL_EDGE = "#F7F7F7", "#D9D9D9"
REMOVE_FILL, REMOVE_EDGE = "#DCE6F5", "#4F72B0"  # removes fixes
FLAG_FILL, FLAG_EDGE = "#EDEDED", "#8C8C8C"  # flags edges
GATE_FILL, GATE_EDGE = "#FBEBD7", "#D08C3E"  # feature-specific gate
PROPOSED_EDGE = "#9E9E9E"  # grey, dashed = proposed
CLEAN_FILL, CLEAN_EDGE = "#E6F2E8", "#6AA97A"
TEXT, SUBTEXT, LINE = "#1F2A37", "#5B6573", "#8C8C8C"
DASH = (0, (3, 2))


def rbox(ax, x, y, w, h, fill, edge, *, lw=1.0, ls="-", hatch=None, r=1.0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fill, ec=edge, lw=lw, ls=ls, hatch=hatch, zorder=z))


def chip(ax, x, y, w, h, label, kind):
    fill, edge, ls, hatch = {
        "remove": (REMOVE_FILL, REMOVE_EDGE, "-", None),
        "flag": (FLAG_FILL, FLAG_EDGE, "-", None),
        "gate": (GATE_FILL, GATE_EDGE, "-", None),
        "proposed": ("white", PROPOSED_EDGE, DASH, None),
    }[kind]
    rbox(ax, x, y, w, h, fill, edge, ls=ls, r=0.7, z=2)
    muted = kind == "proposed"
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9,
            color=SUBTEXT if muted else TEXT, style="italic" if muted else "normal", zorder=3)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=0,
                arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.0, shrinkA=0, shrinkB=0,
                                mutation_scale=10))


def panel(ax, x, y, w, h, title, *, edge=PANEL_EDGE, fill=PANEL_FILL, lw=1.0, ls="-"):
    rbox(ax, x, y, w, h, fill, edge, lw=lw, ls=ls)
    ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="center", fontsize=11,
            weight="bold", color=TEXT)


def level(ax, y, label):
    ax.text(20, y, label, ha="right", va="center", fontsize=11, weight="bold", color=SUBTEXT)


def chip_grid(ax, x, y_top, w, labels, ncol, h=3.6, gap=1.2, inset=2.0):
    """Lay chips out in rows of ncol inside a panel of width w starting at x."""
    cw = (w - 2 * inset - gap * (ncol - 1)) / ncol
    for i, (label, kind) in enumerate(labels):
        r, c = divmod(i, ncol)
        chip(ax, x + inset + c * (cw + gap), y_top - (r + 1) * h - r * gap, cw, h, label, kind)


def draw(out: Path) -> None:
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(13, 10.5))
    ax.set_xlim(0, 130)
    ax.set_ylim(16, 120)
    ax.axis("off")
    cx = 72  # centre of the main column
    ax.text(cx, 118, "GPS Quality Control", ha="center", va="top",
            fontsize=16, weight="bold", color=TEXT)

    # ---- Point level ----
    level(ax, 91.5, "Point level")
    rbox(ax, cx - 14, 107, 28, 5.5, "#FFFFFF", BOX_EDGE)
    ax.text(cx, 109.75, "Raw GPS", ha="center", va="center", fontsize=11, weight="bold",
            color=TEXT)
    arrow(ax, cx, 107, cx, 104.5)

    panel(ax, cx - 30, 79.5, 60, 25, "Point-level QC  ·  removes fixes", edge=REMOVE_EDGE,
          fill="#EEF3FB", lw=1.6)
    chip_grid(ax, cx - 30, 99.5, 60, [
        ("No timestamp", "remove"),
        ("Outside requested days", "remove"),
        ("Missing field", "remove"),
        ("Lat / lon out of range", "remove"),
        ("Accuracy ≤ 0", "remove"),
        ("Accuracy above max  (toggled off)", "remove"),
        ("Duplicate timestamp", "remove"),
        ("Outlier detection  (toggled off)", "proposed"),
    ], ncol=2)
    arrow(ax, cx, 79.5, cx, 76.5)

    rbox(ax, cx - 16, 70.5, 32, 6, CLEAN_FILL, CLEAN_EDGE, lw=1.4)
    ax.text(cx, 73.5, "Cleaned observed GPS", ha="center", va="center", fontsize=11.5,
            weight="bold", color=TEXT)
    arrow(ax, cx, 70.5, cx, 67.5)

    # ---- Edge level ----
    level(ax, 62, "Edge level")
    panel(ax, cx - 30, 57, 60, 10.5, "Edge-level QC  ·  flags, keeps data")
    chip_grid(ax, cx - 30, 63, 60, [
        ("Gap too long", "flag"),
        ("Within accuracy", "flag"),
        ("Impossible speed", "flag"),
    ], ncol=3)

    # ---- Feature level ----
    level(ax, 41.5, "Feature level")
    # Gates sit at the top of each branch, flags at the bottom.
    branches = [
        # Broad gate categories: Spatial / Temporal / Accuracy / Missingness.
        #   Places: anchor compatibility + place overlap         -> Spatial
        #           >= 10 min stay for significant places (PR #14) -> Temporal
        #   Home:   >= 6 h supported time per day                -> Missingness
        #           >= 50 % of night-time at one place           -> Spatial
        #   Trips:  >= 10 min dwell at trip endpoints            -> Temporal
        #           Kalman smoothing weighted by fix accuracy    -> Accuracy
        ("Places", [("Spatial threshold", "gate"), ("Temporal threshold", "gate")],
         [("Stationary edges only", "flag")]),
        ("Home", [("Missingness threshold", "gate"), ("Spatial threshold", "gate")], []),
        ("Trips", [("Temporal threshold", "gate"), ("Accuracy threshold", "gate")],
         [("Plausible edges only", "flag")]),
    ]
    n = len(branches)
    bw, gap = 26, 4
    x_first = cx - (n * bw + (n - 1) * gap) / 2
    bus_y = 54
    arrow(ax, cx, 57, cx, bus_y)
    centres = [x_first + i * (bw + gap) + bw / 2 for i in range(n)]
    ax.plot([centres[0], centres[-1]], [bus_y, bus_y], color=LINE, lw=1.0, zorder=0)
    panel_bottom, panel_top = 31.5, 51.5
    for (title, gates, flags), xc in zip(branches, centres):
        x = xc - bw / 2
        if abs(xc - cx) > 0.1:
            arrow(ax, xc, bus_y, xc, panel_top)
        else:
            arrow(ax, cx, bus_y, cx, panel_top)
        panel(ax, x, panel_bottom, bw, panel_top - panel_bottom, title)
        chip_grid(ax, x, 47, bw, gates, ncol=1, inset=1.5)
        if flags:
            h, g = 3.6, 1.2
            flag_top = 47 - len(gates) * (h + g)  # flags sit directly under the gates
            chip_grid(ax, x, flag_top, bw, flags, ncol=1, inset=1.5)

    legend = [
        Patch(fc=REMOVE_FILL, ec=REMOVE_EDGE, label="Removes fixes"),
        Patch(fc=FLAG_FILL, ec=FLAG_EDGE, label="Flags, data kept"),
        Patch(fc=GATE_FILL, ec=GATE_EDGE, label="Feature-specific gate"),
        Patch(fc="white", ec=PROPOSED_EDGE, ls="--", label="Missing"),
    ]
    ax.legend(handles=legend, loc="center", bbox_to_anchor=(cx / 130, (25 - 16) / 104), ncol=4,
              frameon=False, fontsize=9.5, handlelength=2.2)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/gps_qc_meeting/1_qc_layer_map.png"))
    draw(p.parse_args().out)
