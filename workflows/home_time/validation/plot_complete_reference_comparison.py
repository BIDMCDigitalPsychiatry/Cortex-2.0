import os
import ast
import re
import ipaddress
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

os.umask(0o077)

# =====================================================
# Offline protection
# =====================================================

source = Path(__file__).with_name("match_nad_addresses.py")
tree = ast.parse(source.read_text())

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "assert_offline"
]

assert len(nodes) == 1

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(source), "exec"
    ),
    globals()
)

assert_offline()

ROOT = (
    Path.home()
    / "Research/degauss_social_media"
    / "final_reference_validation"
)

DUAL = ROOT / "dual_address_validation"
OUT = DUAL / "figures"

OUT.mkdir(parents=True, exist_ok=True)

# =====================================================
# Load complete-reference cohort
# =====================================================

participants = pd.read_csv(
    DUAL / "participant_dual_address_validation.csv"
)

complete = participants[
    participants["reference_availability"].isin([
        "same_reported_address",
        "both_distinct_addresses"
    ])
].copy()

assert len(complete) == 141

ids = set(complete["participant_id"])

# =====================================================
# Load paired address-level distances
# =====================================================

paired = pd.read_csv(
    ROOT / "paired_address_validation.csv"
)

paired = paired[
    paired["participant_id"].isin(ids)
].dropna(
    subset=[
        "cortex_reference_m",
        "cortex_degauss_m"
    ]
)

# Determine which participants have complete
# common references across both geocoders.

availability = complete.set_index(
    "participant_id"
)["reference_availability"]

paired["availability"] = (
    paired["participant_id"].map(availability)
)

counts = paired.groupby(
    "participant_id"
)["address_type"].nunique()

valid_ids = {
    pid for pid, n in counts.items()
    if (
        availability.loc[pid] == "same_reported_address"
        or n == 2
    )
}

paired = paired[
    paired["participant_id"].isin(valid_ids)
]

# Minimum distance to either common reported address

comparison = paired.groupby(
    "participant_id"
).agg(
    degauss_m=("cortex_degauss_m", "min"),
    address_point_m=("cortex_reference_m", "min")
).reset_index()

N = len(comparison)

assert N > 0

thresholds = [25, 50, 100, 200]

print("\nCOHORT AVAILABILITY")
print("=" * 60)

print("Complete address-point cohort:", len(complete))
print("Complete paired comparison cohort:", N)
print("Excluded due to incomplete paired references:",
      len(complete)-N)

# =====================================================
# Figure styling
# =====================================================

BLUE = "#245A81"
ORANGE = "#E69F00"
TEXT = "#263238"
GRAY = "#64748B"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 13,
    "axes.labelsize": 13,
    "axes.titlesize": 15,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT
})

fig, axes = plt.subplots(
    2, 1,
    figsize=(11, 10),
    sharex=True
)

fig.subplots_adjust(
    left=0.12,
    right=0.94,
    top=0.88,
    bottom=0.13,
    hspace=0.85
)

fig.suptitle(
    "Agreement with reported home locations",
    fontsize=21,
    fontweight="bold",
    y=0.975
)

fig.text(
    0.5, 0.935,
    f"Social Media Study — Complete paired references (N = {N})",
    ha="center",
    fontsize=14,
    color=GRAY
)

# =====================================================
# Draw individual panels
# =====================================================

def draw_panel(ax, values, color, title, letter):

    values = pd.to_numeric(
        values, errors="coerce"
    ).dropna()

    n = len(values)

    counts = np.array([
        values.le(t).sum()
        for t in thresholds
    ])

    percentages = 100 * counts / n
    median = values.median()

    y = np.arange(len(thresholds))

    ax.barh(
        y,
        percentages,
        height=0.57,
        color=color,
        zorder=3
    )

    for i, (pct, count) in enumerate(
        zip(percentages, counts)
    ):

        # Participant count inside the bar
        if pct >= 7:
            ax.text(
                pct-2,
                i,
                str(count),
                ha="right",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=14
            )
        else:
            ax.text(
                pct+1,
                i,
                str(count),
                ha="left",
                va="center",
                color=TEXT,
                fontweight="bold",
                fontsize=12
            )

        # Percentage outside the bar
        ax.text(
            pct + (5 if pct < 7 else 1.8),
            i,
            f"{pct:.1f}%",
            ha="left",
            va="center",
            fontsize=14,
            fontweight="bold",
            color=TEXT
        )

    ax.set_yticks(y)

    ax.set_yticklabels([
        f"≤{t} m" for t in thresholds
    ])

    ax.invert_yaxis()

    ax.set_xlim(0, 109)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(
        PercentFormatter(xmax=100, decimals=0)
    )

    ax.tick_params(
        axis="x",
        labelbottom=True,
        length=4
    )

    ax.tick_params(axis="y", length=0)

    ax.grid(
        axis="x",
        color="#D9DDE2",
        linewidth=0.8,
        alpha=0.7,
        zorder=0
    )

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.spines["bottom"].set_color("#AAAAAA")

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold",
        pad=14
    )

    ax.text(
        -0.10, 1.12,
        letter,
        transform=ax.transAxes,
        fontsize=20,
        fontweight="bold",
        va="center"
    )

    ax.set_xlabel(
        "Cumulative geographical agreement",
        labelpad=10
    )

    # Median geographical distance below each panel
    ax.text(
        0.5, -0.40,
        f"{median:.1f} m",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=27,
        fontweight="bold",
        color=color
    )

    ax.text(
        0.5, -0.51,
        "Median geographical distance",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=12,
        color=TEXT
    )

    print(f"\n{title}")
    print("=" * 60)
    print("Participants:", n)
    print(f"Median distance: {median:.2f} m")
    print(
        f"IQR: {values.quantile(.25):.2f}"
        f"–{values.quantile(.75):.2f} m"
    )

    for t, count, pct in zip(
        thresholds, counts, percentages
    ):
        print(
            f"Within {t:3d} m: "
            f"{count}/{n} ({pct:.1f}%)"
        )

# =====================================================
# Panel A: DeGAUSS
# =====================================================

draw_panel(
    axes[0],
    comparison["degauss_m"],
    ORANGE,
    "DeGAUSS reference coordinates",
    "A"
)

# =====================================================
# Panel B: Address points
# =====================================================

draw_panel(
    axes[1],
    comparison["address_point_m"],
    BLUE,
    "Address-point references (NAD + OpenAddresses)",
    "B"
)

# =====================================================
# Save figures
# =====================================================

assert_offline()

for ext in ["png", "pdf", "svg"]:

    fig.savefig(
        OUT / f"complete_reference_geocoder_comparison.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.25
    )

plt.close(fig)

print("\nFigures saved to:", OUT)

assert_offline()

print("\nFIGURE GENERATION COMPLETED")
