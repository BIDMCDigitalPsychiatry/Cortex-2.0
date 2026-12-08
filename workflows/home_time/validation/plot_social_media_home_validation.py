from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter, MultipleLocator

# ==========================================================
# Configuration
# ==========================================================

ROOT = (
    Path.home()
    / "Research/degauss_social_media/validation_50m"
)

OUT = ROOT / "final_validation_figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#245A81"
LIGHT_BLUE = "#75B5D5"
ORANGE = "#E69F00"
GRAY = "#D1D5DB"
DARK = "#263238"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#A0A0A0",
    "axes.labelcolor": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "text.color": DARK,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})


def save(fig, name):

    for extension in ["png", "pdf"]:

        fig.savefig(
            OUT / f"{name}.{extension}",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.2
        )

    plt.close(fig)

    print(f"Saved: {name}")


def percentage_axis(ax):

    ax.set_xlim(0, 108)

    ax.set_xticks([0, 25, 50, 75, 100])

    ax.xaxis.set_major_formatter(
        PercentFormatter(xmax=100, decimals=0)
    )

    ax.grid(
        axis="x",
        color="#E5E7EB",
        linewidth=0.8
    )

    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


# ==========================================================
# FIGURE 1
# Agreement with reported home locations
# ==========================================================

cohort = pd.read_csv(
    ROOT
    / "address_disagreement"
    / "primary_cohort_geocoding_quality.csv"
)

assert len(cohort) == 180

errors = cohort["closest_distance"].dropna()

N = len(errors)

assert N == 171

# Approximate 500 m category includes D01, D03 and D05.
# Operational upper bound: 655 m.

thresholds = [50, 100, 200, 655]

labels = [
    "~50 m",
    "~100 m",
    "~200 m",
    "~500 m"
]

counts = np.array([
    errors.le(t).sum()
    for t in thresholds
])

assert counts.tolist() == [61, 110, 144, 161]

percentages = counts / N * 100

fig, ax = plt.subplots(figsize=(10, 5.8))

y = np.arange(len(labels))

ax.barh(
    y,
    percentages,
    height=0.57,
    color=BLUE,
    zorder=3
)

for i, (count, pct) in enumerate(
    zip(counts, percentages)
):

    ax.text(
        pct - 2,
        i,
        str(count),
        ha="right",
        va="center",
        color="white",
        fontsize=14,
        fontweight="bold"
    )

    ax.text(
        pct + 1.8,
        i,
        f"{pct:.1f}%",
        va="center",
        ha="left",
        fontsize=14,
        fontweight="bold"
    )

ax.set_yticks(y, labels)
ax.invert_yaxis()

percentage_axis(ax)

ax.set_xlabel(
    "Cumulative geographical agreement",
    labelpad=12
)

ax.set_title(
    "Agreement with reported home locations",
    pad=28
)

ax.text(
    0.5, 1.025,
    f"Social Media Study (N = {N})",
    transform=ax.transAxes,
    ha="center",
    fontsize=12,
    color="#64748B"
)

fig.tight_layout()

fig.subplots_adjust(bottom=0.32)

fig.text(
    0.32, 0.12,
    "95.0%",
    ha="center",
    fontsize=25,
    fontweight="bold",
    color=BLUE
)

fig.text(
    0.32, 0.065,
    "Home detection rate (171/180)",
    ha="center",
    fontsize=11
)

fig.text(
    0.73, 0.12,
    f"{errors.median():.1f} m",
    ha="center",
    fontsize=25,
    fontweight="bold",
    color=BLUE
)

fig.text(
    0.73, 0.065,
    "Median geographical distance",
    ha="center",
    fontsize=11
)

save(
    fig,
    "figure_1_geographical_agreement"
)


# ==========================================================
# FIGURE 2
# Remaining 10 identified homes
# ==========================================================

large = pd.read_csv(
    ROOT
    / "large_disagreement_diagnostics"
    / "summary.csv"
)

small = pd.read_csv(
    ROOT
    / "primary_remaining6_diagnostics"
    / "summary.csv"
)

diagnostics = pd.concat(
    [large, small],
    ignore_index=True
)

selected = [
    "D11", "D12", "D14",
    "D15", "D17", "D18",
    "D19", "D21", "D22", "D24"
]

g = diagnostics[
    diagnostics["case"].isin(selected)
].copy()

g = g.sort_values("error_km").reset_index(drop=True)

assert len(g) == 10

g["participant"] = [
    f"P{i+1:02d}"
    for i in range(len(g))
]

fig, ax = plt.subplots(figsize=(11, 7))

y = np.arange(len(g))

height = 0.32

ax.barh(
    y - height/2,
    g["saved_confidence_pct"],
    height=height,
    color=BLUE,
    label="Home confidence",
    zorder=3
)

ax.barh(
    y + height/2,
    g["home_dominant_nights_pct"],
    height=height,
    color=LIGHT_BLUE,
    label="Home-dominant nights",
    zorder=3
)

for i, row in g.iterrows():

    ax.text(
        row["saved_confidence_pct"] - 1.5,
        i - height/2,
        f'{row["saved_confidence_pct"]:.1f}%',
        va="center",
        ha="right",
        color="white",
        fontsize=10,
        fontweight="bold"
    )

    ax.text(
        row["home_dominant_nights_pct"] - 1.5,
        i + height/2,
        f'{row["home_dominant_nights_pct"]:.1f}%',
        va="center",
        ha="right",
        color=DARK,
        fontsize=10,
        fontweight="bold"
    )

    distance = row["error_km"]

    label = (
        f"{distance:,.0f} km"
        if distance >= 100
        else f"{distance:.1f} km"
    )

    ax.text(
        110,
        i,
        label,
        ha="left",
        va="center",
        fontsize=12
    )

ax.set_yticks(y, g["participant"])
ax.invert_yaxis()

percentage_axis(ax)

ax.set_xlim(0, 108)

ax.set_xlabel(
    "Nighttime residential consistency",
    labelpad=10
)

ax.set_title(
    "Nighttime behavior at inferred homes",
    pad=45
)

ax.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.015),
    ncol=2,
    fontsize=12
)

ax.text(
    110,
    -0.85,
    "Distance to\nreported address",
    ha="left",
    va="bottom",
    fontsize=10,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 0.89, 1])

save(
    fig,
    "figure_2_identified_home_consistency"
)


# ==========================================================
# FIGURE 3
# Nighttime variability for unidentified homes
# ==========================================================

# Each row contains actual nightly dominant-location counts.
# Locations are ranked independently for each participant.

cases = [
    ("P01", [14, 7, 4, 3],       2, 48.52),
    ("P02", [12, 3, 3, 3, 2, 1], 18, 49.85),
    ("P03", [9, 7, 4, 3, 2, 1],   3, 37.11),
    ("P04", [6, 4, 2, 2],        7, 42.86),
    ("P05", [9, 9, 5, 1],        5, 36.97),
    ("P06", [12, 9, 3, 1],       3, 46.98),
    ("P07", [10, 6, 4, 2, 1, 1],  2, 42.08),
    ("P08", [12, 10, 6, 6, 2],    1, 37.71),
    ("P09", [10, 5, 5],          1, 47.38)
]

location_colors = [
    "#245A81",
    "#E69F00",
    "#009E73",
    "#9775BD",
    "#56B4E9",
    "#BC7972"
]

fig, ax = plt.subplots(figsize=(11, 6.5))

for i, (case, counts, missing, confidence) in enumerate(cases):

    left = 0

    for j, count in enumerate(counts):

        ax.barh(
            i,
            count,
            left=left,
            height=0.58,
            color=location_colors[j],
            edgecolor="white",
            linewidth=0.8,
            zorder=3
        )

        if count >= 2:

            ax.text(
                left + count/2,
                i,
                str(count),
                ha="center",
                va="center",
                color="white" if j != 1 else DARK,
                fontweight="bold",
                fontsize=11
            )

        left += count

    ax.barh(
        i,
        missing,
        left=left,
        height=0.58,
        color=GRAY,
        edgecolor="white",
        linewidth=0.8,
        zorder=3
    )

    if missing >= 3:

        ax.text(
            left + missing/2,
            i,
            str(missing),
            va="center",
            ha="center",
            color=DARK,
            fontsize=11
        )

    ax.text(
        46,
        i,
        f"{confidence:.1f}%",
        va="center",
        ha="left",
        fontsize=12
    )

ax.set_yticks(
    np.arange(len(cases)),
    [c[0] for c in cases]
)

ax.invert_yaxis()

ax.set_xlim(0, 44)

ax.xaxis.set_major_locator(
    MultipleLocator(10)
)

ax.grid(
    axis="x",
    color="#E5E7EB",
    linewidth=0.8
)

ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)

ax.set_xlabel(
    "Number of nights",
    labelpad=10
)

ax.set_title(
    "Nighttime location variability in unidentified homes",
    pad=60
)

ax.text(
    46,
    -0.9,
    "Home\nconfidence",
    va="bottom",
    ha="left",
    fontsize=11,
    fontweight="bold"
)

legend = [
    Patch(
        facecolor=color,
        label=f"Location {i+1}"
    )
    for i, color in enumerate(location_colors)
]

legend.append(
    Patch(
        facecolor=GRAY,
        label="Unobserved"
    )
)

ax.legend(
    handles=legend,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.015),
    ncol=4,
    fontsize=11,
    columnspacing=1.5
)

fig.tight_layout(rect=[0, 0, 0.90, 1])

save(
    fig,
    "figure_3_unidentified_home_variability"
)


print("\n" + "=" * 65)
print("ALL THREE FIGURES COMPLETED")
print("=" * 65)
print("Output directory:", OUT)
