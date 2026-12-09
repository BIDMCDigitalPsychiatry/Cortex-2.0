from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path("outputs/home_time_validation/extrasensory")

OUT = ROOT / "final_validation_figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#245A81"
DARK = "#263238"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#A0A0A0",
    "text.color": DARK,
    "axes.labelcolor": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white"
})

df = pd.read_csv(
    ROOT / "extrasensory_home_validation.csv"
)

if "max_gap_ms" in df.columns:
    df = df[df["max_gap_ms"].eq(60000)]

assert len(df) == 43, (
    f"Expected 43 participants, found {len(df)}"
)

# Identify the geographical error column.
error_col = next(
    (
        c for c in [
            "home_error_m",
            "distance_error_m",
            "error_m",
            "home_distance_m"
        ]
        if c in df.columns
    ),
    None
)

if error_col is None:
    raise ValueError(
        f"Distance column not found. Columns: "
        f"{df.columns.tolist()}"
    )

errors = df[error_col].dropna()

N = len(errors)
total = len(df)

thresholds = [50, 100, 200]
labels = ["~50 m", "~100 m", "~200 m"]

counts = np.array([
    errors.le(t).sum()
    for t in thresholds
])

percentages = counts / N * 100

fig, ax = plt.subplots(figsize=(10, 5.8))

fig.subplots_adjust(
    left=0.11,
    right=0.94,
    top=0.78,
    bottom=0.34
)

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
        ha="left",
        va="center",
        fontsize=14,
        fontweight="bold"
    )

ax.set_yticks(y, labels)
ax.invert_yaxis()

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

ax.set_xlabel(
    "Cumulative geographical agreement",
    fontsize=14,
    labelpad=10
)

fig.suptitle(
    "Agreement with reference home locations",
    fontsize=17,
    fontweight="bold",
    y=0.94
)

fig.text(
    0.5, 0.865,
    f"ExtraSensory Dataset (N = {N})",
    ha="center",
    fontsize=12,
    color="#64748B"
)

# Summary statistics in a separate footer.
fig.text(
    0.32, 0.13,
    f"{100*N/total:.1f}%",
    ha="center",
    fontsize=25,
    fontweight="bold",
    color=BLUE
)

fig.text(
    0.32, 0.075,
    f"Home detection rate ({N}/{total})",
    ha="center",
    fontsize=11
)

fig.text(
    0.73, 0.13,
    f"{errors.median():.1f} m",
    ha="center",
    fontsize=25,
    fontweight="bold",
    color=BLUE
)

fig.text(
    0.73, 0.075,
    "Median geographical distance",
    ha="center",
    fontsize=11
)

for ext in ["png", "pdf"]:
    fig.savefig(
        OUT / f"extrasensory_home_validation.{ext}",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.2
    )

plt.close(fig)

print("\nEXTRASENSORY HOME VALIDATION")
print("=" * 50)
print(f"Participants: {total}")
print(f"Homes identified: {N}")
print(f"Detection rate: {100*N/total:.2f}%")

for t, n, pct in zip(
    thresholds, counts, percentages
):
    print(f"Within {t} m: {n}/{N} ({pct:.2f}%)")

print(f"Median distance: {errors.median():.2f} m")
print("\nFigures saved in:", OUT)
