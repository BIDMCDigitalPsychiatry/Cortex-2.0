from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = (
    Path.home()
    / "Research/degauss_social_media/validation_50m"
    / "clinical_comparison/sleep"
)

df = pd.read_csv(
    ROOT / "sleep_sensitivity_summary.csv"
)

df = df[df["method"].eq("Robust")].set_index("measure")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

BLUE = "#245A81"
ORANGE = "#E69F00"
GRAY = "#F3F5F7"

fig, ax = plt.subplots(figsize=(9, 4.8))

measures = [
    ("bedtime_variability", "Bedtime variability"),
    ("wake_variability", "Wake-time variability")
]

for i, (measure, label) in enumerate(measures):

    y = i * 2.0

    a = df.loc[measure, "identified_mean"]
    b = df.loc[measure, "unidentified_mean"]

    ax.text(
        0, y - 0.48,
        label,
        fontsize=14,
        fontweight="bold",
        va="center"
    )

    for value, position, color in [
        (a, y, BLUE),
        (b, y + 0.48, ORANGE)
    ]:

        ax.barh(
            position,
            1.75,
            height=0.32,
            color=GRAY,
            edgecolor="none"
        )

        ax.barh(
            position,
            value,
            height=0.32,
            color=color,
            edgecolor="none"
        )

        ax.text(
            1.80,
            position,
            f"{value:.2f} h",
            fontsize=13,
            va="center"
        )

    increase = (b / a - 1) * 100

    ax.text(
        0, y + 0.92,
        f"{increase:.0f}% higher variability",
        fontsize=11,
        color="#666666",
        va="center"
    )

ax.set_xlim(0, 2.05)
ax.set_ylim(3.25, -0.75)

ax.set_xticks([])
ax.set_yticks([])

for spine in ax.spines.values():
    spine.set_visible(False)

# Title

fig.suptitle(
    "Sleep timing variability",
    fontsize=20,
    fontweight="bold",
    x=0.06,
    y=0.97,
    ha="left"
)

# Legend

fig.legend(
    handles=[
        Patch(
            facecolor=BLUE,
            label="Identified home (n=171)"
        ),
        Patch(
            facecolor=ORANGE,
            label="Unidentified home (n=9)"
        )
    ],
    loc="upper left",
    bbox_to_anchor=(0.05, 0.89),
    ncol=2,
    frameon=False,
    fontsize=11,
    handlelength=1.2
)

# Footnote

fig.text(
    0.06, 0.04,
    "Variability estimated using median absolute circular deviation.",
    fontsize=10,
    color="#666666",
    ha="left"
)

fig.subplots_adjust(
    left=0.06,
    right=0.97,
    top=0.76,
    bottom=0.12
)

# Save figure

for ext in ["png", "pdf", "svg"]:

    fig.savefig(
        ROOT / f"sleep_robust_group_comparison.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

plt.close(fig)

print("Figure saved in:", ROOT)
