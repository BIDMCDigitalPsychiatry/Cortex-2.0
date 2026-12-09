from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = (
    Path.home()
    / "Research/degauss_social_media/validation_50m"
    / "clinical_comparison/sleep"
)

df = pd.read_csv(ROOT / "sleep_sensitivity_summary.csv")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

BLUE = "#245A81"
ORANGE = "#E69F00"
GRAY = "#F3F5F7"

methods = ["Original", "Quality-filtered", "Robust"]

measures = {
    "bedtime_variability": "Bedtime variability",
    "wake_variability": "Wake-time variability"
}

fig, axes = plt.subplots(
    2, 1,
    figsize=(10, 9.5),
    sharex=True
)

for ax, (measure, title) in zip(axes, measures.items()):

    g = (
        df[df["measure"].eq(measure)]
        .set_index("method")
        .reindex(methods)
    )

    for i, method in enumerate(methods):

        y = i * 1.5

        a = g.loc[method, "identified_mean"]
        b = g.loc[method, "unidentified_mean"]

        ax.text(
            0, y - 0.42,
            method,
            fontsize=11,
            color="#555555",
            va="center"
        )

        for value, position, color in [
            (a, y, BLUE),
            (b, y + 0.48, ORANGE)
        ]:

            # Background track
            ax.barh(
                position,
                2.5,
                height=0.31,
                color=GRAY,
                edgecolor="none"
            )

            # Actual value
            ax.barh(
                position,
                value,
                height=0.31,
                color=color,
                edgecolor="none"
            )

            # Numerical label
            ax.text(
                2.55,
                position,
                f"{value:.2f} h",
                fontsize=12,
                va="center",
                ha="left"
            )

    ax.set_title(
        title,
        loc="left",
        fontsize=15,
        fontweight="bold",
        pad=12
    )

    ax.set_xlim(0, 2.85)
    ax.set_ylim(3.85, -0.65)

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

# ==========================================================
# Title and legend
# ==========================================================

fig.suptitle(
    "Sleep timing variability",
    fontsize=20,
    fontweight="bold",
    x=0.07,
    y=0.98,
    ha="left"
)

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
    bbox_to_anchor=(0.06, 0.94),
    ncol=2,
    frameon=False,
    fontsize=11,
    handlelength=1.2
)

fig.text(
    0.07, 0.035,
    "Original and filtered estimates use circular standard deviation;\n"
    "robust estimates use median absolute circular deviation. "
    "Compare groups within each method.",
    fontsize=10,
    color="#666666",
    ha="left",
    linespacing=1.5
)

fig.subplots_adjust(
    left=0.07,
    right=0.97,
    top=0.86,
    bottom=0.105,
    hspace=0.24
)

# ==========================================================
# Save figure
# ==========================================================

for ext in ["png", "pdf"]:

    fig.savefig(
        ROOT / f"sleep_sensitivity_group_comparison.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

plt.close(fig)

print("Figure saved in:", ROOT)
