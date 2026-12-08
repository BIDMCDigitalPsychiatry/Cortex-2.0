from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(
    "outputs/trip_distance_validation/digital_clinic/"
    "full_benchmark/figures"
)
OUT.mkdir(parents=True, exist_ok=True)

# Participant-averaged MAE (meters), averaged over
# simulated GPS accuracy conditions: 5, 15, 30 m.
# Values from the completed Digital Clinic benchmark.
data = {
    5:  [3811, 655, 354],
    10: [1733, 368, 381],
    30: [545, 340, 407],
    60: [425, 1145, 1121],
}

methods = ["Raw GPS", "Legacy Cortex", "Kalman/RTS"]
colors = ["#6796C5", "#8E9BA6", "#238C78"]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(
    1, 4, figsize=(12.5, 4.0),
    facecolor="white"
)

for ax, (interval, values) in zip(axes, data.items()):
    x = np.arange(3)

    bars = ax.bar(
        x, values, width=0.65,
        color=colors, edgecolor="none"
    )

    ax.set_title(
        f"{interval}-second sampling",
        fontsize=11, fontweight="bold", pad=14
    )

    ax.set_ylim(0, max(values) * 1.23)

    ax.set_xticks(x)
    ax.set_xticklabels(
        ["Raw", "Legacy", "Kalman/RTS"],
        fontsize=8.5
    )

    ax.grid(axis="y", alpha=0.15, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, colors="#53616A")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#D9E1E5")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            value + max(values)*0.035,
            f"{value:,}",
            ha="center", va="bottom",
            fontsize=9, color="#253746"
        )

axes[0].set_ylabel("Mean absolute error (m)", fontsize=10)

fig.suptitle(
    "Travel-distance estimation under GPS degradation",
    x=0.07, y=1.02, ha="left",
    fontsize=15, fontweight="bold",
    color="#253746"
)

fig.text(
    0.07, 0.94,
    "Digital Clinic | 257 participants | 508 GPS segments",
    fontsize=10, color="#647580"
)

fig.text(
    0.07, 0.88,
    "MAE averaged across simulated GPS accuracy conditions "
    "(5, 15, and 30 m)",
    fontsize=9, color="#647580"
)

fig.text(
    0.07, 0.015,
    "Reference: original observed GPS trajectories. "
    "Vertical scales differ between panels.",
    fontsize=8.5, color="#647580"
)

fig.subplots_adjust(
    left=0.07, right=0.985,
    bottom=0.16, top=0.77,
    wspace=0.32
)

for ext in ("png", "pdf", "svg"):
    target = OUT / f"digital_clinic_sampling_accuracy.{ext}"
    fig.savefig(
        target, dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )
    print("Saved:", target)

plt.close(fig)
