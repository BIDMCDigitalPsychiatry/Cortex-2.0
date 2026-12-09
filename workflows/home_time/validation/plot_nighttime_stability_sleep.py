from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from scipy.stats import spearmanr

ROOT = (
    Path.home()
    / "Research/degauss_social_media/validation_50m"
    / "cohort_nighttime_features/clinical_associations"
)

df = pd.read_csv(
    ROOT / "nighttime_sleep_analysis_dataset.csv"
)

df = df[df["method"].eq("Robust")].copy()

assert len(df) == 180

df["primary_night_share_pct"] = (
    df["primary_night_share"] * 100
)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

BLUE = "#245A81"
ORANGE = "#E69F00"

panels = [
    (
        "primary_night_share_pct",
        "Primary-location night share (%)",
        "Nighttime location consistency"
    ),
    (
        "occupancy_entropy_bits",
        "Nighttime occupancy entropy (bits)",
        "Nighttime location diversity"
    )
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5.8),
    sharey=True
)

for i, (ax, panel) in enumerate(zip(axes, panels)):

    predictor, xlabel, title = panel

    g = df.dropna(
        subset=[predictor, "wake_variability"]
    )

    # Participant-level observations

    for group, color in [
        ("Identified", BLUE),
        ("Unidentified", ORANGE)
    ]:

        d = g[g["group"].eq(group)]

        ax.scatter(
            d[predictor],
            d["wake_variability"],
            color=color,
            s=40 if group == "Identified" else 70,
            alpha=.50 if group == "Identified" else .95,
            edgecolor="none",
            label=f"{group} home (n={len(d)})",
            zorder=2
        )

    # Linear trend and confidence interval

    x = g[predictor].to_numpy()
    y = g["wake_variability"].to_numpy()

    model = sm.OLS(
        y,
        sm.add_constant(x)
    ).fit(cov_type="HC3")

    xx = np.linspace(x.min(), x.max(), 200)

    pred = model.get_prediction(
        sm.add_constant(xx)
    ).summary_frame()

    ax.plot(
        xx,
        pred["mean"],
        color="#333333",
        linewidth=2.2,
        zorder=3
    )

    ax.fill_between(
        xx,
        pred["mean_ci_lower"].to_numpy(),
        pred["mean_ci_upper"].to_numpy(),
        color="#999999",
        alpha=.18,
        linewidth=0,
        zorder=1
    )

    # Spearman correlation

    rho, p = spearmanr(x, y)

    p_label = (
        "p < 0.001"
        if p < .001
        else f"p = {p:.4f}"
    )

    ax.text(
        .05, .95,
        f"Spearman ρ = {rho:.2f}\n"
        f"{p_label}\n"
        f"n = {len(g)}",
        transform=ax.transAxes,
        fontsize=11,
        va="top",
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=.85,
            pad=4
        )
    )

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=16
    )

    ax.text(
        -.10, 1.08,
        chr(65 + i),
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold"
    )

    ax.set_xlabel(xlabel, labelpad=10)

    ax.set_ylim(0, 5.6)

    ax.grid(
        alpha=.12,
        linewidth=.7
    )

    ax.set_axisbelow(True)

    if i == 0:
        ax.set_xlim(28, 103)
    else:
        ax.set_xlim(-.08, 2.65)

axes[0].set_ylabel(
    "Wake-time variability (hours)",
    labelpad=10
)

# Shared title and legend

fig.suptitle(
    "Nighttime location behavior and wake-time variability",
    fontsize=19,
    fontweight="bold",
    y=.97
)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(.5, .09),
    ncol=2,
    frameon=False,
    fontsize=12
)

fig.text(
    .5, .035,
    "Wake-time variability is measured using median absolute "
    "circular deviation.\n"
    "Lines represent unadjusted linear trends with "
    "95% confidence intervals.",
    ha="center",
    fontsize=10,
    color="#555555",
    linespacing=1.5
)

fig.subplots_adjust(
    left=.09,
    right=.98,
    top=.80,
    bottom=.25,
    wspace=.16
)

# Save figure

for ext in ["png", "pdf", "svg"]:

    fig.savefig(
        ROOT / f"nighttime_location_sleep_robust.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

plt.close(fig)

print("Figure saved in:", ROOT)
