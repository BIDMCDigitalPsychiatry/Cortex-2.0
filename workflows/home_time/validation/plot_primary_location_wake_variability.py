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

# ==========================================================
# Figure style
# ==========================================================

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

fig, ax = plt.subplots(figsize=(9, 6.5))

# ==========================================================
# Participant-level observations
# ==========================================================

for group, color in [
    ("Identified", BLUE),
    ("Unidentified", ORANGE)
]:

    g = df[df["group"].eq(group)]

    ax.scatter(
        g["primary_night_share_pct"],
        g["wake_variability"],
        color=color,
        s=50 if group == "Identified" else 85,
        alpha=.50 if group == "Identified" else .95,
        edgecolor="none",
        label=f"{group} home (n={len(g)})",
        zorder=3
    )

# ==========================================================
# Regression trend and confidence interval
# ==========================================================

x = df["primary_night_share_pct"].to_numpy()
y = df["wake_variability"].to_numpy()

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
    linewidth=2.5,
    zorder=4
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

# ==========================================================
# Statistical annotation
# ==========================================================

rho, p = spearmanr(x, y)

ax.text(
    .04, .96,
    f"Spearman ρ = {rho:.2f}\n"
    f"p = {p:.4f}\n"
    f"n = {len(df)}",
    transform=ax.transAxes,
    fontsize=12,
    va="top",
    ha="left"
)

# ==========================================================
# Labels and layout
# ==========================================================

ax.set_title(
    "Nighttime location consistency and wake-time variability",
    fontsize=18,
    fontweight="bold",
    pad=22
)

ax.set_xlabel(
    "Primary-location night share (%)",
    fontsize=13,
    labelpad=12
)

ax.set_ylabel(
    "Wake-time variability (hours)",
    fontsize=13,
    labelpad=12
)

ax.set_xlim(28, 103)
ax.set_ylim(0, 5.8)

ax.set_xticks(np.arange(30, 101, 10))
ax.set_yticks(np.arange(0, 6, 1))

ax.grid(
    alpha=.12,
    linewidth=.7
)

ax.set_axisbelow(True)

handles, labels = ax.get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(.5, .085),
    ncol=2,
    frameon=False,
    fontsize=12
)

fig.text(
    .5, .025,
    "Wake-time variability is measured using median absolute circular deviation.\n"
    "The line represents an unadjusted linear trend with a 95% confidence interval.",
    ha="center",
    fontsize=10,
    color="#555555",
    linespacing=1.5
)

fig.subplots_adjust(
    left=.12,
    right=.97,
    top=.87,
    bottom=.25
)

# ==========================================================
# Save figure
# ==========================================================

for ext in ["png", "pdf", "svg"]:

    fig.savefig(
        ROOT / f"primary_location_wake_variability.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

plt.close(fig)

print("Participants:", len(df))
print("Spearman rho:", round(rho, 4))
print("p-value:", round(p, 6))
print("Figure saved in:", ROOT)
