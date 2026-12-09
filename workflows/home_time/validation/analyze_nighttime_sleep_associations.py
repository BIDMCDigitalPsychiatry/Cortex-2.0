from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media/validation_50m"

OUT = ROOT / "cohort_nighttime_features" / "clinical_associations"
OUT.mkdir(parents=True, exist_ok=True)

gps = pd.read_csv(
    ROOT / "cohort_nighttime_features"
    / "nighttime_features_all.csv"
)

sleep = pd.read_csv(
    ROOT / "clinical_comparison/sleep"
    / "sleep_sensitivity_all_participants.csv"
)

assert gps["case"].is_unique
assert len(gps) == 180

df = gps.merge(
    sleep,
    on=["case", "group"],
    validate="one_to_many"
)

assert len(df) == 540
assert df["case"].nunique() == 180

# ==========================================================
# Analysis definitions
# ==========================================================

predictors = {
    "primary_night_share": "Primary-location night share",
    "night_entropy_bits": "Nighttime location entropy",
    "occupancy_entropy_bits": "Nighttime occupancy entropy",
    "transition_rate": "Night-to-night transition rate"
}

outcomes = {
    "wake_variability": "Wake-time variability",
    "bedtime_variability": "Bedtime variability"
}

methods = [
    "Original",
    "Quality-filtered",
    "Robust"
]

covariates = [
    "observed_night_fraction",
    "nighttime_assigned_fraction",
    "log_observed_nights"
]

df["log_observed_nights"] = np.log(
    df["observed_nights"]
)

# ==========================================================
# Associations
# ==========================================================

def analyze(frame, predictor, outcome):

    d = frame[
        [predictor, outcome, *covariates]
    ].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    rho, p_spearman = spearmanr(
        d[predictor],
        d[outcome]
    )

    # Standardized regression coefficients
    # adjusted for observation coverage.

    X = d[[predictor, *covariates]]

    X = (
        (X - X.mean())
        / X.std(ddof=0)
    )

    y = (
        (d[outcome] - d[outcome].mean())
        / d[outcome].std(ddof=0)
    )

    model = sm.OLS(
        y,
        sm.add_constant(X)
    ).fit(cov_type="HC3")

    ci = model.conf_int().loc[predictor]

    return {
        "n": len(d),
        "spearman_rho": rho,
        "spearman_p": p_spearman,
        "adjusted_beta": model.params[predictor],
        "ci_lower": ci.iloc[0],
        "ci_upper": ci.iloc[1],
        "adjusted_p": model.pvalues[predictor],
        "r_squared": model.rsquared
    }


rows = []

for method in methods:

    g = df[df["method"].eq(method)]

    for predictor in predictors:

        for outcome in outcomes:

            rows.append({
                "method": method,
                "predictor": predictor,
                "outcome": outcome,
                **analyze(g, predictor, outcome)
            })

results = pd.DataFrame(rows)

# Multiple-comparison correction for the exploratory
# family of predictor-outcome associations.

results["adjusted_q"] = multipletests(
    results["adjusted_p"],
    method="fdr_bh"
)[1]

print("\nCOHORT-WIDE ASSOCIATIONS")
print("=" * 120)

print(results[[
    "method",
    "predictor",
    "outcome",
    "n",
    "spearman_rho",
    "adjusted_beta",
    "ci_lower",
    "ci_upper",
    "adjusted_p",
    "adjusted_q"
]].round(4).to_string(index=False))

# ==========================================================
# Primary association
# ==========================================================

primary = results[
    results["predictor"].eq("primary_night_share")
    & results["outcome"].eq("wake_variability")
]

print("\nPRIMARY ASSOCIATION")
print("=" * 100)
print(primary.round(4).to_string(index=False))

# ==========================================================
# Influence of the nine unidentified-home participants
# ==========================================================

sensitivity = []

for method in methods:

    g = df[df["method"].eq(method)]

    for sample, subset in [
        ("All participants", g),
        (
            "Identified homes only",
            g[g["group"].eq("Identified")]
        )
    ]:

        sensitivity.append({
            "method": method,
            "sample": sample,
            **analyze(
                subset,
                "primary_night_share",
                "wake_variability"
            )
        })

sensitivity = pd.DataFrame(sensitivity)

print("\nSUBGROUP INFLUENCE SENSITIVITY")
print("=" * 100)
print(sensitivity.round(4).to_string(index=False))

# ==========================================================
# Save results
# ==========================================================

results.to_csv(
    OUT / "nighttime_sleep_associations.csv",
    index=False
)

sensitivity.to_csv(
    OUT / "primary_association_sensitivity.csv",
    index=False
)

df.to_csv(
    OUT / "nighttime_sleep_analysis_dataset.csv",
    index=False
)

# ==========================================================
# Figure: primary continuous association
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

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5.2),
    sharex=True
)

for ax, method in zip(axes, methods):

    g = df[
        df["method"].eq(method)
    ].dropna(subset=[
        "primary_night_share",
        "wake_variability"
    ])

    for group, color in [
        ("Identified", BLUE),
        ("Unidentified", ORANGE)
    ]:

        d = g[g["group"].eq(group)]

        ax.scatter(
            d["primary_night_share"] * 100,
            d["wake_variability"],
            s=35 if group == "Identified" else 65,
            color=color,
            alpha=.50 if group == "Identified" else .95,
            edgecolor="none",
            label=f"{group} home",
            zorder=2 if group == "Identified" else 3
        )

    x = g["primary_night_share"].to_numpy() * 100
    y = g["wake_variability"].to_numpy()

    # Descriptive, unadjusted linear trend.

    model = sm.OLS(
        y,
        sm.add_constant(x)
    ).fit(cov_type="HC3")

    xx = np.linspace(x.min(), x.max(), 150)

    pred = model.get_prediction(
        sm.add_constant(xx)
    ).summary_frame()

    ax.plot(
        xx,
        pred["mean"],
        color="#333333",
        linewidth=2
    )

    ax.fill_between(
        xx,
        pred["mean_ci_lower"].to_numpy(),
        pred["mean_ci_upper"].to_numpy(),
        color="#999999",
        alpha=.15
    )

    result = primary[
        primary["method"].eq(method)
    ].iloc[0]

    ax.text(
        .04, .96,
        f"Spearman rho = {result.spearman_rho:.2f}\n"
        f"p = {result.spearman_p:.3g}\n"
        f"n = {int(result.n)}",
        transform=ax.transAxes,
        va="top",
        fontsize=11
    )

    ax.set_title(
        method,
        fontweight="bold",
        pad=14
    )

    ax.set_xlabel(
        "Primary-location night share (%)"
    )

    ax.set_ylabel(
        "Wake-time variability (hours)"
    )

    ax.set_xlim(28, 103)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.12)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(.5, .075)
)

fig.suptitle(
    "Nighttime location stability and wake-time variability",
    fontsize=19,
    fontweight="bold"
)

fig.text(
    .5, .025,
    "Lines represent unadjusted linear trends with 95% confidence intervals. "
    "Robust variability uses median absolute circular deviation.",
    ha="center",
    fontsize=10,
    color="#555555"
)

fig.tight_layout(rect=[0, .16, 1, .91])

for ext in ["png", "pdf"]:

    fig.savefig(
        OUT / f"nighttime_stability_wake_variability.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nResults saved in:", OUT)
