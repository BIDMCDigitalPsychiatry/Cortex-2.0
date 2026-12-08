from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from scipy.stats import spearmanr, wilcoxon

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media/validation_50m"
GPS = ROOT / "cohort_nighttime_features"
SLEEP = ROOT / "clinical_comparison/sleep"
OUT = GPS / "clinical_associations"

OUT.mkdir(exist_ok=True, parents=True)

# ==========================================================
# Load existing datasets
# ==========================================================

between = pd.read_csv(
    OUT / "nighttime_sleep_analysis_dataset.csv"
)

between = between[
    between["method"].eq("Robust")
].copy()

assert len(between) == 180
assert between["case"].is_unique

sleep = pd.read_csv(
    SLEEP / "sleep_response_quality_audit.csv"
)

sleep["date"] = pd.to_datetime(
    sleep["date"]
).dt.normalize()

assert sleep["case"].nunique() == 180

# ==========================================================
# Circular statistics
# ==========================================================

def circular_distance(a, b):

    return np.abs((a - b + 12) % 24 - 12)


def circular_mean(values):

    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if not len(x):
        return np.nan

    z = np.mean(np.exp(2j * np.pi * x / 24))

    if abs(z) < 1e-12:
        return np.nan

    return (np.angle(z) % (2 * np.pi)) * 24 / (2 * np.pi)


def circular_center(values):

    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if not len(x):
        return np.nan

    distances = circular_distance(
        x[:, None],
        x[None, :]
    )

    return x[np.argmin(distances.sum(axis=0))]


# ==========================================================
# Within-person analysis
# ==========================================================

daily = sleep.groupby(
    ["case", "date"],
    as_index=False
).agg(
    wake_time=("wake_time", circular_mean)
)

rows = []

for r in between.itertuples(index=False):

    # A tied primary location has no unique reference.
    if r.primary_location_ties > 1:
        continue

    nightly = pd.read_csv(
        GPS / "participants"
        / r.case / "nightly.csv"
    )

    nightly["date"] = pd.to_datetime(
        nightly["date"]
    ).dt.normalize()

    g = daily[
        daily["case"].eq(r.case)
    ].copy()

    g = g.merge(
        nightly[[
            "date",
            "location_condition"
        ]],
        on="date",
        how="inner",
        validate="one_to_one"
    )

    g = g[
        g["location_condition"].isin([
            "Primary", "Away"
        ])
    ].dropna(subset=["wake_time"])

    # Calculate a leave-one-day-out reference wake time
    # to avoid using the evaluated response in its own
    # usual wake-time estimate.

    deviations = []

    for s in g.itertuples(index=False):

        others = g.loc[
            g["date"].ne(s.date),
            "wake_time"
        ]

        center = circular_center(others)

        deviations.append(
            circular_distance(
                s.wake_time,
                center
            )
        )

    g["wake_deviation"] = deviations

    primary = g.loc[
        g["location_condition"].eq("Primary"),
        "wake_deviation"
    ].dropna()

    away = g.loc[
        g["location_condition"].eq("Away"),
        "wake_deviation"
    ].dropna()

    if not len(primary) or not len(away):
        continue

    rows.append({
        "case": r.case,
        "group": r.group,
        "primary_days": len(primary),
        "away_days": len(away),
        "primary_mean": primary.mean(),
        "away_mean": away.mean(),
        "difference": away.mean() - primary.mean()
    })

within = pd.DataFrame(rows)

assert not within.empty

within.to_csv(
    OUT / "primary_away_wake_comparison.csv",
    index=False
)

# ==========================================================
# Statistical results
# ==========================================================

rho, p_between = spearmanr(
    between["occupancy_entropy_bits"],
    between["wake_variability"]
)

diff = within["difference"].to_numpy()

p_within = (
    wilcoxon(diff).pvalue
    if np.any(diff != 0)
    else 1.0
)

print("\nBETWEEN-PERSON ASSOCIATION")
print("=" * 80)

print("Participants:", len(between))
print("Spearman rho:", round(rho, 4))
print("p-value:", round(p_between, 6))

print("\nWITHIN-PERSON ASSOCIATION")
print("=" * 80)

print("Participants:", len(within))
print("Primary-location nights:", within["primary_days"].sum())
print("Away-location nights:", within["away_days"].sum())

print(
    "Mean primary-location wake deviation:",
    round(within["primary_mean"].mean(), 3)
)

print(
    "Mean away-location wake deviation:",
    round(within["away_mean"].mean(), 3)
)

print("Mean difference:", round(diff.mean(), 3))
print("Median difference:", round(np.median(diff), 3))
print("Wilcoxon p-value:", round(p_within, 6))

print("Greater deviation away:", int((diff > 0).sum()))
print("Lower deviation away:", int((diff < 0).sum()))
print("No difference:", int((diff == 0).sum()))

print("\nMATCHED NIGHT COUNTS")
print(
    within[["primary_days", "away_days"]]
    .describe()
    .round(2)
    .to_string()
)

# ==========================================================
# Figure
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
    1, 2,
    figsize=(12, 5.8)
)

# ----------------------------------------------------------
# Panel A: Between-person association
# ----------------------------------------------------------

ax = axes[0]

for group, color in [
    ("Identified", BLUE),
    ("Unidentified", ORANGE)
]:

    g = between[between["group"].eq(group)]

    ax.scatter(
        g["occupancy_entropy_bits"],
        g["wake_variability"],
        color=color,
        alpha=.50 if group == "Identified" else .95,
        s=40 if group == "Identified" else 70,
        edgecolor="none",
        label=f"{group} home (n={len(g)})",
        zorder=3
    )

x = between["occupancy_entropy_bits"].to_numpy()
y = between["wake_variability"].to_numpy()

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
    linewidth=2,
    zorder=4
)

ax.fill_between(
    xx,
    pred["mean_ci_lower"].to_numpy(),
    pred["mean_ci_upper"].to_numpy(),
    color="#999999",
    alpha=.18,
    linewidth=0
)

p_label = (
    "p < 0.001"
    if p_between < .001
    else f"p = {p_between:.4f}"
)

ax.text(
    .04, .96,
    f"Spearman ρ = {rho:.2f}\n"
    f"{p_label}\n"
    f"n = {len(between)}",
    transform=ax.transAxes,
    va="top",
    fontsize=11
)

ax.set_title(
    "A  Between-person",
    loc="left",
    fontweight="bold",
    fontsize=15,
    pad=16
)

ax.set_xlabel("Nighttime occupancy entropy (bits)")
ax.set_ylabel("Wake-time variability (hours)")
ax.set_ylim(bottom=0)
ax.legend(
    loc="upper right",
    frameon=False,
    fontsize=9
)

ax.grid(alpha=.12)
ax.set_axisbelow(True)

# ----------------------------------------------------------
# Panel B: Within-person association
# ----------------------------------------------------------

ax = axes[1]

# Each participant contributes equally to both estimates.

values = [
    within["primary_mean"].to_numpy(),
    within["away_mean"].to_numpy()
]

# Participant-level paired bootstrap confidence intervals.

rng = np.random.default_rng(42)

indices = rng.integers(
    0,
    len(within),
    size=(10000, len(within))
)

means = []
lower = []
upper = []

for v in values:

    estimate = v.mean()

    boot = v[indices].mean(axis=1)

    lo, hi = np.quantile(
        boot,
        [.025, .975]
    )

    means.append(estimate)
    lower.append(estimate - lo)
    upper.append(hi - estimate)

ax.bar(
    [0, 1],
    means,
    width=.48,
    color=[BLUE, ORANGE],
    zorder=3
)

ax.errorbar(
    [0, 1],
    means,
    yerr=[lower, upper],
    fmt="none",
    color="#333333",
    linewidth=1.6,
    capsize=5,
    zorder=4
)

for j, value in enumerate(means):

    ax.text(
        j,
        value + upper[j] + .035,
        f"{value:.2f} h",
        ha="center",
        fontsize=13,
        fontweight="bold"
    )

p_label = (
    "p < 0.001"
    if p_within < .001
    else f"p = {p_within:.4f}"
)

ax.text(
    .04, .96,
    f"Mean paired difference = {diff.mean():+.2f} h\n"
    f"Wilcoxon {p_label}\n"
    f"n = {len(within)}",
    transform=ax.transAxes,
    va="top",
    fontsize=11
)

ax.set_xticks(
    [0, 1],
    ["Primary location", "Away location"]
)

ax.set_ylabel(
    "Mean deviation from usual wake time (hours)"
)

ax.set_title(
    "B  Within-person",
    loc="left",
    fontweight="bold",
    fontsize=15,
    pad=16
)

ax.set_ylim(
    0,
    max(
        m + u for m, u in zip(means, upper)
    ) * 1.55
)

ax.set_xlim(-.65, 1.65)
ax.grid(axis="y", alpha=.12)
ax.set_axisbelow(True)

# ----------------------------------------------------------
# Shared figure elements
# ----------------------------------------------------------

fig.suptitle(
    "Nighttime location behavior and wake-time regularity",
    fontsize=19,
    fontweight="bold",
    y=.97
)

fig.text(
    .5, .035,
    "Panel A: robust wake-time variability and unadjusted linear trend. "
    "Panel B: paired participant means.\n"
    "Shaded band and error bars represent 95% confidence intervals.",
    ha="center",
    fontsize=10,
    color="#555555",
    linespacing=1.5
)

fig.subplots_adjust(
    left=.09,
    right=.98,
    top=.82,
    bottom=.20,
    wspace=.30
)

for ext in ["png", "pdf", "svg"]:

    fig.savefig(
        OUT / f"nighttime_location_wake_mechanism.{ext}",
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

plt.close(fig)

print("\nResults and figure saved in:", OUT)
