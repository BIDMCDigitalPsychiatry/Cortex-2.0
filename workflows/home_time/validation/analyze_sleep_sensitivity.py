from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = (
    Path.home()
    / "Research/degauss_social_media/validation_50m"
    / "clinical_comparison/sleep"
)

data = pd.read_csv(
    ROOT / "sleep_response_quality_audit.csv"
)

assert data["case"].nunique() == 180

data["date"] = pd.to_datetime(data["date"])

# ==========================================================
# Statistical functions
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


def circular_sd(values):

    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < 2:
        return np.nan

    R = abs(np.mean(np.exp(2j * np.pi * x / 24)))

    if R < 1e-12:
        return np.nan

    return (
        np.sqrt(-2 * np.log(min(R, 1.0)))
        * 24 / (2 * np.pi)
    )


def circular_mad(values):

    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < 2:
        return np.nan

    distances = circular_distance(
        x[:, None], x[None, :]
    )

    center = x[np.argmin(distances.sum(axis=0))]

    return np.median(
        circular_distance(x, center)
    )


def linear_mad(values):

    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < 2:
        return np.nan

    return np.median(
        np.abs(x - np.median(x))
    )


# ==========================================================
# Prepare daily observations
# ==========================================================

# Preserve the original treatment of identical clock times.
data.loc[data["interval"].eq(0), "interval"] = np.nan

# Existing descriptive audit boundaries.
flagged = (
    data["interval"].lt(3)
    | data["interval"].gt(15)
)

filtered = data.loc[~flagged].copy()

print("\nFILTERING SUMMARY")
print("=" * 90)

for group, g in data.groupby("group"):

    f = flagged.loc[g.index]

    print(
        group,
        "| Original responses:", len(g),
        "| Excluded:", f.sum(),
        "| Retained:", (~f).sum(),
        "| Retained %:", round(100 * (~f).mean(), 2)
    )


def daily_aggregate(frame):

    return frame.groupby(
        ["case", "group", "date"],
        as_index=False
    ).agg({
        "bedtime": circular_mean,
        "wake_time": circular_mean,
        "interval": "mean"
    })


original_daily = daily_aggregate(data)
filtered_daily = daily_aggregate(filtered)

# ==========================================================
# Participant-level measures
# ==========================================================

rows = []

for method, frame in [
    ("Original", original_daily),
    ("Quality-filtered", filtered_daily),
    ("Robust", original_daily)
]:

    for (case, group), g in frame.groupby(
        ["case", "group"]
    ):

        bed = g["bedtime"]
        wake = g["wake_time"]
        duration = g["interval"]

        if method == "Robust":

            bedtime_variability = circular_mad(bed)
            wake_variability = circular_mad(wake)

            interval_center = duration.median()
            interval_variability = linear_mad(duration)

        else:

            bedtime_variability = circular_sd(bed)
            wake_variability = circular_sd(wake)

            interval_center = duration.mean()
            interval_variability = duration.std(ddof=1)

        rows.append({
            "method": method,
            "case": case,
            "group": group,
            "sleep_days": duration.notna().sum(),
            "bedtime_variability": bedtime_variability,
            "wake_variability": wake_variability,
            "sleep_interval_center": interval_center,
            "sleep_interval_variability": interval_variability
        })

results = pd.DataFrame(rows)

metrics = [
    "bedtime_variability",
    "wake_variability",
    "sleep_interval_center",
    "sleep_interval_variability"
]

# ==========================================================
# Group comparisons
# ==========================================================

summary = []

for method, g in results.groupby("method", sort=False):

    for m in metrics:

        a = g.loc[
            g["group"].eq("Identified"), m
        ].dropna()

        b = g.loc[
            g["group"].eq("Unidentified"), m
        ].dropna()

        summary.append({
            "method": method,
            "measure": m,
            "identified_n": len(a),
            "unidentified_n": len(b),
            "identified_mean": a.mean(),
            "unidentified_mean": b.mean(),
            "mean_difference": b.mean() - a.mean(),
            "identified_median": a.median(),
            "unidentified_median": b.median(),
            "median_difference": b.median() - a.median()
        })

summary = pd.DataFrame(summary)

print("\nSLEEP SENSITIVITY ANALYSIS")
print("=" * 110)

print(summary.round(2).to_string(index=False))

# ==========================================================
# Individual comparisons
# ==========================================================

individual = results[
    results["group"].eq("Unidentified")
].copy()

for m in metrics:

    print("\n" + m.upper())
    print("=" * 90)

    table = individual.pivot(
        index="case",
        columns="method",
        values=m
    )

    table = table[
        ["Original", "Quality-filtered", "Robust"]
    ]

    print(table.round(2).to_string())

print("\nRETAINED SLEEP DAYS")
print("=" * 90)

print(
    individual.pivot(
        index="case",
        columns="method",
        values="sleep_days"
    ).to_string()
)

# ==========================================================
# Save results
# ==========================================================

summary.to_csv(
    ROOT / "sleep_sensitivity_summary.csv",
    index=False
)

individual.to_csv(
    ROOT / "individual_sleep_sensitivity.csv",
    index=False
)

results.to_csv(
    ROOT / "sleep_sensitivity_all_participants.csv",
    index=False
)

# ==========================================================
# Figure: Original versus quality-filtered
# ==========================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

BLUE = "#245A81"
ORANGE = "#E69F00"

labels = {
    "bedtime_variability": "Bedtime variability",
    "wake_variability": "Wake-time variability",
    "sleep_interval_center": "Mean sleep interval",
    "sleep_interval_variability": "Sleep interval variability"
}

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 9)
)

cases = sorted(individual["case"].unique())

for ax, (m, title) in zip(
    axes.flat,
    labels.items()
):

    a = individual[
        individual["method"].eq("Original")
    ].set_index("case").reindex(cases)

    b = individual[
        individual["method"].eq("Quality-filtered")
    ].set_index("case").reindex(cases)

    ref = results.loc[
        results["method"].eq("Quality-filtered")
        & results["group"].eq("Identified"),
        m
    ].dropna()

    ax.axvspan(
        ref.quantile(.25),
        ref.quantile(.75),
        color=BLUE,
        alpha=.08
    )

    ax.axvline(
        ref.mean(),
        color=BLUE,
        linestyle="--",
        linewidth=1.5,
        alpha=.7
    )

    for j, case in enumerate(cases):

        x = a.loc[case, m]
        y = b.loc[case, m]

        if not np.isfinite(x) or not np.isfinite(y):
            continue

        ax.plot(
            [x, y], [j, j],
            color="#B0B0B0",
            linewidth=2
        )

        ax.scatter(
            x, j,
            color=BLUE,
            s=65,
            zorder=3
        )

        ax.scatter(
            y, j,
            color=ORANGE,
            marker="D",
            s=65,
            zorder=4
        )

    ax.set_yticks(range(len(cases)), cases)
    ax.set_ylim(len(cases)-.5, -.5)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Hours")
    ax.grid(axis="x", alpha=.15)

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

fig.legend(
    handles=[
        Line2D(
            [], [], color=BLUE,
            marker="o", linestyle="none",
            label="Original"
        ),
        Line2D(
            [], [], color=ORANGE,
            marker="D", linestyle="none",
            label="Quality-filtered"
        ),
        Line2D(
            [], [], color=BLUE,
            linestyle="--",
            label="Filtered reference mean"
        ),
        Patch(
            facecolor=BLUE,
            alpha=.08,
            label="Filtered reference IQR"
        )
    ],
    loc="lower center",
    ncol=2,
    frameon=False
)

fig.suptitle(
    "Sensitivity of sleep characteristics to extreme responses",
    fontsize=18,
    fontweight="bold"
)

fig.tight_layout(rect=[0, .09, 1, .93])

for ext in ["png", "pdf"]:

    fig.savefig(
        ROOT / f"sleep_quality_sensitivity.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nResults saved in:", ROOT)
