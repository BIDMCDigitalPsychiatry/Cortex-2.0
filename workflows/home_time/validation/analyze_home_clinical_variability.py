from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media/validation_50m"
OUT = ROOT / "clinical_comparison"

OUT.mkdir(parents=True, exist_ok=True)

# ==========================================================
# Load existing data
# ==========================================================

home = pd.read_csv(
    ROOT / "home_validation_all_n211_seed42.csv",
    dtype={"participant_id": str, "mindlamp_uid": str}
)

cohort = pd.read_csv(
    ROOT / "address_disagreement/primary_cohort_geocoding_quality.csv",
    dtype={"participant_id": str}
)

clinical = pd.read_csv(
    Path.home()
    / "dropbox_ali/Social Media Phase 2"
    / "active/survey_scores_wide.csv",
    dtype={"participant_id": str}
)

unidentified = home[
    home["home_status"].eq("low_home_confidence")
].sort_values("mindlamp_uid").copy()

assert len(unidentified) == 9

unidentified["case"] = [
    f"P{i+1:02d}" for i in range(9)
]

df = cohort.merge(
    unidentified[["participant_id", "case"]],
    on="participant_id",
    how="left",
    validate="one_to_one"
)

df["group"] = np.where(
    df["case"].notna(),
    "Unidentified",
    "Identified"
)

assert len(df) == 180
assert df["group"].eq("Identified").sum() == 171
assert df["group"].eq("Unidentified").sum() == 9

df = df.merge(
    clinical,
    on="participant_id",
    how="left",
    validate="one_to_one"
)

MEASURES = {
    "phq9": "Depression (PHQ-9)",
    "gad7": "Anxiety (GAD-7)",
    "isi": "Insomnia (ISI)",
    "ucla": "Loneliness (UCLA)"
}

# ==========================================================
# Within-person variability
# ==========================================================

def calculate_variability(values):

    x = np.asarray(values, dtype=float)
    valid = x[np.isfinite(x)]

    # Standard deviation across observed weeks.
    sd = (
        np.std(valid, ddof=1)
        if len(valid) >= 2
        else np.nan
    )

    # Differences only between consecutive observed weeks.
    # Do not bridge missing weeks.
    differences = np.diff(x)
    differences = differences[np.isfinite(differences)]

    rmssd = (
        np.sqrt(np.mean(differences ** 2))
        if len(differences) >= 1
        else np.nan
    )

    return pd.Series({
        "sd": sd,
        "rmssd": rmssd,
        "mean": (
            valid.mean()
            if len(valid)
            else np.nan
        ),
        "n_weeks": len(valid),
        "n_pairs": len(differences)
    })


for measure in MEASURES:

    cols = [
        f"{measure}_w{i}"
        for i in range(6)
    ]

    df[cols] = df[cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    results = df[cols].apply(
        calculate_variability,
        axis=1
    )

    for c in results.columns:
        df[f"{measure}_{c}"] = results[c]

reference = df[df["group"].eq("Identified")]
target = df[df["group"].eq("Unidentified")].sort_values("case")

# ==========================================================
# Group comparison
# ==========================================================

rows = []

for measure in MEASURES:

    for metric in ["sd", "rmssd"]:

        col = f"{measure}_{metric}"

        a = reference[col].dropna()
        b = target[col].dropna()

        rows.append({
            "measure": measure,
            "metric": metric,
            "identified_n": len(a),
            "unidentified_n": len(b),
            "identified_mean": a.mean(),
            "unidentified_mean": b.mean(),
            "identified_median": a.median(),
            "unidentified_median": b.median(),
            "mean_difference": b.mean() - a.mean(),
            "above_reference_mean": int(b.gt(a.mean()).sum())
        })

summary = pd.DataFrame(rows)

print("\nCLINICAL SYMPTOM VARIABILITY")
print("=" * 100)
print(summary.round(2).to_string(index=False))

summary.to_csv(
    OUT / "clinical_variability_summary.csv",
    index=False
)

# ==========================================================
# Individual comparison
# ==========================================================

individual = target[["case"]].copy()

for measure in MEASURES:

    for metric in ["sd", "rmssd"]:

        col = f"{measure}_{metric}"

        individual[col] = target[col]

        individual[f"{col}_difference"] = (
            target[col] - reference[col].mean()
        )

    individual[f"{measure}_n_weeks"] = (
        target[f"{measure}_n_weeks"]
    )

    individual[f"{measure}_n_pairs"] = (
        target[f"{measure}_n_pairs"]
    )

print("\nINDIVIDUAL SYMPTOM VARIABILITY")
print("=" * 100)
print(individual.round(2).to_string(index=False))

individual.to_csv(
    OUT / "individual_clinical_variability.csv",
    index=False
)

# ==========================================================
# Figures
# ==========================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

BLUE = "#245A81"
ORANGE = "#D97706"
GRAY = "#D1D5DB"

for metric in ["sd", "rmssd"]:

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8)
    )

    for ax, (measure, label) in zip(
        axes.flat,
        MEASURES.items()
    ):

        col = f"{measure}_{metric}"

        a = reference[col].dropna()
        mean = a.mean()

        ax.axvspan(
            a.quantile(.25),
            a.quantile(.75),
            color=GRAY,
            alpha=.45,
            zorder=0
        )

        ax.axvline(
            mean,
            color="#64748B",
            linestyle="--",
            linewidth=1.8
        )

        for i, (_, r) in enumerate(target.iterrows()):

            value = r[col]

            if pd.isna(value):
                continue

            color = ORANGE if value > mean else BLUE

            ax.hlines(
                i,
                min(mean, value),
                max(mean, value),
                color=color,
                alpha=.55,
                linewidth=1.8
            )

            ax.scatter(
                value, i,
                color=color,
                s=65,
                zorder=4
            )

            ax.annotate(
                f"{value:.1f}",
                (value, i),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=10
            )

        ax.set_yticks(
            range(len(target)),
            target["case"]
        )

        ax.set_ylim(len(target)-.5, -.5)

        ax.set_title(
            f"{label}\nReference mean: {mean:.1f} (n={len(a)})",
            fontsize=13,
            fontweight="bold",
            pad=12
        )

        xmax = max(
            a.quantile(.75),
            target[col].max(),
            mean
        )

        ax.set_xlim(0, max(xmax * 1.25, 1))

        ax.set_xlabel(
            "Within-person standard deviation"
            if metric == "sd"
            else "Successive weekly change (RMSSD)"
        )

        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)

    title = (
        "Clinical symptom variability"
        if metric == "sd"
        else "Week-to-week symptom fluctuations"
    )

    fig.suptitle(
        title,
        fontsize=18,
        fontweight="bold",
        y=.98
    )

    handles = [
        Line2D([], [], marker="o", linestyle="none",
               color=ORANGE, label="Above reference mean"),
        Line2D([], [], marker="o", linestyle="none",
               color=BLUE, label="At or below reference mean"),
        Line2D([], [], linestyle="--",
               color="#64748B", label="Reference mean"),
        Patch(facecolor=GRAY, alpha=.45,
              label="Reference group IQR")
    ]

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(.5, .015)
    )

    fig.tight_layout(rect=[0, .07, 1, .94])

    for ext in ["png", "pdf"]:

        fig.savefig(
            OUT / f"clinical_variability_{metric}.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)

print("\nResults saved in:", OUT)
