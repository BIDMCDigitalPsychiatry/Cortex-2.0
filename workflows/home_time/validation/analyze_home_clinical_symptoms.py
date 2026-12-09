from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media/validation_50m"

OUT = ROOT / "clinical_comparison"
OUT.mkdir(parents=True, exist_ok=True)

CLINICAL = (
    Path.home()
    / "dropbox_ali/Social Media Phase 2"
    / "active/survey_scores_wide.csv"
)

# ==========================================================
# Load existing results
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
    CLINICAL,
    dtype={"participant_id": str}
)

assert len(cohort) == 180

# Preserve the ordering of the original unidentified-home figure.

unidentified = (
    home[home["home_status"].eq("low_home_confidence")]
    .sort_values("mindlamp_uid")
    .copy()
)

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

assert df["group"].eq("Unidentified").sum() == 9
assert df["group"].eq("Identified").sum() == 171

df = df.merge(
    clinical,
    on="participant_id",
    how="left",
    validate="one_to_one"
)

# ==========================================================
# Clinical measures
# ==========================================================

measures = {
    "phq9": "Depression (PHQ-9)",
    "gad7": "Anxiety (GAD-7)",
    "isi": "Insomnia (ISI)",
    "ucla": "Loneliness (UCLA)"
}

for measure in measures:

    cols = [
        f"{measure}_w{i}"
        for i in range(6)
    ]

    df[cols] = df[cols].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df[f"{measure}_baseline"] = df[f"{measure}_w0"]

    df[f"{measure}_average"] = df[cols].mean(axis=1)

    df[f"{measure}_n_weeks"] = df[cols].notna().sum(axis=1)

# ==========================================================
# Descriptive comparison
# ==========================================================

reference = df[df["group"].eq("Identified")]
target = df[df["group"].eq("Unidentified")].sort_values("case")

summary = []

for measure, label in measures.items():

    for period in ["baseline", "average"]:

        col = f"{measure}_{period}"

        a = reference[col].dropna()
        b = target[col].dropna()

        summary.append({
            "measure": measure,
            "period": period,
            "identified_n": len(a),
            "unidentified_n": len(b),
            "identified_mean": a.mean(),
            "unidentified_mean": b.mean(),
            "identified_median": a.median(),
            "unidentified_median": b.median(),
            "mean_difference": b.mean() - a.mean(),
            "identified_sd": a.std(),
            "unidentified_sd": b.std(),
            "unidentified_above_reference_mean":
                int(b.gt(a.mean()).sum())
        })

summary = pd.DataFrame(summary)

print("\nCLINICAL GROUP COMPARISON")
print("=" * 100)
print(summary.round(2).to_string(index=False))

summary.to_csv(
    OUT / "clinical_group_summary.csv",
    index=False
)

# ==========================================================
# Individual participant comparison
# ==========================================================

individual = target[["case"]].copy()

for measure in measures:

    for period in ["baseline", "average"]:

        col = f"{measure}_{period}"

        individual[col] = target[col]

        individual[f"{col}_difference"] = (
            target[col] - reference[col].mean()
        )

    individual[f"{measure}_n_weeks"] = (
        target[f"{measure}_n_weeks"]
    )

print("\nINDIVIDUAL CLINICAL SCORES")
print("=" * 100)
print(individual.round(2).to_string(index=False))

individual.to_csv(
    OUT / "individual_clinical_comparison.csv",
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

for period in ["baseline", "average"]:

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8)
    )

    for ax, (measure, label) in zip(
        axes.flat,
        measures.items()
    ):

        col = f"{measure}_{period}"

        a = reference[col].dropna()
        mean = a.mean()

        q1 = a.quantile(.25)
        q3 = a.quantile(.75)

        ax.axvspan(
            q1, q3,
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
            fontweight="bold",
            fontsize=13,
            pad=12
        )

        ax.set_xlabel("Clinical score")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
        ax.margins(x=.15)

    title = (
        "Baseline clinical symptoms"
        if period == "baseline"
        else "Average clinical symptoms across study weeks"
    )

    fig.suptitle(
        title,
        fontsize=18,
        fontweight="bold",
        y=.98
    )

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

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
            OUT / f"clinical_comparison_{period}.{ext}",
            dpi=600,
            bbox_inches="tight"
        )

    plt.close(fig)

print("\nResults and figures saved in:", OUT)
