from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(
    "outputs/trip_distance_validation/digital_clinic/"
    "full_pipeline_masked_validation"
)
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "full_cohort_results_ground200.csv")

success = df["imputed_gap_distance_m"].notna()

n_yes = int(success.sum())
n_no = int((~success).sum())
n_total = len(df)

km_yes = df.loc[success, "reference_gap_distance_m"].sum() / 1000
km_no = df.loc[~success, "reference_gap_distance_m"].sum() / 1000
km_total = km_yes + km_no

median_error = df.loc[
    success, "imputed_gap_absolute_error_m"
].median()

participant_count = df.uid.nunique()

pct_count = 100 * n_yes / n_total
pct_km = 100 * km_yes / km_total

# Muted scientific palette
TEAL = "#267F78"
GRAY = "#C5CDD0"
DARK = "#29343B"
MUTED = "#69757C"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(9.2, 3.5))
fig.patch.set_facecolor("white")

fig.text(
    0.09, 0.91,
    "Reconstruction of missing GPS intervals",
    fontsize=14, fontweight="bold", color=DARK
)
fig.text(
    0.09, 0.835,
    f"Digital Clinic  |  {participant_count} participants  |  "
    f"{n_total:,} deliberately masked intervals",
    fontsize=9.5, color=MUTED
)

ax.set_position([0.30, 0.30, 0.61, 0.39])
ax.set_xlim(0, 100)
ax.set_ylim(-0.5, 1.5)

rows = [
    {
        "y": 1,
        "label": "GPS intervals",
        "pct": pct_count,
        "yes": f"{n_yes:,} ({pct_count:.1f}%)",
        "no": f"{n_no:,} ({100-pct_count:.1f}%)",
    },
    {
        "y": 0,
        "label": "Withheld distance",
        "pct": pct_km,
        "yes": f"{km_yes:.2f} km",
        "no": f"{km_no:.2f} km",
    },
]

for r in rows:
    y, pct = r["y"], r["pct"]

    ax.barh(
        y, pct, height=0.33,
        color=TEAL, edgecolor="none"
    )
    ax.barh(
        y, 100-pct, left=pct, height=0.33,
        color=GRAY, edgecolor="none"
    )

    # Direct labels inside the bars
    ax.text(
        pct / 2, y, r["yes"],
        ha="center", va="center",
        color="white", fontsize=9.5, fontweight="bold"
    )
    ax.text(
        pct + (100-pct)/2, y, r["no"],
        ha="center", va="center",
        color=DARK, fontsize=9
    )

ax.set_yticks([1, 0])
ax.set_yticklabels(
    [r["label"] for r in rows],
    fontsize=10, color=DARK
)
ax.tick_params(axis="y", length=0, pad=12)
ax.set_xticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

fig.legend(
    handles=[
        Patch(facecolor=TEAL, label="Reconstructed"),
        Patch(facecolor=GRAY, label="Unresolved"),
    ],
    loc="lower center",
    bbox_to_anchor=(0.61, 0.19),
    ncol=2, frameon=False,
    fontsize=9, columnspacing=2.5
)

fig.text(
    0.09, 0.115,
    f"Median absolute distance error among reconstructed intervals: "
    f"{median_error:.1f} m",
    fontsize=9.3, color=DARK
)
fig.text(
    0.09, 0.055,
    "Distance totals are based on withheld observed GPS trajectories.",
    fontsize=8.2, color=MUTED
)

for ext in ("png", "svg", "pdf"):
    target = OUT / f"digital_clinic_imputation_success.{ext}"
    fig.savefig(
        target, dpi=300, bbox_inches="tight",
        facecolor="white"
    )
    print("Saved:", target)

plt.close(fig)

print(f"Reconstructed: {n_yes}/{n_total} ({pct_count:.2f}%)")
print(f"Withheld travel: {km_yes:.2f} km reconstructed-group, "
      f"{km_no:.2f} km unresolved-group")
