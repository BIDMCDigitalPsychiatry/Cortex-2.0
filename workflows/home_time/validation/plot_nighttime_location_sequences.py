from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

ROOT = (
    Path.home()
    / "Research/degauss_social_media/validation_50m"
)

SOURCE = ROOT / "unidentified_home_nights"
OUT = ROOT / "final_validation_figures"
OUT.mkdir(exist_ok=True, parents=True)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

files = [
    SOURCE / f"U{i:02d}_nightly.csv"
    for i in range(1, 10)
]

sequences = []
summary = []

for i, p in enumerate(files, 1):

    df = pd.read_csv(p).sort_values("night")

    observed = (
        df["assigned_hours"].gt(0)
        & df["dominant_place"].notna()
    )

    counts = (
        df.loc[observed, "dominant_place"]
        .value_counts()
    )

    # Rank locations separately for each participant.
    mapping = {
        place: rank
        for rank, place in enumerate(counts.index, 1)
    }

    sequence = np.zeros(len(df), dtype=int)

    sequence[observed.to_numpy()] = (
        df.loc[observed, "dominant_place"]
        .map(mapping)
        .to_numpy()
    )

    sequences.append(sequence)

    # Only compare consecutive observed nights.
    valid = (
        (sequence[1:] > 0)
        & (sequence[:-1] > 0)
        & (np.diff(df["night"].to_numpy()) == 1)
    )

    changed = (
        valid
        & (sequence[1:] != sequence[:-1])
    )

    longest = 0
    run = 0
    previous = 0

    for j, place in enumerate(sequence):

        consecutive = (
            j > 0
            and df["night"].iloc[j]
            - df["night"].iloc[j-1] == 1
        )

        if place == 0:
            run = 0
        elif place == previous and consecutive:
            run += 1
        else:
            run = 1

        longest = max(longest, run)
        previous = place

    fractions = counts / counts.sum()

    summary.append({
        "case": f"P{i:02d}",
        "total_nights": len(df),
        "observed_nights": int(observed.sum()),
        "distinct_locations": len(counts),
        "primary_night_share_pct": (
            100 * fractions.max()
        ),
        "night_entropy_bits": (
            -(fractions * np.log2(fractions)).sum()
        ),
        "comparable_night_pairs": int(valid.sum()),
        "location_changes": int(changed.sum()),
        "transition_rate_pct": (
            100 * changed.sum() / valid.sum()
            if valid.sum() else np.nan
        ),
        "longest_consecutive_stay": longest
    })

summary = pd.DataFrame(summary)

max_nights = max(map(len, sequences))
max_locations = max(s.max() for s in sequences)

colors = [
    "#D1D5DB",
    "#245A81",
    "#E69F00",
    "#439A80",
    "#9575B7",
    "#B86F65",
    "#65A9C5"
]

assert max_locations < len(colors)

cmap = ListedColormap(
    colors[:max_locations + 1]
)

cmap.set_bad("white")

norm = BoundaryNorm(
    np.arange(-0.5, max_locations + 1.5),
    cmap.N
)

matrix = np.full(
    (9, max_nights),
    np.nan
)

for i, sequence in enumerate(sequences):
    matrix[i, :len(sequence)] = sequence

fig, ax = plt.subplots(
    figsize=(14, 5.8)
)

ax.pcolormesh(
    np.arange(max_nights + 1) + 0.5,
    np.arange(10) - 0.5,
    np.ma.masked_invalid(matrix),
    cmap=cmap,
    norm=norm,
    edgecolors="white",
    linewidth=0.6
)

ax.set_yticks(
    np.arange(9),
    summary["case"]
)

ax.set_xticks(
    [1] + list(range(5, max_nights + 1, 5))
)

ax.set_xlim(0.5, max_nights + 0.5)
ax.set_ylim(8.5, -0.5)

ax.set_xlabel("Study night")
ax.set_ylabel("Participant")

ax.set_title(
    "Nighttime location sequences",
    fontsize=19,
    fontweight="bold",
    loc="left",
    pad=20
)

for spine in ax.spines.values():
    spine.set_visible(False)

ax.tick_params(length=0)

handles = [
    Patch(
        facecolor=colors[i],
        label=f"Location {i}"
    )
    for i in range(1, max_locations + 1)
]

handles.append(
    Patch(
        facecolor=colors[0],
        label="Unobserved"
    )
)

fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.065),
    ncol=4,
    frameon=False
)

fig.text(
    0.5, 0.035,
    "Locations are ranked independently for each "
    "participant by the number of dominant nights.",
    ha="center",
    fontsize=10,
    color="#666666"
)

fig.subplots_adjust(
    left=0.11,
    right=0.98,
    top=0.86,
    bottom=0.27
)

for ext in ["png", "pdf"]:
    fig.savefig(
        OUT / f"figure_5_nighttime_location_sequences.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

summary.to_csv(
    SOURCE / "nighttime_temporal_pattern_summary.csv",
    index=False
)

print("\nNIGHTTIME TEMPORAL PATTERNS")
print("=" * 120)
print(summary.round(2).to_string(index=False))

print("\nFigure saved in:", OUT)
