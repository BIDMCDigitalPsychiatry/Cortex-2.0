from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media/validation_50m"
STUDY = Path.home() / "dropbox_ali/Social Media Phase 2"

GPS = STUDY / "passive/gps"
EMA = STUDY / "active/daily_survey"
NIGHTS = ROOT / "unidentified_home_nights"

OUT = ROOT / "clinical_comparison"
OUT.mkdir(exist_ok=True, parents=True)

MEASURES = {
    "score_dep": "Daily depressive symptoms",
    "score_anx": "Daily anxiety",
    "score_fxn": "Daily functional difficulty"
}

home = pd.read_csv(
    ROOT / "home_validation_all_n211_seed42.csv",
    dtype={"participant_id": str, "mindlamp_uid": str}
)

selected = home[
    home["home_status"].eq("low_home_confidence")
].sort_values("mindlamp_uid").copy()

assert len(selected) == 9

selected["case"] = [
    f"U{i+1:02d}" for i in range(9)
]

aligned = []

# ==========================================================
# Recover nightly dates and align with daily EMA
# ==========================================================

for i, r in enumerate(selected.itertuples(index=False), 1):

    print(f"[{i}/9] Processing {r.case}", flush=True)

    nightly = pd.read_csv(
        NIGHTS / f"{r.case}_nightly.csv"
    )

    files = sorted(
        GPS.glob(f"gps_{r.mindlamp_uid}_*.csv")
    )

    assert files, f"No GPS files for {r.case}"

    first = np.inf
    last = -np.inf

    # Read only timestamps, not GPS coordinates.
    for p in files:

        timestamps = pd.to_numeric(
            pd.read_csv(p, usecols=["timestamp"])["timestamp"],
            errors="coerce"
        ).dropna()

        if len(timestamps):
            first = min(first, timestamps.min())
            last = max(last, timestamps.max())

    assert np.isfinite(first)
    assert np.isfinite(last)

    start_date = pd.to_datetime(
        first, unit="ms", utc=True
    ).tz_convert(r.timezone).date()

    end_date = pd.to_datetime(
        last, unit="ms", utc=True
    ).tz_convert(r.timezone).date()

    dates = pd.date_range(
        start_date,
        end_date,
        freq="D"
    )

    assert len(dates) == len(nightly), (
        f"{r.case}: recovered date count does not match "
        f"saved nightly records"
    )

    assert nightly["night"].tolist() == list(
        range(1, len(nightly) + 1)
    )

    nightly["date"] = dates

    nightly["observed"] = (
        nightly["assigned_hours"].gt(0)
        & nightly["dominant_place"].notna()
    )

    # Both consecutive nights must have GPS observations.
    valid_pair = (
        nightly["observed"]
        & nightly["observed"].shift(1, fill_value=False)
    )

    nightly["condition"] = np.where(
        valid_pair,
        np.where(
            nightly["dominant_place"].eq(
                nightly["dominant_place"].shift(1)
            ),
            "Unchanged",
            "Changed"
        ),
        "Unavailable"
    )

    ema_file = (
        OUT / "corrected_daily_ema" / f"P{i:02d}_daily.csv"
    )

    if not ema_file.exists():
        print(f"{r.case}: EMA file unavailable")
        continue

    clinical = pd.read_csv(
        ema_file,
        usecols=["date", *MEASURES]
    )

    clinical["date"] = pd.to_datetime(
        clinical["date"],
        errors="coerce"
    ).dt.normalize()

    for c in MEASURES:
        clinical[c] = pd.to_numeric(
            clinical[c],
            errors="coerce"
        )

    # One clinical value per day.
    clinical = (
        clinical.groupby("date", as_index=False)
        [list(MEASURES)].mean()
    )

    # Midnight–06:00 occupancy is assigned to the
    # same calendar day's daytime clinical assessment.

    g = nightly.merge(
        clinical,
        on="date",
        how="left",
        validate="one_to_one"
    )

    g["case"] = f"P{i:02d}"

    aligned.append(g)

assert aligned, "No matched EMA files"

data = pd.concat(aligned, ignore_index=True)

# ==========================================================
# Within-person clinical comparison
# ==========================================================

rows = []

for case, g in data.groupby("case"):

    for measure in MEASURES:

        unchanged = g.loc[
            g["condition"].eq("Unchanged"),
            measure
        ].dropna()

        changed = g.loc[
            g["condition"].eq("Changed"),
            measure
        ].dropna()

        rows.append({
            "case": case,
            "measure": measure,
            "unchanged_days": len(unchanged),
            "changed_days": len(changed),
            "unchanged_mean": unchanged.mean(),
            "changed_mean": changed.mean(),
            "difference": changed.mean() - unchanged.mean()
        })

results = pd.DataFrame(rows)

print("\nWITHIN-PERSON CLINICAL COMPARISON")
print("=" * 100)

print(results.round(2).to_string(index=False))

results.to_csv(
    OUT / "night_location_clinical_comparison.csv",
    index=False
)

# Equal participant weighting.
# Only participants with both conditions contribute.

summary = []

for measure in MEASURES:

    g = results[
        results["measure"].eq(measure)
    ].dropna(subset=["difference"])

    summary.append({
        "measure": measure,
        "participants": len(g),
        "unchanged_mean": g["unchanged_mean"].mean(),
        "changed_mean": g["changed_mean"].mean(),
        "mean_difference": g["difference"].mean(),
        "median_difference": g["difference"].median(),
        "positive_difference": g["difference"].gt(0).sum(),
        "negative_difference": g["difference"].lt(0).sum(),
        "unchanged_score": g["difference"].eq(0).sum()
    })

summary = pd.DataFrame(summary)

print("\nOVERALL CLINICAL COMPARISON")
print("=" * 100)

print(summary.round(2).to_string(index=False))

summary.to_csv(
    OUT / "night_location_clinical_summary.csv",
    index=False
)

# ==========================================================
# Visualization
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
ORANGE = "#E69F00"

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 6.2)
)

cases = [f"P{i+1:02d}" for i in range(9)]

for ax, (measure, label) in zip(axes, MEASURES.items()):

    g = (
        results[results["measure"].eq(measure)]
        .set_index("case")
        .reindex(cases)
    )

    for i, case in enumerate(cases):

        a = g.loc[case, "unchanged_mean"]
        b = g.loc[case, "changed_mean"]

        if not np.isfinite(a) or not np.isfinite(b):
            ax.text(
                0.5, i, "Insufficient paired data",
                transform=ax.get_yaxis_transform(),
                ha="center", va="center",
                fontsize=9, color="gray"
            )
            continue

        ax.plot(
            [a, b], [i, i],
            color="#B0B0B0",
            linewidth=2,
            zorder=1
        )

        ax.scatter(
            a, i,
            color=BLUE,
            s=80,
            zorder=3
        )

        ax.scatter(
            b, i,
            color=ORANGE,
            s=80,
            marker="D",
            zorder=4
        )

    ax.set_yticks(range(9), cases)
    ax.set_ylim(8.5, -.5)

    ax.set_title(
        label,
        fontweight="bold",
        fontsize=14,
        pad=15
    )

    ax.set_xlabel("Mean daily score")
    ax.grid(axis="x", alpha=.15)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=.15)

fig.suptitle(
    "Clinical symptoms following nighttime location changes",
    fontsize=19,
    fontweight="bold",
    y=.97
)

handles = [
    Line2D(
        [], [], marker="o", linestyle="none",
        color=BLUE,
        label="Nighttime location unchanged"
    ),
    Line2D(
        [], [], marker="D", linestyle="none",
        color=ORANGE,
        label="Nighttime location changed"
    )
]

fig.legend(
    handles=handles,
    loc="lower center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(.5, .025)
)

fig.tight_layout(rect=[0, .10, 1, .91])

for ext in ["png", "pdf"]:

    fig.savefig(
        OUT / f"clinical_night_location_changes.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nResults saved in:", OUT)
