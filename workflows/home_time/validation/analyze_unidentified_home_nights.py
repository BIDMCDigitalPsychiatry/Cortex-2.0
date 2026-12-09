import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from timezonefinder import TimezoneFinder

from validate_social_media_home import (
    OUTPUT_DIR,
    MAX_GAP_MS,
    index_gps_files,
    load_gps,
    get_timezone,
)

from validate_extrasensory_home import (
    build_participant_places,
    infer_home,
)

os.umask(0o077)

CAP = 50

folder = OUTPUT_DIR / "unidentified_home_nights"
folder.mkdir(exist_ok=True, mode=0o700)

df = pd.read_csv(
    OUTPUT_DIR / "home_validation_all_n211_seed42.csv",
    dtype={"participant_id": str, "mindlamp_uid": str}
)

selected = df[
    df["home_status"].eq("low_home_confidence")
].sort_values("mindlamp_uid").copy()

assert len(selected) > 0, "Empty cohort"

selected["case"] = [
    f"U{i+1:02d}" for i in range(len(selected))
]

print("Participants selected:", len(selected))

gps_index = index_gps_files()
tf = TimezoneFinder()

summary_rows = []
location_rows = []

for i, r in enumerate(
    selected.itertuples(index=False), 1
):

    print(
        f"\n[{i}/{len(selected)}] Processing {r.case}",
        flush=True
    )

    fixes = load_gps(gps_index[r.mindlamp_uid])
    tz = get_timezone(fixes, tf)

    if tz is None:
        raise ValueError("Timezone unavailable")

    clean, assignments, places, supported = (
        build_participant_places(
            fixes, tz, MAX_GAP_MS
        )
    )

    h = infer_home(
        clean, assignments, places,
        supported, tz, MAX_GAP_MS
    )

    # Verify that the original outcome is reproduced.
    assert h["home_status"] == "low_home_confidence"

    assert np.isclose(
        h["home_confidence"],
        r.home_confidence
    )

    timestamps = pd.to_datetime(
        fixes["timestamp"],
        unit="ms",
        utc=True
    ).dt.tz_convert(tz)

    dates = pd.date_range(
        timestamps.min().date(),
        timestamps.max().date(),
        freq="D"
    )

    a = assignments[[
        "episode_start_ms",
        "episode_end_ms",
        "place_candidate_id"
    ]].apply(
        pd.to_numeric,
        errors="coerce"
    ).dropna()

    a = a[
        a["episode_end_ms"]
        > a["episode_start_ms"]
    ]

    starts = a["episode_start_ms"].to_numpy(float)
    ends = a["episode_end_ms"].to_numpy(float)
    ids = a["place_candidate_id"].to_numpy(int)

    nightly_rows = []

    for day in dates:

        lo = pd.Timestamp(
            f"{day.date()} 00:00:00"
        ).tz_localize(tz).timestamp() * 1000

        hi = pd.Timestamp(
            f"{day.date()} 06:00:00"
        ).tz_localize(tz).timestamp() * 1000

        overlap = np.maximum(
            0,
            np.minimum(ends, hi)
            - np.maximum(starts, lo)
        )

        valid = overlap > 0

        dominant = None

        if valid.any():

            sums = pd.Series(
                overlap[valid],
                index=ids[valid]
            ).groupby(level=0).sum().sort_index()

            dominant = int(sums.idxmax())

        nightly_rows.append({
            "night": len(nightly_rows) + 1,
            "dominant_place": dominant,
            "assigned_hours":
                float(overlap.sum()) / 3600000
        })

    nightly = pd.DataFrame(nightly_rows)

    counts = (
        nightly["dominant_place"]
        .value_counts()
        .rename_axis("place")
        .reset_index(name="nights")
        .sort_values(
            ["nights", "place"],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    counts["location"] = [
        f"Location {j+1}"
        for j in range(len(counts))
    ]

    counts["case"] = r.case

    total = len(dates)
    observed = int(counts["nights"].sum())
    missing = total - observed

    assert observed == int(r.home_valid_nights)

    row = {
        "case": r.case,
        "collection_nights": total,
        "observed_nights": observed,
        "unobserved_nights": missing,
        "distinct_locations": len(counts),
        "home_confidence_pct":
            100 * h["home_confidence"]
    }

    summary_rows.append(row)

    location_rows.extend(
        counts.to_dict("records")
    )

    nightly.to_csv(
        folder / f"{r.case}_nightly.csv",
        index=False
    )

    counts.to_csv(
        folder / f"{r.case}_location_counts.csv",
        index=False
    )

    pd.DataFrame(summary_rows).to_csv(
        folder / "summary.csv",
        index=False
    )

    pd.DataFrame(location_rows).to_csv(
        folder / "location_counts_long.csv",
        index=False
    )

    print(
        pd.DataFrame([row])
        .round(2)
        .to_string(index=False)
    )

    print(
        counts[["location", "nights"]]
        .to_string(index=False),
        flush=True
    )

# ------------------------------------------------
# Visualization
# ------------------------------------------------

summary = pd.DataFrame(summary_rows)
locations = pd.DataFrame(location_rows)

summary = summary.sort_values(
    "collection_nights",
    ascending=False
).reset_index(drop=True)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11
})

palette = [
    "#245A81",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#8D76B8",
    "#8C6D31"
]

max_locations = int(
    summary["distinct_locations"].max()
)

colors = {
    f"Location {j+1}": (
        palette[j]
        if j < len(palette)
        else plt.cm.tab20(j % 20)
    )
    for j in range(max_locations)
}

fig, ax = plt.subplots(figsize=(13, 8))

for y, s in enumerate(
    summary.itertuples(index=False)
):

    c = locations[
        locations["case"].eq(s.case)
    ]

    # Gray background: total GPS collection span.
    ax.barh(
        y,
        min(s.collection_nights, CAP),
        height=0.65,
        color="#D5D9DE",
        zorder=1
    )

    left = 0
    breakdown = []

    for r in c.itertuples(index=False):

        value = int(r.nights)
        breakdown.append(str(value))

        visible = max(
            0, min(value, CAP-left)
        )

        if visible > 0:

            ax.barh(
                y,
                visible,
                left=left,
                height=0.65,
                color=colors[r.location],
                edgecolor="white",
                linewidth=0.7,
                zorder=3
            )

            if visible >= 3:

                ax.text(
                    left + visible/2,
                    y,
                    str(value),
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold"
                )

        left += value

    if s.collection_nights > CAP:

        ax.text(
            CAP-0.5,
            y,
            "//",
            ha="center",
            va="center",
            fontweight="bold",
            color="#555555",
            zorder=5
        )

    ax.text(
        CAP+2,
        y-0.18,
        f"{s.collection_nights} total / "
        f"{s.observed_nights} observed",
        va="center",
        fontweight="bold"
    )

    ax.text(
        CAP+2,
        y+0.08,
        " + ".join(breakdown)
        + f" nights | {s.unobserved_nights} unobserved",
        fontsize=9,
        va="center",
        color="#555555"
    )

    ax.text(
        CAP+2,
        y+0.34,
        f"{s.distinct_locations} locations | "
        f"Confidence: {s.home_confidence_pct:.1f}%",
        fontsize=9,
        va="center",
        color="#555555"
    )

ax.set_yticks(range(len(summary)))
ax.set_yticklabels(
    summary["case"],
    fontweight="bold"
)

ax.invert_yaxis()
ax.set_xlim(0, CAP)
ax.set_xticks(np.arange(0, CAP+1, 10))

ax.set_xlabel("Number of nights")

ax.spines[[
    "top", "right", "left"
]].set_visible(False)

ax.tick_params(axis="y", length=0)
ax.grid(axis="x", alpha=0.15)
ax.set_axisbelow(True)

handles = [
    Patch(facecolor=color, label=label)
    for label, color in colors.items()
]

handles.append(
    Patch(
        facecolor="#D5D9DE",
        label="Unobserved nights"
    )
)

fig.legend(
    handles=handles,
    loc="lower center",
    ncol=5,
    frameon=False,
    fontsize=10
)

fig.suptitle(
    "Nighttime location patterns in participants "
    "without an identified home",
    fontsize=16,
    fontweight="bold"
)

fig.subplots_adjust(
    left=0.07,
    right=0.61,
    top=0.90,
    bottom=0.18
)

for ext in ["png", "svg", "pdf"]:

    fig.savefig(
        folder / f"unidentified_home_patterns.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nFINAL SUMMARY")
print(summary.round(2).to_string(index=False))

print("\nSaved to:", folder)
