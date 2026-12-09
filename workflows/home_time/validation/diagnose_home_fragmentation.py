import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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

folder = OUTPUT_DIR / "home_fragmentation_diagnostics"
folder.mkdir(exist_ok=True, mode=0o700)

RADII = [10, 25, 50, 100, 200]

def distance(lat1, lon1, lat2, lon2):
    a, b, c, d = map(
        np.radians,
        [lat1, lon1, lat2, lon2]
    )

    z = (
        np.sin((c-a)/2)**2
        + np.cos(a)*np.cos(c)
        * np.sin((d-b)/2)**2
    )

    return (
        2 * 6371008.8
        * np.arcsin(np.sqrt(np.clip(z, 0, 1)))
    )

df = pd.read_csv(
    OUTPUT_DIR / "home_validation_all_n211_seed42.csv",
    dtype={"participant_id": str, "mindlamp_uid": str}
)

selected = df[
    df["home_status"].eq("low_home_confidence")
].sort_values("mindlamp_uid").reset_index(drop=True)

assert len(selected) == 10

selected["case"] = [
    f"U{i+1:02d}" for i in range(len(selected))
]

checkpoint = folder / "summary.csv"

rows = (
    pd.read_csv(checkpoint).to_dict("records")
    if checkpoint.exists()
    else []
)

completed = {r["case"] for r in rows}

gps_index = index_gps_files()
tf = TimezoneFinder()

for i, r in enumerate(
    selected.itertuples(index=False), 1
):

    if r.case in completed:
        continue

    print(f"\n[{i}/10] {r.case}", flush=True)

    if r.case == "U10":

        # Reuse previously calculated results.
        result = pd.read_csv(
            OUTPUT_DIR / "U10_spatial_diagnostics"
            / "location_distances.csv"
        )

        result = result.sort_values(
            "total_hours", ascending=False
        ).reset_index(drop=True)

        assert result.loc[0, "location"] == "L01"
        assert result.loc[1, "location"] == "L02"

        result["distance_to_top_m"] = (
            result["distance_to_L01_m"]
        )

        separation = float(
            result.loc[1, "distance_to_top_m"]
        )

    else:

        fixes = load_gps(gps_index[r.mindlamp_uid])
        tz = get_timezone(fixes, tf)

        if tz is None:
            raise ValueError("Timezone unavailable")

        clean, a, places, supported = (
            build_participant_places(
                fixes, tz, MAX_GAP_MS
            )
        )

        h = infer_home(
            clean, a, places, supported,
            tz, MAX_GAP_MS
        )

        assert h["home_status"] == "low_home_confidence"

        assert np.isclose(
            h["home_confidence"],
            r.home_confidence
        )

        a = a[[
            "episode_start_ms",
            "episode_end_ms",
            "place_candidate_id"
        ]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()

        a = a[
            a["episode_end_ms"]
            > a["episode_start_ms"]
        ]

        starts = a["episode_start_ms"].to_numpy(float)
        ends = a["episode_end_ms"].to_numpy(float)
        ids = a["place_candidate_id"].to_numpy(int)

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

            sums = pd.Series(
                overlap[valid],
                index=ids[valid]
            ).groupby(level=0).sum()

            nightly_rows.append(sums / 3600000)

        nightly = pd.DataFrame(
            nightly_rows
        ).fillna(0)

        hours = nightly.sum(axis=0)

        observed = nightly[
            nightly.sum(axis=1) > 0
        ]

        dominant = observed.reindex(
            sorted(observed.columns),
            axis=1
        ).idxmax(axis=1)

        dominant_counts = dominant.value_counts()

        result = pd.DataFrame({
            "total_hours": hours,
            "dominant_nights": dominant_counts.reindex(
                hours.index, fill_value=0
            )
        })

        result["occupancy_pct"] = (
            100 * result["total_hours"]
            / result["total_hours"].sum()
        )

        result = result.sort_values(
            "total_hours", ascending=False
        )

        assert np.isclose(
            result["occupancy_pct"].max(),
            100 * r.home_confidence
        )

        lookup = places.set_index(
            "place_candidate_id"
        )

        result = result.join(
            lookup[[
                "representative_latitude",
                "representative_longitude"
            ]]
        )

        lat = result["representative_latitude"]
        lon = result["representative_longitude"]

        assert lat.notna().all()
        assert lon.notna().all()

        lat0 = lat.iloc[0]
        lon0 = lon.iloc[0]

        result["distance_to_top_m"] = distance(
            lat, lon, lat0, lon0
        )

        separation = float(
            result["distance_to_top_m"].iloc[1]
        )

        result["location"] = [
            f"L{j+1:02d}" for j in range(len(result))
        ]

        # Relative coordinates for local visualization.
        result["x_m"] = (
            6371008.8
            * np.radians((lon-lon0+180) % 360 - 180)
            * np.cos(np.radians(lat0))
        )

        result["y_m"] = (
            6371008.8 * np.radians(lat-lat0)
        )

        fig, ax = plt.subplots(figsize=(7, 7))

        ax.scatter(
            result["x_m"].iloc[1:],
            result["y_m"].iloc[1:],
            s=20 + result["occupancy_pct"].iloc[1:]*15,
            color="#9CA3AF",
            alpha=0.75
        )

        ax.scatter(
            result["x_m"].iloc[0],
            result["y_m"].iloc[0],
            s=20 + result["occupancy_pct"].iloc[0]*15,
            color="#245A81",
            label="Dominant location",
            zorder=5
        )

        ax.scatter(
            result["x_m"].iloc[1],
            result["y_m"].iloc[1],
            s=20 + result["occupancy_pct"].iloc[1]*15,
            color="#E69F00",
            label="Second location",
            zorder=5
        )

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("East–west distance (m)")
        ax.set_ylabel("North–south distance (m)")
        ax.set_title(r.case)
        ax.legend(frameon=False)
        ax.grid(alpha=0.15)

        fig.tight_layout()

        fig.savefig(
            folder / f"{r.case}_spatial.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    row = {
        "case": r.case,
        "observed_nights": int(r.home_valid_nights),
        "nighttime_hours": result["total_hours"].sum(),
        "distinct_places": len(result),
        "confidence_pct": 100*r.home_confidence,
        "top_two_distance_m": separation,
    }

    for radius in RADII:

        near = result["distance_to_top_m"] <= radius

        row[f"places_within_{radius}m"] = int(
            near.sum()
        )

        row[f"occupancy_within_{radius}m_pct"] = (
            result.loc[near, "occupancy_pct"].sum()
        )

    result[[
        "location",
        "total_hours",
        "dominant_nights",
        "occupancy_pct",
        "distance_to_top_m"
    ]].to_csv(
        folder / f"{r.case}_locations.csv",
        index=False
    )

    rows.append(row)

    tmp = folder / "summary.tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(checkpoint)

    print(
        pd.DataFrame([row]).round(2).to_string(
            index=False
        ),
        flush=True
    )

summary = pd.DataFrame(rows).sort_values("case")

cols = [
    "case",
    "observed_nights",
    "distinct_places",
    "confidence_pct",
    "top_two_distance_m",
] + [
    f"occupancy_within_{radius}m_pct"
    for radius in RADII
]

print("\n" + "="*100)
print("FINAL SPATIAL FRAGMENTATION SUMMARY")
print("="*100)

print(
    summary[cols].round(2).to_string(index=False)
)

# Cohort-level visualization

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11
})

fig, ax = plt.subplots(figsize=(11, 5.5))

x = np.arange(len(summary))
w = 0.19

series = [
    ("confidence_pct", "Original confidence", "#245A81"),
    ("occupancy_within_10m_pct", "Within 10 m", "#70A5C5"),
    ("occupancy_within_25m_pct", "Within 25 m", "#009E73"),
    ("occupancy_within_50m_pct", "Within 50 m", "#E69F00"),
]

for j, (column, label, color) in enumerate(series):

    ax.bar(
        x + (j-1.5)*w,
        summary[column],
        width=w,
        color=color,
        label=label
    )

ax.axhline(
    50,
    color="#555555",
    linestyle="--",
    linewidth=1,
    label="Current confidence threshold"
)

ax.set_xticks(x)
ax.set_xticklabels(summary["case"])
ax.set_ylim(0, 105)
ax.set_ylabel("Nighttime occupancy (%)")
ax.set_xlabel("Participants")

ax.set_title(
    "Spatial concentration of nighttime occupancy",
    pad=16
)

ax.legend(
    frameon=False,
    ncol=3,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15)
)

ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()

for ext in ["png", "svg", "pdf"]:
    fig.savefig(
        folder / f"fragmentation_summary.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nResults saved to:", folder)
