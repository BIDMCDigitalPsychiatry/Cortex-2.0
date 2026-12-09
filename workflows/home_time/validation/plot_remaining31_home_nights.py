import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from timezonefinder import TimezoneFinder

from validate_social_media_home import (
    REFERENCE_DIR,
    OUTPUT_DIR,
    MAX_GAP_MS,
    index_gps_files,
    load_gps,
    get_timezone,
)

from validate_extrasensory_home import (
    build_participant_places,
    infer_home,
    haversine_m,
)

os.umask(0o077)

df = pd.read_csv(
    OUTPUT_DIR / "home_validation_all_n211_seed42.csv",
    dtype={"participant_id": str, "mindlamp_uid": str}
)

addresses = pd.read_csv(
    REFERENCE_DIR / "participant_addresses.csv",
    dtype=str
)

alt = pd.read_csv(
    REFERENCE_DIR /
    "alternative_addresses_geocoder_3.2.0_score_threshold_0.5.csv",
    dtype={"participant_id": str}
)

def normalize(s):
    return (
        s.fillna("")
        .str.lower()
        .str.replace(r"[^a-z0-9]", "", regex=True)
    )

addresses["same_address"] = (
    normalize(addresses["current_address"])
    == normalize(addresses["home_address"])
)

df = df.merge(
    addresses[["participant_id", "same_address"]],
    on="participant_id",
    validate="one_to_one"
)

alt = alt[
    alt["geocode_result"].eq("geocoded")
    & alt["lat"].notna()
    & alt["lon"].notna()
]

df = df.merge(
    alt[["participant_id", "precision"]].rename(
        columns={"precision": "alt_precision"}
    ),
    on="participant_id",
    how="left",
    validate="one_to_one"
)

range_precision = df["geocoding_precision"].eq("range")

concordant = (
    range_precision
    & df["same_address"]
)

dual_reference = (
    range_precision
    & ~df["same_address"]
    & df["alt_precision"].eq("range")
)

located = (
    df["inferred_latitude"].notna()
    & df["inferred_longitude"].notna()
)

selected = df[
    located
    & ~concordant
    & ~dual_reference
].sort_values("mindlamp_uid").copy()

selected["case"] = [
    f"P{i+1:02d}" for i in range(len(selected))
]

print("Participants selected:", len(selected))

assert len(selected) > 0, "Empty cohort"

folder = OUTPUT_DIR / "remaining_home_nights"
folder.mkdir(exist_ok=True, mode=0o700)

checkpoint = folder / "summary.csv"

rows = (
    pd.read_csv(checkpoint).to_dict("records")
    if checkpoint.exists()
    else []
)

completed = {r["case"] for r in rows}

index = index_gps_files()
tf = TimezoneFinder()

for i, r in enumerate(
    selected.itertuples(index=False), 1
):

    if r.case in completed:
        continue

    print(
        f"\n[{i}/{len(selected)}] Processing {r.case}",
        flush=True
    )

    fixes = load_gps(index[r.mindlamp_uid])
    tz = get_timezone(fixes, tf)

    if tz is None:
        raise ValueError("Timezone unavailable")

    clean, a, p, supported = build_participant_places(
        fixes, tz, MAX_GAP_MS
    )

    h = infer_home(
        clean, a, p, supported, tz, MAX_GAP_MS
    )

    home = int(h["home_place_candidate_id"])

    reproduced = haversine_m(
        h["inferred_latitude"],
        h["inferred_longitude"],
        r.inferred_latitude,
        r.inferred_longitude
    )

    # First and last recorded GPS dates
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

    a = a[[
        "episode_start_ms",
        "episode_end_ms",
        "place_candidate_id"
    ]].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()

    a = a[
        a["episode_end_ms"] > a["episode_start_ms"]
    ]

    starts = a["episode_start_ms"].to_numpy(float)
    ends = a["episode_end_ms"].to_numpy(float)
    ids = a["place_candidate_id"].to_numpy(int)

    observed_nights = 0
    home_nights = 0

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

        if not valid.any():
            continue

        observed_nights += 1

        sums = pd.Series(
            overlap[valid],
            index=ids[valid]
        ).groupby(level=0).sum().sort_index()

        dominant = int(sums.idxmax())

        if dominant == home:
            home_nights += 1

    row = {
        "case": r.case,
        "collection_nights": len(dates),
        "observed_nights": observed_nights,
        "home_nights": home_nights,
        "home_nights_pct":
            100 * home_nights / observed_nights
            if observed_nights else np.nan,
        "reproduced_home_distance_m": reproduced
    }

    rows.append(row)

    tmp = folder / "summary.tmp"

    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(checkpoint)

    print(pd.DataFrame([row]).round(2).to_string(index=False))

# Create three-panel bar chart

result = pd.DataFrame(rows).sort_values(
    "collection_nights",
    ascending=False
).reset_index(drop=True)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11
})

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 10),
    sharey=True
)

groups = [
    result.iloc[:11],
    result.iloc[11:21],
    result.iloc[21:]
]

w = 0.25
ymax = result["collection_nights"].max() * 1.12

for i, (ax, group) in enumerate(zip(axes, groups)):

    x = np.arange(len(group))

    ax.bar(
        x-w, group["collection_nights"],
        width=w, color="#BFC5CC",
        label="GPS observation period"
    )

    ax.bar(
        x, group["observed_nights"],
        width=w, color="#8BB8D8",
        label="Observed nights"
    )

    ax.bar(
        x+w, group["home_nights"],
        width=w, color="#245A81",
        label="Home-dominant nights"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(group["case"])
    ax.set_xlim(-0.6, 10.6)
    ax.set_ylim(0, ymax)

    ax.set_title(
        ["A", "B", "C"][i],
        loc="left",
        fontweight="bold"
    )

    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.95),
    ncol=3,
    frameon=False
)

fig.suptitle(
    f"Nighttime residence consistency across {len(selected)} participants",
    fontsize=15,
    y=0.99
)

fig.supylabel("Number of nights")
fig.supxlabel("Participants")

fig.tight_layout(rect=[0.03, 0.03, 1, 0.91])

for ext in ["png", "svg", "pdf"]:
    fig.savefig(
        folder / f"home_nights_{len(selected)}_participants.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nFINAL SUMMARY")
print(result.round(2).to_string(index=False))
print("\nResults saved to:", folder)
