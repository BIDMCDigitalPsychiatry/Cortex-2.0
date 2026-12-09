import os
from pathlib import Path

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
)

os.umask(0o077)

TARGET_CASES = ["P04", "P27", "P08", "P13"]
HOUR_MS = 3600000.0

def normalize(s):
    return (
        s.fillna("")
        .str.lower()
        .str.replace(r"[^a-z0-9]", "", regex=True)
    )

def get_remaining31_cases():
    df = pd.read_csv(
        OUTPUT_DIR / "home_validation_all_n211_seed42.csv",
        dtype={"participant_id": str, "mindlamp_uid": str}
    )

    addresses = pd.read_csv(
        REFERENCE_DIR / "participant_addresses.csv",
        dtype=str
    )

    alt = pd.read_csv(
        REFERENCE_DIR / "alternative_addresses_geocoder_3.2.0_score_threshold_0.5.csv",
        dtype={"participant_id": str}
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
    ].copy()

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

    selected["case"] = [f"P{i+1:02d}" for i in range(len(selected))]
    return selected

def nightly_dominant_places(assignments, tz):
    a = assignments[[
        "episode_start_ms",
        "episode_end_ms",
        "place_candidate_id"
    ]].apply(pd.to_numeric, errors="coerce").dropna()

    a = a[a["episode_end_ms"] > a["episode_start_ms"]].copy()

    starts = a["episode_start_ms"].to_numpy(float)
    ends = a["episode_end_ms"].to_numpy(float)
    ids = a["place_candidate_id"].to_numpy(int)

    first = pd.to_datetime(starts.min(), unit="ms", utc=True).tz_convert(tz).date()
    last = pd.to_datetime(ends.max(), unit="ms", utc=True).tz_convert(tz).date()

    dates = pd.date_range(first, last, freq="D")

    rows = []

    for day in dates:
        lo = pd.Timestamp(f"{day.date()} 00:00:00").tz_localize(tz).timestamp() * 1000
        hi = pd.Timestamp(f"{day.date()} 06:00:00").tz_localize(tz).timestamp() * 1000

        overlap = np.maximum(
            0,
            np.minimum(ends, hi) - np.maximum(starts, lo)
        )

        valid = overlap > 0

        if not valid.any():
            rows.append({
                "date": str(day.date()),
                "observed": 0,
                "assigned_hours": 0.0,
                "dominant_place_candidate_id": np.nan,
            })
            continue

        sums = (
            pd.Series(overlap[valid], index=ids[valid])
            .groupby(level=0)
            .sum()
            .sort_values(ascending=False)
        )

        dominant = int(sums.index[0])

        rows.append({
            "date": str(day.date()),
            "observed": 1,
            "assigned_hours": float(sums.sum()) / HOUR_MS,
            "dominant_place_candidate_id": dominant,
        })

    return pd.DataFrame(rows)

def main():
    selected = get_remaining31_cases()
    target = selected[selected["case"].isin(TARGET_CASES)].copy()

    if len(target) != 4:
        raise RuntimeError(f"Expected 4 target participants, found {len(target)}")

    folder = OUTPUT_DIR / "four_participant_location_breakdown"
    folder.mkdir(mode=0o700, exist_ok=True)

    tf = TimezoneFinder()
    gps_index = index_gps_files()

    summary_rows = []
    long_rows = []

    for row in target.itertuples(index=False):
        print(f"\nProcessing {row.case}", flush=True)

        fixes = load_gps(gps_index[row.mindlamp_uid])
        tz = get_timezone(fixes, tf)

        if tz is None:
            raise ValueError(f"Timezone unavailable for {row.case}")

        clean, assignments, places, supported = build_participant_places(
            fixes, tz, MAX_GAP_MS
        )

        home = infer_home(
            clean, assignments, places, supported, tz, MAX_GAP_MS
        )

        home_id = int(home["home_place_candidate_id"])

        nightly = nightly_dominant_places(assignments, tz)
        nightly["case"] = row.case
        nightly["is_home"] = nightly["dominant_place_candidate_id"].eq(home_id)

        collection_nights = len(nightly)
        observed_nights = int(nightly["observed"].sum())
        home_nights = int(nightly["is_home"].sum())
        unobserved_nights = int(collection_nights - observed_nights)

        observed_only = nightly[nightly["observed"] == 1].copy()

        counts = (
            observed_only["dominant_place_candidate_id"]
            .value_counts(dropna=True)
            .rename_axis("place_candidate_id")
            .reset_index(name="nights")
        )

        if counts.empty:
            counts = pd.DataFrame(columns=["place_candidate_id", "nights"])

        counts["case"] = row.case
        counts["location_label"] = [
            "Home" if int(pid) == home_id else None
            for pid in counts["place_candidate_id"]
        ]

        other_counter = 2
        for i in counts.index:
            if counts.loc[i, "location_label"] is None:
                counts.loc[i, "location_label"] = f"Location {other_counter}"
                other_counter += 1

        nightly.to_csv(folder / f"{row.case}_nightly.csv", index=False)
        counts.to_csv(folder / f"{row.case}_location_counts.csv", index=False)

        summary_rows.append({
            "case": row.case,
            "collection_nights": collection_nights,
            "observed_nights": observed_nights,
            "home_nights": home_nights,
            "other_location_nights": observed_nights - home_nights,
            "unobserved_nights": unobserved_nights,
        })

        for c in counts.itertuples(index=False):
            long_rows.append({
                "case": row.case,
                "place_candidate_id": int(c.place_candidate_id),
                "location_label": c.location_label,
                "nights": int(c.nights),
            })

        print(pd.DataFrame([summary_rows[-1]]).to_string(index=False), flush=True)
        print(counts[["location_label", "nights"]].to_string(index=False), flush=True)

    summary = pd.DataFrame(summary_rows)
    long_df = pd.DataFrame(long_rows)

    summary.to_csv(folder / "summary.csv", index=False)
    long_df.to_csv(folder / "location_counts_long.csv", index=False)

    # plotting
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 11
    })

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    color_map = {
        "Home": "#245A81",
        "Location 2": "#E69F00",
        "Location 3": "#56B4E9",
        "Location 4": "#009E73",
        "Other locations": "#CC79A7",
    }

    for ax, case in zip(axes, TARGET_CASES):
        s = summary[summary["case"] == case].iloc[0]
        c = long_df[long_df["case"] == case].copy()

        # keep top 3 non-home locations, collapse the rest
        home_part = c[c["location_label"] == "Home"].copy()
        other_part = c[c["location_label"] != "Home"].sort_values("nights", ascending=False).copy()

        top_others = other_part.iloc[:3].copy()
        remainder = other_part.iloc[3:]["nights"].sum()

        plot_rows = []

        if not home_part.empty:
            plot_rows.append(("Home", int(home_part["nights"].iloc[0])))

        for r in top_others.itertuples(index=False):
            plot_rows.append((r.location_label, int(r.nights)))

        if remainder > 0:
            plot_rows.append(("Other locations", int(remainder)))

        # gray background = total collection nights
        ax.bar(
            [0],
            [s["collection_nights"]],
            width=0.6,
            color="#C9CED4",
            label="GPS collection period",
            zorder=1
        )

        bottom = 0
        used_labels = set()

        for label, value in plot_rows:
            ax.bar(
                [0],
                [value],
                bottom=[bottom],
                width=0.42,
                color=color_map.get(label, "#999999"),
                label=label if label not in used_labels else None,
                zorder=3
            )
            ax.text(
                0, bottom + value / 2,
                str(value),
                ha="center", va="center",
                fontsize=10
            )
            used_labels.add(label)
            bottom += value

        ax.set_xlim(-0.7, 0.7)
        ax.set_xticks([0])
        ax.set_xticklabels([case])

        ymax = max(int(s["collection_nights"]), int(s["observed_nights"])) * 1.12
        ax.set_ylim(0, ymax)

        ax.set_title(
            f"{case}\ncollection={int(s['collection_nights'])}, observed={int(s['observed_nights'])}",
            fontsize=11
        )

        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    handles = []
    labels = []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll and ll not in labels:
                handles.append(hh)
                labels.append(ll)

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=3,
        frameon=False
    )

    fig.suptitle(
        "Nighttime location breakdown for four participants",
        fontsize=15,
        y=1.02
    )
    fig.supylabel("Number of nights")

    fig.tight_layout(rect=[0, 0, 1, 0.92])

    for ext in ["png", "svg", "pdf"]:
        fig.savefig(folder / f"four_participant_location_breakdown.{ext}",
                    dpi=300, bbox_inches="tight")

    plt.close(fig)

    print("\nSaved to:", folder)
    print("Main figure:", folder / "four_participant_location_breakdown.png")

if __name__ == "__main__":
    main()
