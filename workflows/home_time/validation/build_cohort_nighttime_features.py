import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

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

from timezonefinder import TimezoneFinder

os.umask(0o077)

OUT = OUTPUT_DIR / "cohort_nighttime_features"
CACHE = OUT / "participants"

CACHE.mkdir(parents=True, exist_ok=True)

# ==========================================================
# Select the same 180-person clinical cohort
# ==========================================================

home = pd.read_csv(
    OUTPUT_DIR / "home_validation_all_n211_seed42.csv",
    dtype={"participant_id": str, "mindlamp_uid": str}
)

cohort = pd.read_csv(
    OUTPUT_DIR
    / "address_disagreement"
    / "primary_cohort_geocoding_quality.csv",
    dtype={"participant_id": str}
)

selected = (
    cohort[["participant_id"]]
    .merge(
        home,
        on="participant_id",
        validate="one_to_one"
    )
    .sort_values("mindlamp_uid")
    .reset_index(drop=True)
)

assert len(selected) == 180

selected["group"] = np.where(
    selected["home_status"].eq("low_home_confidence"),
    "Unidentified",
    "Identified"
)

mask = selected["group"].eq("Unidentified")

assert mask.sum() == 9

# Match the case labels used in the sleep quality audit.

selected["case"] = [
    f"R{i+1:03d}" for i in range(len(selected))
]

selected.loc[mask, "case"] = [
    f"P{i+1:02d}" for i in range(9)
]

selected[[
    "case",
    "participant_id",
    "mindlamp_uid",
    "group"
]].to_csv(
    OUT / "participant_crosswalk.csv",
    index=False
)

print("Participants selected:", len(selected))

# ==========================================================
# Statistical functions
# ==========================================================

def entropy(weights):

    x = np.asarray(weights, dtype=float)

    x = x[np.isfinite(x) & (x > 0)]

    if not len(x):
        return np.nan

    p = x / x.sum()

    return float(-(p * np.log2(p)).sum())


def summarize_nights(nightly, occupancy):

    observed = (
        nightly["dominant_place"].notna()
        & nightly["assigned_hours"].gt(0)
    )

    counts = (
        nightly.loc[observed, "dominant_place"]
        .value_counts()
        .rename_axis("place_candidate_id")
        .reset_index(name="nights")
        .sort_values(
            ["nights", "place_candidate_id"],
            ascending=[False, True]
        )
    )

    total = len(nightly)
    n_observed = int(observed.sum())

    primary = (
        int(counts.iloc[0]["place_candidate_id"])
        if len(counts) else None
    )

    primary_ties = (
        int(counts["nights"].eq(
            counts["nights"].max()
        ).sum())
        if len(counts) else 0
    )

    primary_share = (
        counts["nights"].max() / n_observed
        if n_observed else np.nan
    )

    duration_by_place = (
        occupancy.groupby("place_candidate_id")
        ["assigned_hours"].sum()
    )

    total_hours = duration_by_place.sum()

    comparable = (
        observed
        & observed.shift(1, fill_value=False)
    )

    changed = (
        comparable
        & nightly["dominant_place"].ne(
            nightly["dominant_place"].shift(1)
        )
    )

    n_pairs = int(comparable.sum())
    n_changes = int(changed.sum())

    longest = 0
    run = 0
    previous = None

    for place in nightly["dominant_place"]:

        if pd.isna(place):

            run = 0
            previous = None

        elif previous is not None and place == previous:

            run += 1
            previous = place

        else:

            run = 1
            previous = place

        longest = max(longest, run)

    return {
        "collection_nights": total,
        "observed_nights": n_observed,
        "unobserved_nights": total - n_observed,

        "observed_night_fraction": (
            n_observed / total
            if total else np.nan
        ),

        "nighttime_assigned_hours": total_hours,

        "nighttime_assigned_fraction": (
            total_hours / nightly["window_hours"].sum()
            if total else np.nan
        ),

        "distinct_dominant_locations": len(counts),

        "distinct_occupied_locations": (
            len(duration_by_place)
        ),

        "primary_location_id": primary,

        "primary_location_ties": primary_ties,

        "primary_night_share": primary_share,

        "night_entropy_bits": entropy(
            counts["nights"]
        ),

        "occupancy_entropy_bits": entropy(
            duration_by_place
        ),

        "primary_occupancy_share": (
            duration_by_place.max() / total_hours
            if total_hours > 0 else np.nan
        ),

        "comparable_night_pairs": n_pairs,

        "location_changes": n_changes,

        "transition_rate": (
            n_changes / n_pairs
            if n_pairs else np.nan
        ),

        "longest_consecutive_stay": longest
    }


# ==========================================================
# Checkpoint management
# ==========================================================

REQUIRED = [
    "place_assignments.csv.gz",
    "places.csv.gz",
    "nightly.csv",
    "nightly_occupancy.csv.gz",
    "features.csv"
]


def completed(case):

    folder = CACHE / case

    return all(
        (folder / name).is_file()
        for name in REQUIRED
    )


def update_cohort_summary():

    frames = []

    for case in selected["case"]:

        if completed(case):

            frames.append(
                pd.read_csv(
                    CACHE / case / "features.csv"
                )
            )

    if frames:

        combined = pd.concat(
            frames,
            ignore_index=True
        )

        temporary = OUT / "nighttime_features_all.tmp"

        combined.to_csv(
            temporary,
            index=False
        )

        os.replace(
            temporary,
            OUT / "nighttime_features_all.csv"
        )

        return combined

    return pd.DataFrame()


# ==========================================================
# Process participants
# ==========================================================

pending = [
    case for case in selected["case"]
    if not completed(case)
]

print("Already completed:", len(selected) - len(pending))
print("Remaining:", len(pending))

gps_index = index_gps_files() if pending else {}
tf = TimezoneFinder() if pending else None

errors = []

for i, r in enumerate(
    selected.itertuples(index=False), 1
):

    if completed(r.case):

        print(
            f"[{i}/180] {r.case}: checkpoint available",
            flush=True
        )

        continue

    print(
        f"\n[{i}/180] Processing {r.case}",
        flush=True
    )

    temp = Path(
        tempfile.mkdtemp(
            prefix=f".{r.case}_",
            dir=CACHE
        )
    )

    try:

        # --------------------------------------------------
        # Existing Cortex place detection
        # --------------------------------------------------

        fixes = load_gps(
            gps_index[r.mindlamp_uid]
        )

        tz = get_timezone(fixes, tf)

        if tz is None:
            raise ValueError("Timezone unavailable")

        assert tz == r.timezone, "Timezone mismatch"

        clean, assignments, places, supported = (
            build_participant_places(
                fixes,
                tz,
                MAX_GAP_MS
            )
        )

        h = infer_home(
            clean,
            assignments,
            places,
            supported,
            tz,
            MAX_GAP_MS
        )

        # Ensure that the existing algorithm is reproduced.

        assert h["home_status"] == r.home_status, (
            "Home status mismatch"
        )

        assert np.isclose(
            h["home_confidence"],
            r.home_confidence,
            equal_nan=True
        ), "Home confidence mismatch"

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

        # --------------------------------------------------
        # Nighttime occupancy
        # --------------------------------------------------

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
        occupancy_rows = []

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
            dominant_hours = 0.0
            n_places = 0

            if valid.any():

                sums = pd.Series(
                    overlap[valid],
                    index=ids[valid]
                ).groupby(level=0).sum().sort_index()

                dominant = int(sums.idxmax())

                dominant_hours = (
                    float(sums.max()) / 3600000
                )

                n_places = len(sums)

                for place, duration in sums.items():

                    occupancy_rows.append({
                        "date": day.date(),
                        "night": len(nightly_rows) + 1,
                        "place_candidate_id": int(place),
                        "assigned_hours": (
                            float(duration) / 3600000
                        )
                    })

            assigned_hours = (
                float(overlap.sum()) / 3600000
            )

            window_hours = (hi - lo) / 3600000

            nightly_rows.append({
                "date": day.date(),
                "night": len(nightly_rows) + 1,
                "dominant_place": dominant,
                "assigned_hours": assigned_hours,
                "dominant_hours": dominant_hours,
                "distinct_places": n_places,
                "window_hours": window_hours
            })

        nightly = pd.DataFrame(nightly_rows)

        occupancy = pd.DataFrame(
            occupancy_rows,
            columns=[
                "date",
                "night",
                "place_candidate_id",
                "assigned_hours"
            ]
        )

        observed = nightly["dominant_place"].notna()

        assert observed.sum() == int(
            r.home_valid_nights
        ), "Observed night count mismatch"

        assert np.isclose(
            nightly["assigned_hours"].sum(),
            occupancy["assigned_hours"].sum()
        ), "Occupancy duration mismatch"

        assert (
            nightly["assigned_hours"]
            <= nightly["window_hours"] + 1e-6
        ).all(), "Overlapping nighttime assignments"

        # --------------------------------------------------
        # Participant-level features
        # --------------------------------------------------

        features = summarize_nights(
            nightly,
            occupancy
        )

        primary = features["primary_location_id"]

        nightly["location_condition"] = np.where(
            ~observed,
            "Unobserved",
            np.where(
                nightly["dominant_place"].eq(primary),
                "Primary",
                "Away"
            )
        )

        comparable = (
            observed
            & observed.shift(1, fill_value=False)
        )

        nightly["transition_condition"] = np.where(
            comparable,
            np.where(
                nightly["dominant_place"].ne(
                    nightly["dominant_place"].shift(1)
                ),
                "Changed",
                "Unchanged"
            ),
            "Unavailable"
        )

        features.update({
            "case": r.case,
            "group": r.group,
            "timezone": tz,
            "home_status": h["home_status"],
            "home_confidence": h["home_confidence"],
            "cortex_home_location_id": (
                h["home_place_candidate_id"]
            ),
            "max_gap_ms": MAX_GAP_MS
        })

        # --------------------------------------------------
        # Permanent participant checkpoint
        # --------------------------------------------------

        assignments.to_csv(
            temp / "place_assignments.csv.gz",
            index=False,
            compression="gzip"
        )

        places.to_csv(
            temp / "places.csv.gz",
            index=False,
            compression="gzip"
        )

        nightly.to_csv(
            temp / "nightly.csv",
            index=False
        )

        occupancy.to_csv(
            temp / "nightly_occupancy.csv.gz",
            index=False,
            compression="gzip"
        )

        pd.DataFrame([features]).to_csv(
            temp / "features.csv",
            index=False
        )

        destination = CACHE / r.case

        if destination.exists():

            raise RuntimeError(
                "Incomplete checkpoint already exists"
            )

        # Publish only after all outputs are written.
        os.replace(temp, destination)

        update_cohort_summary()

        print(
            f"{r.case}"
            f" | Nights: {features['observed_nights']}"
            f"/{features['collection_nights']}"
            f" | Primary share: "
            f"{features['primary_night_share']:.3f}"
            f" | Entropy: "
            f"{features['night_entropy_bits']:.3f}"
            f" | Transition rate: "
            f"{features['transition_rate']:.3f}",
            flush=True
        )

    except Exception as exc:

        # Avoid printing file paths or participant identifiers.

        errors.append({
            "case": r.case,
            "error_type": type(exc).__name__
        })

        print(
            f"{r.case}: FAILED ({type(exc).__name__})",
            flush=True
        )

        if isinstance(exc, AssertionError):
            print(str(exc), flush=True)

        pd.DataFrame(errors).to_csv(
            OUT / "processing_errors.csv",
            index=False
        )

    finally:

        if temp.exists():
            shutil.rmtree(temp)


# ==========================================================
# Final cohort summary
# ==========================================================

combined = update_cohort_summary()

print("\nPROCESSING SUMMARY")
print("=" * 90)

print("Expected participants:", len(selected))
print("Completed participants:", len(combined))
print("Errors this run:", len(errors))

if not combined.empty:

    metrics = [
        "observed_nights",
        "observed_night_fraction",
        "nighttime_assigned_fraction",
        "distinct_dominant_locations",
        "primary_night_share",
        "night_entropy_bits",
        "occupancy_entropy_bits",
        "transition_rate",
        "longest_consecutive_stay"
    ]

    print("\nCOHORT FEATURE DISTRIBUTIONS")

    print(
        combined[metrics]
        .describe()
        .round(3)
        .to_string()
    )

    print("\nGROUP COMPARISON")

    print(
        combined.groupby("group")[metrics]
        .mean()
        .round(3)
        .to_string()
    )

    print("\nPRIMARY LOCATION TIES:")
    print(
        combined["primary_location_ties"]
        .gt(1).sum()
    )

print("\nOutputs saved in:", OUT)

if len(combined) != len(selected):
    raise SystemExit("Cohort processing incomplete")
