import os
import ast
import re
import ipaddress
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

os.umask(0o077)

# =====================================================
# Offline protection
# =====================================================

source = Path(__file__).with_name("match_nad_addresses.py")
tree = ast.parse(source.read_text())

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "assert_offline"
]

assert len(nodes) == 1

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(source),
        "exec"
    ),
    globals()
)

assert_offline()

ROOT = Path.home() / "Research/degauss_social_media"

VAL = ROOT / "validation_50m"
REF = ROOT / "final_reference_validation"
CACHE = VAL / "cohort_nighttime_features"
OUT = REF / "large_discrepancy_audit"

OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

def numeric(df, columns):
    for col in columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )
    return df

def distance(lat1, lon1, lat2, lon2):

    a1 = np.radians(lat1)
    a2 = np.radians(lat2)

    dlat = a2 - a1
    dlon = np.radians(lon2 - lon1)

    h = (
        np.sin(dlat / 2)**2
        + np.cos(a1) * np.cos(a2)
        * np.sin(dlon / 2)**2
    )

    return (
        2 * 6371008.8
        * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    )

# =====================================================
# 1. Reproduce our final participant-level analysis
# =====================================================

data = read(
    REF / "address_level_home_validation.csv"
)

data = numeric(
    data,
    [
        "latitude",
        "longitude",
        "inferred_latitude",
        "inferred_longitude",
        "cortex_reference_m",
        "home_confidence"
    ]
)

data["_priority"] = np.where(
    data["address_type"].eq("current_address"),
    0, 1
)

primary = (
    data.sort_values(
        ["participant_id", "_priority"]
    )
    .drop_duplicates("participant_id")
    .copy()
)

primary["group"] = np.where(
    primary["cortex_reference_m"].gt(500),
    "large_discrepancy",
    "comparison"
)

assert len(primary) == 166

large = primary[
    primary["group"].eq("large_discrepancy")
]

assert len(large) == 26

print("\nDISCREPANCY COHORT")
print("=" * 70)

print("Total validated participants:", len(primary))
print("Large discrepancies:", len(large))
print("Comparison participants:", len(primary)-len(large))

print("\nLarge discrepancy distance distribution (km):")

print(
    (large["cortex_reference_m"]/1000)
    .describe().round(3).to_string()
)

# =====================================================
# 2. Compare both reported addresses
# =====================================================

addresses = read(
    ROOT / "participant_addresses.csv"
)

def address_key(s):
    return re.sub(
        r"\s+", " ",
        re.sub(r"[.,]", "", str(s).upper())
    ).strip()

addresses["same_reported_address"] = (
    addresses["current_address"].map(address_key)
    == addresses["home_address"].map(address_key)
)

address_evidence = []

for r in primary.itertuples(index=False):

    g = data[
        data["participant_id"].eq(r.participant_id)
    ]

    current = g[
        g["address_type"].eq("current_address")
    ]

    home = g[
        g["address_type"].eq("home_address")
    ]

    current_m = (
        current["cortex_reference_m"].iloc[0]
        if len(current) else np.nan
    )

    alternative_m = (
        home["cortex_reference_m"].iloc[0]
        if len(home) else np.nan
    )

    separation = np.nan

    if len(current) and len(home):

        a = current.iloc[0]
        b = home.iloc[0]

        separation = distance(
            a.latitude, a.longitude,
            b.latitude, b.longitude
        )

    address_evidence.append({
        "participant_id": r.participant_id,
        "current_address_m": current_m,
        "alternative_address_m": alternative_m,
        "nearest_reported_reference_m":
            g["cortex_reference_m"].min(),
        "reported_reference_separation_m":
            separation,
        "available_reference_types":
            g["address_type"].nunique()
    })

evidence = primary.merge(
    pd.DataFrame(address_evidence),
    on="participant_id",
    validate="one_to_one"
)

evidence = evidence.merge(
    addresses[
        ["participant_id", "same_reported_address"]
    ],
    on="participant_id",
    how="left",
    validate="one_to_one"
)

# =====================================================
# 3. Compare DeGAUSS and address-point references
#    for the selected reported address
# =====================================================

paired = read(
    REF / "paired_address_validation.csv"
)

paired = numeric(
    paired,
    [
        "cortex_degauss_m",
        "reference_degauss_m"
    ]
)

evidence = evidence.merge(
    paired[
        [
            "participant_id",
            "address_type",
            "cortex_degauss_m",
            "reference_degauss_m"
        ]
    ],
    on=["participant_id", "address_type"],
    how="left",
    validate="one_to_one"
)

large = evidence[
    evidence["group"].eq("large_discrepancy")
].copy()

print("\nREPORTED ADDRESS COMPARISON")
print("=" * 70)

print(
    "Same reported current and alternative address:",
    int(large["same_reported_address"].sum())
)

print(
    "Different reported addresses:",
    int((~large["same_reported_address"]).sum())
)

print(
    "Both addresses successfully geocoded:",
    int(large["available_reference_types"].eq(2).sum())
)

for t in [25, 50, 100, 200, 500]:

    print(
        f"Within {t} m of either reported reference:",
        int(
            large["nearest_reported_reference_m"]
            .le(t).sum()
        )
    )

print("\nGEOCODER AGREEMENT IN LARGE-DISCREPANCY CASES")
print("=" * 70)

print(
    large[
        [
            "cortex_reference_m",
            "cortex_degauss_m",
            "reference_degauss_m"
        ]
    ].describe().round(2).to_string()
)

print("\nREFERENCE SOURCE DISTRIBUTION")
print("=" * 70)

print(pd.crosstab(
    evidence["source_system"],
    evidence["group"]
).to_string())

print("\nMATCHING METHOD DISTRIBUTION")

print(pd.crosstab(
    evidence["matching_method"],
    evidence["group"]
).to_string())

# =====================================================
# 4. Link cached nighttime behavior
# =====================================================

crosswalk = read(
    CACHE / "participant_crosswalk.csv"
)

features = read(
    CACHE / "nighttime_features_all.csv"
)

assert not crosswalk["participant_id"].duplicated().any()
assert not features["case"].duplicated().any()

feature_columns = [
    "collection_nights",
    "observed_nights",
    "observed_night_fraction",
    "nighttime_assigned_hours",
    "nighttime_assigned_fraction",
    "distinct_dominant_locations",
    "distinct_occupied_locations",
    "primary_night_share",
    "primary_occupancy_share",
    "night_entropy_bits",
    "occupancy_entropy_bits",
    "transition_rate",
    "longest_consecutive_stay"
]

features = numeric(features, feature_columns)

behavior = crosswalk[
    ["case", "participant_id"]
].merge(
    features[
        ["case"] + feature_columns
    ],
    on="case",
    validate="one_to_one"
)

evidence = evidence.merge(
    behavior,
    on="participant_id",
    how="left",
    validate="one_to_one"
)

print("\nNIGHTTIME CACHE AVAILABILITY")
print("=" * 70)

print(pd.crosstab(
    evidence["group"],
    evidence["case"].notna()
).to_string())

# =====================================================
# 5. Compare nighttime behavioral characteristics
# =====================================================

behavior_summary = []

for metric in ["home_confidence"] + feature_columns:

    for group, g in evidence.groupby("group"):

        x = g[metric].dropna()

        behavior_summary.append({
            "metric": metric,
            "group": group,
            "n": len(x),
            "median": x.median(),
            "q25": x.quantile(.25),
            "q75": x.quantile(.75)
        })

behavior_summary = pd.DataFrame(
    behavior_summary
)

print("\nNIGHTTIME BEHAVIOR COMPARISON")
print("=" * 70)

print(
    behavior_summary.pivot(
        index="metric",
        columns="group",
        values="median"
    ).round(3).to_string()
)

# =====================================================
# 6. Examine all cached nighttime locations
# =====================================================

def place_key(value):

    s = str(value).strip()

    if not s or s.lower() == "nan":
        return ""

    try:
        x = float(s)
        if x.is_integer():
            return str(int(x))
    except ValueError:
        pass

    return s

place_results = []
timeline_results = []

for r in evidence.itertuples(index=False):

    if pd.isna(r.case) or not str(r.case).strip():
        continue

    folder = CACHE / "participants" / str(r.case)

    places_path = folder / "places.csv.gz"
    nights_path = folder / "nightly.csv"

    if not places_path.exists() or not nights_path.exists():
        continue

    places = read(places_path)
    nights = read(nights_path)

    places = numeric(
        places,
        [
            "representative_latitude",
            "representative_longitude"
        ]
    )

    places = places.dropna(
        subset=[
            "representative_latitude",
            "representative_longitude"
        ]
    )

    if places.empty:
        continue

    places["place"] = (
        places["place_candidate_id"].map(place_key)
    )

    nights["place"] = (
        nights["dominant_place"].map(place_key)
    )

    nights = numeric(
        nights, ["assigned_hours", "dominant_hours"]
    )

    nights["date"] = pd.to_datetime(
        nights["date"], errors="coerce"
    )

    nights = nights.sort_values("date")

    observed = nights[
        nights["place"].ne("")
        & nights["assigned_hours"].gt(0)
        & nights["date"].notna()
    ].copy()

    if observed.empty:
        continue

    # Identify places from their coordinates, not
    # by assuming identical place IDs across runs.

    places["distance_to_inferred_m"] = distance(
        places["representative_latitude"],
        places["representative_longitude"],
        r.inferred_latitude,
        r.inferred_longitude
    )

    places["distance_to_reference_m"] = distance(
        places["representative_latitude"],
        places["representative_longitude"],
        r.latitude,
        r.longitude
    )

    # Only consider places that dominated at least
    # one observed night for the nighttime analysis.

    occupied = places[
        places["place"].isin(observed["place"])
    ].copy()

    if occupied.empty:
        continue

    inferred_place = occupied.loc[
        occupied["distance_to_inferred_m"].idxmin()
    ]

    reference_place = occupied.loc[
        occupied["distance_to_reference_m"].idxmin()
    ]

    inferred_id = inferred_place["place"]
    reference_id = reference_place["place"]

    inferred_nights = observed[
        observed["place"].eq(inferred_id)
    ]

    reference_nights = observed[
        observed["place"].eq(reference_id)
    ]

    midpoint = (
        observed["date"].min()
        + (
            observed["date"].max()
            - observed["date"].min()
        ) / 2
    )

    early = observed[
        observed["date"].le(midpoint)
    ]

    late = observed[
        observed["date"].gt(midpoint)
    ]

    def share(g, place):
        return (
            float(g["place"].eq(place).mean())
            if len(g) else np.nan
        )

    def top_place(g):

        if g.empty:
            return ""

        return str(
            g["place"].value_counts().index[0]
        )

    early_top = top_place(early)
    late_top = top_place(late)

    place_results.append({
        "participant_id": r.participant_id,
        "group": r.group,
        "observed_nights_cached": len(observed),
        "inferred_place_alignment_m":
            inferred_place["distance_to_inferred_m"],
        "nearest_nighttime_place_to_reference_m":
            reference_place["distance_to_reference_m"],
        "inferred_place_nights":
            len(inferred_nights),
        "reference_nearest_place_nights":
            len(reference_nights),
        "inferred_place_night_share":
            share(observed, inferred_id),
        "reference_nearest_place_night_share":
            share(observed, reference_id),
        "inferred_share_early":
            share(early, inferred_id),
        "inferred_share_late":
            share(late, inferred_id),
        "reference_share_early":
            share(early, reference_id),
        "reference_share_late":
            share(late, reference_id),
        "dominant_place_changed_between_halves":
            bool(
                early_top and late_top
                and early_top != late_top
            )
    })

    # Save private nightly evidence for later
    # visualization of the discrepant cases.

    if r.group == "large_discrepancy":

        timeline = observed.merge(
            occupied[
                [
                    "place",
                    "distance_to_inferred_m",
                    "distance_to_reference_m"
                ]
            ],
            on="place",
            how="left"
        )

        timeline["participant_id"] = r.participant_id

        timeline["day_since_first_observed_night"] = (
            timeline["date"]
            - timeline["date"].min()
        ).dt.days

        timeline["location"] = np.select(
            [
                timeline["place"].eq(inferred_id),
                timeline["place"].eq(reference_id)
            ],
            [
                "inferred_home_nearest_place",
                "reference_nearest_place"
            ],
            default="other_place"
        )

        timeline_results.append(
            timeline[
                [
                    "participant_id",
                    "day_since_first_observed_night",
                    "location",
                    "assigned_hours",
                    "dominant_hours",
                    "distance_to_inferred_m",
                    "distance_to_reference_m"
                ]
            ]
        )

places_audit = pd.DataFrame(place_results)

if not places_audit.empty:

    evidence = evidence.merge(
        places_audit.drop(columns="group"),
        on="participant_id",
        how="left",
        validate="one_to_one"
    )

    print("\nNIGHTTIME LOCATION EVIDENCE")
    print("=" * 70)

    print(
        places_audit.groupby("group")
        .median(numeric_only=True)
        .round(3)
        .T.to_string()
    )

    lp = places_audit[
        places_audit["group"].eq(
            "large_discrepancy"
        )
    ]

    print("\nREFERENCE LOCATION VISITED AT NIGHT")
    print("=" * 70)

    print(
        "Large-discrepancy participants with place cache:",
        len(lp)
    )

    for t in [25, 50, 100, 200, 500]:

        print(
            f"Nighttime dominant place within {t} m "
            "of reported reference:",
            int(
                lp["nearest_nighttime_place_to_reference_m"]
                .le(t).sum()
            )
        )

    print(
        "Dominant nighttime location changed "
        "between study halves:",
        int(
            lp["dominant_place_changed_between_halves"]
            .sum()
        )
    )

else:

    print("\nNo usable participant place caches found.")

# =====================================================
# 7. Save private results
# =====================================================

assert_offline()

evidence.to_csv(
    OUT / "all_participant_discrepancy_evidence.csv",
    index=False
)

evidence[
    evidence["group"].eq("large_discrepancy")
].to_csv(
    OUT / "large_discrepancy_cases.csv",
    index=False
)

behavior_summary.to_csv(
    OUT / "nighttime_behavior_comparison.csv",
    index=False
)

places_audit.to_csv(
    OUT / "nighttime_place_evidence.csv",
    index=False
)

if timeline_results:

    pd.concat(
        timeline_results,
        ignore_index=True
    ).to_csv(
        OUT / "large_discrepancy_nightly_timelines.csv",
        index=False
    )

assert_offline()

print("\nLARGE DISCREPANCY AUDIT COMPLETED")
