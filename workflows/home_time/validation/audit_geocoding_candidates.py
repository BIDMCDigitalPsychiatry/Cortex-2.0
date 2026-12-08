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
# Reuse established offline protection
# =====================================================

source = Path(__file__).with_name(
    "match_nad_addresses.py"
)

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
NAD = ROOT / "nad_validation"
OA = ROOT / "openaddresses_validation"

OUT = ROOT / "candidate_resolution"

OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

def flag(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

accepted = {
    "address_match",
    "building_match",
    "unit_match"
}

# =====================================================
# 1. Establish the remaining unmatched cohort
# =====================================================

nad_matches = read(
    NAD / "nad_address_matches_n227_standardized.csv"
)

oa_matches = read(
    OA / "openaddresses_matches.csv"
)

ne_matches = read(
    OA / "openaddresses_northeast_matches.csv"
)

all_ids = set(nad_matches["participant_id"])

matched_ids = set(
    nad_matches.loc[
        nad_matches["match_status"].isin(accepted),
        "participant_id"
    ]
)

for df in [oa_matches, ne_matches]:

    matched_ids.update(
        df.loc[
            df["match_status"].isin(accepted),
            "participant_id"
        ]
    )

unmatched_ids = all_ids - matched_ids

assert len(all_ids) == 227
assert len(matched_ids) == 167
assert len(unmatched_ids) == 60

print("\nCANDIDATE RESOLUTION COHORT")
print("=" * 70)
print("Total participants:", len(all_ids))
print("Already matched:", len(matched_ids))
print("Remaining unmatched:", len(unmatched_ids))

# =====================================================
# 2. Load saved candidate records
# =====================================================

nad = read(
    NAD / "component_recovery/"
    "component_recovery_candidates.csv"
)

oa = read(
    OA / "openaddresses_candidates.csv"
)

ne = read(
    OA / "openaddresses_northeast_candidates.csv"
)

nad = nad[
    nad["participant_id"].isin(unmatched_ids)
].copy()

oa = oa[
    oa["participant_id"].isin(unmatched_ids)
].copy()

ne = ne[
    ne["participant_id"].isin(unmatched_ids)
].copy()

oa["collection"] = "OA_three_regions"
ne["collection"] = "OA_northeast"

oa = pd.concat([oa, ne], ignore_index=True)

print("\nSAVED CANDIDATE RECORDS")
print("=" * 70)

print("NAD records:", len(nad))
print("OpenAddresses records:", len(oa))

print(
    "NAD participants:",
    nad["participant_id"].nunique()
)

print(
    "OpenAddresses participants:",
    oa["participant_id"].nunique()
)

candidate_ids = (
    set(nad["participant_id"])
    | set(oa["participant_id"])
)

print(
    "Unique unmatched participants with candidates:",
    len(candidate_ids)
)

print(
    "Remaining participants without saved candidates:",
    len(unmatched_ids - candidate_ids)
)

# =====================================================
# 3. Standardize candidate evidence
# =====================================================

def unit_evidence(df):

    requested = (
        df["requested_unit"]
        .astype(str).str.strip().str.upper()
    )

    candidate = (
        df["candidate_unit"]
        .astype(str).str.strip().str.upper()
    )

    return np.select(
        [
            requested.ne("") & requested.eq(candidate),
            requested.ne("") & candidate.eq(""),
            requested.eq("") & candidate.eq(""),
            requested.eq("")
        ],
        [
            "exact_unit",
            "building_fallback",
            "building_address",
            "unit_not_requested"
        ],
        default="unit_conflict"
    )

# NAD candidates

nad["source_system"] = "NAD"
nad["query_method"] = "DeGAUSS_assisted"
nad["city_match"] = flag(nad["city_agreement"])
nad["zip_match"] = flag(nad["zip_agreement"])

nad["street_exact"] = (
    nad["method"].eq("canonical_exact")
)

nad["street_similarity"] = pd.to_numeric(
    nad["street_similarity"],
    errors="coerce"
)

nad["locality_evidence"] = np.select(
    [
        nad["city_match"] & nad["zip_match"],
        nad["city_match"] & nad["reported_zip"].eq(""),
        nad["city_match"] & nad["candidate_zip"].eq(""),
        nad["city_match"],
        nad["zip_match"]
    ],
    [
        "strict_city_ZIP",
        "reported_ZIP_missing",
        "database_ZIP_missing",
        "ZIP_conflict",
        "city_missing_or_conflicting"
    ],
    default="insufficient_locality"
)

nad["source_reference"] = (
    nad["nad_source"].astype(str)
    + "|"
    + nad["address_authority"].astype(str)
)

nad["coordinate_placement"] = (
    nad["placement"].astype(str)
)

nad["unit_evidence"] = unit_evidence(nad)

# OpenAddresses candidates

oa["source_system"] = "OpenAddresses"
oa["city_match"] = flag(oa["city_agreement"])
oa["zip_match"] = flag(oa["zip_agreement"])
oa["city_conflict_flag"] = flag(oa["city_conflict"])
oa["zip_conflict_flag"] = flag(oa["zip_conflict"])

oa["city_missing"] = flag(
    oa["candidate_city_missing"]
)

oa["zip_missing"] = flag(
    oa["candidate_zip_missing"]
)

oa["street_exact"] = True
oa["street_similarity"] = 1.0

oa["locality_evidence"] = np.select(
    [
        oa["locality_quality"].eq("strict_locality"),

        oa["zip_match"]
        & oa["city_missing"]
        & ~oa["city_conflict_flag"],

        oa["city_match"]
        & oa["zip_missing"]
        & ~oa["zip_conflict_flag"],

        oa["city_match"]
        & oa["zip_conflict_flag"],

        oa["zip_match"]
        & oa["city_conflict_flag"]
    ],
    [
        "strict_locality",
        "database_city_missing",
        "database_ZIP_missing",
        "ZIP_conflict",
        "city_conflict"
    ],
    default="other_locality_review"
)

oa["source_reference"] = oa["source_file"]

# The previous scan did not retain OA accuracy.
oa["coordinate_placement"] = "not_retained"

oa["unit_evidence"] = unit_evidence(oa)

# =====================================================
# 4. Combine candidate evidence
# =====================================================

columns = [
    "query_id",
    "participant_id",
    "address_type",
    "source_system",
    "query_method",
    "street_exact",
    "street_similarity",
    "city_match",
    "zip_match",
    "locality_evidence",
    "unit_evidence",
    "latitude",
    "longitude",
    "source_reference",
    "coordinate_placement"
]

c = pd.concat(
    [nad[columns], oa[columns]],
    ignore_index=True
)

for col in ["latitude", "longitude"]:

    c[col] = pd.to_numeric(
        c[col], errors="coerce"
    )

c = c[
    c["latitude"].between(-90, 90)
    & c["longitude"].between(-180, 180)
    & (
        c["latitude"].ne(0)
        | c["longitude"].ne(0)
    )
].copy()

assert not c.empty

# =====================================================
# 5. Calculate candidate spatial agreement
# =====================================================

from scipy.spatial.distance import pdist

def coordinate_diameter(g):

    coords = g[
        ["latitude", "longitude"]
    ].drop_duplicates().to_numpy(dtype=float)

    n = len(coords)

    if n <= 1:
        return n, 0.0

    lat = np.radians(coords[:, 0])
    lon = np.radians(coords[:, 1])

    xyz = np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat)
    ])

    chord = float(pdist(xyz).max())

    distance = (
        2 * 6371008.8
        * np.arcsin(min(1.0, chord / 2))
    )

    return n, float(distance)

strict_locality = {
    "strict_city_ZIP",
    "strict_locality",
    "reported_ZIP_missing"
}

missing_metadata = {
    "database_city_missing",
    "database_ZIP_missing"
}

def prefer_units(g):

    # Apply unit preferences separately by source
    # and address-text method.

    groups = []

    for _, s in g.groupby(
        ["source_system", "query_method"]
    ):

        exact = s[
            s["unit_evidence"].eq("exact_unit")
        ]

        building = s[
            s["unit_evidence"].isin([
                "building_fallback",
                "building_address"
            ])
        ]

        no_unit_requested = s[
            s["unit_evidence"].eq(
                "unit_not_requested"
            )
        ]

        if not exact.empty:
            groups.append(exact)

        elif not building.empty:
            groups.append(building)

        elif not no_unit_requested.empty:
            groups.append(no_unit_requested)

    if not groups:
        return g.iloc[0:0].copy()

    return pd.concat(groups, ignore_index=True)

# =====================================================
# 6. Evaluate each address across both databases
# =====================================================

rows = []
review_sets = []

for (pid, address_type), g in c.groupby(
    ["participant_id", "address_type"]
):

    exact = g[g["street_exact"]]

    strict = prefer_units(
        exact[
            exact["locality_evidence"].isin(
                strict_locality
            )
        ]
    )

    relaxed = prefer_units(
        exact[
            exact["locality_evidence"].isin(
                strict_locality | missing_metadata
            )
        ]
    )

    row = {
        "participant_id": pid,
        "address_type": address_type,
        "candidate_records": len(g),
        "source_systems":
            g["source_system"].nunique(),
        "source_references":
            g["source_reference"].nunique(),
        "strict_records": len(strict),
        "missing_metadata_records": int(
            exact["locality_evidence"]
            .isin(missing_metadata).sum()
        ),
        "strict_coordinates": 0,
        "strict_diameter_m": np.nan,
        "review_coordinates": 0,
        "review_diameter_m": np.nan,
        "review_category": ""
    }

    if not strict.empty:

        n, diameter = coordinate_diameter(strict)

        row["strict_coordinates"] = n
        row["strict_diameter_m"] = diameter

        if n == 1:
            category = "strict_unique_coordinate"
        else:
            category = "strict_multiple_coordinates"

        review = strict

    elif not relaxed.empty:

        n, diameter = coordinate_diameter(relaxed)

        if n == 1:
            category = "missing_metadata_unique"
        else:
            category = "missing_metadata_multiple"

        review = relaxed

    elif not exact.empty:

        locality = prefer_units(exact)

        if locality.empty:

            category = "unit_conflict"
            review = exact

        else:

            category = "locality_conflict"
            review = locality

    else:

        category = "fuzzy_street_review"
        review = g

    n, diameter = coordinate_diameter(review)

    row["review_category"] = category
    row["review_coordinates"] = n
    row["review_diameter_m"] = diameter

    row["review_source_systems"] = (
        review["source_system"].nunique()
    )

    row["review_source_references"] = (
        review["source_reference"].nunique()
    )

    row["original_address_evidence"] = bool(
        review["query_method"]
        .eq("original_address").any()
    )

    rows.append(row)

    review = review.copy()
    review["review_category"] = category

    review_sets.append(review)

audit = pd.DataFrame(rows)

review_candidates = pd.concat(
    review_sets,
    ignore_index=True
)

# =====================================================
# 7. Aggregate recovery opportunities
# =====================================================

print("\nUNIFIED ADDRESS REVIEW")
print("=" * 70)

summary = audit.groupby(
    "review_category"
).agg(
    address_records=("address_type", "size"),
    participants=("participant_id", "nunique")
).sort_values(
    "participants", ascending=False
)

print(summary.to_string())

print("\nLOCALITY EVIDENCE")
print("=" * 70)

locality_summary = (
    c[
        [
            "participant_id",
            "address_type",
            "source_system",
            "locality_evidence"
        ]
    ]
    .drop_duplicates()
    .groupby(
        ["source_system", "locality_evidence"]
    )
    .size()
    .unstack(fill_value=0)
)

print(locality_summary.T.to_string())

# =====================================================
# 8. Examine geographical disagreement
# =====================================================

print("\nMULTIPLE-COORDINATE DISAGREEMENT")
print("=" * 70)

multiple = audit[
    audit["review_category"].isin([
        "strict_multiple_coordinates",
        "missing_metadata_multiple"
    ])
].copy()

if multiple.empty:

    print("No eligible multiple-coordinate cases.")

else:

    print(
        multiple["review_diameter_m"]
        .describe(
            percentiles=[.25, .5, .75, .9]
        )
        .round(2)
        .to_string()
    )

threshold_rows = []

base = audit[
    audit["review_category"].isin([
        "strict_unique_coordinate",
        "strict_multiple_coordinates",
        "missing_metadata_unique",
        "missing_metadata_multiple"
    ])
].copy()

strict_base = base[
    base["review_category"].str.startswith(
        "strict_"
    )
]

for threshold in [0, 5, 10, 25, 50, 100]:

    strict_selected = strict_base[
        strict_base["review_diameter_m"]
        .le(threshold)
    ]

    selected = base[
        base["review_diameter_m"]
        .le(threshold)
    ]

    ids = set(selected["participant_id"])

    threshold_rows.append({
        "max_separation_m": threshold,
        "strict_addresses": len(strict_selected),
        "strict_participants":
            strict_selected["participant_id"].nunique(),
        "all_review_addresses": len(selected),
        "potential_new_participants": len(ids),
        "potential_total": len(matched_ids | ids),
        "potential_coverage_pct": round(
            100*len(matched_ids | ids)/227, 2
        )
    })

threshold_table = pd.DataFrame(threshold_rows)

print("\nRECOVERY SENSITIVITY")
print("=" * 70)
print(threshold_table.to_string(index=False))

# =====================================================
# 9. Cross-database evidence
# =====================================================

cross = audit[
    audit["review_source_systems"].ge(2)
]

print("\nCROSS-DATABASE CANDIDATES")
print("=" * 70)

print("Address records:", len(cross))
print("Participants:", cross["participant_id"].nunique())

if not cross.empty:

    print(
        cross.groupby("review_category")
        .agg(
            addresses=("address_type", "size"),
            participants=("participant_id", "nunique"),
            median_separation_m=(
                "review_diameter_m", "median"
            )
        )
        .round(2)
        .to_string()
    )

# =====================================================
# 10. Candidate provenance
# =====================================================

print("\nNAD COORDINATE PLACEMENT")
print("=" * 70)

print(
    nad[
        [
            "participant_id",
            "address_type",
            "coordinate_placement"
        ]
    ]
    .drop_duplicates()
    ["coordinate_placement"]
    .replace("", "Unknown")
    .value_counts()
    .to_string()
)

print("\nOPENADDRESSES SOURCE LEVEL")
print("=" * 70)

source_level = (
    oa["source_reference"]
    .str.extract(
        r"-addresses-([^.]+)\.geojson$",
        expand=False
    )
    .fillna("unknown")
)

print(
    oa.assign(source_level=source_level)[
        [
            "participant_id",
            "address_type",
            "source_level"
        ]
    ]
    .drop_duplicates()
    ["source_level"]
    .value_counts()
    .to_string()
)

# =====================================================
# 11. Save local private results
# =====================================================

assert_offline()

audit.to_csv(
    OUT / "unified_candidate_audit.csv",
    index=False
)

review_candidates.to_csv(
    OUT / "unified_review_candidates.csv",
    index=False
)

summary.to_csv(
    OUT / "review_category_summary.csv"
)

threshold_table.to_csv(
    OUT / "recovery_sensitivity.csv",
    index=False
)

locality_summary.to_csv(
    OUT / "locality_evidence_summary.csv"
)

assert_offline()

print("\nUNIFIED CANDIDATE AUDIT COMPLETED")
print("Saved locally:", OUT)
