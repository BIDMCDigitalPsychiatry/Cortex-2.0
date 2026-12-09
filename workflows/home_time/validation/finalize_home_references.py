import os
import ast
import re
import ipaddress
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

os.umask(0o077)

# Reuse established offline protection.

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
NAD = ROOT / "nad_validation"
OA = ROOT / "openaddresses_validation"
CR = ROOT / "candidate_resolution"
OUT = ROOT / "final_reference_validation"

OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

accepted = {
    "address_match",
    "building_match",
    "unit_match"
}

# =====================================================
# 1. Preserve existing NAD and OpenAddresses references
# =====================================================

nad = read(
    NAD / "nad_address_matches_n227_standardized.csv"
)

nad = nad[
    nad["match_status"].isin(accepted)
].copy()

nad["source_system"] = "NAD"

nad["matching_method"] = np.where(
    nad["recovery_method"].str.startswith("standardized"),
    "DeGAUSS_assisted",
    "direct"
)

nad["source_reference"] = (
    nad["nad_source"] + "|" + nad["address_authority"]
)

nad["coordinate_placement"] = nad["placement"]

oa = pd.concat([
    read(OA / "openaddresses_matches.csv"),
    read(OA / "openaddresses_northeast_matches.csv")
], ignore_index=True)

oa = oa[
    oa["match_status"].isin(accepted)
].copy()

oa["source_system"] = "OpenAddresses"

oa["matching_method"] = np.where(
    oa["query_method"].eq("original_address"),
    "direct",
    "DeGAUSS_assisted"
)

oa["source_reference"] = oa["source_files"]
oa["coordinate_placement"] = "unspecified"

columns = [
    "participant_id",
    "address_type",
    "latitude",
    "longitude",
    "source_system",
    "matching_method",
    "source_reference",
    "coordinate_placement"
]

baseline = pd.concat(
    [nad[columns], oa[columns]],
    ignore_index=True
)

for col in ["latitude", "longitude"]:
    baseline[col] = pd.to_numeric(
        baseline[col], errors="coerce"
    )

assert baseline["latitude"].notna().all()
assert baseline["longitude"].notna().all()
assert baseline["participant_id"].nunique() == 167

baseline["reference_tier"] = "existing"
baseline["candidate_diameter_m"] = np.nan
baseline["candidate_coordinates"] = 1
baseline["selection_method"] = "existing_unique_match"

baseline_ids = set(baseline["participant_id"])

# =====================================================
# 2. Load existing recovery candidates
# =====================================================

audit = read(
    CR / "unified_candidate_audit.csv"
)

c = read(
    CR / "unified_review_candidates.csv"
)

for col in ["latitude", "longitude"]:
    c[col] = pd.to_numeric(
        c[col], errors="coerce"
    )

audit["review_diameter_m"] = pd.to_numeric(
    audit["review_diameter_m"], errors="coerce"
)

eligible_categories = {
    "strict_unique_coordinate",
    "strict_multiple_coordinates",
    "missing_metadata_unique",
    "missing_metadata_multiple"
}

# Exploratory expanded reference cohort.
# Five meters is an agreement criterion, not a
# guarantee of absolute positional accuracy.

potential = audit[
    audit["review_category"].isin(
        eligible_categories
    )
    & audit["review_diameter_m"].le(5)
].copy()

assert len(potential) == 30

# =====================================================
# 3. Spatial medoid calculation
# =====================================================

def spatial_medoid(g):

    coords = (
        g[["latitude", "longitude"]]
        .drop_duplicates()
        .sort_values(["latitude", "longitude"])
        .to_numpy(dtype=float)
    )

    lat = np.radians(coords[:, 0])
    lon = np.radians(coords[:, 1])

    xyz = np.column_stack([
        np.cos(lat) * np.cos(lon),
        np.cos(lat) * np.sin(lon),
        np.sin(lat)
    ])

    chord = cdist(xyz, xyz)

    distances = (
        2 * 6371008.8
        * np.arcsin(np.clip(chord / 2, 0, 1))
    )

    idx = np.argmin(distances.sum(axis=1))

    return (
        float(coords[idx, 0]),
        float(coords[idx, 1]),
        float(distances.max()),
        len(coords)
    )

# =====================================================
# 4. Resolve expanded reference candidates
# =====================================================

rows = []
decisions = []

for r in potential.itertuples(index=False):

    g = c[
        c["participant_id"].eq(r.participant_id)
        & c["address_type"].eq(r.address_type)
    ].copy()

    decision = {
        "participant_id": r.participant_id,
        "address_type": r.address_type,
        "review_category": r.review_category,
        "decision": ""
    }

    if r.participant_id in baseline_ids:
        decision["decision"] = "already_matched"
        decisions.append(decision)
        continue

    if g.empty:
        decision["decision"] = "missing_candidates"
        decisions.append(decision)
        continue

    allowed_locality = {
        "strict_city_ZIP",
        "strict_locality",
        "reported_ZIP_missing",
        "database_city_missing",
        "database_ZIP_missing"
    }

    valid = (
        g["street_exact"]
        .str.lower().isin(["true", "1"])
        & g["locality_evidence"].isin(allowed_locality)
        & ~g["unit_evidence"].eq("unit_conflict")
    )

    # Never silently discard a conflicting record
    # from the selected review set.

    if not valid.all():
        decision["decision"] = "conflicting_evidence"
        decisions.append(decision)
        continue

    lat, lon, diameter, n = spatial_medoid(g)

    if diameter > 5:
        decision["decision"] = "excessive_separation"
        decisions.append(decision)
        continue

    selected = g[
        g["latitude"].eq(lat)
        & g["longitude"].eq(lon)
    ]

    methods = set(selected["query_method"])

    matching_method = (
        "direct"
        if "original_address" in methods
        else "DeGAUSS_assisted"
    )

    rows.append({
        "participant_id": r.participant_id,
        "address_type": r.address_type,
        "latitude": lat,
        "longitude": lon,
        "source_system": "|".join(sorted(
            set(selected["source_system"])
        )),
        "matching_method": matching_method,
        "source_reference": "|".join(sorted(
            set(selected["source_reference"])
        )),
        "coordinate_placement": "|".join(sorted(
            set(selected["coordinate_placement"])
        )),
        "reference_tier": "expanded_sensitivity",
        "candidate_diameter_m": diameter,
        "candidate_coordinates": n,
        "selection_method": (
            "unique_coordinate"
            if n == 1
            else "spatial_medoid"
        )
    })

    decision["decision"] = "accepted_expanded"
    decisions.append(decision)

expanded = pd.DataFrame(
    rows, columns=baseline.columns
)

references = pd.concat(
    [baseline, expanded],
    ignore_index=True
)

decisions = pd.DataFrame(decisions)

assert not references.duplicated(
    ["participant_id", "address_type"]
).any()

# =====================================================
# 5. Report final matching coverage
# =====================================================

print("\nREFERENCE RESOLUTION RESULTS")
print("=" * 70)

print(decisions["decision"].value_counts().to_string())

print("\nFINAL REFERENCE COVERAGE")
print("=" * 70)

print("Existing participants:",
      baseline["participant_id"].nunique())

print("Additional address records:", len(expanded))

print("Additional participants:",
      expanded["participant_id"].nunique())

print("Combined participants:",
      references["participant_id"].nunique())

print(
    "Combined coverage:",
    round(
        100 * references["participant_id"].nunique() / 227,
        2
    ),
    "%"
)

print("\nREFERENCE ADDRESS RECORDS BY SOURCE")
print("=" * 70)

print(pd.crosstab(
    references["source_system"],
    references["reference_tier"]
).to_string())

print("\nMATCHING METHODS")
print("=" * 70)

print(pd.crosstab(
    references["matching_method"],
    references["reference_tier"]
).to_string())

if not expanded.empty:

    print("\nEXPANDED REFERENCE DISAGREEMENT")
    print("=" * 70)

    print(
        expanded["candidate_diameter_m"]
        .describe()
        .round(3)
        .to_string()
    )

# =====================================================
# 6. Save references
# =====================================================

assert_offline()

baseline.to_csv(
    OUT / "existing_reference_coordinates.csv",
    index=False
)

references.to_csv(
    OUT / "expanded_reference_coordinates.csv",
    index=False
)

decisions.to_csv(
    OUT / "reference_resolution_decisions.csv",
    index=False
)

assert_offline()

print("\nREFERENCE FINALIZATION COMPLETED")
