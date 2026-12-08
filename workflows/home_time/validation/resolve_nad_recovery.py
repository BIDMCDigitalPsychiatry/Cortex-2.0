import os
import ast
import re
import ipaddress
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

os.umask(0o077)

source = Path(__file__).with_name("match_nad_addresses.py")
tree = ast.parse(source.read_text())

check = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "assert_offline"
)

exec(
    compile(
        ast.Module(body=[check], type_ignores=[]),
        str(source),
        "exec"
    ),
    globals()
)

assert_offline()

ROOT = Path.home() / "Research/degauss_social_media"
NAD = ROOT / "nad_validation"
AUDIT = NAD / "matching_audit_n227"

original = pd.read_csv(
    NAD / "nad_address_matches_n227.csv",
    dtype={"participant_id": str},
    keep_default_na=False
)

candidates = pd.read_csv(
    AUDIT / "recovery_candidates.csv",
    dtype={"participant_id": str},
    keep_default_na=False
)

assert len(original) == 454
assert original["participant_id"].nunique() == 227

accepted = {
    "address_match",
    "building_match",
    "unit_match"
}

def as_bool(s):
    return s.astype(str).str.lower().eq("true")

for col in [
    "exact_street",
    "exact_number",
    "reported_zip_missing",
    "same_zip"
]:
    candidates[col] = as_bool(candidates[col])

for col in ["latitude", "longitude"]:
    candidates[col] = pd.to_numeric(
        candidates[col],
        errors="coerce"
    )

candidates = candidates[
    candidates["latitude"].between(-90, 90)
    & candidates["longitude"].between(-180, 180)
    & (
        candidates["latitude"].ne(0)
        | candidates["longitude"].ne(0)
    )
].copy()

def haversine(lat1, lon1, lat2, lon2):

    lat1, lon1, lat2, lon2 = map(
        np.radians,
        [lat1, lon1, lat2, lon2]
    )

    a = (
        np.sin((lat2-lat1)/2)**2
        + np.cos(lat1)*np.cos(lat2)
        * np.sin((lon2-lon1)/2)**2
    )

    return 6371000 * 2 * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )

def max_separation(points):

    xy = points.to_numpy(float)

    if len(xy) < 2:
        return 0.0

    maximum = 0.0

    for i in range(len(xy)-1):

        distances = haversine(
            xy[i, 0],
            xy[i, 1],
            xy[i+1:, 0],
            xy[i+1:, 1]
        )

        maximum = max(
            maximum,
            float(np.max(distances))
        )

    return maximum

results = []
recovered = []

for qid, group in candidates.groupby("query_id"):

    exact = group[
        group["exact_street"]
        & group["exact_number"]
    ].copy()

    row = {
        "query_id": qid,
        "participant_id": group["participant_id"].iloc[0],
        "address_type": group["address_type"].iloc[0],
        "original_status": group["original_status"].iloc[0],
        "candidate_records": len(group),
        "exact_records": len(exact),
        "unique_coordinates": 0,
        "maximum_separation_m": np.nan,
        "resolution": ""
    }

    if exact.empty:

        row["resolution"] = "street_format_review"
        results.append(row)
        continue

    missing_zip = bool(
        exact["reported_zip_missing"].iloc[0]
    )

    if missing_zip:
        eligible = exact.copy()
        zip_status = "missing_zip"

    elif exact["same_zip"].any():
        eligible = exact[exact["same_zip"]].copy()
        zip_status = "same_zip"

    else:
        eligible = exact.copy()
        zip_status = "conflicting_zip"

    requested_unit = str(
        eligible["requested_unit"].iloc[0]
    ).strip()

    if requested_unit:

        unit = eligible[
            eligible["candidate_unit"].eq(
                requested_unit
            )
        ]

        building = eligible[
            eligible["candidate_unit"].eq("")
        ]

        if not unit.empty:
            eligible = unit
            match_level = "unit_match"

        elif not building.empty:
            eligible = building
            match_level = "building_match"

        else:
            row["resolution"] = "unit_review"
            results.append(row)
            continue

    else:

        building = eligible[
            eligible["candidate_unit"].eq("")
        ]

        if not building.empty:
            eligible = building

        match_level = "address_match"

    coords = eligible[
        ["latitude", "longitude"]
    ].drop_duplicates()

    row["unique_coordinates"] = len(coords)

    row["maximum_separation_m"] = (
        max_separation(coords)
    )

    row["zip_status"] = zip_status
    row["match_level"] = match_level

    if zip_status == "conflicting_zip":

        row["resolution"] = "conflicting_ZIP_review"

    elif len(coords) != 1:

        row["resolution"] = "multiple_coordinates_review"

    else:

        row["resolution"] = "recovered"

        c = eligible.iloc[0]

        record = {
            "query_id": qid,
            "latitude": c["latitude"],
            "longitude": c["longitude"],
            "unit": c["candidate_unit"],
            "match_status": match_level,
            "candidate_count": len(eligible),
            "recovery_method": zip_status
        }

        metadata = {
            "placement": "placement",
            "address_point": "address_point",
            "nad_address_type": "address_type_nad",
            "nad_source": "nad_source",
            "address_authority": "address_authority"
        }

        for dst, src in metadata.items():

            record[dst] = "|".join(sorted({
                str(v) for v in eligible[src]
                if str(v).strip()
            }))

        recovered.append(record)

    results.append(row)

audit = pd.DataFrame(results)

updated = original.copy()

for col in ["latitude", "longitude"]:
    updated[col] = pd.to_numeric(
        updated[col], errors="coerce"
    ).astype("float64")

updated["candidate_count"] = pd.to_numeric(
    updated["candidate_count"], errors="coerce"
).fillna(0).astype("int64")

updated["recovery_method"] = "original_matching"

for record in recovered:

    mask = (
        updated["query_id"].eq(record["query_id"])
        & ~updated["match_status"].isin(accepted)
    )

    assert mask.sum() == 1

    for key, value in record.items():

        if key == "query_id":
            continue

        updated.loc[mask, key] = value

old_ids = set(
    original.loc[
        original["match_status"].isin(accepted),
        "participant_id"
    ]
)

new_ids = set(
    updated.loc[
        updated["match_status"].isin(accepted),
        "participant_id"
    ]
)

print("\nRECOVERY RESOLUTION")
print("=" * 70)

print(audit["resolution"].value_counts().to_string())

print("\nRECOVERED ADDRESS RECORDS")
print("=" * 70)

print("Recovered:", len(recovered))

if recovered:

    print(
        pd.DataFrame(recovered)["recovery_method"]
        .value_counts().to_string()
    )

print("\nPARTICIPANT COVERAGE")
print("=" * 70)

print("Original participants matched:", len(old_ids))
print("Updated participants matched:", len(new_ids))
print("New participants recovered:", len(new_ids-old_ids))

print(
    "Updated coverage:",
    round(100*len(new_ids)/227, 2),
    "%"
)

print(
    "Participants still unmatched:",
    227-len(new_ids)
)

print("\nAMBIGUOUS CANDIDATE SEPARATIONS")
print("=" * 70)

ambiguous = audit[
    audit["resolution"].eq(
        "multiple_coordinates_review"
    )
]

print("Address queries:", len(ambiguous))

if not ambiguous.empty:

    print(
        ambiguous["maximum_separation_m"]
        .describe()
        .round(2)
        .to_string()
    )

print("\nCONFLICTING ZIP CANDIDATES")
print("=" * 70)

conflict = audit[
    audit["resolution"].eq(
        "conflicting_ZIP_review"
    )
]

print("Address queries:", len(conflict))

print(
    "Queries with unique coordinates:",
    int(conflict["unique_coordinates"].eq(1).sum())
)

assert_offline()

audit.to_csv(
    AUDIT / "recovery_resolution_audit.csv",
    index=False
)

updated.to_csv(
    NAD / "nad_address_matches_n227_recovered.csv",
    index=False
)

assert_offline()

print("\nRECOVERY COMPLETED")
