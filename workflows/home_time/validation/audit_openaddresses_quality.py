import os
import ast
import re
import ipaddress
import subprocess
import zipfile
from pathlib import Path
from collections import defaultdict, Counter

import orjson
import numpy as np
import pandas as pd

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
OA = ROOT / "openaddresses_validation"
NAD = ROOT / "nad_validation"
OUT = ROOT / "candidate_resolution"

def read(path):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

# =====================================================
# 1. Identify candidates requiring quality assessment
# =====================================================

c = pd.concat([
    read(OA / "openaddresses_candidates.csv"),
    read(OA / "openaddresses_northeast_candidates.csv")
], ignore_index=True)

review = read(
    OUT / "unified_review_candidates.csv"
)

audit = read(
    OUT / "unified_candidate_audit.csv"
)

accepted_oa = read(
    OA / "openaddresses_matches.csv"
)

accepted_oa = accepted_oa[
    accepted_oa["match_status"].eq("address_match")
]

review = review[
    review["source_system"].eq("OpenAddresses")
]

def coord_key(lat, lon):
    return (
        round(float(lat), 8),
        round(float(lon), 8)
    )

review_keys = {
    (
        r.participant_id,
        r.address_type,
        r.source_reference,
        *coord_key(r.latitude, r.longitude)
    )
    for r in review.itertuples(index=False)
}

accepted_keys = {
    (
        r.participant_id,
        r.address_type,
        *coord_key(r.latitude, r.longitude)
    )
    for r in accepted_oa.itertuples(index=False)
}

keep = []

for r in c.itertuples(index=False):

    xy = coord_key(r.latitude, r.longitude)

    in_review = (
        r.participant_id,
        r.address_type,
        r.source_file,
        *xy
    ) in review_keys

    in_accepted = (
        r.participant_id,
        r.address_type,
        *xy
    ) in accepted_keys

    keep.append(in_review or in_accepted)

c = c.loc[keep].copy()

assert not c.empty

print("\nTARGETED QUALITY ASSESSMENT")
print("=" * 70)
print("Candidate records:", len(c))
print("Participants:", c["participant_id"].nunique())
print("Source files:", c["source_file"].nunique())
print("Previously accepted OA addresses:", len(accepted_oa))

# =====================================================
# 2. Retrieve exact source records
# =====================================================

quality_rows = []
metadata_rows = []

for (archive_name, member), g in c.groupby(
    ["source_archive", "source_file"]
):

    archive = OA / "public_data" / archive_name

    wanted = defaultdict(set)

    for r in g.itertuples(index=False):

        xy = coord_key(r.latitude, r.longitude)

        wanted[xy].add((
            str(r.source_hash),
            str(r.source_id)
        ))

    found = 0

    with zipfile.ZipFile(archive) as z:

        with z.open(member) as stream:

            for line in stream:

                if not line.strip():
                    continue

                obj = orjson.loads(line)

                geom = obj.get("geometry") or {}

                if geom.get("type") != "Point":
                    continue

                xy = geom.get("coordinates") or []

                if len(xy) < 2:
                    continue

                key = coord_key(xy[1], xy[0])

                if key not in wanted:
                    continue

                p = {
                    k.lower(): v
                    for k, v in (
                        obj.get("properties") or {}
                    ).items()
                }

                record_id = (
                    str(p.get("hash") or ""),
                    str(p.get("id") or "")
                )

                if record_id not in wanted[key]:
                    continue

                accuracy = p.get("accuracy")

                quality_rows.append({
                    "source_archive": archive_name,
                    "source_file": member,
                    "source_hash": record_id[0],
                    "source_id": record_id[1],
                    "latitude_key": key[0],
                    "longitude_key": key[1],
                    "accuracy": (
                        "" if accuracy is None
                        else str(accuracy)
                    ),
                    "source_city_missing": not bool(
                        str(p.get("city") or "").strip()
                    ),
                    "source_zip_missing": not bool(
                        str(p.get("postcode") or "").strip()
                    )
                })

                found += 1

        meta_name = member + ".meta"

        if meta_name in z.namelist():

            destination = (
                OUT / "source_quality_metadata"
                / archive_name / meta_name
            )

            destination.parent.mkdir(
                parents=True, exist_ok=True
            )

            destination.write_bytes(
                z.read(meta_name)
            )

            metadata_available = True

        else:
            metadata_available = False

    metadata_rows.append({
        "source_archive": archive_name,
        "source_file": member,
        "candidate_records": len(g),
        "retrieved_records": found,
        "metadata_available": metadata_available
    })

    assert_offline()

    print(
        f"Source {len(metadata_rows)}/"
        f"{c['source_file'].nunique()} "
        f"| Retrieved records: {len(quality_rows)}",
        flush=True
    )

# =====================================================
# 3. Link source quality to saved candidates
# =====================================================

quality = pd.DataFrame(quality_rows)

assert not quality.empty

keys = [
    "source_archive",
    "source_file",
    "source_hash",
    "source_id",
    "latitude_key",
    "longitude_key"
]

quality = quality.drop_duplicates()

c["latitude_key"] = pd.to_numeric(
    c["latitude"]
).round(8)

c["longitude_key"] = pd.to_numeric(
    c["longitude"]
).round(8)

enriched = c.merge(
    quality,
    on=keys,
    how="left",
    indicator=True
)

enriched["retrieved"] = (
    enriched["_merge"].eq("both")
)

enriched["accuracy"] = (
    enriched["accuracy"]
    .fillna("")
    .replace("", "Not specified")
)

enriched["assessment_group"] = [
    "previously_accepted"
    if (
        r.participant_id,
        r.address_type,
        *coord_key(r.latitude, r.longitude)
    ) in accepted_keys
    else "candidate_review"
    for r in enriched.itertuples(index=False)
]

# =====================================================
# 4. Aggregate quality evidence
# =====================================================

print("\nSOURCE RECORD RETRIEVAL")
print("=" * 70)

print("Target candidate records:", len(c))
print("Enriched records:", len(enriched))
print(
    "Unretrieved records:",
    int((~enriched["retrieved"]).sum())
)

print("\nOPENADDRESSES ACCURACY FIELD")
print("=" * 70)

distinct = enriched[
    [
        "participant_id",
        "address_type",
        "assessment_group",
        "accuracy"
    ]
].drop_duplicates()

print(
    pd.crosstab(
        distinct["accuracy"],
        distinct["assessment_group"]
    ).to_string()
)

# Preserve the original accuracy values without
# assuming their units or interpretation.

print("\nSOURCE METADATA AVAILABILITY")
print("=" * 70)

metadata = pd.DataFrame(metadata_rows)

print(
    metadata["metadata_available"]
    .value_counts().to_string()
)

# =====================================================
# 5. Review quality by candidate category
# =====================================================

candidate_quality = enriched[
    enriched["assessment_group"].eq("candidate_review")
].merge(
    audit[
        [
            "participant_id",
            "address_type",
            "review_category",
            "review_diameter_m"
        ]
    ],
    on=["participant_id", "address_type"],
    how="left",
    validate="many_to_one"
)

print("\nACCURACY BY REVIEW CATEGORY")
print("=" * 70)

distinct_review = candidate_quality[
    [
        "participant_id",
        "address_type",
        "review_category",
        "accuracy"
    ]
].drop_duplicates()

print(
    pd.crosstab(
        distinct_review["review_category"],
        distinct_review["accuracy"]
    ).to_string()
)

# =====================================================
# 6. Characterize small-separation candidates
# =====================================================

a = audit.copy()

a["review_diameter_m"] = pd.to_numeric(
    a["review_diameter_m"], errors="coerce"
)

potential = a[
    a["review_category"].isin([
        "strict_multiple_coordinates",
        "strict_unique_coordinate",
        "missing_metadata_unique",
        "missing_metadata_multiple"
    ])
    & a["review_diameter_m"].le(5)
]

print("\nHIGH-PRIORITY RECOVERY CANDIDATES")
print("=" * 70)

print("Address records:", len(potential))
print(
    "Participants:",
    potential["participant_id"].nunique()
)

print(
    potential.groupby("review_category").agg(
        addresses=("address_type", "size"),
        participants=("participant_id", "nunique")
    ).to_string()
)

# =====================================================
# 7. Save private outputs
# =====================================================

assert_offline()

enriched.to_csv(
    OUT / "openaddresses_quality_enriched.csv",
    index=False
)

metadata.to_csv(
    OUT / "openaddresses_metadata_audit.csv",
    index=False
)

candidate_quality.to_csv(
    OUT / "candidate_reference_quality.csv",
    index=False
)

potential.to_csv(
    OUT / "high_priority_recovery_candidates.csv",
    index=False
)

assert_offline()

print("\nREFERENCE QUALITY ASSESSMENT COMPLETED")
