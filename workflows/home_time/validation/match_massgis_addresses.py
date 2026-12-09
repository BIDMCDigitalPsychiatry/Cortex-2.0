import os
import ast
import re
import time
import ipaddress
import subprocess
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np
import pyogrio
import pyproj
import usaddress
import us

os.umask(0o077)

# =====================================================
# Reuse verified offline safety and normalization
# =====================================================

source = Path(__file__).with_name("match_nad_addresses.py")
tree = ast.parse(source.read_text())

names = {
    "assert_offline", "clean", "street_key",
    "zip_key", "unit_key", "state_key"
}

nodes = []

for node in tree.body:
    if isinstance(node, ast.FunctionDef):
        if node.name in names:
            nodes.append(node)

    elif isinstance(node, ast.Assign):
        if any(
            isinstance(t, ast.Name)
            and t.id == "ABBREVIATIONS"
            for t in node.targets
        ):
            nodes.append(node)

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(source),
        "exec"
    ),
    globals()
)

assert_offline()

# Prevent PROJ from retrieving remote resources.
pyproj.network.set_network_enabled(False)

ROOT = Path.home() / "Research/degauss_social_media"
NAD = ROOT / "nad_validation"
OUT = ROOT / "massgis_validation"

databases = list(
    (OUT / "public_data").rglob(
        "MassGIS_Statewide_Address_Points.gdb"
    )
)

assert len(databases) == 1

database = databases[0]
layer = "MAD_ADDRESS_POINTS_GC"

def read(p):
    return pd.read_csv(
        p, dtype=str, keep_default_na=False
    )

def text(v):
    return "" if pd.isna(v) else clean(v)

def number_key(v):
    return re.sub(r"\s+", "", text(v))

def postcode(v):
    s = text(v)

    if re.fullmatch(r"\d{4}", s):
        s = s.zfill(5)

    return zip_key(s)

def normalize_unit(v):
    return re.sub(
        r"^(?:APT|APARTMENT|UNIT|STE|SUITE)\s+|^#\s*",
        "",
        text(v)
    ).strip()

# =====================================================
# 1. Load all 227 eligible participants
# =====================================================

addresses = read(ROOT / "participant_addresses.csv")

eligible = read(
    ROOT / "geocoding_input.csv"
)[["participant_id"]].drop_duplicates()

cohort = eligible.merge(
    addresses,
    on="participant_id",
    validate="one_to_one"
)

assert len(cohort) == 227

long = cohort.melt(
    id_vars="participant_id",
    value_vars=["current_address", "home_address"],
    var_name="address_type",
    value_name="reported_address"
)

assert len(long) == 454

# =====================================================
# 2. Parse participant-reported addresses
# =====================================================

queries = []
targets = defaultdict(list)

for qid, row in enumerate(long.itertuples(index=False)):

    q = {
        "query_id": qid,
        "participant_id": row.participant_id,
        "address_type": row.address_type,
        "number": "",
        "street": "",
        "city": "",
        "state": "",
        "zip": "",
        "unit": "",
        "parser_status": "",
        "eligibility": ""
    }

    address = row.reported_address.replace("\n", ", ")

    try:
        parts, kind = usaddress.tag(address)

        q["parser_status"] = kind

        q["number"] = number_key("".join(
            parts.get(k, "")
            for k in [
                "AddressNumberPrefix",
                "AddressNumber",
                "AddressNumberSuffix"
            ]
        ))

        q["street"] = street_key(" ".join(
            parts.get(k, "")
            for k in [
                "StreetNamePreModifier",
                "StreetNamePreDirectional",
                "StreetNamePreType",
                "StreetName",
                "StreetNamePostType",
                "StreetNamePostDirectional",
                "StreetNamePostModifier"
            ]
        ))

        q["city"] = text(parts.get("PlaceName", ""))
        q["state"] = state_key(parts.get("StateName", ""))
        q["zip"] = zip_key(parts.get("ZipCode", ""))
        q["unit"] = normalize_unit(
            parts.get("OccupancyIdentifier", "")
        )

    except usaddress.RepeatedLabelError:

        q["parser_status"] = "repeated_labels"

    # Recover an explicitly written Massachusetts
    # state suffix if the parser missed it.

    if not q["state"]:

        tail = re.search(
            r"\b(?:MA|MASSACHUSETTS)"
            r"(?:[\s,]+\d{5}(?:-\d{4})?)?"
            r"(?:[\s,]+(?:USA|US))?[\s,.]*$",
            address.upper()
        )

        if tail:
            q["state"] = "MA"

    if not q["state"]:

        q["eligibility"] = "unknown_state"

    elif q["state"] != "MA":

        q["eligibility"] = "outside_Massachusetts"

    elif not q["number"] or not q["street"]:

        q["eligibility"] = "incomplete_MA_address"

    elif not q["city"] and not q["zip"]:

        q["eligibility"] = "missing_city_and_ZIP"

    else:

        q["eligibility"] = "eligible"

        targets[
            (q["number"], q["street"])
        ].append(qid)

    queries.append(q)

query_df = pd.DataFrame(queries)

ma = query_df[query_df["state"].eq("MA")]

eligible_ids = set(
    query_df.loc[
        query_df["eligibility"].eq("eligible"),
        "participant_id"
    ]
)

print("\nMASSGIS ELIGIBILITY")
print("=" * 70)

print("Original participants:", len(cohort))
print("Address records:", len(query_df))

print("\nAddress classifications:")
print(
    query_df["eligibility"].value_counts().to_string()
)

print(
    "\nParticipants with at least one Massachusetts address:",
    ma["participant_id"].nunique()
)

print(
    "Participants with searchable Massachusetts addresses:",
    len(eligible_ids)
)

print(
    "Unique house-number and street keys:",
    len(targets)
)

if not targets:
    raise SystemExit("No eligible Massachusetts addresses.")

assert_offline()

# =====================================================
# 3. Scan the current MassGIS layer
# =====================================================

columns = [
    "CENTROID_ID",
    "FULL_NUMBER_STANDARDIZED",
    "STREET_NAME",
    "UNIT",
    "UNIT_TYPE",
    "MASTER_ADDRESS_ID",
    "REL_LOC",
    "SITE_ID",
    "COMMUNITY_NAME",
    "GEOGRAPHIC_TOWN",
    "STATE",
    "POSTCODE",
    "PC_NAME",
    "POINT_TYPE"
]

info = pyogrio.read_info(database, layer=layer)

total_features = info["features"]

transformer = pyproj.Transformer.from_crs(
    info["crs"],
    "EPSG:4326",
    always_xy=True
)

target_numbers = {
    key[0] for key in targets
}

candidates = defaultdict(list)

chunk_size = 250_000
started = time.time()

print("\nSTARTING OFFLINE MASSGIS SCAN", flush=True)

for offset in range(0, total_features, chunk_size):

    g = pyogrio.read_dataframe(
        database,
        layer=layer,
        columns=columns,
        skip_features=offset,
        max_features=chunk_size
    )

    numbers = (
        g["FULL_NUMBER_STANDARDIZED"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
        .str.replace(r"[.,']", "", regex=True)
    )

    subset = g[numbers.isin(target_numbers)]

    for r in subset.itertuples(index=False):

        key = (
            number_key(r.FULL_NUMBER_STANDARDIZED),
            street_key(text(r.STREET_NAME))
        )

        if key not in targets:
            continue

        if r.geometry is None or r.geometry.is_empty:
            continue

        longitude, latitude = transformer.transform(
            r.geometry.x,
            r.geometry.y
        )

        if not (
            np.isfinite(latitude)
            and np.isfinite(longitude)
            and -90 <= latitude <= 90
            and -180 <= longitude <= 180
        ):
            continue

        cities = {
            text(r.COMMUNITY_NAME),
            text(r.GEOGRAPHIC_TOWN),
            text(r.PC_NAME)
        } - {""}

        z = postcode(r.POSTCODE)

        for qid in targets[key]:

            q = queries[qid]

            candidates[qid].append({
                "query_id": qid,
                "participant_id": q["participant_id"],
                "address_type": q["address_type"],
                "latitude": latitude,
                "longitude": longitude,
                "candidate_unit": normalize_unit(r.UNIT),
                "reported_unit": q["unit"],
                "reported_zip": q["zip"],
                "candidate_zip": z,
                "city_agreement": bool(
                    q["city"] and q["city"] in cities
                ),
                "zip_agreement": bool(
                    q["zip"] and q["zip"] == z
                ),
                "centroid_id": text(r.CENTROID_ID),
                "master_address_id": text(r.MASTER_ADDRESS_ID),
                "point_type": text(r.POINT_TYPE),
                "relative_location": text(r.REL_LOC),
                "site_id": text(r.SITE_ID)
            })

    assert_offline()

    print(
        f"Scanned {offset+len(g):,}/{total_features:,}"
        f" | Queries with candidates: {len(candidates)}"
        f" | {(time.time()-started)/60:.1f} min",
        flush=True
    )

# =====================================================
# 4. Resolve matches without using GPS coordinates
# =====================================================

results = []
candidate_rows = []

for q in queries:

    qid = q["query_id"]

    row = {
        "query_id": qid,
        "participant_id": q["participant_id"],
        "address_type": q["address_type"],
        "eligibility": q["eligibility"],
        "match_status": q["eligibility"],
        "candidate_count": 0,
        "unique_coordinates": 0,
        "match_method": "",
        "latitude": np.nan,
        "longitude": np.nan,
        "point_type": "",
        "relative_location": "",
        "centroid_id": ""
    }

    if q["eligibility"] != "eligible":
        results.append(row)
        continue

    records = candidates.get(qid, [])

    candidate_rows.extend(records)

    row["candidate_count"] = len(records)

    if not records:

        row["match_status"] = "number_street_not_found"
        results.append(row)
        continue

    c = pd.DataFrame(records)

    # Require agreement on both city and ZIP when
    # both are supplied in the reported address.

    if q["city"] and q["zip"]:

        valid = c[
            c["city_agreement"]
            & c["zip_agreement"]
        ]

        method = "city_and_ZIP"

    elif q["city"]:

        valid = c[c["city_agreement"]]
        method = "city_missing_ZIP"

    else:

        valid = c[c["zip_agreement"]]
        method = "ZIP_missing_city"

    if valid.empty:

        if c["city_agreement"].any():

            row["match_status"] = "ZIP_conflict_review"

        elif c["zip_agreement"].any():

            row["match_status"] = "city_conflict_review"

        else:

            row["match_status"] = "locality_not_matched"

        results.append(row)
        continue

    row["match_method"] = method

    # Prefer exact apartment/unit when supplied.
    # Otherwise allow an explicitly unit-free
    # building/address record.

    building = valid[
        valid["candidate_unit"].eq("")
    ]

    if q["unit"]:

        exact_unit = valid[
            valid["candidate_unit"].eq(q["unit"])
        ]

        if not exact_unit.empty:

            valid = exact_unit
            status = "unit_match"

        elif not building.empty:

            valid = building
            status = "building_match"

        else:

            row["match_status"] = "unit_review"
            results.append(row)
            continue

    else:

        if not building.empty:
            valid = building

        status = "address_match"

    coords = valid[
        ["latitude", "longitude"]
    ].drop_duplicates()

    row["unique_coordinates"] = len(coords)

    if len(coords) != 1:

        row["match_status"] = "ambiguous_coordinates"
        results.append(row)
        continue

    row["match_status"] = status

    row["latitude"] = coords["latitude"].iloc[0]
    row["longitude"] = coords["longitude"].iloc[0]

    for field in [
        "point_type",
        "relative_location",
        "centroid_id"
    ]:

        row[field] = "|".join(sorted({
            str(v) for v in valid[field]
            if str(v).strip()
        }))

    results.append(row)

results = pd.DataFrame(results)

accepted = {
    "address_match",
    "unit_match",
    "building_match"
}

results["matched"] = results[
    "match_status"
].isin(accepted)

matched = results[results["matched"]]

massgis_ids = set(matched["participant_id"])

# =====================================================
# 5. Compare coverage with NAD and DeGAUSS
# =====================================================

nad = read(
    NAD / "nad_address_matches_n227_recovered.csv"
)

nad_ids = set(
    nad.loc[
        nad["match_status"].isin(accepted),
        "participant_id"
    ]
)

degauss = read(
    ROOT / "reference_home_coordinates.csv"
)

dg_ids = set(degauss["participant_id"])

all_ids = set(cohort["participant_id"])

nad_ids &= all_ids
dg_ids &= all_ids

ma_ids = set(ma["participant_id"])

print("\nMASSGIS MATCHING RESULTS")
print("=" * 70)

print("\nAddress status:")
print(pd.crosstab(
    results["match_status"],
    results["address_type"]
).to_string())

print("\nSuccessful address records:", len(matched))

print("\nSuccessful matching methods:")
print(
    matched["match_method"].value_counts().to_string()
)

print("\nPoint types:")
print(
    matched["point_type"].value_counts().to_string()
)

print("\nRelative location types:")
print(
    matched["relative_location"].value_counts().to_string()
)

print("\nMASSACHUSETTS PARTICIPANT COVERAGE")
print("=" * 70)

print("Participants with MA addresses:", len(ma_ids))
print("Searchable MA participants:", len(eligible_ids))
print("MassGIS matched:", len(massgis_ids))

if ma_ids:
    print(
        "MassGIS coverage:",
        round(100*len(massgis_ids)/len(ma_ids), 2),
        "%"
    )

print("NAD matched among MA participants:",
      len(nad_ids & ma_ids))

print("DeGAUSS matched among MA participants:",
      len(dg_ids & ma_ids))

print("\nADDITIONAL REFERENCE COVERAGE")
print("=" * 70)

print("Original NAD participants:", len(nad_ids))
print("MassGIS participants:", len(massgis_ids))
print("Matched by both:", len(nad_ids & massgis_ids))
print("MassGIS only:", len(massgis_ids-nad_ids))

combined = nad_ids | massgis_ids

print(
    "NAD + MassGIS:",
    len(combined), "/ 227"
)

print(
    "Combined address-point coverage:",
    round(100*len(combined)/227, 2),
    "%"
)

print(
    "Recovered beyond both NAD and DeGAUSS:",
    len(massgis_ids - nad_ids - dg_ids)
)

# =====================================================
# 6. Coverage by original geographical discrepancy
# =====================================================

validation = read(
    ROOT / "validation_50m/address_agreement/"
    "participant_validation_cohorts.csv"
)

p = validation[
    validation["validation_cohort"].isin([
        "concordant_range",
        "dual_reference_range"
    ])
].copy()

p["original_distance_m"] = np.where(
    p["validation_cohort"].eq("concordant_range"),
    pd.to_numeric(
        p["home_error_m"], errors="coerce"
    ),
    pd.to_numeric(
        p["nearest_reference_error_m"],
        errors="coerce"
    )
)

p["massachusetts"] = p["participant_id"].isin(ma_ids)
p["NAD"] = p["participant_id"].isin(nad_ids)
p["MassGIS"] = p["participant_id"].isin(massgis_ids)

p["combined"] = p["participant_id"].isin(combined)

p["distance_group"] = pd.cut(
    p["original_distance_m"],
    bins=[0, 50, 100, 200, 500, np.inf],
    labels=[
        "0-50 m", "50-100 m",
        "100-200 m", "200-500 m", ">500 m"
    ],
    include_lowest=True
)

coverage = p.groupby(
    "distance_group",
    observed=True
).agg(
    participants=("participant_id", "size"),
    Massachusetts=("massachusetts", "sum"),
    NAD=("NAD", "sum"),
    MassGIS=("MassGIS", "sum"),
    combined=("combined", "sum")
)

print("\nCOVERAGE BY ORIGINAL GEOGRAPHICAL DISTANCE")
print("=" * 70)

print(coverage.to_string())

# =====================================================
# 7. Save private outputs
# =====================================================

assert_offline()

results.to_csv(
    OUT / "massgis_address_matches_n227.csv",
    index=False
)

pd.DataFrame(candidate_rows).to_csv(
    OUT / "massgis_address_candidates_n227.csv",
    index=False
)

coverage.to_csv(
    OUT / "massgis_coverage_by_distance.csv"
)

assert_offline()

print("\nMASSGIS MATCHING COMPLETED")
print("Results saved locally in:", OUT)
