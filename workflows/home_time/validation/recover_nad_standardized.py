import os
import ast
import re
import time
import ipaddress
import subprocess
from pathlib import Path
from collections import defaultdict, Counter

import pandas as pd
import numpy as np
import usaddress
import us

os.umask(0o077)

# =====================================================
# Reuse existing offline and normalization functions
# =====================================================

source = Path(__file__).with_name("match_nad_addresses.py")
tree = ast.parse(source.read_text())

names = {
    "assert_offline", "clean", "street_key",
    "zip_key", "state_key", "unit_key"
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

ROOT = Path.home() / "Research/degauss_social_media"
NAD = ROOT / "nad_validation"
OUT = NAD / "standardized_recovery"

OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

original = read(
    NAD / "nad_address_matches_n227_recovered.csv"
)

addresses = read(
    ROOT / "participant_addresses.csv"
)

accepted = {
    "address_match",
    "building_match",
    "unit_match"
}

assert len(original) == 454
assert original["participant_id"].nunique() == 227

# Read only DeGAUSS textual information.
# Coordinates are deliberately excluded.

text_columns = [
    "participant_id",
    "address",
    "matched_street",
    "matched_city",
    "matched_state",
    "matched_zip",
    "score",
    "precision"
]

dg = pd.concat([
    pd.read_csv(
        ROOT /
        "geocoding_input_geocoder_3.2.0_score_threshold_0.5.csv",
        usecols=text_columns,
        dtype=str,
        keep_default_na=False
    ),
    pd.read_csv(
        ROOT /
        "alternative_addresses_geocoder_3.2.0_score_threshold_0.5.csv",
        usecols=text_columns,
        dtype=str,
        keep_default_na=False
    )
], ignore_index=True)

dg = dg[
    pd.to_numeric(
        dg["score"], errors="coerce"
    ).ge(.5)
].copy()

# =====================================================
# 1. Address normalization
# =====================================================

ABBREVIATIONS.update({
    "HIGHWY": "HWY",
    "HIWAY": "HWY",
    "AV": "AVE",
    "AVEN": "AVE",
    "BOUL": "BLVD",
    "STR": "ST",
    "STRT": "ST",
    "DRIV": "DR",
    "CIRC": "CIR",
    "CENTRE": "CTR",
    "CENTER": "CTR",
    "CROSSING": "XING",
    "JUNCTION": "JCT",
    "EXPRESSWAY": "EXPY",
    "EXTENSION": "EXT",
    "GARDENS": "GDNS",
    "HEIGHTS": "HTS",
    "HILLS": "HLS",
    "MOUNT": "MT",
    "MOUNTAIN": "MTN",
    "RIDGE": "RDG",
    "VALLEY": "VLY",
    "VILLAGE": "VLG",
    "WALK": "WALK",
    "ALLEY": "ALY"
})

def address_key(s):
    return re.sub(
        r"\s+", " ",
        re.sub(r"[.,]", "", str(s).upper())
    ).strip()

def normalize_number(s):
    return re.sub(r"\s+", "", clean(s))

def normalize_street(s):
    return street_key(s)

def normalize_zip(s):

    s = str(s).strip()

    if re.fullmatch(r"\d{4}", s):
        s = s.zfill(5)

    return zip_key(s)

def normalize_unit(s):
    return re.sub(
        r"^(?:APT|APARTMENT|UNIT|STE|SUITE)\s+|^#\s*",
        "",
        clean(s)
    ).strip()

def original_components(address):

    number = ""
    unit = ""

    try:
        parts, kind = usaddress.tag(
            address.replace("\n", ", ")
        )

        if kind == "PO Box":
            return "", ""

        number = normalize_number("".join(
            parts.get(k, "")
            for k in [
                "AddressNumberPrefix",
                "AddressNumber",
                "AddressNumberSuffix"
            ]
        ))

        unit = normalize_unit(
            parts.get("OccupancyIdentifier", "")
        )

    except usaddress.RepeatedLabelError:
        pass

    # Conservative recovery of an explicitly
    # written leading house number.

    if not number:

        m = re.match(
            r"^\s*(\d+(?:-\d+)?[A-Z]?)\s+",
            address.upper()
        )

        if m:
            number = normalize_number(m.group(1))

    return number, unit


def standardized_street(value, original_number):

    s = clean(value)

    if not s:
        return None

    # DeGAUSS matched_street may contain a full
    # numbered address or just the street name.

    m = re.match(
        r"^(\d+(?:-\d+)?[A-Z]?)\s+(.+)$",
        s
    )

    if m:

        candidate_number = normalize_number(m.group(1))

        if candidate_number == original_number:
            s = m.group(2)

        elif candidate_number.isdigit():
            # Do not silently substitute another
            # house number.
            return None

    return normalize_street(s)


# =====================================================
# 2. Link standardized text to the identical
#    participant-reported address
# =====================================================

long = addresses.melt(
    id_vars="participant_id",
    value_vars=["current_address", "home_address"],
    var_name="address_type",
    value_name="reported_address"
)

pending = original[
    ~original["match_status"].isin(accepted)
].copy()

pending = pending.merge(
    long,
    on=["participant_id", "address_type"],
    validate="one_to_one"
)

pending["address_key"] = (
    pending["reported_address"].map(address_key)
)

dg["address_key"] = dg["address"].map(address_key)

linked = pending.merge(
    dg,
    on=["participant_id", "address_key"],
    how="left"
)

queries = {}
preparation = Counter()

for qid, g in linked.groupby("query_id"):

    first = g.iloc[0]

    number, unit = original_components(
        first["reported_address"]
    )

    if not number:

        preparation["original_number_unresolved"] += 1
        continue

    alternatives = set()

    for r in g.itertuples(index=False):

        if pd.isna(r.matched_street):
            continue

        street = standardized_street(
            r.matched_street, number
        )

        state = state_key(r.matched_state)
        city = clean(r.matched_city)
        zipcode = normalize_zip(r.matched_zip)

        if not all([number, street, state, city]):
            continue

        alternatives.add(
            (state, zipcode, city, number, street)
        )

    if not alternatives:

        preparation["no_usable_standardized_address"] += 1
        continue

    if len(alternatives) != 1:

        preparation["conflicting_standardized_addresses"] += 1
        continue

    state, zipcode, city, number, street = next(
        iter(alternatives)
    )

    queries[str(qid)] = {
        "query_id": str(qid),
        "participant_id": first["participant_id"],
        "address_type": first["address_type"],
        "number": number,
        "street": street,
        "state": state,
        "city": city,
        "zip": zipcode,
        "unit": unit
    }

    preparation["searchable"] += 1

print("\nSTANDARDIZED QUERY PREPARATION")
print("=" * 70)

print("Unmatched address records:", len(pending))

for key, count in preparation.items():
    print(key, count)

print(
    "Searchable participants:",
    len({q["participant_id"] for q in queries.values()})
)

if not queries:
    raise SystemExit("No eligible standardized queries.")

# =====================================================
# 3. Search NAD once
# =====================================================

targets = defaultdict(list)

for qid, q in queries.items():

    targets[
        (q["state"], q["number"], q["street"])
    ].append(qid)

target_number_keys = {
    state + "|" + number
    for state, number, street in targets
}

target_states = {
    q["state"] for q in queries.values()
}

cols = [
    "AddNo_Full",
    "StNam_Full",
    "State",
    "Zip_Code",
    "Post_City",
    "Inc_Muni",
    "Census_Plc",
    "Unit",
    "Latitude",
    "Longitude",
    "Placement",
    "AddrPoint",
    "Addr_Type",
    "NAD_Source",
    "AddAuth"
]

command = [
    "7zz", "x", "-so",
    str(NAD / "public_data/NAD_r24.zip"),
    "TXT/NAD_r24.txt"
]

candidates = defaultdict(list)
total = 0
started = time.time()

assert_offline()

print("\nSTARTING STANDARDIZED NAD SEARCH", flush=True)

with subprocess.Popen(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL
) as proc:

    reader = pd.read_csv(
        proc.stdout,
        usecols=cols,
        dtype=str,
        keep_default_na=False,
        chunksize=250_000,
        encoding="utf-8-sig"
    )

    for i, chunk in enumerate(reader, 1):

        total += len(chunk)

        state = (
            chunk["State"].str.strip().str.upper()
        )

        number = (
            chunk["AddNo_Full"]
            .str.upper()
            .str.replace(r"\s+", "", regex=True)
            .str.replace(r"[.,']", "", regex=True)
        )

        subset = chunk[
            state.isin(target_states)
            & (state + "|" + number).isin(
                target_number_keys
            )
        ]

        for r in subset.itertuples(index=False):

            key = (
                clean(r.State),
                normalize_number(r.AddNo_Full),
                normalize_street(r.StNam_Full)
            )

            if key not in targets:
                continue

            try:
                lat = float(r.Latitude)
                lon = float(r.Longitude)
            except ValueError:
                continue

            if not (
                np.isfinite(lat)
                and np.isfinite(lon)
                and -90 <= lat <= 90
                and -180 <= lon <= 180
                and (lat != 0 or lon != 0)
            ):
                continue

            cities = {
                clean(r.Post_City),
                clean(r.Inc_Muni),
                clean(r.Census_Plc)
            } - {""}

            zipcode = normalize_zip(r.Zip_Code)

            for qid in targets[key]:

                q = queries[qid]

                candidates[qid].append({
                    "query_id": qid,
                    "latitude": lat,
                    "longitude": lon,
                    "unit": normalize_unit(r.Unit),
                    "city_agreement": q["city"] in cities,
                    "candidate_zip": zipcode,
                    "zip_agreement": bool(
                        q["zip"] and q["zip"] == zipcode
                    ),
                    "placement": r.Placement,
                    "address_point": r.AddrPoint,
                    "nad_address_type": r.Addr_Type,
                    "nad_source": r.NAD_Source,
                    "address_authority": r.AddAuth
                })

        if i % 20 == 0:

            assert_offline()

            print(
                f"Scanned {total:,} records | "
                f"Queries with candidates: {len(candidates)} | "
                f"{(time.time()-started)/60:.1f} min",
                flush=True
            )

    proc.stdout.close()

    if proc.wait() != 0:
        raise RuntimeError("NAD archive scan failed.")

assert_offline()

# =====================================================
# 4. Resolve candidates conservatively
# =====================================================

audit_rows = []
recoveries = []
candidate_rows = []

for qid, q in queries.items():

    row = {
        "query_id": qid,
        "participant_id": q["participant_id"],
        "address_type": q["address_type"],
        "resolution": "",
        "candidate_count": 0
    }

    records = candidates.get(qid, [])

    row["candidate_count"] = len(records)
    candidate_rows.extend(records)

    if not records:

        row["resolution"] = "number_street_not_found"
        audit_rows.append(row)
        continue

    c = pd.DataFrame(records)

    city = c[c["city_agreement"]]

    if city.empty:

        row["resolution"] = "city_not_matched"
        audit_rows.append(row)
        continue

    if q["zip"]:

        eligible = city[city["zip_agreement"]]

        if eligible.empty:

            row["resolution"] = "ZIP_conflict_review"
            audit_rows.append(row)
            continue

        method = "standardized_city_ZIP"

    else:

        eligible = city
        method = "standardized_city_missing_ZIP"

    building = eligible[eligible["unit"].eq("")]

    if q["unit"]:

        exact_unit = eligible[
            eligible["unit"].eq(q["unit"])
        ]

        if not exact_unit.empty:

            eligible = exact_unit
            status = "unit_match"

        elif not building.empty:

            eligible = building
            status = "building_match"

        else:

            row["resolution"] = "unit_review"
            audit_rows.append(row)
            continue

    else:

        if not building.empty:
            eligible = building

        status = "address_match"

    coords = eligible[
        ["latitude", "longitude"]
    ].drop_duplicates()

    row["unique_coordinates"] = len(coords)

    if len(coords) != 1:

        row["resolution"] = "ambiguous_coordinates"
        audit_rows.append(row)
        continue

    row["resolution"] = "recovered"
    audit_rows.append(row)

    c = eligible.iloc[0]

    recovery = {
        "query_id": qid,
        "match_status": status,
        "latitude": float(c["latitude"]),
        "longitude": float(c["longitude"]),
        "unit": c["unit"],
        "candidate_count": len(eligible),
        "recovery_method": method
    }

    for field in [
        "placement",
        "address_point",
        "nad_address_type",
        "nad_source",
        "address_authority"
    ]:

        recovery[field] = "|".join(sorted({
            str(v) for v in eligible[field]
            if str(v).strip()
        }))

    recoveries.append(recovery)

# =====================================================
# 5. Preserve existing matches and add recoveries
# =====================================================

updated = original.copy()

for col in ["latitude", "longitude"]:

    updated[col] = pd.to_numeric(
        updated[col], errors="coerce"
    ).astype("float64")

updated["candidate_count"] = pd.to_numeric(
    updated["candidate_count"], errors="coerce"
).fillna(0).astype("int64")

if "recovery_method" not in updated:
    updated["recovery_method"] = "original_matching"

for record in recoveries:

    mask = (
        updated["query_id"].eq(record["query_id"])
        & ~updated["match_status"].isin(accepted)
    )

    assert mask.sum() == 1

    for key, value in record.items():

        if key != "query_id":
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

audit = pd.DataFrame(audit_rows)

print("\nSTANDARDIZED RECOVERY RESULTS")
print("=" * 70)

print(audit["resolution"].value_counts().to_string())

print("\nRecovered address records:", len(recoveries))
print("Original participants matched:", len(old_ids))
print("Additional participants:", len(new_ids-old_ids))
print("Total participants matched:", len(new_ids), "/ 227")

print(
    "Updated coverage:",
    round(100*len(new_ids)/227, 2),
    "%"
)

print("Still unmatched:", 227-len(new_ids))

# =====================================================
# 6. Coverage among original discrepancy groups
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

p["distance"] = np.where(
    p["validation_cohort"].eq("concordant_range"),
    pd.to_numeric(p["home_error_m"], errors="coerce"),
    pd.to_numeric(
        p["nearest_reference_error_m"],
        errors="coerce"
    )
)

p["before"] = p["participant_id"].isin(old_ids)
p["after"] = p["participant_id"].isin(new_ids)

p["distance_group"] = pd.cut(
    p["distance"],
    bins=[0, 50, 100, 200, 500, np.inf],
    labels=[
        "0-50 m", "50-100 m", "100-200 m",
        "200-500 m", ">500 m"
    ],
    include_lowest=True
)

coverage = p.groupby(
    "distance_group",
    observed=True
).agg(
    participants=("participant_id", "size"),
    before=("before", "sum"),
    after=("after", "sum")
)

print("\nCOVERAGE BY ORIGINAL DISTANCE")
print("=" * 70)

print(coverage.to_string())

assert_offline()

audit.to_csv(
    OUT / "standardized_recovery_audit.csv",
    index=False
)

pd.DataFrame(candidate_rows).to_csv(
    OUT / "standardized_candidates.csv",
    index=False
)

updated.to_csv(
    NAD / "nad_address_matches_n227_standardized.csv",
    index=False
)

coverage.to_csv(
    OUT / "coverage_by_distance.csv"
)

assert_offline()

print("\nSTANDARDIZED RECOVERY COMPLETED")
