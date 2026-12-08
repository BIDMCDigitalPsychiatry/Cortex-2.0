import os
import ast
import re
import time
import ipaddress
import subprocess
from pathlib import Path
from collections import Counter, defaultdict

import pandas as pd
import numpy as np
import usaddress
import us

os.umask(0o077)

# Reuse the verified offline safety and address
# normalization functions from the existing script.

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

ROOT = Path.home() / "Research/degauss_social_media"
NAD = ROOT / "nad_validation"
OUT = NAD / "matching_audit_n227"

OUT.mkdir(parents=True, exist_ok=True)

def read(p):
    return pd.read_csv(
        p,
        dtype={"participant_id": str},
        keep_default_na=False
    )

addresses = read(ROOT / "participant_addresses.csv")

matches = read(
    NAD / "nad_address_matches_n227.csv"
)

original = read(
    ROOT / "reference_home_coordinates.csv"
)

long = addresses.melt(
    id_vars="participant_id",
    value_vars=["current_address", "home_address"],
    var_name="address_type",
    value_name="reported_address"
)

d = matches.merge(
    long,
    on=["participant_id", "address_type"],
    validate="one_to_one"
)

assert len(d) == 454
assert d["participant_id"].nunique() == 227

accepted = {
    "address_match",
    "unit_match",
    "building_match"
}

d["matched"] = d["match_status"].isin(accepted)

# =====================================================
# 1. Diagnose address parsing
# =====================================================

def relaxed_street(s):

    s = street_key(s)

    s = re.sub(
        r"\b(\d+)(ST|ND|RD|TH)\b",
        r"\1", s
    )

    return re.sub(r"[^A-Z0-9]", "", s)


def parse_components(address):

    result = {
        "number": "",
        "street": "",
        "city": "",
        "state": "",
        "zip": "",
        "unit": "",
        "parser_status": "",
        "missing_components": "",
        "zip_recovered": False,
        "state_recovered": False
    }

    if not address.strip():
        result["parser_status"] = "empty_address"
        return result

    try:
        parts, kind = usaddress.tag(
            address.replace("\n", ", ")
        )

    except usaddress.RepeatedLabelError:
        result["parser_status"] = "repeated_labels"
        return result

    result["parser_status"] = kind

    result["number"] = clean("".join(
        parts.get(k, "")
        for k in [
            "AddressNumberPrefix",
            "AddressNumber",
            "AddressNumberSuffix"
        ]
    ))

    result["street"] = street_key(" ".join(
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

    result["city"] = clean(
        parts.get("PlaceName", "")
    )

    result["state"] = state_key(
        parts.get("StateName", "")
    )

    result["zip"] = zip_key(
        parts.get("ZipCode", "")
    )

    result["unit"] = unit_key(
        parts.get("OccupancyIdentifier", "")
    )

    result["missing_components"] = "|".join(
        k for k in ["number", "street", "state", "zip"]
        if not result[k]
    )

    # Diagnostic recovery from an explicit state/ZIP
    # suffix in the original reported address.

    tail = re.search(
        r"\b([A-Z]{2})[\s,]+"
        r"(\d{5})(?:-\d{4})?"
        r"(?:[\s,]+(?:USA|US|UNITED STATES))?\s*$",
        address.upper()
    )

    if tail:

        state = state_key(tail.group(1))

        if not result["state"] and state:
            result["state"] = state
            result["state_recovered"] = True

        if not result["zip"]:
            result["zip"] = tail.group(2)
            result["zip_recovered"] = True

    return result


parsed = pd.DataFrame([
    parse_components(a)
    for a in d["reported_address"]
])

d = pd.concat(
    [d.reset_index(drop=True), parsed],
    axis=1
)

d["relaxed_street"] = d["street"].map(
    relaxed_street
)

d["relaxed_number"] = (
    d["number"].str.replace(
        r"\s+", "", regex=True
    )
)

failed = d[d["match_status"].eq("unparsed")]

print("\nPARSING FAILURE AUDIT")
print("=" * 75)

print("Unparsed address records:", len(failed))

print("\nParser classifications:")
print(failed["parser_status"].value_counts().to_string())

print("\nOriginally missing components:")
print(
    failed["missing_components"]
    .replace("", "none")
    .value_counts()
    .to_string()
)

print("\nComponents still missing after suffix recovery:")

for col in ["number", "street", "city", "state", "zip"]:
    print(col, int(failed[col].eq("").sum()))

print("\nZIP recovered from original text:",
      int(failed["zip_recovered"].sum()))

print("State recovered from original text:",
      int(failed["state_recovered"].sum()))

# =====================================================
# 2. Construct diagnostic search keys
# =====================================================

queries = {
    int(r.query_id): r
    for r in d.itertuples(index=False)
}

by_number = defaultdict(list)
by_street_zip = defaultdict(list)

target_states = set()
target_zips = set()

for qid, r in queries.items():

    if r.state:
        target_states.add(r.state)

    if r.state and r.zip:
        target_zips.add((r.state, r.zip))

    if r.state and r.relaxed_number and r.relaxed_street:

        by_number[
            (r.state, r.relaxed_number)
        ].append(qid)

    if r.state and r.zip and r.relaxed_street:

        by_street_zip[
            (r.state, r.zip, r.relaxed_street)
        ].append(qid)

number_keys = {
    state + "|" + number
    for state, number in by_number
}

zip_keys = {
    state + "|" + zipcode
    for state, zipcode in target_zips
}

state_counts = Counter()
zip_counts = Counter()
evidence = defaultdict(Counter)
recovery_candidates = []

# =====================================================
# 3. Scan NAD for coverage and alternative text matches
# =====================================================

cols = [
    "AddNo_Full",
    "StNam_Full",
    "State",
    "Zip_Code",
    "Post_City",
    "Inc_Muni",
    "Census_Plc",
    "Unit",
    "Placement",
    "Latitude",
    "Longitude",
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

total = 0
started = time.time()

print("\nSTARTING FULL NAD COVERAGE AUDIT", flush=True)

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

        chunk["State"] = (
            chunk["State"].str.strip().str.upper()
        )

        chunk = chunk[
            chunk["State"].isin(target_states)
        ].copy()

        state_counts.update(
            chunk["State"].value_counts().to_dict()
        )

        chunk["_zip"] = (
            chunk["Zip_Code"].str.strip().str[:5]
        )

        chunk["_number"] = (
            chunk["AddNo_Full"]
            .str.upper()
            .str.replace(r"\s+", "", regex=True)
        )

        area = chunk["State"] + "|" + chunk["_zip"]

        zip_subset = chunk[area.isin(zip_keys)]

        for key, count in zip_subset.groupby(
            ["State", "_zip"]
        ).size().items():
            zip_counts[key] += int(count)

        number_mask = (
            chunk["State"] + "|" + chunk["_number"]
        ).isin(number_keys)

        subset = chunk[
            number_mask | area.isin(zip_keys)
        ]

        for r in subset.itertuples(index=False):

            state = r.State
            zipcode = zip_key(r.Zip_Code)
            number = re.sub(
                r"\s+", "", clean(r.AddNo_Full)
            )
            street = relaxed_street(r.StNam_Full)

            cities = {
                clean(r.Post_City),
                clean(r.Inc_Muni),
                clean(r.Census_Plc)
            }

            for qid in by_street_zip.get(
                (state, zipcode, street), []
            ):

                evidence[qid]["street_in_zip"] += 1

                if number == queries[qid].relaxed_number:

                    evidence[qid][
                        "number_street_in_zip"
                    ] += 1

            for qid in by_number.get(
                (state, number), []
            ):

                q = queries[qid]
                e = evidence[qid]

                same_zip = bool(
                    q.zip and q.zip == zipcode
                )

                same_city = bool(
                    q.city and q.city in cities
                )

                if same_zip:
                    e["number_in_zip"] += 1

                if street != q.relaxed_street:
                    continue

                if not q.matched and same_city:

                    recovery_candidates.append({
                        "query_id": qid,
                        "participant_id": q.participant_id,
                        "address_type": q.address_type,
                        "original_status": q.match_status,
                        "reported_zip_missing": not bool(q.zip),
                        "same_zip": same_zip,
                        "reported_zip": q.zip,
                        "candidate_zip": zipcode,
                        "reported_city": q.city,
                        "candidate_postal_city": clean(r.Post_City),
                        "candidate_municipality": clean(r.Inc_Muni),
                        "candidate_census_place": clean(r.Census_Plc),
                        "exact_street": (
                            street_key(r.StNam_Full) == q.street
                        ),
                        "exact_number": (
                            clean(r.AddNo_Full) == q.number
                        ),
                        "requested_unit": q.unit,
                        "candidate_unit": unit_key(r.Unit),
                        "latitude": r.Latitude,
                        "longitude": r.Longitude,
                        "placement": r.Placement,
                        "address_point": r.AddrPoint,
                        "address_type_nad": r.Addr_Type,
                        "nad_source": r.NAD_Source,
                        "address_authority": r.AddAuth
                    })

                e["number_street_in_state"] += 1

                if same_city:
                    e["number_street_city"] += 1

                if same_zip:

                    e["relaxed_match"] += 1

                    if street_key(r.StNam_Full) == q.street:

                        e["exact_match"] += 1

                        if q.city:

                            e["city_checked"] += 1

                            if clean(r.Post_City) == q.city:
                                e["postal_city_match"] += 1

                            if same_city:
                                e["any_city_match"] += 1

                elif q.zip:

                    e["different_zip"] += 1

                    if same_city:

                        e["different_zip_same_city"] += 1

        if i % 20 == 0:

            assert_offline()

            print(
                f"Scanned {total:,} records | "
                f"{(time.time()-started)/60:.1f} min",
                flush=True
            )

    proc.stdout.close()

    if proc.wait() != 0:
        raise RuntimeError("NAD archive scan failed.")

assert_offline()

# =====================================================
# 4. Classify matching failures
# =====================================================

rows = []

for r in d.itertuples(index=False):

    e = evidence[int(r.query_id)]

    state_n = state_counts[r.state]
    zip_n = zip_counts[(r.state, r.zip)]

    if r.matched:

        reason = "matched"

    elif r.match_status == "ambiguous":

        reason = "ambiguous_coordinates"

    elif r.match_status == "unit_unmatched":

        reason = "apartment_unit_mismatch"

    elif e["exact_match"]:

        reason = "exact_candidate_requires_review"

    elif e["relaxed_match"]:

        reason = "potential_street_formatting_difference"

    elif e["different_zip_same_city"]:

        reason = "potential_ZIP_difference_same_city"

    elif (
        not r.zip
        and e["number_street_city"]
    ):

        reason = "missing_ZIP_candidate_in_same_city"

    elif (
        not r.number
        or not r.street
        or not r.state
        or not r.zip
    ):

        reason = "incomplete_or_unparsed_address"

    elif state_n == 0:

        reason = "no_NAD_records_for_state"

    elif zip_n == 0:

        reason = "no_NAD_records_for_ZIP"

    elif e["different_zip"]:

        reason = "number_street_found_in_other_ZIP"

    elif e["street_in_zip"]:

        reason = "street_found_house_number_missing"

    elif e["number_in_zip"]:

        reason = "house_number_found_street_not_matched"

    else:

        reason = "no_matching_number_or_street_in_ZIP"

    rows.append({
        "query_id": r.query_id,
        "participant_id": r.participant_id,
        "address_type": r.address_type,
        "match_status": r.match_status,
        "matched": r.matched,
        "parser_status": r.parser_status,
        "missing_components": r.missing_components,
        "state_available": bool(r.state),
        "zip_available": bool(r.zip),
        "state_has_NAD_records": state_n > 0,
        "zip_has_NAD_records": zip_n > 0,
        "reason": reason,
        **dict(e)
    })

audit = pd.DataFrame(rows).fillna(0)

excluded = audit[~audit["matched"]]

print("\nNAD RECORDS SCANNED:", f"{total:,}")

print("\nADDRESS-LEVEL EXCLUSION REASONS")
print("=" * 75)

print(excluded["reason"].value_counts().to_string())

print("\nREASONS BY ADDRESS TYPE")

print(pd.crosstab(
    excluded["reason"],
    excluded["address_type"]
).to_string())

# =====================================================
# 5. Diagnose participants without any matched address
# =====================================================

participant_status = (
    audit.groupby("participant_id")["matched"]
    .any()
)

unmatched_ids = set(
    participant_status[
        ~participant_status
    ].index
)

missing = audit[
    audit["participant_id"].isin(unmatched_ids)
]

print("\nPARTICIPANTS WITHOUT ANY NAD MATCH")
print("=" * 75)

print("Participants:", len(unmatched_ids))

print("\nReasons affecting these participants")
print("(Categories may overlap):")

reason_participants = (
    missing.groupby("reason")["participant_id"]
    .nunique()
    .sort_values(ascending=False)
)

print(reason_participants.to_string())

# =====================================================
# 6. Check geographic coverage
# =====================================================

u = audit[
    audit["match_status"].eq("unmatched")
]

print("\nGEOGRAPHIC COVERAGE: UNMATCHED PARSED ADDRESSES")
print("=" * 75)

print("Address records:", len(u))

print(
    "State represented in NAD:",
    int(u["state_has_NAD_records"].sum())
)

print(
    "ZIP represented in NAD:",
    int(u["zip_has_NAD_records"].sum())
)

# =====================================================
# 7. Validate city agreement for existing matches
# =====================================================

matched = audit[audit["matched"]]

def evidence_count(frame, col):

    if col not in frame.columns:
        return 0

    return int(frame[col].gt(0).sum())

print("\nCITY AGREEMENT FOR EXISTING MATCHES")
print("=" * 75)

print("Matched address records:", len(matched))

print(
    "City available and checked:",
    evidence_count(matched, "city_checked")
)

print(
    "Matching postal city:",
    evidence_count(matched, "postal_city_match")
)

print(
    "Matching city or municipality:",
    evidence_count(matched, "any_city_match")
)

# =====================================================
# 8. Compare NAD and DeGAUSS participant coverage
# =====================================================

p = participant_status.rename(
    "nad_matched"
).reset_index()

p["degauss_matched"] = p["participant_id"].isin(
    set(original["participant_id"])
)

comparison = pd.crosstab(
    p["degauss_matched"],
    p["nad_matched"]
).reindex(
    index=[False, True],
    columns=[False, True],
    fill_value=0
)

print("\nNAD VS DEGAUSS COVERAGE")
print("=" * 75)

print(comparison.to_string())

print("\nMatched by both:",
      int(comparison.loc[True, True]))

print("NAD only:",
      int(comparison.loc[False, True]))

print("DeGAUSS only:",
      int(comparison.loc[True, False]))

print("Neither:",
      int(comparison.loc[False, False]))

# =====================================================
# 9. Check selection by original home distance
# =====================================================

cohort = read(
    ROOT / "validation_50m/address_agreement/"
    "participant_validation_cohorts.csv"
)

cohort = cohort[
    cohort["validation_cohort"].isin([
        "concordant_range",
        "dual_reference_range"
    ])
].copy()

assert len(cohort) == 171

cohort["original_distance_m"] = np.where(
    cohort["validation_cohort"].eq("concordant_range"),
    pd.to_numeric(
        cohort["home_error_m"], errors="coerce"
    ),
    pd.to_numeric(
        cohort["nearest_reference_error_m"],
        errors="coerce"
    )
)

cohort = cohort.merge(
    p,
    on="participant_id",
    validate="one_to_one"
)

cohort["distance_group"] = pd.cut(
    cohort["original_distance_m"],
    bins=[0, 50, 100, 200, 500, np.inf],
    labels=[
        "0-50 m", "50-100 m", "100-200 m",
        "200-500 m", ">500 m"
    ],
    include_lowest=True
)

coverage = cohort.groupby(
    "distance_group",
    observed=True
).agg(
    participants=("participant_id", "size"),
    matched=("nad_matched", "sum")
)

coverage["matched_pct"] = (
    100 * coverage["matched"]
    / coverage["participants"]
)

print("\nNAD COVERAGE BY ORIGINAL GEOGRAPHICAL DISTANCE")
print("=" * 75)

print(coverage.round(2).to_string())

# =====================================================
# 10. Save private local audit
# =====================================================

audit.to_csv(
    OUT / "address_matching_audit.csv",
    index=False
)

p.to_csv(
    OUT / "participant_matching_status.csv",
    index=False
)

excluded["reason"].value_counts().to_csv(
    OUT / "exclusion_reason_summary.csv"
)

reason_participants.to_csv(
    OUT / "unmatched_participant_reasons.csv"
)

comparison.to_csv(
    OUT / "nad_degauss_coverage.csv"
)

coverage.to_csv(
    OUT / "coverage_by_original_distance.csv"
)

assert_offline()

recovery = pd.DataFrame(recovery_candidates)

recovery.to_csv(
    OUT / "recovery_candidates.csv",
    index=False
)

print("\nRECOVERY CANDIDATES")
print("=" * 75)

if not recovery.empty:

    print("Candidate records:", len(recovery))

    print(
        "Address queries with candidates:",
        recovery["query_id"].nunique()
    )

    print(
        "Participants with candidates:",
        recovery["participant_id"].nunique()
    )

    exact = recovery[
        recovery["exact_street"]
        & recovery["exact_number"]
    ]

    print(
        "Exact house number and street queries:",
        exact["query_id"].nunique()
    )

    print(
        "Exact candidates for missing ZIP:",
        exact.loc[
            exact["reported_zip_missing"],
            "query_id"
        ].nunique()
    )

    print(
        "Exact candidates with different ZIP:",
        exact.loc[
            ~exact["reported_zip_missing"]
            & ~exact["same_zip"],
            "query_id"
        ].nunique()
    )

else:
    print("No recovery candidates found.")

assert_offline()

print("\nAUDIT COMPLETED")
print("Results saved locally:", OUT)
