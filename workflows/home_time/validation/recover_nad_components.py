import os
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

# =====================================================
# Reuse existing query preparation and offline protection
# =====================================================

source = Path(__file__).with_name(
    "recover_nad_standardized.py"
)

s = source.read_text()

marker = "# 3. Search NAD once"

assert s.count(marker) == 1

prefix = s.split(marker)[0]

# Use the latest matching results as our starting point.

old = 'NAD / "nad_address_matches_n227_recovered.csv"'
new = 'NAD / "nad_address_matches_n227_standardized.csv"'

assert prefix.count(old) == 1

prefix = prefix.replace(old, new)

prefix = prefix.replace(
    'OUT = NAD / "standardized_recovery"',
    'OUT = NAD / "component_recovery"'
)

exec(compile(prefix, str(source), "exec"), globals())

assert_offline()

# =====================================================
# 1. More comprehensive street normalization
# =====================================================

ABBREVIATIONS.update({
    "SAINT": "ST",
    "COUNTY": "CO",
    "COUNTYROAD": "CR",
    "ROUTE": "RTE",
    "AVENUE": "AVE",
    "AVENIDA": "AVE",
    "BOULEVARD": "BLVD",
    "BOULV": "BLVD",
    "JUNCTION": "JCT",
    "CROSSROAD": "XRD",
    "CROSSROADS": "XRDS",
    "TRAIL": "TRL",
    "TR": "TRL",
    "PLAZA": "PLZ",
    "GROVE": "GRV",
    "PARK": "PARK",
    "PARKWAY": "PKWY",
    "PKWAY": "PKWY",
    "HARBOR": "HBR",
    "HOLLOW": "HOLW",
    "FOREST": "FRST",
    "SPRINGS": "SPGS",
    "ESTATES": "EST",
    "LANDING": "LNDG",
    "MEADOWS": "MDWS",
    "TURNPIKE": "TPKE",
    "CRESCENT": "CRES"
})

ORDINALS = {
    "FIRST": "1",
    "SECOND": "2",
    "THIRD": "3",
    "FOURTH": "4",
    "FIFTH": "5",
    "SIXTH": "6",
    "SEVENTH": "7",
    "EIGHTH": "8",
    "NINTH": "9",
    "TENTH": "10"
}

def canonical_street(value):

    s = clean(value)

    s = re.sub(
        r"\b(\d+)(ST|ND|RD|TH)\b",
        r"\1",
        s
    )

    tokens = [
        ORDINALS.get(t, t)
        for t in s.split()
    ]

    s = street_key(" ".join(tokens))

    return re.sub(r"[^A-Z0-9]", "", s)


def reconstruct_number(r):

    return normalize_number("".join([
        r.AddNum_Pre,
        r.Add_Number,
        r.AddNum_Suf
    ]))


def reconstruct_street(r):

    return " ".join(
        v for v in [
            r.St_PreMod,
            r.St_PreDir,
            r.St_PreTyp,
            r.St_PreSep,
            r.St_Name,
            r.St_PosTyp,
            r.St_PosDir,
            r.St_PosMod
        ]
        if str(v).strip()
    )


def similarity(a, b):

    if not a or not b:
        return 0.0

    return SequenceMatcher(
        None, a, b,
        autojunk=False
    ).ratio()


# =====================================================
# 2. Prepare search indexes
# =====================================================

by_number = defaultdict(list)

for qid, q in queries.items():

    q["canonical_street"] = canonical_street(
        q["street"]
    )

    by_number[
        (q["state"], q["number"])
    ].append(qid)

number_keys = {
    state + "|" + number
    for state, number in by_number
}

target_states = {
    q["state"] for q in queries.values()
}

target_zips = {
    (q["state"], q["zip"])
    for q in queries.values()
    if q["zip"]
}

state_counts = Counter()
zip_counts = Counter()
evidence = defaultdict(Counter)

candidates = []

cols = [
    "AddNo_Full",
    "AddNum_Pre",
    "Add_Number",
    "AddNum_Suf",
    "StNam_Full",
    "St_PreMod",
    "St_PreDir",
    "St_PreTyp",
    "St_PreSep",
    "St_Name",
    "St_PosTyp",
    "St_PosDir",
    "St_PosMod",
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

# =====================================================
# 3. Scan NAD using full and reconstructed components
# =====================================================

command = [
    "7zz", "x", "-so",
    str(NAD / "public_data/NAD_r24.zip"),
    "TXT/NAD_r24.txt"
]

total = 0
started = time.time()

print("\nSTARTING COMPONENT-BASED NAD SEARCH", flush=True)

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
            chunk["State"].str.upper().str.strip()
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

        for key, n in chunk.groupby(
            ["State", "_zip"]
        ).size().items():

            if key in target_zips:
                zip_counts[key] += int(n)

        full = (
            chunk["AddNo_Full"]
            .str.upper()
            .str.replace(r"\s+|[.,']", "", regex=True)
        )

        reconstructed = (
            chunk["AddNum_Pre"]
            + chunk["Add_Number"]
            + chunk["AddNum_Suf"]
        ).str.upper().str.replace(
            r"\s+|[.,']", "", regex=True
        )

        mask = (
            (chunk["State"] + "|" + full)
            .isin(number_keys)
            |
            (chunk["State"] + "|" + reconstructed)
            .isin(number_keys)
        )

        subset = chunk[mask]

        for r in subset.itertuples(index=False):

            state = clean(r.State)

            numbers = {
                normalize_number(r.AddNo_Full),
                reconstruct_number(r)
            } - {""}

            qids = set()

            for number in numbers:

                qids.update(
                    by_number.get(
                        (state, number), []
                    )
                )

            full_street = canonical_street(
                r.StNam_Full
            )

            component_street = canonical_street(
                reconstruct_street(r)
            )

            cities = {
                clean(r.Post_City),
                clean(r.Inc_Muni),
                clean(r.Census_Plc)
            } - {""}

            zipcode = normalize_zip(r.Zip_Code)

            for qid in qids:

                q = queries[qid]
                e = evidence[qid]

                e["house_number_found"] += 1

                city_match = q["city"] in cities

                zip_match = bool(
                    q["zip"] and q["zip"] == zipcode
                )

                # Fuzzy street matching is considered
                # only within an agreeing city or ZIP.

                if not (city_match or zip_match):
                    continue

                e["number_and_locality_found"] += 1

                target = q["canonical_street"]

                full_score = similarity(
                    target, full_street
                )

                component_score = similarity(
                    target, component_street
                )

                score = max(
                    full_score,
                    component_score
                )

                if score == 1.0:
                    method = "canonical_exact"

                elif score >= .85:
                    method = "fuzzy_review"

                else:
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

                e[method] += 1

                candidates.append({
                    "query_id": qid,
                    "participant_id": q["participant_id"],
                    "address_type": q["address_type"],
                    "method": method,
                    "street_similarity": score,
                    "full_street_similarity": full_score,
                    "component_street_similarity":
                        component_score,
                    "full_number_agreement": (
                        normalize_number(r.AddNo_Full)
                        == q["number"]
                    ),
                    "city_agreement": city_match,
                    "zip_agreement": zip_match,
                    "reported_zip": q["zip"],
                    "candidate_zip": zipcode,
                    "requested_unit": q["unit"],
                    "candidate_unit": normalize_unit(r.Unit),
                    "latitude": lat,
                    "longitude": lon,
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
                f"Candidate records: {len(candidates):,} | "
                f"{(time.time()-started)/60:.1f} min",
                flush=True
            )

    proc.stdout.close()

    if proc.wait() != 0:
        raise RuntimeError("NAD archive scan failed.")

assert_offline()

# =====================================================
# 4. Evaluate candidate quality
# =====================================================

c = pd.DataFrame(candidates)
rows = []

for qid, q in queries.items():

    e = evidence[qid]

    row = {
        "query_id": qid,
        "participant_id": q["participant_id"],
        "address_type": q["address_type"],
        "state_records": state_counts[q["state"]],
        "zip_records": zip_counts[
            (q["state"], q["zip"])
        ],
        "house_number_found":
            e["house_number_found"],
        "number_and_locality_found":
            e["number_and_locality_found"],
        "candidate_records": 0,
        "unique_coordinates": 0,
        "resolution": "",
        "best_similarity": np.nan
    }

    g = (
        c[c["query_id"].eq(qid)].copy()
        if not c.empty
        else pd.DataFrame()
    )

    if g.empty:

        if not row["state_records"]:

            reason = "state_coverage_missing"

        elif not e["number_and_locality_found"]:

            reason = (
                "no_house_number_in_matching_locality"
            )

        else:

            reason = (
                "no_sufficient_street_similarity"
            )

        row["resolution"] = reason
        rows.append(row)
        continue

    row["candidate_records"] = len(g)

    row["best_similarity"] = (
        g["street_similarity"].max()
    )

    exact = g[
        g["method"].eq("canonical_exact")
    ]

    if exact.empty:

        row["resolution"] = "fuzzy_street_review"
        rows.append(row)
        continue

    # Require city agreement and, when present,
    # exact ZIP agreement for the strongest candidates.

    strong = exact[
        exact["city_agreement"]
    ]

    if q["zip"]:

        strong = strong[
            strong["zip_agreement"]
        ]

    if strong.empty:

        row["resolution"] = "locality_conflict_review"
        rows.append(row)
        continue

    building = strong[
        strong["candidate_unit"].eq("")
    ]

    if q["unit"]:

        unit = strong[
            strong["candidate_unit"].eq(q["unit"])
        ]

        if not unit.empty:
            strong = unit

        elif not building.empty:
            strong = building

        else:
            row["resolution"] = "unit_review"
            rows.append(row)
            continue

    elif not building.empty:

        strong = building

    coords = strong[
        ["latitude", "longitude"]
    ].drop_duplicates()

    row["unique_coordinates"] = len(coords)

    if len(coords) == 1:

        row["resolution"] = "unique_exact_candidate"

    else:

        row["resolution"] = "multiple_coordinates_review"

    rows.append(row)

audit = pd.DataFrame(rows)

# =====================================================
# 5. Report additional recovery opportunities
# =====================================================

existing_ids = set(
    original.loc[
        original["match_status"].isin(accepted),
        "participant_id"
    ]
)

strong = audit[
    audit["resolution"].eq(
        "unique_exact_candidate"
    )
]

potential_ids = set(
    strong["participant_id"]
) - existing_ids

print("\nCOMPONENT RECOVERY RESULTS")
print("=" * 70)

print("NAD records scanned:", f"{total:,}")

print("\nAddress-level outcomes:")
print(
    audit["resolution"].value_counts().to_string()
)

print("\nPARTICIPANT RECOVERY POTENTIAL")
print("=" * 70)

print("Current matched participants:", len(existing_ids))
print("Unique exact address candidates:", len(strong))
print("Potential new participants:", len(potential_ids))

print(
    "Potential total coverage:",
    len(existing_ids | potential_ids),
    "/ 227"
)

print("\nFUZZY MATCH REVIEW")
print("=" * 70)

fuzzy = audit[
    audit["resolution"].eq("fuzzy_street_review")
]

print("Address queries:", len(fuzzy))
print(
    "Unique participants:",
    fuzzy["participant_id"].nunique()
)

if not fuzzy.empty:

    print(
        fuzzy["best_similarity"]
        .describe()
        .round(3)
        .to_string()
    )

assert_offline()

audit.to_csv(
    OUT / "component_recovery_audit.csv",
    index=False
)

c.to_csv(
    OUT / "component_recovery_candidates.csv",
    index=False
)

assert_offline()

print("\nCOMPONENT RECOVERY COMPLETED")
print("Results saved locally:", OUT)
