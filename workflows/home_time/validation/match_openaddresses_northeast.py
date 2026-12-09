import os
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import orjson

# =====================================================
# Reuse established NAD preparation and offline checks
# =====================================================

source = Path(__file__).with_name(
    "recover_nad_standardized.py"
)

s = source.read_text()

marker = "# 3. Search NAD once"

assert s.count(marker) == 1

prefix = s.split(marker)[0]

old = 'NAD / "nad_address_matches_n227_recovered.csv"'
new = 'NAD / "nad_address_matches_n227_standardized.csv"'

assert prefix.count(old) == 1

prefix = prefix.replace(old, new)

prefix = prefix.replace(
    'OUT = NAD / "standardized_recovery"',
    'OUT = ROOT / "openaddresses_validation"'
)

exec(compile(prefix, str(source), "exec"), globals())

assert_offline()

# =====================================================
# 1. Identify unmatched participants
# =====================================================

matched_ids = set(
    original.loc[
        original["match_status"].isin(accepted),
        "participant_id"
    ]
)


previous_oa = read(
    OUT / "openaddresses_matches.csv"
)

previous_oa_ids = set(
    previous_oa.loc[
        previous_oa["match_status"].eq("address_match"),
        "participant_id"
    ]
)

assert len(previous_oa_ids) == 24

matched_ids |= previous_oa_ids

all_ids = set(original["participant_id"])


unmatched_ids = all_ids - matched_ids

assert len(matched_ids) == 167
assert len(unmatched_ids) == 60

# =====================================================
# 2. Prepare original and standardized address variants
# =====================================================

def canonical_street(value):

    s = normalize_street(str(value or ""))

    s = re.sub(
        r"\b(\d+)(ST|ND|RD|TH)\b",
        r"\1",
        s
    )

    return re.sub(r"[^A-Z0-9]", "", s)


variants = defaultdict(list)

def add_variant(qid, q, method):

    if q["participant_id"] not in unmatched_ids:
        return

    if not all([
        q["state"], q["number"], q["street"]
    ]):
        return

    if not q["city"] and not q["zip"]:
        return

    item = dict(q)

    item["query_id"] = str(qid)
    item["method"] = method

    item["street"] = canonical_street(q["street"])

    if item["street"]:
        variants[str(qid)].append(item)


# DeGAUSS-assisted address text

for qid, q in queries.items():

    add_variant(
        qid, q,
        "DeGAUSS_assisted"
    )


# Original participant-reported address text

for r in pending.itertuples(index=False):

    if r.participant_id not in unmatched_ids:
        continue

    try:

        parts, kind = usaddress.tag(
            r.reported_address.replace("\n", ", ")
        )

        if kind == "PO Box":
            continue

    except usaddress.RepeatedLabelError:
        continue

    number = normalize_number("".join(
        parts.get(k, "")
        for k in [
            "AddressNumberPrefix",
            "AddressNumber",
            "AddressNumberSuffix"
        ]
    ))

    street = " ".join(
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
    )

    q = {
        "participant_id": r.participant_id,
        "address_type": r.address_type,
        "number": number,
        "street": street,
        "state": state_key(
            parts.get("StateName", "")
        ),
        "city": clean(
            parts.get("PlaceName", "")
        ),
        "zip": normalize_zip(
            parts.get("ZipCode", "")
        ),
        "unit": normalize_unit(
            parts.get("OccupancyIdentifier", "")
        )
    }

    add_variant(
        str(r.query_id),
        q,
        "original_address"
    )

# =====================================================
# 3. Discover available address-point sources
# =====================================================

archives = sorted(
    (OUT / "public_data").glob(
        "collection-us-northeast.zip"
    )
)

assert len(archives) == 1

target_states = {
    q["state"]
    for vv in variants.values()
    for q in vv
}

files = []
available_states = set()

for archive in archives:

    with zipfile.ZipFile(archive) as z:

        for f in z.infolist():

            parts = f.filename.split("/")

            if (
                len(parts) < 3
                or parts[0] != "us"
                or "-addresses-" not in parts[-1]
                or not f.filename.endswith(".geojson")
            ):
                continue

            state = parts[1].upper()

            available_states.add(state)

            if state not in target_states:
                continue

            files.append({
                "archive": archive,
                "member": f.filename,
                "state": state,
                "size": f.file_size
            })

# Search index by state, house number and street.

targets = defaultdict(list)

for qid, vv in variants.items():

    for q in vv:

        if q["state"] not in available_states:
            continue

        key = (
            q["state"],
            q["number"],
            q["street"]
        )

        targets[key].append(q)

numbers = defaultdict(set)

for state, number, street in targets:
    numbers[state].add(number)

searchable_ids = {
    q["participant_id"]
    for vv in targets.values()
    for q in vv
}

print("\nOPENADDRESSES SEARCH PREPARATION")
print("=" * 70)

print("Previously matched participants:", len(matched_ids))
print("Remaining unmatched participants:", len(unmatched_ids))
print("Searchable participants:", len(searchable_ids))
print("Search keys:", len(targets))
print("Address-point files to scan:", len(files))

print(
    "Uncompressed address data selected (GB):",
    round(sum(f["size"] for f in files)/1e9, 2)
)

print("\nSelected states:")

for state, count in sorted(
    Counter(f["state"] for f in files).items()
):
    print(state, count)

print(
    "\nStates without downloaded address sources:",
    sorted(target_states - available_states)
)

assert files
assert targets

# =====================================================
# 4. Inspect public source format before full scan
# =====================================================

for archive in archives:

    selected = [
        f for f in files
        if f["archive"] == archive
    ]

    if not selected:
        continue

    with zipfile.ZipFile(archive) as z:

        with z.open(selected[0]["member"]) as stream:

            line = next(
                (x for x in stream if x.strip()),
                b""
            )

            obj = orjson.loads(line)

            assert obj.get("type") == "Feature", (
                "Expected newline-delimited GeoJSON"
            )

            props = {
                k.lower(): v
                for k, v in obj["properties"].items()
            }

            assert {
                "number", "street"
            }.issubset(props)

            print(
                "Format verified:",
                archive.name,
                "| Fields:",
                sorted(props)
            )

# =====================================================
# 5. Stream address-point files
# =====================================================

assert_offline()

candidates = []
source_audit = []

total_records = 0
started = time.time()

files = sorted(
    files,
    key=lambda f: (
        str(f["archive"]),
        f["state"],
        f["member"]
    )
)

print("\nSTARTING OFFLINE OPENADDRESSES SEARCH",
      flush=True)

for archive in archives:

    selected = [
        f for f in files
        if f["archive"] == archive
    ]

    if not selected:
        continue

    with zipfile.ZipFile(archive) as z:

        for i, f in enumerate(selected, 1):

            state = f["state"]
            member = f["member"]

            target_numbers = numbers[state]

            file_records = 0
            file_candidates = 0

            if not target_numbers:
                continue

            with z.open(member) as stream:

                for line in stream:

                    if not line.strip():
                        continue

                    obj = orjson.loads(line)

                    file_records += 1

                    raw_props = obj.get("properties") or {}

                    props = {
                        k.lower(): v
                        for k, v in raw_props.items()
                    }

                    number = normalize_number(
                        str(props.get("number") or "")
                    )

                    if number not in target_numbers:
                        continue

                    street = canonical_street(
                        props.get("street")
                    )

                    key = (state, number, street)

                    if key not in targets:
                        continue

                    geom = obj.get("geometry") or {}

                    if geom.get("type") != "Point":
                        continue

                    xy = geom.get("coordinates") or []

                    if len(xy) < 2:
                        continue

                    try:
                        lon = float(xy[0])
                        lat = float(xy[1])
                    except (TypeError, ValueError):
                        continue

                    if not (
                        np.isfinite(lat)
                        and np.isfinite(lon)
                        and -90 <= lat <= 90
                        and -180 <= lon <= 180
                        and (lat != 0 or lon != 0)
                    ):
                        continue

                    city = clean(
                        str(props.get("city") or "")
                    )

                    district = clean(
                        str(props.get("district") or "")
                    )

                    zipcode = normalize_zip(
                        str(props.get("postcode") or "")
                    )

                    unit = normalize_unit(
                        str(props.get("unit") or "")
                    )

                    for q in targets[key]:

                        city_agreement = bool(
                            q["city"]
                            and q["city"] in {
                                city, district
                            }
                        )

                        zip_agreement = bool(
                            q["zip"]
                            and q["zip"] == zipcode
                        )

                        if not (
                            city_agreement
                            or zip_agreement
                        ):
                            continue

                        city_conflict = bool(
                            q["city"] and city
                            and not city_agreement
                        )

                        zip_conflict = bool(
                            q["zip"] and zipcode
                            and not zip_agreement
                        )

                        locality_complete = (
                            (not q["city"] or city_agreement)
                            and
                            (not q["zip"] or zip_agreement)
                        )

                        if (
                            locality_complete
                            and not city_conflict
                            and not zip_conflict
                        ):
                            quality = "strict_locality"
                        else:
                            quality = "locality_review"

                        candidates.append({
                            "query_id": q["query_id"],
                            "participant_id":
                                q["participant_id"],
                            "address_type":
                                q["address_type"],
                            "query_method": q["method"],
                            "state": state,
                            "latitude": lat,
                            "longitude": lon,
                            "city_agreement":
                                city_agreement,
                            "zip_agreement":
                                zip_agreement,
                            "city_conflict":
                                city_conflict,
                            "zip_conflict":
                                zip_conflict,
                            "locality_quality":
                                quality,
                            "candidate_city_missing":
                                not bool(city),
                            "candidate_zip_missing":
                                not bool(zipcode),
                            "requested_unit":
                                q["unit"],
                            "candidate_unit":
                                unit,
                            "source_archive":
                                archive.name,
                            "source_file":
                                member,
                            "source_id":
                                str(props.get("id") or ""),
                            "source_hash":
                                str(props.get("hash") or "")
                        })

                        file_candidates += 1

            total_records += file_records

            source_audit.append({
                "archive": archive.name,
                "source_file": member,
                "state": state,
                "records": file_records,
                "candidate_records": file_candidates
            })

            # Preserve source metadata for matched files.
            if file_candidates:

                meta_name = member + ".meta"

                if meta_name in z.namelist():

                    metadata_dir = (
                        OUT / "matched_source_metadata"
                        / archive.stem
                    )

                    meta_path = metadata_dir / meta_name

                    meta_path.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    meta_path.write_bytes(
                        z.read(meta_name)
                    )

            if i % 20 == 0 or i == len(selected):

                assert_offline()

                print(
                    f"{archive.name}: "
                    f"{i}/{len(selected)} files | "
                    f"{total_records:,} records | "
                    f"{len(candidates):,} candidates | "
                    f"{(time.time()-started)/60:.1f} min",
                    flush=True
                )

assert_offline()

# =====================================================
# 6. Resolve strict matches
# =====================================================

c = pd.DataFrame(candidates)

results = []

for qid, vv in variants.items():

    q = vv[0]

    row = {
        "query_id": qid,
        "participant_id": q["participant_id"],
        "address_type": q["address_type"],
        "match_status": "",
        "candidate_count": 0,
        "unique_coordinates": 0,
        "latitude": np.nan,
        "longitude": np.nan,
        "query_method": "",
        "source_files": ""
    }

    g = (
        c[c["query_id"].eq(qid)].copy()
        if not c.empty
        else pd.DataFrame()
    )

    row["candidate_count"] = len(g)

    if g.empty:

        row["match_status"] = "no_candidate"
        results.append(row)
        continue

    strict = g[
        g["locality_quality"].eq(
            "strict_locality"
        )
    ]

    if strict.empty:

        row["match_status"] = "locality_review"
        results.append(row)
        continue

    valid_groups = []

    for method, subset in strict.groupby(
        "query_method"
    ):

        requested = subset["requested_unit"]

        exact = subset[
            requested.ne("")
            & requested.eq(
                subset["candidate_unit"]
            )
        ]

        building = subset[
            subset["candidate_unit"].eq("")
        ]

        if not exact.empty:
            valid = exact

        elif not building.empty:
            valid = building

        elif requested.eq("").all():
            valid = subset

        else:
            continue

        valid_groups.append(valid)

    if not valid_groups:

        row["match_status"] = "unit_review"
        results.append(row)
        continue

    valid = pd.concat(
        valid_groups,
        ignore_index=True
    )

    coords = valid[
        ["latitude", "longitude"]
    ].drop_duplicates()

    row["unique_coordinates"] = len(coords)

    if len(coords) != 1:

        row["match_status"] = (
            "multiple_coordinates_review"
        )

        results.append(row)
        continue

    row["match_status"] = "address_match"

    row["latitude"] = coords["latitude"].iloc[0]
    row["longitude"] = coords["longitude"].iloc[0]

    methods = set(valid["query_method"])

    row["query_method"] = (
        "original_address"
        if "original_address" in methods
        else "DeGAUSS_assisted"
    )

    row["source_files"] = "|".join(
        sorted(set(valid["source_file"]))
    )

    results.append(row)

results = pd.DataFrame(results)

successful = results[
    results["match_status"].eq("address_match")
]

oa_ids = set(successful["participant_id"])

combined_ids = matched_ids | oa_ids

assert not (matched_ids & oa_ids)

# =====================================================
# 7. Aggregate coverage
# =====================================================

print("\nOPENADDRESSES MATCHING RESULTS")
print("=" * 70)

print("Address records scanned:",
      f"{total_records:,}")

print("\nAddress matching outcomes:")

print(
    results["match_status"]
    .value_counts().to_string()
)

print("\nSuccessful address records:",
      len(successful))

print("Additional matched participants:",
      len(oa_ids))

print("\nSuccessful query methods:")

print(
    successful["query_method"]
    .value_counts().to_string()
)

print("\nCOMBINED PARTICIPANT COVERAGE")
print("=" * 70)

print("Previous NAD + OpenAddresses:", len(matched_ids))
print("OpenAddresses additional:", len(oa_ids))
print("Combined:", len(combined_ids), "/ 227")

print(
    "Combined coverage:",
    round(100*len(combined_ids)/227, 2),
    "%"
)

print(
    "Still unmatched:",
    227-len(combined_ids)
)

if not successful.empty:

    print("\nSuccessful source states:")

    ss = successful.assign(
        state=successful["source_files"]
        .str.split("/").str[1].str.upper()
    )

    print(
        ss.groupby("state").agg(
            address_records=("query_id", "size"),
            participants=("participant_id", "nunique")
        ).to_string()
    )

# =====================================================
# 8. Coverage by original geographical discrepancy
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
    pd.to_numeric(
        p["home_error_m"], errors="coerce"
    ),
    pd.to_numeric(
        p["nearest_reference_error_m"],
        errors="coerce"
    )
)

p["previous_matches"] = p["participant_id"].isin(matched_ids)
p["OpenAddresses"] = p["participant_id"].isin(oa_ids)
p["combined"] = p["participant_id"].isin(combined_ids)

p["distance_group"] = pd.cut(
    p["distance"],
    bins=[0, 50, 100, 200, 500, np.inf],
    labels=[
        "0-50 m", "50-100 m",
        "100-200 m", "200-500 m", ">500 m"
    ],
    include_lowest=True
)

coverage = p.groupby(
    "distance_group", observed=True
).agg(
    participants=("participant_id", "size"),
    previous_matches=("previous_matches", "sum"),
    OpenAddresses=("OpenAddresses", "sum"),
    combined=("combined", "sum")
)

print("\nCOVERAGE BY ORIGINAL DISTANCE")
print("=" * 70)
print(coverage.to_string())

# =====================================================
# 9. Save private outputs
# =====================================================

assert_offline()

results.to_csv(
    OUT / "openaddresses_northeast_matches.csv",
    index=False
)

c.to_csv(
    OUT / "openaddresses_northeast_candidates.csv",
    index=False
)

pd.DataFrame(source_audit).to_csv(
    OUT / "openaddresses_northeast_source_audit.csv",
    index=False
)

coverage.to_csv(
    OUT / "northeast_coverage_by_distance.csv"
)

assert_offline()

print("\nOPENADDRESSES MATCHING COMPLETED")
