import os
import re
import time
import ipaddress
import subprocess
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np
import usaddress
import us

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media"
OUT = ROOT / "nad_validation"
ARCHIVE = OUT / "public_data/NAD_r24.zip"

# ==========================================================
# Offline safety check
# ==========================================================

def assert_offline():

    interfaces = subprocess.check_output(
        ["/sbin/ifconfig"],
        text=True
    )

    active_ips = []

    for line in interfaces.splitlines():

        match = re.match(
            r"\s+inet6?\s+(\S+)", line
        )

        if not match:
            continue

        try:
            ip = ipaddress.ip_address(
                match.group(1).split("%")[0]
            )
        except ValueError:
            continue

        if not (
            ip.is_loopback
            or ip.is_link_local
            or ip.is_unspecified
        ):
            active_ips.append(ip)

    default_routes = []

    for family in ["inet", "inet6"]:

        result = subprocess.run(
            ["/usr/sbin/netstat", "-rn", "-f", family],
            capture_output=True,
            text=True,
            check=True
        )

        for line in result.stdout.splitlines():

            fields = line.split()

            if fields and fields[0] in (
                "default", "0.0.0.0/0", "::/0"
            ):
                # Ignore link-local IPv6 virtual tunnel routes.
                # Non-local IP addresses are still checked separately.
                if (
                    family == "inet6"
                    and fields[1].startswith("fe80::%utun")
                    and fields[-1].startswith("utun")
                ):
                    continue

                default_routes.append(family)

    if active_ips or default_routes:
        raise SystemExit(
            "STOP: Network connectivity detected. "
            "Disconnect Wi-Fi, Ethernet, VPN, "
            "and other network connections."
        )

    print("OFFLINE CHECK PASSED", flush=True)


assert_offline()

OUT.mkdir(parents=True, exist_ok=True)

# ==========================================================
# Address normalization
# ==========================================================

ABBREVIATIONS = {
    "STREET": "ST",
    "AVENUE": "AVE",
    "ROAD": "RD",
    "DRIVE": "DR",
    "BOULEVARD": "BLVD",
    "LANE": "LN",
    "COURT": "CT",
    "CIRCLE": "CIR",
    "PLACE": "PL",
    "TERRACE": "TER",
    "PARKWAY": "PKWY",
    "HIGHWAY": "HWY",
    "TRAIL": "TRL",
    "SQUARE": "SQ",
    "WAY": "WAY",
    "CRESCENT": "CRES",
    "TURNPIKE": "TPKE",
    "NORTH": "N",
    "SOUTH": "S",
    "EAST": "E",
    "WEST": "W",
    "NORTHEAST": "NE",
    "NORTHWEST": "NW",
    "SOUTHEAST": "SE",
    "SOUTHWEST": "SW"
}


def clean(value):

    value = str(value).upper().strip()

    value = re.sub(r"[.,']", "", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def street_key(value):

    return " ".join(
        ABBREVIATIONS.get(t, t)
        for t in clean(value).split()
    )


def zip_key(value):

    match = re.match(
        r"^(\d{5})(?:-\d{4})?$",
        str(value).strip()
    )

    return match.group(1) if match else ""


def unit_key(value):

    value = clean(value)

    value = re.sub(
        r"^(APT|APARTMENT|UNIT|STE|SUITE|#)\s*",
        "",
        value
    )

    return value.strip()


def state_key(value):

    state = us.states.lookup(str(value).strip())

    return state.abbr if state else ""


def parse_address(address):

    try:
        parts, address_type = usaddress.tag(
            str(address).replace("\n", ", ")
        )
    except usaddress.RepeatedLabelError:
        return None

    if address_type != "Street Address":
        return None

    number = clean("".join(
        parts.get(k, "")
        for k in [
            "AddressNumberPrefix",
            "AddressNumber",
            "AddressNumberSuffix"
        ]
    ))

    street = street_key(" ".join(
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

    state = state_key(
        parts.get("StateName", "")
    )

    zipcode = zip_key(
        parts.get("ZipCode", "")
    )

    unit = unit_key(
        parts.get("OccupancyIdentifier", "")
    )

    if not all([number, street, state, zipcode]):
        return None

    return (state, zipcode, number, street), unit


# ==========================================================
# Load the existing validation cohort
# ==========================================================

addresses = pd.read_csv(
    ROOT / "participant_addresses.csv",
    dtype=str,
    keep_default_na=False
)

validation = pd.read_csv(
    ROOT / "validation_50m/address_agreement/"
    "participant_validation_cohorts.csv",
    dtype=str
)

eligible = pd.read_csv(
    ROOT / "geocoding_input.csv",
    dtype=str,
    keep_default_na=False
)[["participant_id"]].drop_duplicates()

assert len(eligible) == 227

selected = eligible.merge(
    validation[["participant_id", "validation_cohort"]],
    on="participant_id",
    how="left",
    validate="one_to_one"
)

selected["validation_cohort"] = (
    selected["validation_cohort"]
    .fillna("outside_previous_validation")
)

cohort = selected.merge(
    addresses,
    on="participant_id",
    validate="one_to_one"
)

assert len(cohort) == 227

queries = []
targets = defaultdict(list)

for r in cohort.itertuples(index=False):

    for address_type in [
        "current_address", "home_address"
    ]:

        address = getattr(r, address_type)
        parsed = parse_address(address)

        qid = len(queries)

        queries.append({
            "query_id": qid,
            "participant_id": r.participant_id,
            "validation_cohort": r.validation_cohort,
            "address_type": address_type,
            "parsed": parsed
        })

        if parsed:
            key, unit = parsed
            targets[key].append(qid)

print("Participants:", len(cohort))
print("Address records:", len(queries))
print("Successfully parsed:",
      sum(q["parsed"] is not None for q in queries))
print("Unique address keys:", len(targets))

if not targets:
    raise SystemExit("No addresses could be parsed.")

# ==========================================================
# Stream NAD database
# ==========================================================

columns = [
    "AddNo_Full",
    "StNam_Full",
    "Post_City",
    "State",
    "Zip_Code",
    "Unit",
    "Longitude",
    "Latitude",
    "Placement",
    "AddrPoint",
    "Addr_Type",
    "NAD_Source",
    "AddAuth"
]

target_areas = {
    (key[0], key[1])
    for key in targets
}

area_keys = {
    state + "|" + zipcode
    for state, zipcode in target_areas
}

candidates = defaultdict(list)

command = [
    "7zz", "x", "-so",
    str(ARCHIVE),
    "TXT/NAD_r24.txt"
]

print("\nStarting offline NAD scan", flush=True)

started = time.time()
total_rows = 0

with subprocess.Popen(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL
) as proc:

    reader = pd.read_csv(
        proc.stdout,
        usecols=columns,
        dtype=str,
        keep_default_na=False,
        chunksize=250_000,
        encoding="utf-8-sig"
    )

    for i, chunk in enumerate(reader, 1):

        total_rows += len(chunk)

        area = (
            chunk["State"].str.upper().str.strip()
            + "|"
            + chunk["Zip_Code"].str[:5]
        )

        subset = chunk[
            area.isin(area_keys)
        ]

        for r in subset.itertuples(index=False):

            key = (
                clean(r.State),
                zip_key(r.Zip_Code),
                clean(r.AddNo_Full),
                street_key(r.StNam_Full)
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

            candidates[key].append({
                "latitude": lat,
                "longitude": lon,
                "unit": unit_key(r.Unit),
                "placement": r.Placement,
                "address_point": r.AddrPoint,
                "nad_address_type": r.Addr_Type,
                "nad_source": r.NAD_Source,
                "address_authority": r.AddAuth
            })

        if i % 20 == 0:

            assert_offline()

            print(
                f"Scanned {total_rows:,} records | "
                f"Matched address keys: "
                f"{len(candidates)}/{len(targets)} | "
                f"{(time.time()-started)/60:.1f} min",
                flush=True
            )

    proc.stdout.close()

    if proc.wait() != 0:
        raise RuntimeError(
            "NAD extraction failed. "
            "No final results written."
        )

assert_offline()

# ==========================================================
# Resolve matches independently of GPS
# ==========================================================

results = []
candidate_rows = []

for q in queries:

    row = {
        k: v for k, v in q.items()
        if k != "parsed"
    }

    row["match_status"] = "unparsed"
    row["candidate_count"] = 0

    if q["parsed"]:

        key, unit = q["parsed"]

        matches = candidates.get(key, [])

        row["candidate_count"] = len(matches)

        for c in matches:
            candidate_rows.append({
                **row,
                **c
            })

        if not matches:

            row["match_status"] = "unmatched"

        else:

            if unit:

                exact = [
                    c for c in matches
                    if c["unit"] == unit
                ]

                building = [
                    c for c in matches
                    if not c["unit"]
                ]

                if exact:
                    eligible = exact
                    status = "unit_match"

                elif building:
                    eligible = building
                    status = "building_match"

                else:
                    eligible = []
                    status = "unit_unmatched"

            else:

                building = [
                    c for c in matches
                    if not c["unit"]
                ]

                eligible = building or matches
                status = "address_match"

            coordinates = {
                (c["latitude"], c["longitude"])
                for c in eligible
            }

            if len(coordinates) == 1:

                row.update(eligible[0])
                row["match_status"] = status

                for field in [
                    "placement",
                    "address_point",
                    "nad_address_type",
                    "nad_source",
                    "address_authority"
                ]:
                    row[field] = "|".join(sorted({
                        c[field] for c in eligible
                        if c[field]
                    }))

            elif len(coordinates) > 1:

                row["match_status"] = "ambiguous"

            else:

                row["match_status"] = status

    results.append(row)

results = pd.DataFrame(results)

results.to_csv(
    OUT / "nad_address_matches_n227.csv",
    index=False
)

pd.DataFrame(candidate_rows).to_csv(
    OUT / "nad_address_candidates_n227.csv",
    index=False
)

# ==========================================================
# Aggregate results only
# ==========================================================

matched_statuses = [
    "address_match",
    "unit_match",
    "building_match"
]

results["matched"] = results[
    "match_status"
].isin(matched_statuses)

print("\nNAD MATCHING RESULTS")
print("=" * 65)

print("NAD records scanned:", f"{total_rows:,}")

print("\nMatch status by address type:")
print(pd.crosstab(
    results["match_status"],
    results["address_type"]
).to_string())

print("\nParticipants with at least one matched address:")

print(
    results.groupby(
        "participant_id"
    )["matched"].any().sum(),
    "/",
    len(cohort)
)

print("\nPlacement types among matched addresses:")

if "placement" in results.columns:
    print(
        results.loc[
            results["matched"], "placement"
        ].value_counts().to_string()
    )

print("\nProcessing completed.")
print("Private outputs saved locally in:", OUT)

assert_offline()
