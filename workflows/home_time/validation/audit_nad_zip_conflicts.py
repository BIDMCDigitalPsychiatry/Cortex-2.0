import os
import ast
import re
import ipaddress
import subprocess
from pathlib import Path

import pandas as pd

os.umask(0o077)

source = Path(__file__).with_name("match_nad_addresses.py")

tree = ast.parse(source.read_text())

check = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "assert_offline"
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

def read(p):
    return pd.read_csv(
        p, dtype=str, keep_default_na=False
    )

candidates = read(AUDIT / "recovery_candidates.csv")
resolution = read(AUDIT / "recovery_resolution_audit.csv")

addresses = read(ROOT / "participant_addresses.csv")

current = read(
    ROOT /
    "geocoding_input_geocoder_3.2.0_score_threshold_0.5.csv"
)

alternative = read(
    ROOT /
    "alternative_addresses_geocoder_3.2.0_score_threshold_0.5.csv"
)

def normalize(s):
    return re.sub(
        r"\s+", " ",
        re.sub(r"[.,]", "", str(s).upper())
    ).strip()

def zip5(s):
    m = re.fullmatch(
        r"(\d{5})(?:-\d{4})?",
        str(s).strip()
    )
    return m.group(1) if m else ""

dg = pd.concat(
    [current, alternative],
    ignore_index=True
)

dg["address_key"] = dg["address"].map(normalize)
dg["matched_zip"] = dg["matched_zip"].map(zip5)

long = addresses.melt(
    id_vars="participant_id",
    value_vars=["current_address", "home_address"],
    var_name="address_type",
    value_name="reported_address"
)

long["address_key"] = long["reported_address"].map(normalize)

conflicts = resolution[
    resolution["resolution"].eq("conflicting_ZIP_review")
].copy()

assert len(conflicts) == 18

rows = []

for r in conflicts.itertuples(index=False):

    c = candidates[
        candidates["query_id"].eq(r.query_id)
        & candidates["exact_street"].str.lower().eq("true")
        & candidates["exact_number"].str.lower().eq("true")
    ].copy()

    c = c[
        c["same_zip"].str.lower().eq("false")
    ]

    requested_unit = c["requested_unit"].iloc[0]

    if requested_unit:

        exact = c[c["candidate_unit"].eq(requested_unit)]
        building = c[c["candidate_unit"].eq("")]

        c = exact if not exact.empty else building

    else:

        building = c[c["candidate_unit"].eq("")]

        if not building.empty:
            c = building

    assert not c.empty

    nad_zips = {
        zip5(z) for z in c["candidate_zip"]
        if zip5(z)
    }

    reported_zips = {
        zip5(z) for z in c["reported_zip"]
        if zip5(z)
    }

    a = long[
        long["participant_id"].eq(r.participant_id)
        & long["address_type"].eq(r.address_type)
    ]

    assert len(a) == 1

    key = a["address_key"].iloc[0]

    g = dg[
        dg["participant_id"].eq(r.participant_id)
        & dg["address_key"].eq(key)
    ].copy()

    g = g[
        g["precision"].isin(["range", "street"])
        & pd.to_numeric(
            g["score"], errors="coerce"
        ).ge(.5)
    ]

    dg_zips = set(g["matched_zip"]) - {""}

    if len(nad_zips) != 1:

        status = "multiple_or_missing_NAD_ZIPs"

    elif not dg_zips:

        status = "no_eligible_DeGAUSS_ZIP"

    elif len(dg_zips) != 1:

        status = "conflicting_DeGAUSS_ZIPs"

    elif nad_zips == dg_zips:

        status = "NAD_and_DeGAUSS_agree"

    elif reported_zips == dg_zips:

        status = "DeGAUSS_agrees_with_reported"

    else:

        status = "all_sources_disagree"

    typo_distance = None

    if len(nad_zips) == len(reported_zips) == 1:

        z1 = next(iter(nad_zips))
        z2 = next(iter(reported_zips))

        typo_distance = sum(
            a != b for a, b in zip(z1, z2)
        )

    rows.append({
        "query_id": r.query_id,
        "participant_id": r.participant_id,
        "address_type": r.address_type,
        "zip_evidence": status,
        "zip_digit_differences": typo_distance,
        "candidate_records": len(c),
        "unique_coordinates": len(
            c[["latitude", "longitude"]].drop_duplicates()
        )
    })

result = pd.DataFrame(rows)

print("\nZIP CONFLICT INVESTIGATION")
print("=" * 70)

print("Address records:", len(result))
print("Unique participants:", result["participant_id"].nunique())

print("\nAgreement between sources:")
print(result["zip_evidence"].value_counts().to_string())

print("\nNumber of differing ZIP digits:")
print(
    result["zip_digit_differences"]
    .value_counts(dropna=False)
    .sort_index()
    .to_string()
)

print("\nAgreement by ZIP digit differences:")
print(pd.crosstab(
    result["zip_evidence"],
    result["zip_digit_differences"]
).to_string())

updated = read(
    NAD / "nad_address_matches_n227_recovered.csv"
)

matched_ids = set(
    updated.loc[
        updated["match_status"].isin([
            "address_match",
            "unit_match",
            "building_match"
        ]),
        "participant_id"
    ]
)

supported = result[
    result["zip_evidence"].eq("NAD_and_DeGAUSS_agree")
    & result["unique_coordinates"].eq(1)
]

new_ids = set(supported["participant_id"]) - matched_ids

print("\nPOTENTIAL ADDITIONAL COVERAGE")
print("=" * 70)

print("Supported address candidates:", len(supported))
print("Potential new participants:", len(new_ids))
print("Current participants matched:", len(matched_ids))
print("Potential updated coverage:", len(matched_ids | new_ids), "/ 227")

assert_offline()

result.to_csv(
    AUDIT / "zip_conflict_audit.csv",
    index=False
)

print("\nZIP AUDIT COMPLETED")
