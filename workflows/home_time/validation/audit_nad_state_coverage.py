import os
import ast
import re
import ipaddress
import subprocess
from pathlib import Path

import pandas as pd
import numpy as np
import usaddress
import us

os.umask(0o077)

# Reuse established offline protection.

source = Path(__file__).with_name(
    "match_nad_addresses.py"
)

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
OUT = NAD / "state_coverage"

OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

accepted = {
    "address_match",
    "building_match",
    "unit_match"
}

# =====================================================
# 1. Load existing matching results
# =====================================================

matches = read(
    NAD / "nad_address_matches_n227_standardized.csv"
)

direct = read(
    NAD / "nad_address_matches_n227_recovered.csv"
)

audit = read(
    NAD / "component_recovery/component_recovery_audit.csv"
)

addresses = read(
    ROOT / "participant_addresses.csv"
)

eligible = read(
    ROOT / "geocoding_input.csv"
)[["participant_id"]].drop_duplicates()

dg_current = read(
    ROOT /
    "geocoding_input_geocoder_3.2.0_score_threshold_0.5.csv"
)

dg_home = read(
    ROOT /
    "alternative_addresses_geocoder_3.2.0_score_threshold_0.5.csv"
)

assert matches["participant_id"].nunique() == 227
assert len(matches) == 454

matched_ids = set(
    matches.loc[
        matches["match_status"].isin(accepted),
        "participant_id"
    ]
)

direct_ids = set(
    direct.loc[
        direct["match_status"].isin(accepted),
        "participant_id"
    ]
)

assert len(matched_ids) == 143
assert len(direct_ids) == 133

# =====================================================
# 2. Determine state from reported address text
# =====================================================

def normalize_state(value):

    value = str(value).strip()

    if not value:
        return ""

    s = us.states.lookup(value)

    return s.abbr if s else ""

def reported_state(address):

    try:
        parts, _ = usaddress.tag(
            address.replace("\n", ", ")
        )

        return normalize_state(
            parts.get("StateName", "")
        )

    except usaddress.RepeatedLabelError:
        return ""

def address_key(value):

    return re.sub(
        r"\s+", " ",
        re.sub(r"[.,]", "", str(value).upper())
    ).strip()

cohort = eligible.merge(
    addresses,
    on="participant_id",
    validate="one_to_one"
)

long = cohort.melt(
    id_vars="participant_id",
    value_vars=["current_address", "home_address"],
    var_name="address_type",
    value_name="reported_address"
)

long["reported_state"] = (
    long["reported_address"].map(reported_state)
)

long["address_key"] = (
    long["reported_address"].map(address_key)
)

# Use DeGAUSS textual state only as a fallback.
# Do not replace explicitly reported states.

dg = pd.concat(
    [dg_current, dg_home],
    ignore_index=True
)

dg["address_key"] = dg["address"].map(address_key)

dg["dg_state"] = (
    dg["matched_state"].map(normalize_state)
)

dg["numeric_score"] = pd.to_numeric(
    dg["score"], errors="coerce"
)

dg = dg[
    dg["numeric_score"].ge(.5)
    & dg["dg_state"].ne("")
].copy()

dg = (
    dg.groupby(
        ["participant_id", "address_key"]
    )["dg_state"]
    .agg(
        lambda x: (
            x.iloc[0] if x.nunique() == 1 else ""
        )
    )
    .reset_index()
)

long = long.merge(
    dg,
    on=["participant_id", "address_key"],
    how="left",
    validate="many_to_one"
)

long["dg_state"] = long["dg_state"].fillna("")

long["state_conflict"] = (
    long["reported_state"].ne("")
    & long["dg_state"].ne("")
    & long["reported_state"].ne(long["dg_state"])
)

long["state"] = np.where(
    long["reported_state"].ne(""),
    long["reported_state"],
    long["dg_state"]
)

long["state"] = long["state"].replace("", "Unknown")

long["state_source"] = np.select(
    [
        long["reported_state"].ne(""),
        long["dg_state"].ne("")
    ],
    [
        "reported",
        "DeGAUSS_fallback"
    ],
    default="unresolved"
)

# =====================================================
# 3. Link address-level matching outcomes
# =====================================================

long = long.merge(
    matches[
        [
            "query_id",
            "participant_id",
            "address_type",
            "match_status"
        ]
    ],
    on=["participant_id", "address_type"],
    validate="one_to_one"
)

long["address_matched"] = (
    long["match_status"].isin(accepted)
)

long["participant_matched"] = (
    long["participant_id"].isin(matched_ids)
)

long["direct_match"] = (
    long["participant_id"].isin(direct_ids)
)

long["assisted_only"] = (
    long["participant_matched"]
    & ~long["direct_match"]
)

# =====================================================
# 4. Participant coverage by current residential state
# =====================================================

current = long[
    long["address_type"].eq("current_address")
].copy()

assert len(current) == 227

current["unmatched"] = (
    ~current["participant_matched"]
)

summary = current.groupby("state").agg(
    participants=("participant_id", "size"),
    direct_NAD=("direct_match", "sum"),
    assisted_only=("assisted_only", "sum"),
    total_matched=("participant_matched", "sum"),
    unmatched=("unmatched", "sum")
)

summary["coverage_pct"] = (
    100 * summary["total_matched"]
    / summary["participants"]
).round(1)

summary = summary.sort_values(
    ["unmatched", "participants"],
    ascending=False
)

print("\nSTATE-LEVEL PARTICIPANT COVERAGE")
print("=" * 85)
print(summary.to_string())

print("\nTOTALS")
print("=" * 85)

print("Participants:", len(current))
print("Direct NAD:", len(direct_ids))
print("DeGAUSS-assisted only:",
      len(matched_ids - direct_ids))
print("Total matched:", len(matched_ids))
print("Unmatched:", 227 - len(matched_ids))

print("\nSTATE IDENTIFICATION QUALITY")
print("=" * 85)

print(
    long["state_source"].value_counts().to_string()
)

print(
    "Reported vs DeGAUSS state conflicts:",
    int(long["state_conflict"].sum())
)

# =====================================================
# 5. Address-level failure reasons by state
# =====================================================

long = long.merge(
    audit[
        [
            "query_id",
            "state_records",
            "zip_records",
            "resolution"
        ]
    ],
    on="query_id",
    how="left",
    validate="one_to_one"
)

remaining = long[
    ~long["address_matched"]
    & ~long["participant_matched"]
].copy()

remaining["resolution"] = (
    remaining["resolution"]
    .fillna("not_searchable")
)

failures = pd.crosstab(
    remaining["state"],
    remaining["resolution"]
)

failures["total"] = failures.sum(axis=1)

failures = failures.sort_values(
    "total", ascending=False
)

print("\nFAILURE REASONS FOR UNMATCHED PARTICIPANTS")
print("=" * 85)
print(failures.to_string())

# These coverage flags apply to the standardized
# queries used in the previous NAD scan.

remaining["state_records"] = pd.to_numeric(
    remaining["state_records"],
    errors="coerce"
)

remaining["zip_records"] = pd.to_numeric(
    remaining["zip_records"],
    errors="coerce"
)

missing_coverage = remaining[
    remaining["resolution"].eq(
        "state_coverage_missing"
    )
]

print("\nQUERIES WITH NO NAD STATE COVERAGE")
print("=" * 85)

if missing_coverage.empty:
    print("None")
else:
    print(
        missing_coverage.groupby("state").agg(
            address_records=("query_id", "size"),
            participants=("participant_id", "nunique")
        ).to_string()
    )

# =====================================================
# 6. Potential additional recovery from saved candidates
# =====================================================

review_reasons = [
    "locality_conflict_review",
    "fuzzy_street_review",
    "multiple_coordinates_review",
    "unit_review"
]

review = remaining[
    remaining["resolution"].isin(review_reasons)
]

print("\nPOTENTIAL ADDITIONAL RECOVERY")
print("=" * 85)

if review.empty:
    print("No remaining candidates for review.")
else:
    print(
        review.groupby("resolution").agg(
            address_records=("query_id", "size"),
            participants=("participant_id", "nunique")
        ).to_string()
    )

print(
    "\nUnique unmatched participants with candidates:",
    review["participant_id"].nunique()
)

# =====================================================
# 7. Prioritize additional state databases
# =====================================================

opportunity = remaining[
    remaining["state"].ne("Unknown")
].groupby("state").agg(
    unmatched_participants=("participant_id", "nunique"),
    unmatched_addresses=("query_id", "size")
).sort_values(
    "unmatched_participants",
    ascending=False
)

print("\nADDITIONAL STATE DATABASE OPPORTUNITIES")
print("=" * 85)
print(opportunity.head(15).to_string())

print(
    "\nUnmatched participants with unresolved states:",
    remaining.loc[
        remaining["state"].eq("Unknown"),
        "participant_id"
    ].nunique()
)

# =====================================================
# 8. Save aggregate outputs only
# =====================================================

assert_offline()

summary.to_csv(
    OUT / "participant_coverage_by_state.csv"
)

failures.to_csv(
    OUT / "address_failures_by_state.csv"
)

opportunity.to_csv(
    OUT / "state_database_opportunities.csv"
)

assert_offline()

print("\nSTATE COVERAGE AUDIT COMPLETED")
