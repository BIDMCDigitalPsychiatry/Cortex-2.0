import os
import ast
import re
import ipaddress
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

os.umask(0o077)

# =====================================================
# Offline protection
# =====================================================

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
REF = ROOT / "final_reference_validation"
OUT = REF / "dual_address_validation"

OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False
    )

def numeric(df, columns):
    for col in columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )
    return df

def address_key(s):
    return re.sub(
        r"\s+", " ",
        re.sub(r"[.,]", "", str(s).upper())
    ).strip()

# =====================================================
# 1. Load existing validation results
# =====================================================

data = read(
    REF / "address_level_home_validation.csv"
)

data = numeric(
    data,
    [
        "cortex_reference_m",
        "latitude",
        "longitude",
        "home_confidence"
    ]
)

paired = read(
    REF / "paired_address_validation.csv"
)

paired = numeric(
    paired,
    [
        "cortex_reference_m",
        "cortex_degauss_m",
        "reference_degauss_m"
    ]
)

addresses = read(
    ROOT / "participant_addresses.csv"
)

addresses["same_reported_address"] = (
    addresses["current_address"].map(address_key)
    == addresses["home_address"].map(address_key)
)

data = data.merge(
    addresses[
        [
            "participant_id",
            "same_reported_address"
        ]
    ],
    on="participant_id",
    validate="many_to_one"
)

assert data["participant_id"].nunique() == 166
assert paired["participant_id"].nunique() == 153

# =====================================================
# 2. Participant-level distances to either address
# =====================================================

def participant_summary(df):

    rows = []

    for pid, g in df.groupby("participant_id"):

        g = g.dropna(
            subset=["cortex_reference_m"]
        )

        if g.empty:
            continue

        current = g[
            g["address_type"].eq("current_address")
        ]

        alternative = g[
            g["address_type"].eq("home_address")
        ]

        current_m = (
            current["cortex_reference_m"].iloc[0]
            if len(current) else np.nan
        )

        alternative_m = (
            alternative["cortex_reference_m"].iloc[0]
            if len(alternative) else np.nan
        )

        best = g.loc[
            g["cortex_reference_m"].idxmin()
        ]

        same = bool(
            g["same_reported_address"].iloc[0]
        )

        if same:
            availability = "same_reported_address"

        elif len(current) and len(alternative):
            availability = "both_distinct_addresses"

        else:
            availability = "one_of_two_addresses"

        rows.append({
            "participant_id": pid,
            "current_address_m": current_m,
            "alternative_address_m": alternative_m,
            "current_first_m": (
                current_m
                if np.isfinite(current_m)
                else alternative_m
            ),
            "either_address_m":
                best["cortex_reference_m"],
            "closest_address_type":
                best["address_type"],
            "closest_reference_source":
                best["source_system"],
            "closest_matching_method":
                best["matching_method"],
            "reference_availability": availability,
            "same_reported_address": same,
            "available_address_types":
                g["address_type"].nunique()
        })

    return pd.DataFrame(rows)

existing = participant_summary(
    data[data["reference_tier"].eq("existing")]
)

expanded = participant_summary(data)

assert len(existing) == 152
assert len(expanded) == 166

print("\nREFERENCE AVAILABILITY")
print("=" * 75)

print(
    expanded["reference_availability"]
    .value_counts().to_string()
)

# =====================================================
# 3. Main geographical validation
# =====================================================

thresholds = [10, 25, 50, 100, 200]

def summarize(values, cohort, method):

    x = values.dropna()

    row = {
        "cohort": cohort,
        "method": method,
        "n": len(x),
        "median_m": x.median(),
        "q25_m": x.quantile(.25),
        "q75_m": x.quantile(.75),
        "p90_m": x.quantile(.90)
    }

    for t in thresholds:

        row[f"within_{t}m_n"] = int(
            x.le(t).sum()
        )

        row[f"within_{t}m_pct"] = (
            100*x.le(t).mean()
        )

    return row

summary_rows = []

for label, df in [
    ("Existing", existing),
    ("Expanded", expanded)
]:

    summary_rows.append(
        summarize(
            df["either_address_m"],
            label,
            "Either reported address"
        )
    )

    summary_rows.append(
        summarize(
            df["current_address_m"],
            label,
            "Current address only"
        )
    )

    summary_rows.append(
        summarize(
            df["current_first_m"],
            label,
            "Previous current-first method"
        )
    )

summary = pd.DataFrame(summary_rows)

display_columns = [
    "cohort",
    "method",
    "n",
    "median_m",
    "q25_m",
    "q75_m",
    "p90_m"
] + [
    f"within_{t}m_pct"
    for t in thresholds
]

print("\nMAIN GEOGRAPHICAL VALIDATION")
print("=" * 75)

print(
    summary[display_columns]
    .round(2).to_string(index=False)
)

# =====================================================
# 4. Validation by address availability
# =====================================================

availability_rows = []

for group, g in expanded.groupby(
    "reference_availability"
):

    availability_rows.append(
        summarize(
            g["either_address_m"],
            group,
            "Either available address"
        )
    )

availability_summary = pd.DataFrame(
    availability_rows
)

print("\nVALIDATION BY ADDRESS AVAILABILITY")
print("=" * 75)

print(
    availability_summary[display_columns]
    .round(2).to_string(index=False)
)

# =====================================================
# 5. Paired comparison with DeGAUSS
# =====================================================

# Both methods must use exactly the same set of
# reported addresses available to both geocoders.
#
# Each geocoder can have a different closest address.
# This measures agreement with the reported address
# set, rather than with one fixed address.

paired_rows = []
paired_participants = []

for label, p in [
    (
        "Existing",
        paired[
            paired["reference_tier"].eq("existing")
        ]
    ),
    ("Expanded", paired)
]:

    p = p.dropna(
        subset=[
            "cortex_reference_m",
            "cortex_degauss_m"
        ]
    )

    g = p.groupby("participant_id").agg(
        address_point_m=(
            "cortex_reference_m", "min"
        ),
        degauss_m=(
            "cortex_degauss_m", "min"
        ),
        common_address_types=(
            "address_type", "nunique"
        )
    ).reset_index()

    g["cohort"] = label

    g["improvement_m"] = (
        g["degauss_m"]
        - g["address_point_m"]
    )

    paired_participants.append(g)

    paired_rows.append(
        summarize(
            g["address_point_m"],
            label,
            "Address points"
        )
    )

    paired_rows.append(
        summarize(
            g["degauss_m"],
            label,
            "DeGAUSS"
        )
    )

paired_summary = pd.DataFrame(paired_rows)

paired_people = pd.concat(
    paired_participants,
    ignore_index=True
)

print("\nPAIRED DUAL-ADDRESS VALIDATION")
print("=" * 75)

print(
    paired_summary[display_columns]
    .round(2).to_string(index=False)
)

comparison_rows = []

for label, g in paired_people.groupby("cohort"):

    delta = g["improvement_m"]

    pvalue = (
        float(wilcoxon(delta).pvalue)
        if len(delta) and delta.ne(0).any()
        else np.nan
    )

    comparison_rows.append({
        "cohort": label,
        "participants": len(g),
        "median_degauss_m":
            g["degauss_m"].median(),
        "median_address_point_m":
            g["address_point_m"].median(),
        "median_paired_improvement_m":
            delta.median(),
        "participants_improved":
            int(delta.gt(0).sum()),
        "participants_improved_pct":
            100*delta.gt(0).mean(),
        "wilcoxon_p": pvalue
    })

comparison = pd.DataFrame(comparison_rows)

print("\nPAIRED GEOCODER COMPARISON")
print("=" * 75)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6g}"
    )
)

# =====================================================
# 6. Quantify improvement from dual-address validation
# =====================================================

print("\nEFFECT OF CONSIDERING BOTH REPORTED ADDRESSES")
print("=" * 75)

print(
    "Participants with a smaller distance:",
    int(
        expanded["either_address_m"]
        .lt(expanded["current_first_m"]).sum()
    )
)

for t in thresholds:

    before = expanded["current_first_m"].le(t)
    after = expanded["either_address_m"].le(t)

    print(
        f"Within {t} m:"
        f" {int(before.sum())} -> {int(after.sum())}"
        f" (+{int((after & ~before).sum())})"
    )

# =====================================================
# 7. Identify remaining discrepancies
# =====================================================

remaining = expanded[
    expanded["either_address_m"].gt(100)
].copy()

remaining["distance_group"] = pd.cut(
    remaining["either_address_m"],
    bins=[100, 200, 1000, 10000, np.inf],
    labels=[
        "100-200 m",
        "200 m-1 km",
        "1-10 km",
        ">10 km"
    ]
)

print("\nREMAINING DISCREPANCIES BEYOND 100 M")
print("=" * 75)

print("Participants:", len(remaining))

print("\nBy distance:")
print(
    remaining["distance_group"]
    .value_counts(sort=False).to_string()
)

print("\nBy reference availability:")

print(
    remaining["reference_availability"]
    .value_counts().to_string()
)

print("\nBy distance and reference availability:")

print(pd.crosstab(
    remaining["distance_group"],
    remaining["reference_availability"]
).to_string())

print("\nRemaining discrepancy distance (meters):")

print(
    remaining["either_address_m"]
    .describe().round(2).to_string()
)

# =====================================================
# 8. Save private analytical outputs
# =====================================================

assert_offline()

expanded.to_csv(
    OUT / "participant_dual_address_validation.csv",
    index=False
)

summary.to_csv(
    OUT / "main_validation_summary.csv",
    index=False
)

availability_summary.to_csv(
    OUT / "address_availability_summary.csv",
    index=False
)

paired_summary.to_csv(
    OUT / "paired_dual_address_summary.csv",
    index=False
)

comparison.to_csv(
    OUT / "paired_geocoder_comparison.csv",
    index=False
)

paired_people.to_csv(
    OUT / "paired_participant_distances.csv",
    index=False
)

remaining.to_csv(
    OUT / "remaining_discrepancies_over_100m.csv",
    index=False
)

assert_offline()

print("\nDUAL-ADDRESS VALIDATION COMPLETED")
