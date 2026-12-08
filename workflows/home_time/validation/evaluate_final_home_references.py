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
OUT = ROOT / "final_reference_validation"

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

def distance(lat1, lon1, lat2, lon2):

    a1 = np.radians(lat1)
    a2 = np.radians(lat2)

    dlat = a2 - a1
    dlon = np.radians(lon2 - lon1)

    h = (
        np.sin(dlat/2)**2
        + np.cos(a1)*np.cos(a2)
        * np.sin(dlon/2)**2
    )

    return (
        2 * 6371008.8
        * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    )

# =====================================================
# 1. Load final references and cached Cortex homes
# =====================================================

refs = read(
    OUT / "expanded_reference_coordinates.csv"
)

refs = numeric(
    refs, ["latitude", "longitude"]
)

homes = read(
    ROOT / "validation_50m/"
    "inferred_homes_all_n211_seed42.csv"
)

homes = numeric(
    homes,
    ["inferred_latitude", "inferred_longitude"]
)

homes = homes[
    homes["inferred_latitude"].notna()
    & homes["inferred_longitude"].notna()
].copy()

assert not homes["participant_id"].duplicated().any()

data = refs.merge(
    homes[
        [
            "participant_id",
            "inferred_latitude",
            "inferred_longitude",
            "home_status",
            "home_confidence"
        ]
    ],
    on="participant_id",
    how="inner",
    validate="many_to_one"
)

data["cortex_reference_m"] = distance(
    data["inferred_latitude"],
    data["inferred_longitude"],
    data["latitude"],
    data["longitude"]
)

# =====================================================
# 2. Link each coordinate to its reported address
# =====================================================

addresses = read(
    ROOT / "participant_addresses.csv"
).melt(
    id_vars="participant_id",
    value_vars=["current_address", "home_address"],
    var_name="address_type",
    value_name="reported_address"
)

def address_key(s):
    return re.sub(
        r"\s+", " ",
        re.sub(r"[.,]", "", str(s).upper())
    ).strip()

addresses["address_key"] = (
    addresses["reported_address"].map(address_key)
)

data = data.merge(
    addresses[
        [
            "participant_id",
            "address_type",
            "address_key"
        ]
    ],
    on=["participant_id", "address_type"],
    validate="many_to_one"
)

# =====================================================
# 3. Load DeGAUSS coordinates for the same addresses
# =====================================================

dg = pd.concat([
    read(
        ROOT /
        "geocoding_input_geocoder_3.2.0_score_threshold_0.5.csv"
    ),
    read(
        ROOT /
        "alternative_addresses_geocoder_3.2.0_score_threshold_0.5.csv"
    )
], ignore_index=True)

dg = numeric(dg, ["lat", "lon", "score"])

dg = dg[
    dg["precision"].eq("range")
    & dg["score"].ge(.5)
    & dg["lat"].notna()
    & dg["lon"].notna()
].copy()

dg["address_key"] = dg["address"].map(address_key)

dg = dg.rename(columns={
    "lat": "degauss_latitude",
    "lon": "degauss_longitude"
})

dg_columns = [
    "participant_id",
    "address_key",
    "degauss_latitude",
    "degauss_longitude"
]

dg = dg[dg_columns].drop_duplicates()

# Exclude conflicting DeGAUSS coordinates for
# the identical reported address.

dg = dg[
    ~dg.duplicated(
        ["participant_id", "address_key"],
        keep=False
    )
]

paired = data.merge(
    dg,
    on=["participant_id", "address_key"],
    how="inner",
    validate="many_to_one"
)

paired["cortex_degauss_m"] = distance(
    paired["inferred_latitude"],
    paired["inferred_longitude"],
    paired["degauss_latitude"],
    paired["degauss_longitude"]
)

paired["reference_degauss_m"] = distance(
    paired["latitude"],
    paired["longitude"],
    paired["degauss_latitude"],
    paired["degauss_longitude"]
)

# =====================================================
# 4. Primary participant-level analysis
# =====================================================

# Use current residential address as primary.
# If unavailable, use the alternative reported
# address. This choice does not depend on GPS error.

def one_per_participant(df):

    x = df.copy()

    x["_priority"] = np.where(
        x["address_type"].eq("current_address"),
        0, 1
    )

    return (
        x.sort_values(
            ["participant_id", "_priority"]
        )
        .drop_duplicates("participant_id")
        .drop(columns="_priority")
    )

thresholds = [10, 25, 50, 100, 200, 500]

def summarize(df, col, cohort, reference):

    x = df[col].dropna()

    result = {
        "cohort": cohort,
        "reference": reference,
        "n": len(x),
        "median_m": x.median(),
        "q25_m": x.quantile(.25),
        "q75_m": x.quantile(.75),
        "p90_m": x.quantile(.90)
    }

    for t in thresholds:
        result[f"within_{t}m_pct"] = (
            100*x.le(t).mean()
        )

    return result

summary_rows = []
paired_rows = []

for label, tiers in [
    ("Existing", ["existing"]),
    (
        "Expanded",
        ["existing", "expanded_sensitivity"]
    )
]:

    d = one_per_participant(
        data[data["reference_tier"].isin(tiers)]
    )

    p = one_per_participant(
        paired[paired["reference_tier"].isin(tiers)]
    )

    summary_rows.append(
        summarize(
            d, "cortex_reference_m",
            label, "Address points"
        )
    )

    summary_rows.append(
        summarize(
            p, "cortex_reference_m",
            label + " paired", "Address points"
        )
    )

    summary_rows.append(
        summarize(
            p, "cortex_degauss_m",
            label + " paired", "DeGAUSS"
        )
    )

    delta = (
        p["cortex_degauss_m"]
        - p["cortex_reference_m"]
    )

    if len(delta) and delta.ne(0).any():
        test = wilcoxon(delta)
        pvalue = float(test.pvalue)
    else:
        pvalue = np.nan

    paired_rows.append({
        "cohort": label,
        "participants": len(p),
        "median_degauss_error_m":
            p["cortex_degauss_m"].median(),
        "median_address_point_error_m":
            p["cortex_reference_m"].median(),
        "median_reference_disagreement_m":
            p["reference_degauss_m"].median(),
        "median_paired_improvement_m":
            delta.median(),
        "participants_improved":
            int(delta.gt(0).sum()),
        "wilcoxon_p": pvalue
    })

summary = pd.DataFrame(summary_rows)
comparison = pd.DataFrame(paired_rows)

# =====================================================
# 5. Reference-source sensitivity analysis
# =====================================================

primary = one_per_participant(data)

source_rows = []

for key, g in primary.groupby(
    ["source_system", "matching_method"]
):

    source_rows.append(
        summarize(
            g,
            "cortex_reference_m",
            key[1],
            key[0]
        )
    )

source_summary = pd.DataFrame(source_rows)

# =====================================================
# 6. Report aggregate results
# =====================================================

print("\nHOME VALIDATION COVERAGE")
print("=" * 80)

print("Geocoded participants:",
      refs["participant_id"].nunique())

print("Cached detected homes:",
      homes["participant_id"].nunique())

print("Participants with reference and inferred home:",
      data["participant_id"].nunique())

print("Participants with paired DeGAUSS reference:",
      paired["participant_id"].nunique())

print("\nFINAL GEOGRAPHICAL ACCURACY")
print("=" * 80)
print(summary.round(2).to_string(index=False))

print("\nPAIRED REFERENCE COMPARISON")
print("=" * 80)
print(comparison.to_string(
    index=False,
    float_format=lambda x: f"{x:.6g}"
))

print("\nREFERENCE SOURCE SENSITIVITY")
print("=" * 80)
print(source_summary.round(2).to_string(index=False))

# =====================================================
# 7. Save private analytical results
# =====================================================

assert_offline()

data.drop(columns="address_key").to_csv(
    OUT / "address_level_home_validation.csv",
    index=False
)

paired.drop(columns="address_key").to_csv(
    OUT / "paired_address_validation.csv",
    index=False
)

summary.to_csv(
    OUT / "final_accuracy_summary.csv",
    index=False
)

comparison.to_csv(
    OUT / "paired_reference_comparison.csv",
    index=False
)

source_summary.to_csv(
    OUT / "reference_source_sensitivity.csv",
    index=False
)

assert_offline()

print("\nFINAL HOME VALIDATION COMPLETED")
