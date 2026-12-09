import os
import ast
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon

os.umask(0o077)

# Reuse the previously established offline safety check,
# without executing the address-matching script itself.

source = Path(__file__).with_name(
    "match_nad_addresses.py"
)

tree = ast.parse(source.read_text())

check = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "assert_offline"
)

import re
import ipaddress

module = ast.Module(
    body=[check],
    type_ignores=[]
)

exec(
    compile(module, str(source), "exec"),
    globals()
)

assert_offline()

ROOT = Path.home() / "Research/degauss_social_media"
VAL = ROOT / "validation_50m"
OUT = ROOT / "nad_validation"
RESULTS = OUT / "comparison"
RESULTS.mkdir(parents=True, exist_ok=True)

# ==========================================================
# Load existing results
# ==========================================================

def read(path):
    return pd.read_csv(
        path,
        dtype={"participant_id": str}
    )

nad = read(
    OUT / "nad_address_matches.csv"
)

addresses = read(
    ROOT / "participant_addresses.csv"
)

current = read(
    ROOT /
    "geocoding_input_geocoder_3.2.0_score_threshold_0.5.csv"
)

alternative = read(
    ROOT /
    "alternative_addresses_geocoder_3.2.0_score_threshold_0.5.csv"
)

homes = read(
    VAL / "home_validation_all_n211_seed42.csv"
)

cohorts = read(
    VAL / "address_agreement/"
    "participant_validation_cohorts.csv"
)

# ==========================================================
# Ensure we are comparing identical addresses
# ==========================================================

def normalize_address(s):

    return (
        s.fillna("")
        .astype(str)
        .str.upper()
        .str.replace(r"[.,]", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

address_long = addresses.melt(
    id_vars="participant_id",
    value_vars=[
        "current_address",
        "home_address"
    ],
    var_name="address_type",
    value_name="reported_address"
)

address_long["address_key"] = normalize_address(
    address_long["reported_address"]
)

geocodes = pd.concat([
    current.assign(source="current"),
    alternative.assign(source="alternative")
], ignore_index=True)

geocodes["address_key"] = normalize_address(
    geocodes["address"]
)

geocodes["lat"] = pd.to_numeric(
    geocodes["lat"], errors="coerce"
)

geocodes["lon"] = pd.to_numeric(
    geocodes["lon"], errors="coerce"
)

geocodes = geocodes.dropna(
    subset=["lat", "lon"]
)

geocodes = geocodes[
    geocodes["lat"].between(-90, 90)
    & geocodes["lon"].between(-180, 180)
].copy()

geocodes = geocodes[
    geocodes["precision"].eq("range")
    & pd.to_numeric(
        geocodes["score"], errors="coerce"
    ).ge(.5)
].copy()

# Identical address keys with conflicting coordinates
# are not resolved using GPS proximity.

keys = ["participant_id", "address_key"]

geocodes = geocodes.drop_duplicates(
    subset=keys + ["lat", "lon"]
)

conflicting = geocodes.duplicated(
    subset=keys,
    keep=False
)

print(
    "Conflicting DeGAUSS records excluded:",
    int(conflicting.sum())
)

geocodes = geocodes[~conflicting].copy()

geocodes = geocodes.rename(columns={
    "lat": "degauss_lat",
    "lon": "degauss_lon",
    "score": "degauss_score",
    "precision": "degauss_precision"
})

# ==========================================================
# Match reference records
# ==========================================================

nad = nad[
    nad["match_status"].isin([
        "address_match",
        "unit_match",
        "building_match"
    ])
].copy()

nad = nad.rename(columns={
    "latitude": "nad_lat",
    "longitude": "nad_lon"
})

d = nad.merge(
    address_long[
        [
            "participant_id",
            "address_type",
            "address_key"
        ]
    ],
    on=["participant_id", "address_type"],
    validate="one_to_one"
)

d = d.merge(
    geocodes[
        keys + [
            "degauss_lat",
            "degauss_lon",
            "degauss_score",
            "degauss_precision"
        ]
    ],
    on=keys,
    validate="many_to_one"
)

d = d.merge(
    homes[
        [
            "participant_id",
            "inferred_latitude",
            "inferred_longitude",
            "home_confidence",
            "home_error_m"
        ]
    ],
    on="participant_id",
    validate="many_to_one"
)

d = d.dropna(subset=[
    "inferred_latitude",
    "inferred_longitude",
    "nad_lat",
    "nad_lon"
])

# Avoid counting the same current and mailing
# address twice for the same participant.

d = d.drop_duplicates(
    subset=[
        "participant_id",
        "address_key",
        "nad_lat",
        "nad_lon",
        "degauss_lat",
        "degauss_lon"
    ]
).copy()

# ==========================================================
# Geographical distances
# ==========================================================

def distance(lat1, lon1, lat2, lon2):

    lat1, lon1, lat2, lon2 = [
        np.radians(
            np.asarray(x, dtype=float)
        )
        for x in [lat1, lon1, lat2, lon2]
    ]

    a = (
        np.sin((lat2-lat1)/2)**2
        + np.cos(lat1)*np.cos(lat2)
        * np.sin((lon2-lon1)/2)**2
    )

    return 6371000 * 2 * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )

d["degauss_nad_m"] = distance(
    d["degauss_lat"],
    d["degauss_lon"],
    d["nad_lat"],
    d["nad_lon"]
)

d["cortex_degauss_m"] = distance(
    d["inferred_latitude"],
    d["inferred_longitude"],
    d["degauss_lat"],
    d["degauss_lon"]
)

d["cortex_nad_m"] = distance(
    d["inferred_latitude"],
    d["inferred_longitude"],
    d["nad_lat"],
    d["nad_lon"]
)

d["improvement_m"] = (
    d["cortex_degauss_m"]
    - d["cortex_nad_m"]
)

# Only explicitly documented structure-level
# placement is included in the strict subset.

d["structure_level"] = (
    d["placement"].fillna("").isin([
        "Structure - Rooftop",
        "Structure - Entrance"
    ])
)

assert_offline()

print("\nMATCHED VALIDATION SAMPLE")
print("=" * 75)

print("Unique addresses:", len(d))
print("Participants:", d["participant_id"].nunique())

print(
    "Structure-level addresses:",
    int(d["structure_level"].sum())
)

print(
    "Structure-level participants:",
    d.loc[
        d["structure_level"],
        "participant_id"
    ].nunique()
)

# ==========================================================
# Summary functions
# ==========================================================

summary_rows = []

def summarize(label, x, paired_test=False):

    print("\n" + label)
    print("=" * 75)

    print("Records:", len(x))
    print(
        "Participants:",
        x["participant_id"].nunique()
    )

    if x.empty:
        print("No eligible records.")
        return

    for col, name in [
        ("degauss_nad_m", "DeGAUSS vs NAD"),
        ("cortex_degauss_m", "Cortex vs DeGAUSS"),
        ("cortex_nad_m", "Cortex vs NAD")
    ]:

        values = x[col].dropna()

        print(
            f"\n{name}:"
            f"\n  Mean: {values.mean():,.2f} m"
            f"\n  Median: {values.median():,.2f} m"
            f"\n  IQR: {values.quantile(.25):,.2f}"
            f"–{values.quantile(.75):,.2f} m"
        )

        result = {
            "sample": label,
            "comparison": name,
            "n": len(values),
            "mean_m": values.mean(),
            "median_m": values.median(),
            "q1_m": values.quantile(.25),
            "q3_m": values.quantile(.75)
        }

        for t in [25, 50, 100, 200, 500]:

            n = int(values.le(t).sum())
            pct = 100*n/len(values)

            result[f"within_{t}m_n"] = n
            result[f"within_{t}m_pct"] = pct

            print(
                f"  Within {t:3d} m: "
                f"{n}/{len(values)} ({pct:.1f}%)"
            )

        summary_rows.append(result)

    delta = x["improvement_m"]

    print("\nPAIRED CHANGE")

    print(
        "Median individual improvement:",
        round(delta.median(), 2), "m"
    )

    print("Improved:", int(delta.gt(0).sum()))
    print("Worsened:", int(delta.lt(0).sum()))
    print("Unchanged:", int(delta.eq(0).sum()))

    if paired_test and delta.ne(0).any():

        stat, p = wilcoxon(delta)

        print("Paired Wilcoxon p:", round(p, 6))


summarize("ALL UNIQUE MATCHED ADDRESSES", d)

summarize(
    "STRUCTURE-LEVEL ADDRESSES",
    d[d["structure_level"]]
)

# ==========================================================
# Participant-level comparison
# ==========================================================

# Select the original nearest DeGAUSS reference
# among addresses available in BOTH databases.
# Evaluate NAD at that identical address.

def participant_comparison(x):

    if x.empty:
        return x.copy()

    return (
        x.sort_values([
            "cortex_degauss_m",
            "address_type"
        ])
        .drop_duplicates("participant_id")
        .copy()
    )

p = participant_comparison(d)

strict = participant_comparison(
    d[d["structure_level"]]
)

summarize(
    "PARTICIPANT LEVEL: SAME ADDRESS",
    p,
    paired_test=True
)

summarize(
    "PARTICIPANT LEVEL: STRUCTURE-LEVEL",
    strict,
    paired_test=True
)

# ==========================================================
# Investigate original geographical discrepancies
# ==========================================================

labels = [
    "0–50 m",
    "50–100 m",
    "100–200 m",
    "200–500 m",
    ">500 m"
]

p["distance_group"] = pd.cut(
    p["cortex_degauss_m"],
    bins=[0, 50, 100, 200, 500, np.inf],
    labels=labels,
    include_lowest=True
)

group_summary = p.groupby(
    "distance_group",
    observed=True
).agg(
    participants=("participant_id", "size"),
    degauss_nad_m=("degauss_nad_m", "median"),
    cortex_degauss_m=("cortex_degauss_m", "median"),
    cortex_nad_m=("cortex_nad_m", "median"),
    improvement_m=("improvement_m", "median"),
    improved_pct=(
        "improvement_m",
        lambda x: 100*x.gt(0).mean()
    )
)

print("\nORIGINAL DISCREPANCY GROUPS")
print("=" * 100)

print(
    group_summary.round(2).to_string()
)

# ==========================================================
# Save outputs without addresses or coordinates
# ==========================================================

safe_columns = [
    "participant_id",
    "address_type",
    "placement",
    "structure_level",
    "degauss_nad_m",
    "cortex_degauss_m",
    "cortex_nad_m",
    "improvement_m"
]

d[safe_columns].to_csv(
    RESULTS / "paired_address_distances.csv",
    index=False
)

p[safe_columns + ["distance_group"]].to_csv(
    RESULTS / "participant_paired_distances.csv",
    index=False
)

pd.DataFrame(summary_rows).to_csv(
    RESULTS / "geocoder_comparison_summary.csv",
    index=False
)

group_summary.to_csv(
    RESULTS / "geographical_discrepancy_groups.csv"
)

# ==========================================================
# Cumulative geographical agreement figure
# ==========================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5.2),
    sharey=True
)

thresholds = np.linspace(0, 500, 501)

for ax, data, title in [
    (
        axes[0],
        p,
        "All matched participants"
    ),
    (
        axes[1],
        strict,
        "Structure-level references"
    )
]:

    if data.empty:
        ax.set_visible(False)
        continue

    for col, label, color in [
        (
            "cortex_degauss_m",
            "DeGAUSS",
            "#E69F00"
        ),
        (
            "cortex_nad_m",
            "NAD",
            "#245A81"
        )
    ]:

        values = data[col].to_numpy()

        agreement = np.array([
            100*np.mean(values <= t)
            for t in thresholds
        ])

        ax.plot(
            thresholds,
            agreement,
            color=color,
            linewidth=2.8,
            label=(
                f"{label}: median "
                f"{np.median(values):.1f} m"
            )
        )

    ax.set_title(
        f"{title}\n(n = {len(data)})",
        fontweight="bold"
    )

    ax.set_xlim(0, 500)
    ax.set_ylim(0, 105)

    ax.set_xticks([
        0, 50, 100, 200, 300, 400, 500
    ])

    ax.set_xlabel(
        "Distance to reference address (m)"
    )

    ax.grid(alpha=.12)
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=10
    )

axes[0].set_ylabel(
    "Cumulative geographical agreement (%)"
)

fig.suptitle(
    "Independent address-point validation",
    fontsize=17,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, .92])

for ext in ["png", "pdf", "svg"]:

    fig.savefig(
        RESULTS / f"nad_degauss_agreement.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

assert_offline()

print("\nCOMPARISON COMPLETED")
print("Results saved in:", RESULTS)
