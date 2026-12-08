from pathlib import Path
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import spearmanr

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media/validation_50m"

CACHE = ROOT / "cohort_nighttime_features"
OUT = ROOT / "geographical_uncertainty"
OUT.mkdir(parents=True, exist_ok=True)

validation = pd.read_csv(
    ROOT / "address_agreement/participant_validation_cohorts.csv",
    dtype={"participant_id": str}
)

crosswalk = pd.read_csv(
    CACHE / "participant_crosswalk.csv",
    dtype={"participant_id": str}
)

selected = validation[
    validation["validation_cohort"].isin([
        "concordant_range",
        "dual_reference_range"
    ])
].copy()

selected["reference_distance_m"] = np.where(
    selected["validation_cohort"].eq("concordant_range"),
    selected["home_error_m"],
    selected["nearest_reference_error_m"]
)

selected = selected.merge(
    crosswalk[["participant_id", "case"]],
    on="participant_id",
    validate="one_to_one"
)

assert len(selected) == 171
assert selected["reference_distance_m"].notna().all()

# ==========================================================
# Distance and weighted statistics
# ==========================================================

def haversine(lat1, lon1, lat2, lon2):

    lat1, lon1, lat2, lon2 = map(
        np.radians,
        [lat1, lon1, lat2, lon2]
    )

    a = (
        np.sin((lat2-lat1)/2)**2
        + np.cos(lat1)*np.cos(lat2)
        * np.sin((lon2-lon1)/2)**2
    )

    return 6371000 * 2 * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )


def weighted_quantile(values, weights, q):

    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)

    valid = (
        np.isfinite(x)
        & np.isfinite(w)
        & (w > 0)
    )

    x, w = x[valid], w[valid]

    if not len(x):
        return np.nan

    order = np.argsort(x)
    x, w = x[order], w[order]

    cumulative = np.cumsum(w) / w.sum()

    return x[
        min(
            np.searchsorted(cumulative, q),
            len(x)-1
        )
    ]


# ==========================================================
# Analyze saved nighttime home episodes
# ==========================================================

rows = []

for i, r in enumerate(selected.itertuples(index=False), 1):

    folder = CACHE / "participants" / r.case

    f = pd.read_csv(
        folder / "features.csv"
    ).iloc[0]

    places = pd.read_csv(
        folder / "places.csv.gz"
    )

    assignments = pd.read_csv(
        folder / "place_assignments.csv.gz"
    )

    nightly = pd.read_csv(
        folder / "nightly.csv"
    )

    home_id = f["cortex_home_location_id"]
    tz = f["timezone"]

    home_place = places[
        places["place_candidate_id"].eq(home_id)
    ]

    assert len(home_place) == 1, r.case

    home_place = home_place.iloc[0]

    home_lat = home_place["representative_latitude"]
    home_lon = home_place["representative_longitude"]

    a = assignments[
        assignments["place_candidate_id"].eq(home_id)
    ].copy()

    starts = a["episode_start_ms"].to_numpy(float)
    ends = a["episode_end_ms"].to_numpy(float)

    weights = np.zeros(len(a))

    # Use the same local midnight–06:00 window
    # as the original Cortex home validation.

    for date in nightly["date"]:

        lo = pd.Timestamp(
            f"{date} 00:00:00"
        ).tz_localize(tz).timestamp() * 1000

        hi = pd.Timestamp(
            f"{date} 06:00:00"
        ).tz_localize(tz).timestamp() * 1000

        weights += np.maximum(
            0,
            np.minimum(ends, hi)
            - np.maximum(starts, lo)
        )

    a["nighttime_weight"] = weights

    a = a[a["nighttime_weight"].gt(0)].copy()

    assert len(a) > 0, r.case

    w = a["nighttime_weight"].to_numpy(float)

    # Spatial dispersion of home episode anchors
    # relative to the final inferred home.

    dispersion = haversine(
        a["anchor_latitude"].to_numpy(float),
        a["anchor_longitude"].to_numpy(float),
        home_lat,
        home_lon
    )

    # Alternative representative location using
    # nighttime episode anchors only.

    lat = a["anchor_latitude"].to_numpy(float)
    lon = a["anchor_longitude"].to_numpy(float)

    valid = (
        np.isfinite(lat)
        & np.isfinite(lon)
    )

    assert valid.any()

    lat_rad = np.radians(lat[valid])
    lon_rad = np.radians(lon[valid])

    vx = np.average(
        np.cos(lat_rad)*np.cos(lon_rad),
        weights=w[valid]
    )

    vy = np.average(
        np.cos(lat_rad)*np.sin(lon_rad),
        weights=w[valid]
    )

    vz = np.average(
        np.sin(lat_rad),
        weights=w[valid]
    )

    nighttime_lat = np.degrees(
        np.arctan2(vz, np.hypot(vx, vy))
    )

    nighttime_lon = np.degrees(
        np.arctan2(vy, vx)
    )

    estimation_shift = float(
        haversine(
            nighttime_lat,
            nighttime_lon,
            home_lat,
            home_lon
        )
    )

    rows.append({
        "case": r.case,
        "validation_cohort": r.validation_cohort,
        "reference_distance_m": r.reference_distance_m,
        "home_confidence": f["home_confidence"],
        "home_nighttime_hours": w.sum()/3600000,
        "home_episodes": len(a),

        "median_anchor_accuracy_m": weighted_quantile(
            a["anchor_accuracy_m"], w, .50
        ),

        "p90_anchor_accuracy_m": weighted_quantile(
            a["anchor_accuracy_m"], w, .90
        ),

        "median_endpoint_accuracy_m": weighted_quantile(
            a["max_endpoint_accuracy_m"], w, .50
        ),

        "median_support_radius_m": weighted_quantile(
            a["support_radius_m"], w, .50
        ),

        "median_spatial_dispersion_m": weighted_quantile(
            dispersion, w, .50
        ),

        "p90_spatial_dispersion_m": weighted_quantile(
            dispersion, w, .90
        ),

        "nighttime_center_shift_m": estimation_shift
    })

    if i % 20 == 0 or i == len(selected):
        print(f"Processed {i}/171", flush=True)


results = pd.DataFrame(rows)

results["distance_group"] = pd.cut(
    results["reference_distance_m"],
    bins=[0, 50, 100, 200, 500, np.inf],
    labels=[
        "0–50 m",
        "50–100 m",
        "100–200 m",
        "200–500 m",
        ">500 m"
    ],
    include_lowest=True
)

metrics = [
    "median_anchor_accuracy_m",
    "p90_anchor_accuracy_m",
    "median_endpoint_accuracy_m",
    "median_support_radius_m",
    "median_spatial_dispersion_m",
    "p90_spatial_dispersion_m",
    "nighttime_center_shift_m",
    "home_confidence"
]

# ==========================================================
# Group summaries
# ==========================================================

grouped = results.groupby(
    "distance_group",
    observed=True
)

summary = grouped[metrics].median()

summary.insert(
    0, "participants", grouped.size()
)

print("\nGEOGRAPHICAL DISCREPANCY INVESTIGATION")
print("=" * 110)

print(summary.round(2).T.to_string())

# ==========================================================
# Correlations
# ==========================================================

correlations = []

for sample, g in [
    ("All 171", results),
    (
        "Within 500 m",
        results[results["reference_distance_m"].le(500)]
    )
]:

    for metric in metrics:

        d = g[
            ["reference_distance_m", metric]
        ].dropna()

        rho, p = spearmanr(
            d["reference_distance_m"],
            d[metric]
        )

        correlations.append({
            "sample": sample,
            "metric": metric,
            "n": len(d),
            "rho": rho,
            "p_value": p
        })

correlations = pd.DataFrame(correlations)

print("\nASSOCIATIONS WITH GEOGRAPHICAL DISTANCE")
print("=" * 110)

print(
    correlations.round(4).to_string(index=False)
)

# ==========================================================
# Save aggregate and participant-level audit
# ==========================================================

results.to_csv(
    OUT / "participant_geographical_uncertainty.csv",
    index=False
)

summary.to_csv(
    OUT / "geographical_uncertainty_summary.csv"
)

correlations.to_csv(
    OUT / "geographical_uncertainty_correlations.csv",
    index=False
)

# ==========================================================
# Figure
# ==========================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

panels = {
    "median_anchor_accuracy_m":
        "Reported GPS uncertainty",

    "p90_spatial_dispersion_m":
        "Spatial dispersion around inferred home",

    "nighttime_center_shift_m":
        "Change using nighttime-only center"
}

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5.5)
)

labels = summary.index.astype(str).tolist()

for ax, (metric, title) in zip(
    axes, panels.items()
):

    values = summary[metric].to_numpy()

    ax.bar(
        range(len(values)),
        values,
        color="#245A81",
        width=.65
    )

    for j, value in enumerate(values):

        if np.isfinite(value):

            ax.annotate(
                f"{value:.1f}",
                (j, value),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=10
            )

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=30,
        ha="right"
    )

    ax.set_title(
        title,
        fontweight="bold",
        fontsize=13,
        pad=15
    )

    ax.set_ylabel("Meters")
    ax.set_xlabel("Distance to reference address")
    ax.set_ylim(bottom=0)
    ax.margins(y=.20)

    ax.grid(axis="y", alpha=.12)
    ax.set_axisbelow(True)

fig.suptitle(
    "Sources of geographical disagreement in home detection",
    fontsize=18,
    fontweight="bold"
)

fig.text(
    .5, .025,
    "Group medians of participant-level estimates "
    "derived from saved nighttime home episodes.",
    ha="center",
    fontsize=10,
    color="#555555"
)

fig.tight_layout(
    rect=[0, .07, 1, .90]
)

for ext in ["png", "pdf"]:

    fig.savefig(
        OUT / f"home_geographical_uncertainty.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nResults saved in:", OUT)
