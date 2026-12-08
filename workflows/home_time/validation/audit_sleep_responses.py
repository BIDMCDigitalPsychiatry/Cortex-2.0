from pathlib import Path
from datetime import datetime
import ast
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media/validation_50m"
ACTIVE = Path.home() / "dropbox_ali/Social Media Phase 2/active"
OUT = ROOT / "clinical_comparison/sleep"
ACTIVITY = "0eg72bwhwmp22vjpy9bv"

home = pd.read_csv(
    ROOT / "home_validation_all_n211_seed42.csv",
    dtype={"participant_id": str, "mindlamp_uid": str}
)

cohort = pd.read_csv(
    ROOT / "address_disagreement/primary_cohort_geocoding_quality.csv",
    dtype={"participant_id": str}
)

df = cohort[["participant_id"]].merge(
    home,
    on="participant_id",
    validate="one_to_one"
).sort_values("mindlamp_uid").reset_index(drop=True)

df["group"] = np.where(
    df["home_status"].eq("low_home_confidence"),
    "Unidentified",
    "Identified"
)

mask = df["group"].eq("Unidentified")

assert len(df) == 180
assert mask.sum() == 9

df["case"] = [
    f"R{i+1:03d}" for i in range(len(df))
]

df.loc[mask, "case"] = [
    f"P{i+1:02d}" for i in range(9)
]


def parse_clock(value):

    s = str(value).strip().upper()

    for fmt in [
        "%I:%M %p",
        "%I:%M%p",
        "%I:%M:%S %p",
        "%I:%M:%S%p"
    ]:
        try:
            t = datetime.strptime(s, fmt)
            return t.hour + t.minute / 60 + t.second / 3600
        except ValueError:
            pass

    return np.nan


def circular_distance(a, b):

    return np.abs((a - b + 12) % 24 - 12)


def circular_center(x):

    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if not len(x):
        return np.nan

    # Robust circular center: observed clock time
    # minimizing total absolute circular deviation.

    loss = [
        circular_distance(x, v).sum()
        for v in x
    ]

    return x[np.argmin(loss)]


records = []

for i, r in enumerate(df.itertuples(index=False), 1):

    raw = pd.read_csv(
        ACTIVE / "survey" / f"survey_{r.mindlamp_uid}.csv",
        usecols=[
            "activity",
            "timestamp",
            "temporal_slices"
        ]
    )

    daily = raw[raw["activity"].eq(ACTIVITY)]

    for s in daily.itertuples(index=False):

        try:
            items = json.loads(s.temporal_slices)
        except (ValueError, TypeError):
            items = ast.literal_eval(s.temporal_slices)

        bed = np.nan
        wake = np.nan

        for item in items:

            q = str(item["item"]).lower()

            if "fall asleep last night" in q:
                bed = parse_clock(item["value"])

            elif "wake up this morning" in q:
                wake = parse_clock(item["value"])

        ts = pd.to_datetime(
            float(s.timestamp),
            unit="ms",
            utc=True
        ).tz_convert(r.timezone)

        records.append({
            "case": r.case,
            "group": r.group,
            "date": ts.date(),
            "bedtime": bed,
            "wake_time": wake,
            "interval": (wake - bed) % 24
        })

    if i % 30 == 0:
        print(f"Processed {i}/180", flush=True)

data = pd.DataFrame(records)

print("\nRESPONSE AVAILABILITY")
print("=" * 90)
print("Total submissions:", len(data))
print("Valid bedtimes:", data["bedtime"].notna().sum())
print("Valid wake times:", data["wake_time"].notna().sum())

data = data.dropna(
    subset=["bedtime", "wake_time"]
).copy()

# Descriptive interval bins, not exclusion thresholds.

bins = [-.001, 1, 3, 5, 7, 9, 12, 15, 18, 24]

data["interval_bin"] = pd.cut(
    data["interval"],
    bins=bins
)

print("\nREPORTED SLEEP INTERVAL DISTRIBUTION")
print("=" * 90)

print(pd.crosstab(
    data["interval_bin"],
    data["group"]
).to_string())

# Compare every response against the participant's
# other responses, without using that response
# to estimate their typical sleep schedule.

audit = []

for case, g in data.groupby("case"):

    g = g.reset_index(drop=True)

    for j, r in g.iterrows():

        # Exclude other responses from the same day
        # when estimating the usual schedule.

        others = g[g["date"].ne(r["date"])]

        if len(others) < 2:
            continue

        usual_bed = circular_center(others["bedtime"])
        usual_wake = circular_center(others["wake_time"])

        bed_dev = circular_distance(
            r["bedtime"], usual_bed
        )

        wake_dev = circular_distance(
            r["wake_time"], usual_wake
        )

        bed_flip = (r["bedtime"] + 12) % 24
        wake_flip = (r["wake_time"] + 12) % 24

        bed_flip_dev = circular_distance(
            bed_flip, usual_bed
        )

        wake_flip_dev = circular_distance(
            wake_flip, usual_wake
        )

        # Positive improvement means that reversing AM/PM
        # brings the response closer to the usual schedule.

        bed_gain = bed_dev - bed_flip_dev
        wake_gain = wake_dev - wake_flip_dev

        audit.append({
            **r.to_dict(),
            "usual_bedtime": usual_bed,
            "usual_wake_time": usual_wake,
            "bedtime_deviation": bed_dev,
            "wake_time_deviation": wake_dev,
            "bedtime_flip_improvement": bed_gain,
            "wake_flip_improvement": wake_gain,
            "interval_if_one_clock_flipped": (
                r["interval"] + 12
            ) % 24
        })

audit = pd.DataFrame(audit)

print("\nINDIVIDUAL SLEEP RESPONSE AUDIT")
print("=" * 90)

rows = []

for case, g in audit[
    audit["group"].eq("Unidentified")
].groupby("case"):

    rows.append({
        "case": case,
        "responses": len(g),
        "median_interval": g["interval"].median(),
        "minimum_interval": g["interval"].min(),
        "maximum_interval": g["interval"].max(),
        "interval_under_3h": g["interval"].lt(3).sum(),
        "interval_over_15h": g["interval"].gt(15).sum(),
        "bed_flip_closer": (
            g["bedtime_flip_improvement"].gt(0).sum()
        ),
        "wake_flip_closer": (
            g["wake_flip_improvement"].gt(0).sum()
        )
    })

summary = pd.DataFrame(rows)

print(summary.round(2).to_string(index=False))

print("\nEXTREME INTERVALS AMONG THE NINE PARTICIPANTS")
print("=" * 90)

extreme = audit[
    audit["group"].eq("Unidentified")
    & (
        audit["interval"].lt(3)
        | audit["interval"].gt(15)
    )
].copy()

# No dates or participant identifiers printed.

print(extreme[[
    "case",
    "interval",
    "interval_if_one_clock_flipped",
    "bedtime_flip_improvement",
    "wake_flip_improvement"
]].round(2).to_string(index=False))

print("\nCOHORT-WIDE EXTREME INTERVAL COUNTS")
print("=" * 90)

for group, g in audit.groupby("group"):

    flag = g["interval"].lt(3) | g["interval"].gt(15)

    print(
        group,
        "| Responses:", len(g),
        "| Extreme intervals:", flag.sum(),
        "| Percentage:", round(100 * flag.mean(), 2),
        "| Participants affected:",
        g.loc[flag, "case"].nunique()
    )

summary.to_csv(
    OUT / "individual_sleep_quality_audit.csv",
    index=False
)

audit.to_csv(
    OUT / "sleep_response_quality_audit.csv",
    index=False
)

# ==========================================================
# Visualization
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
    figsize=(12, 4.8),
    sharex=True,
    sharey=True
)

for ax, group, color in zip(
    axes,
    ["Identified", "Unidentified"],
    ["#245A81", "#E69F00"]
):

    values = data.loc[
        data["group"].eq(group),
        "interval"
    ]

    ax.hist(
        values,
        bins=np.arange(0, 25, 1),
        weights=np.ones(len(values)) / len(values) * 100,
        color=color,
        edgecolor="white"
    )

    ax.set_title(
        f"{group} home",
        fontweight="bold"
    )

    ax.set_xlabel("Reported sleep interval (hours)")
    ax.set_xticks(range(0, 25, 4))
    ax.grid(axis="y", alpha=.15)

axes[0].set_ylabel("Percentage of responses")

fig.suptitle(
    "Distribution of self-reported sleep intervals",
    fontsize=17,
    fontweight="bold"
)

fig.tight_layout(rect=[0, 0, 1, .90])

for ext in ["png", "pdf"]:

    fig.savefig(
        OUT / f"sleep_interval_quality_distribution.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nAudit saved in:", OUT)
