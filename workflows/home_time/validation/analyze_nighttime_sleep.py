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
STUDY = Path.home() / "dropbox_ali/Social Media Phase 2"
ACTIVE = STUDY / "active"
OUT = ROOT / "clinical_comparison" / "sleep"
OUT.mkdir(exist_ok=True, parents=True)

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

df["case"] = ""
df.loc[mask, "case"] = [
    f"P{i+1:02d}" for i in range(9)
]

# ==========================================================
# Sleep clock calculations
# ==========================================================

def clock_minutes(value):

    s = str(value).strip().upper()

    for fmt in [
        "%I:%M %p",
        "%I:%M%p",
        "%I:%M:%S %p",
        "%I:%M:%S%p"
    ]:
        try:
            t = datetime.strptime(s, fmt)
            return t.hour * 60 + t.minute + t.second / 60
        except ValueError:
            pass

    return np.nan


def circular_mean(values):

    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if not len(x):
        return np.nan

    a = x / 1440 * 2 * np.pi
    z = np.mean(np.exp(1j * a))

    if abs(z) < 1e-12:
        return np.nan

    return (np.angle(z) % (2 * np.pi)) * 1440 / (2 * np.pi)


def circular_sd_hours(values):

    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < 2:
        return np.nan

    a = x / 1440 * 2 * np.pi
    R = abs(np.mean(np.exp(1j * a)))

    if R < 1e-12:
        return np.nan

    R = min(R, 1.0)

    return np.sqrt(-2 * np.log(R)) * 24 / (2 * np.pi)


def clock_distance_hours(values, center):

    x = np.asarray(values, dtype=float)

    return np.abs(
        (x - center + 720) % 1440 - 720
    ) / 60


def clock_label(minutes):

    if not np.isfinite(minutes):
        return "NA"

    m = int(round(minutes)) % 1440

    return f"{m // 60:02d}:{m % 60:02d}"


def parse_slices(raw):

    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return ast.literal_eval(raw)


def extract_sleep(r):

    raw = ACTIVE / "survey" / f"survey_{r.mindlamp_uid}.csv"

    if not raw.exists():
        return pd.DataFrame(), 0, 0

    surveys = pd.read_csv(
        raw,
        usecols=[
            "activity",
            "timestamp",
            "temporal_slices"
        ]
    )

    daily = surveys[
        surveys["activity"].eq(ACTIVITY)
    ]

    records = []
    failures = 0

    for s in daily.itertuples(index=False):

        try:
            items = parse_slices(s.temporal_slices)

            bed = np.nan
            wake = np.nan

            for item in items:

                q = str(item["item"]).lower()

                if "fall asleep last night" in q:
                    bed = clock_minutes(item["value"])

                elif "wake up this morning" in q:
                    wake = clock_minutes(item["value"])

            timestamp = pd.to_datetime(
                float(s.timestamp),
                unit="ms",
                utc=True
            ).tz_convert(r.timezone)

            # Both questions refer to the preceding night.
            date = timestamp.date()

            duration = (
                (wake - bed) % 1440 / 60
                if np.isfinite(bed) and np.isfinite(wake)
                else np.nan
            )

            # Identical clock times are ambiguous:
            # zero hours or a complete 24-hour interval.
            if duration == 0:
                duration = np.nan

            records.append({
                "date": date,
                "bedtime_minutes": bed,
                "wake_minutes": wake,
                "sleep_interval_hours": duration
            })

        except (ValueError, TypeError, SyntaxError, KeyError):
            failures += 1

    if not records:
        return pd.DataFrame(), len(daily), failures

    sleep = pd.DataFrame(records)

    sleep["date"] = pd.to_datetime(sleep["date"])

    # Circular means for clock times; arithmetic mean
    # for intervals calculated from each submission.

    sleep = sleep.groupby("date", as_index=False).agg({
        "bedtime_minutes": circular_mean,
        "wake_minutes": circular_mean,
        "sleep_interval_hours": "mean"
    })

    return sleep, len(daily), failures


# ==========================================================
# Between-person sleep characteristics
# ==========================================================

participant_rows = []
within_rows = []

for i, r in enumerate(df.itertuples(index=False), 1):

    sleep, submissions, failures = extract_sleep(r)

    row = {
        "group": r.group,
        "case": r.case,
        "daily_submissions": submissions,
        "parse_errors": failures,
        "sleep_days": 0
    }

    if sleep.empty:
        participant_rows.append(row)
        continue

    bed = sleep["bedtime_minutes"]
    wake = sleep["wake_minutes"]
    duration = sleep["sleep_interval_hours"]

    mean_bed = circular_mean(bed)
    mean_wake = circular_mean(wake)

    row.update({
        "sleep_days": int(duration.notna().sum()),
        "bedtime_days": int(bed.notna().sum()),
        "wake_days": int(wake.notna().sum()),
        "mean_bedtime": clock_label(mean_bed),
        "mean_wake_time": clock_label(mean_wake),
        "bedtime_sd_hours": circular_sd_hours(bed),
        "wake_sd_hours": circular_sd_hours(wake),
        "sleep_mean_hours": duration.mean(),
        "sleep_sd_hours": duration.std(ddof=1),
        "sleep_interval_min": duration.min(),
        "sleep_interval_max": duration.max()
    })

    participant_rows.append(row)

    # ======================================================
    # Within-person nighttime location comparison
    # ======================================================

    if r.group == "Unidentified":

        case_number = int(r.case[1:])

        nightly = pd.read_csv(
            ROOT / "unidentified_home_nights"
            / f"U{case_number:02d}_nightly.csv"
        ).sort_values("night").reset_index(drop=True)

        # Recover the calendar dates of existing nightly
        # records. Read GPS timestamps only.
        first = np.inf
        last = -np.inf

        files = sorted(
            (STUDY / "passive/gps").glob(
                f"gps_{r.mindlamp_uid}_*.csv"
            )
        )

        assert files

        for p in files:

            t = pd.to_numeric(
                pd.read_csv(
                    p,
                    usecols=["timestamp"]
                )["timestamp"],
                errors="coerce"
            ).dropna()

            if len(t):
                first = min(first, t.min())
                last = max(last, t.max())

        start = pd.to_datetime(
            first, unit="ms", utc=True
        ).tz_convert(r.timezone).date()

        end = pd.to_datetime(
            last, unit="ms", utc=True
        ).tz_convert(r.timezone).date()

        dates = pd.date_range(start, end, freq="D")

        assert len(dates) == len(nightly), r.case

        assert nightly["night"].tolist() == list(
            range(1, len(nightly) + 1)
        )

        nightly["date"] = dates

        observed = (
            nightly["assigned_hours"].gt(0)
            & nightly["dominant_place"].notna()
        )

        comparable = (
            observed
            & observed.shift(1, fill_value=False)
        )

        changed = nightly["dominant_place"].ne(
            nightly["dominant_place"].shift(1)
        )

        nightly["condition"] = np.where(
            comparable,
            np.where(changed, "Changed", "Unchanged"),
            "Unavailable"
        )

        sleep["bedtime_deviation_hours"] = (
            clock_distance_hours(
                bed,
                mean_bed
            )
        )

        sleep["wake_deviation_hours"] = (
            clock_distance_hours(
                wake,
                mean_wake
            )
        )

        merged = nightly.merge(
            sleep,
            on="date",
            how="inner",
            validate="one_to_one"
        )

        for measure in [
            "sleep_interval_hours",
            "bedtime_deviation_hours",
            "wake_deviation_hours"
        ]:

            a = merged.loc[
                merged["condition"].eq("Unchanged"),
                measure
            ].dropna()

            b = merged.loc[
                merged["condition"].eq("Changed"),
                measure
            ].dropna()

            within_rows.append({
                "case": r.case,
                "measure": measure,
                "unchanged_days": len(a),
                "changed_days": len(b),
                "unchanged_mean": a.mean(),
                "changed_mean": b.mean(),
                "difference": b.mean() - a.mean()
            })

    if i % 20 == 0 or i == len(df):
        print(f"Processed {i}/{len(df)}", flush=True)


participants = pd.DataFrame(participant_rows)
within = pd.DataFrame(within_rows)

metrics = {
    "bedtime_sd_hours": "Bedtime variability",
    "wake_sd_hours": "Wake-time variability",
    "sleep_mean_hours": "Mean sleep interval",
    "sleep_sd_hours": "Sleep interval variability"
}

reference = participants[
    participants["group"].eq("Identified")
]

individual = participants[
    participants["group"].eq("Unidentified")
].sort_values("case")

summary_rows = []

for m in metrics:

    a = reference[m].dropna()
    b = individual[m].dropna()

    summary_rows.append({
        "measure": m,
        "identified_n": len(a),
        "unidentified_n": len(b),
        "identified_mean": a.mean(),
        "unidentified_mean": b.mean(),
        "identified_median": a.median(),
        "unidentified_median": b.median(),
        "identified_q25": a.quantile(.25),
        "identified_q75": a.quantile(.75)
    })

summary = pd.DataFrame(summary_rows)

print("\nBETWEEN-PERSON SLEEP COMPARISON")
print("=" * 100)
print(summary.round(2).to_string(index=False))

print("\nINDIVIDUAL SLEEP CHARACTERISTICS")
print("=" * 100)
print(individual[[
    "case",
    "sleep_days",
    "mean_bedtime",
    "mean_wake_time",
    *metrics.keys(),
    "sleep_interval_min",
    "sleep_interval_max"
]].round(2).to_string(index=False))

print("\nWITHIN-PERSON SLEEP COMPARISON")
print("=" * 100)
print(within.round(2).to_string(index=False))

within_summary = (
    within.dropna(subset=["difference"])
    .groupby("measure")
    .agg(
        participants=("case", "count"),
        unchanged_mean=("unchanged_mean", "mean"),
        changed_mean=("changed_mean", "mean"),
        mean_difference=("difference", "mean"),
        median_difference=("difference", "median")
    )
    .reset_index()
)

print("\nOVERALL WITHIN-PERSON RESULTS")
print("=" * 100)
print(within_summary.round(2).to_string(index=False))

print("\nSLEEP DATA QUALITY")
print("=" * 100)

print(participants.groupby("group").agg(
    participants=("group", "size"),
    mean_sleep_days=("sleep_days", "mean"),
    total_parse_errors=("parse_errors", "sum")
).round(2))

print("\nObserved sleep interval range, hours:")
print(
    participants["sleep_interval_min"].min(),
    "to",
    participants["sleep_interval_max"].max()
)

summary.to_csv(
    OUT / "sleep_group_summary.csv",
    index=False
)

individual.to_csv(
    OUT / "individual_sleep_characteristics.csv",
    index=False
)

within.to_csv(
    OUT / "within_person_sleep_comparison.csv",
    index=False
)

within_summary.to_csv(
    OUT / "within_person_sleep_summary.csv",
    index=False
)

# ==========================================================
# Figures
# ==========================================================

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

BLUE = "#245A81"
ORANGE = "#E69F00"

# Figure 1: Each participant compared with reference group

fig, axes = plt.subplots(2, 2, figsize=(11, 9))

for ax, (m, title) in zip(axes.flat, metrics.items()):

    ref = reference[m].dropna()

    ax.axvspan(
        ref.quantile(.25),
        ref.quantile(.75),
        color=BLUE,
        alpha=.10
    )

    ax.axvline(
        ref.mean(),
        color=BLUE,
        linestyle="--",
        linewidth=2
    )

    ax.scatter(
        individual[m],
        np.arange(9),
        color=ORANGE,
        s=65,
        zorder=3
    )

    ax.set_yticks(np.arange(9), individual["case"])
    ax.invert_yaxis()
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Hours")
    ax.grid(axis="x", alpha=.15)

fig.suptitle(
    "Sleep characteristics of participants with unidentified homes",
    fontsize=18,
    fontweight="bold"
)

fig.text(
    .5, .025,
    "Dashed line: identified-home group mean    "
    "Shaded area: interquartile range",
    ha="center",
    fontsize=11
)

fig.tight_layout(rect=[0, .06, 1, .93])

for ext in ["png", "pdf"]:
    fig.savefig(
        OUT / f"sleep_reference_comparison.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

# Figure 2: Within-person sleep comparison

labels = {
    "sleep_interval_hours": "Reported sleep interval",
    "bedtime_deviation_hours": "Bedtime deviation",
    "wake_deviation_hours": "Wake-time deviation"
}

fig, axes = plt.subplots(1, 3, figsize=(14, 6))

cases = individual["case"].tolist()

for ax, (m, title) in zip(axes, labels.items()):

    g = (
        within[within["measure"].eq(m)]
        .set_index("case")
        .reindex(cases)
    )

    for j, case in enumerate(cases):

        a = g.loc[case, "unchanged_mean"]
        b = g.loc[case, "changed_mean"]

        if not np.isfinite(a) or not np.isfinite(b):
            continue

        ax.plot(
            [a, b], [j, j],
            color="#B0B0B0",
            linewidth=2
        )

        ax.scatter(a, j, color=BLUE, s=65, zorder=3)
        ax.scatter(b, j, color=ORANGE, s=65, marker="D", zorder=3)

    ax.set_yticks(range(9), cases)
    ax.set_ylim(8.5, -.5)
    ax.set_xlabel("Hours")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", alpha=.15)

from matplotlib.lines import Line2D

fig.legend(
    handles=[
        Line2D(
            [], [], marker="o",
            linestyle="none", color=BLUE,
            label="Location unchanged"
        ),
        Line2D(
            [], [], marker="D",
            linestyle="none", color=ORANGE,
            label="Location changed"
        )
    ],
    loc="lower center",
    ncol=2,
    frameon=False
)

fig.suptitle(
    "Sleep in relation to nighttime location changes",
    fontsize=18,
    fontweight="bold"
)

fig.tight_layout(rect=[0, .10, 1, .92])

for ext in ["png", "pdf"]:
    fig.savefig(
        OUT / f"sleep_location_changes.{ext}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

print("\nResults saved in:", OUT)
